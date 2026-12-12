"""Last-position interventions and fixed-final-scale attribution for Qwen3."""
from contextlib import ExitStack
from collections import defaultdict
import torch
import torch.nn.functional as F
from round3 import pad
from probe import variants


def token(tok,s):
    ids=tok.encode(s,add_special_tokens=False)
    if len(ids)!=1 or tok.decode(ids)!=s:
        raise ValueError(f'Expected one token for {s!r}')
    return ids[0]


def metric(rows,scores):
    # Positive margins favor the requested output. Ties are failures.
    labels=torch.tensor([r['answer'] for r in rows])
    z=scores['scores']
    own=z.gather(1,labels[:,None]).flatten()
    other=z.masked_fill(F.one_hot(labels,z.shape[1]).bool(),-torch.inf).amax(1)
    m=own-other
    ok=m>0
    d=dict(n=len(rows),correct=int(ok.sum()),margin=float(m.mean()),
           native_correct=int((scores['native']==labels).sum()),margins=m.tolist(),
           logits=z.tolist(),native=scores['native'].tolist())
    if z.shape[1]==2:
        d.update(left_bias=float((z[:,0]-z[:,1]).mean()),both=int(ok.reshape(-1,2).all(1).sum()))
    if 'goal' in rows[0]:
        d.pop('both',None)
        d.update(cells=ok.reshape(-1,4).sum(0).tolist(),quartets=int(ok.reshape(-1,4).all(1).sum()),
                 cell_margins=m.reshape(-1,4).mean(0).tolist())
    return d


class Runner:
    def __init__(self,p,batch):
        self.p=p
        self.b=batch
        self.alias=[list(variants(p.tok,w)) for w in ('left','right')]
        self.opp=token(p.tok,' opposite')
        self.axis=F.normalize(p.model.lm_head.weight[self.opp].float(),dim=0)

    @torch.inference_mode()
    def run(self,rows,edits=None,capture=False,aliases=None,trace=False):
        p=self.p
        aliases=aliases or self.alias
        data=defaultdict(list)
        for start in range(0,len(rows),self.b):
            chunk=rows[start:start+self.b]
            x,mask=pad(p,[r['ids'] for r in chunk])
            store={}
            def change(y,i,part):
                h=y[:,-1]
                if capture:
                    store[part,i]=h.clone()
                fn=(edits or {}).get((part,i))
                if fn is None:
                    return y
                v=y.clone()
                v[:,-1]=fn(h.float(),start).to(h.dtype)
                return v

            with ExitStack() as stack:
                for i,block in enumerate(p.layers):
                    op=block.self_attn.o_proj
                    if capture or ('head',i) in (edits or {}):
                        stack.callback(op.register_forward_pre_hook(
                            lambda m,a,i=i:(change(a[0],i,'head'),)).remove)
                    for part,mod in [('attn',op),('mlp',block.mlp),('res',block)]:
                        if capture or (part,i) in (edits or {}):
                            stack.callback(mod.register_forward_hook(
                                lambda m,a,y,i=i,k=part:change(y,i,k)).remove)
                    if trace:
                        def values(m,a,y,i=i):
                            store['values',i]=y
                        stack.callback(block.self_attn.v_proj.register_forward_hook(values).remove)
                out=p.model.model(input_ids=x,attention_mask=mask,use_cache=False,
                     position_ids=(mask.cumsum(-1)-1).clamp_min(0),output_attentions=trace)
            logits=p.model.lm_head(out.last_hidden_state[:,-1]).float()
            top=logits.argmax(-1)
            native=torch.full_like(top,-1)
            for k,ids in enumerate(aliases):
                for v in ids:
                    native[top==v]=k
            store['native']=native
            store['scores']=torch.stack([logits[:,ids].logsumexp(-1) for ids in aliases],1)
            if capture:
                store['initial']=p.model.model.embed_tokens(x[:,-1])
                store['final']=logits[:,sum(self.alias,[])]
                for part in ('head','res','attn','mlp'):
                    store[part]=torch.stack([store.pop((part,i)) for i in range(len(p.layers))],1)
            if trace:
                # The first physical side mention is annotated separately from answer options.
                idx=torch.tensor([len(x[0])-len(r['ids'])+r['src'] for r in chunk],device=p.device)
                ar=torch.arange(len(chunk),device=p.device)
                weights,vals=[],[]
                for i,a in enumerate(out.attentions):
                    weights.append(a[ar,:,-1,idx])
                    vals.append(store.pop(('values',i))[ar,idx])
                store['source_attention']=torch.stack(weights,1)
                store['source_v']=torch.stack(vals,1)
            for k,v in store.items():
                data[k].append(v.cpu())
        return {k:torch.cat(v) for k,v in data.items()}

    @torch.inference_mode()
    def dla(self,rows,c):
        p=self.p
        norm=p.model.model.norm
        h=c['res'].float()
        scale=(h.square().mean(-1)+norm.variance_epsilon).sqrt()
        final=scale[:,-1:]
        ids=sum(self.alias,[])
        U=p.model.lm_head.weight[ids].float()*norm.weight.float()
        def project(v):
            return (v.float()@U.cpu().T)/final.unsqueeze(-1)
        # Reconstruct each individual vocabulary logit, never sum logsumexp differences.
        initial=project(c['initial'][:,None])
        att=project(c['attn'])
        mlp=project(c['mlp'])
        cumulative=project(h)
        writes=att+mlp
        rounding=cumulative-torch.cat([initial,cumulative[:,:-1]],1)-writes
        raw_final=c['final'].float()
        head,src=[],[]
        for i,block in enumerate(p.layers):
            # Project W_O slices first to avoid materializing [batch,heads,d_model].
            W=block.self_attn.o_proj.weight.float()
            mapping=(U@W).reshape(len(ids),p.H,-1).cpu()
            v=c['head'][:,i].float().reshape(len(rows),p.H,-1)
            head.append(torch.einsum('bhd,khd->bhk',v,mapping)/final[:,:,None])
            if 'source_v' in c:
                sv=c['source_v'][:,i].float().reshape(len(rows),-1,v.shape[-1])
                sv=sv.repeat_interleave(p.H//sv.size(1),dim=1)
                contribution=sv*c['source_attention'][:,i,:,None].float()
                src.append(torch.einsum('bhd,khd->bhk',contribution,mapping)/final[:,:,None])
        heads=torch.stack(head,1)
        result=dict(ids=ids,scale=scale.tolist(),initial=initial.tolist(),attention=att.tolist(),
                    mlp=mlp.tolist(),fixed=cumulative.tolist(),rounding=rounding.tolist(),
                    native=raw_final.tolist(),heads=heads.tolist(),
                    max_final_error=float((raw_final-cumulative[:,-1]).abs().max()),
                    max_head_sum_error=float((att-heads.sum(2)).abs().max()),
                    max_addition_error=float(rounding.abs().max()))
        if src:
            result.update(source_heads=torch.stack(src,1).tolist(),
                          source_attention=c['source_attention'].float().tolist())
        # Summaries use fixed space-prefixed tokens irrespective of the preferred spelling.
        indices=[ids.index(token(p.tok,s)) for s in (' left',' right')]
        pos=torch.tensor([r.get('position',r['answer']) for r in rows])
        def summarize(v):
            two=v[...,indices]
            swap=pos.bool().reshape(-1,*([1]*(two.ndim-1)))
            aligned=torch.where(swap,two.flip(-1),two)
            return dict(copy=aligned[...,0].mean(0).tolist(),alternative=aligned[...,1].mean(0).tolist(),
                        left_minus_right=(two[...,0]-two[...,1]).mean(0).tolist())
        result['means']={k:summarize(v) for k,v in [('attention',att),('mlp',mlp),('heads',heads),
                                                    ('fixed',cumulative)]}
        if src:
            result['means']['source']=summarize(torch.stack(src,1))
        return result


def head_edit(H,head,donor=None):
    def edit(x,start):
        y=x.clone().reshape(len(x),H,-1)
        y[:,head]=0 if donor is None else donor[start:start+len(x)].to(x).reshape(len(x),H,-1)[:,head]
        return y.flatten(1)
    return edit


def replace_by(tensor):
    return lambda x,start:tensor[start:start+len(x)].to(x)


def remove(axis,control=None):
    def edit(x,start):
        amount=x@axis
        return x-amount[:,None]*(axis if control is None else control)
    return edit
