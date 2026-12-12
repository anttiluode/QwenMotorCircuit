"""Last prompt position only. All block and head indices start at zero."""
import torch
from contextlib import ExitStack
from collections import defaultdict

RELAY = [(18,12),(17,6),(15,8),(10,6),(24,2),(14,4),(16,5),(19,6)]


class Probe:
    def __init__(self, model, tokenizer):
        self.model = model.eval().requires_grad_(False)
        self.tok = tokenizer
        self.layers = model.model.layers
        self.H = model.config.num_attention_heads
        self.device = model.device
        self.tokens = {}

    def encode(self, cases):
        ids, labels = [], []
        for c in cases:
            if c.prompt not in self.tokens:
                self.tokens[c.prompt] = self.tok.apply_chat_template(
                    [dict(role='user',content=c.prompt)], tokenize=True,
                    add_generation_prompt=True,enable_thinking=False)
            ids.append(self.tokens[c.prompt])
            row = []
            for word in c.labels:
                token = self.tok.encode(word,add_special_tokens=False)
                if len(token)!=1 or self.tok.decode(token)!=word:
                    raise ValueError(f'Need one exact token for {word!r}: {token}')
                row.append(token[0])
            labels.append(row)
        width = max(map(len,ids))
        pad = self.tok.pad_token_id
        x = torch.tensor([[pad]*(width-len(v))+v for v in ids],device=self.device)
        mask = torch.tensor([[0]*(width-len(v))+[1]*len(v) for v in ids],device=self.device)
        return x,mask,torch.tensor(labels,device=self.device)

    def run(self, batch, capture=False, patches=None, grad=False):
        x, mask, labels = batch
        saved = {}
        # Patches are keyed by (block, component). Head indices address
        # concatenated query-head outputs, before the output projection.
        def edit(t, key):
            if capture:
                saved[key] = t[:,-1].detach().clone()
            if key not in changes:
                return t
            out = t.clone()
            for h,value in changes[key]:
                if h is None:
                    out[:,-1] = value
                else:
                    width = t.shape[-1]//self.H
                    out[:,-1,h*width:(h+1)*width] = value
            return out

        changes = defaultdict(list)
        for layer,part,h,value in patches or []:
            changes[layer,part].append((h,value))
        residuals = []
        with ExitStack() as stack, torch.set_grad_enabled(grad):
            for i,block in enumerate(self.layers):
                if capture or (i,'head') in changes:
                    handle = block.self_attn.o_proj.register_forward_pre_hook(
                        lambda m,a,i=i: (edit(a[0],(i,'head')),))
                    stack.callback(handle.remove)
                if capture or (i,'mlp') in changes:
                    handle = block.mlp.register_forward_hook(
                        lambda m,a,y,i=i: edit(y,(i,'mlp')))
                    stack.callback(handle.remove)
                if capture or grad or (i,'res') in changes:
                    def record(m,a,y,i=i):
                        assert isinstance(y,torch.Tensor), 'Use the pinned transformers version'
                        y = edit(y,(i,'res'))
                        if grad:
                            residuals.append(y)
                        return y
                    stack.callback(block.register_forward_hook(record).remove)
            emb = self.model.model.embed_tokens(x).detach().requires_grad_(grad)
            z = self.model.model(inputs_embeds=emb,attention_mask=mask,
                                 position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                                 use_cache=False).last_hidden_state[:,-1]
            logits = self.model.lm_head(z).float()
            scores = logits.gather(1,labels)
            if grad:
                gs = torch.autograd.grad((scores[:,1]-scores[:,0]).sum(),residuals)
                for i,g in enumerate(gs):
                    saved[i,'grad'] = g[:,-1].detach().clone()
            return scores.detach(),saved,logits.argmax(-1)


def metrics(scores):
    margin = scores[:,1]-scores[:,0]
    signed = margin.clone()
    signed[::2] *= -1
    return dict(accuracy=(signed>0).float().mean().item(),margin=signed.mean().item())


def collect(p, cases, batch_size, grad=False):
    data = defaultdict(list)
    logits = []
    for j in range(0,len(cases),batch_size):
        scores,cache,_ = p.run(p.encode(cases[j:j+batch_size]),capture=True,grad=grad)
        logits.append(scores)
        for key,v in cache.items():
            data[key].append(v.cpu())
    return torch.cat(logits),{k:torch.cat(v) for k,v in data.items()}


def effect(p,cases,cache,components,batch_size,mode='swap',means=None):
    results = []
    for j in range(0,len(cases),batch_size):
        group = cases[j:j+batch_size]
        patches = []
        for i,h in components:
            part = 'mlp' if h is None else 'head'
            values = cache[i,part]
            if mode=='mean':
                v = means[i,part].expand(len(group),-1)
            else:
                v = values[j:j+len(group)]
                if mode=='swap':
                    v = v[torch.arange(len(group))^1]
            if h is not None:
                v = v.reshape(len(group),p.H,-1)[:,h]
            patches.append((i,part,h,v.to(p.device)))
        results.append(p.run(p.encode(group),patches=patches)[0])
    return metrics(torch.cat(results))


def directions(p, train, test):
    rows, vectors = [], {}
    for i in range(len(p.layers)):
        x = train[i,'res'].float()
        y = test[i,'res'].float()
        d = (x[1::2]-x[::2]).mean(0)
        g = train[i,'grad'].float().mean(0)
        row = dict(layer=i)
        for name,v in [('d',d),('g',g)]:
            vectors[i,name] = v
            row[name+'_paired'] = (((y[1::2]-y[::2])@v)>0).float().mean().item()
            score = (y-x.mean(0))@v
            score[::2] *= -1
            row[name+'_accuracy'] = (score>0).float().mean().item()
        row['cos_d_g'] = torch.nn.functional.cosine_similarity(d,g,dim=0).item()
        rows.append(row)
    return rows,vectors


def steer(p,cases,vectors,b):
    # Move each recipient toward the other turn, keeping its codebook.
    # Fix the layer and scale before inspecting test scores.
    layer = len(p.layers)//2
    d = vectors[layer,'d'].to(p.device)
    generator = torch.Generator().manual_seed(41)
    controls = {'turn':d,'permuted':d[torch.randperm(len(d),generator=generator).to(p.device)]}
    result = {}
    for name,v in controls.items():
        scores = []
        for j in range(0,len(cases),b):
            group = cases[j:j+b]
            batch = p.encode(group)
            _,cache,_ = p.run(batch,capture=True)
            state = cache[layer,'res']
            delta = v.expand(len(group),-1).clone()
            delta[1::2] *= -1
            changed = (state.float()+delta).to(state.dtype)
            scores.append(p.run(batch,patches=[(layer,'res',None,changed)])[0])
        result[name] = metrics(torch.cat(scores))
    return result


def variants(tok,word):
    spellings = {word} if len(word)==1 else {word,word.capitalize()}
    result = {}
    for spelling in sorted(spellings):
        for prefix in ('',' '):
            text = prefix+spelling
            ids = tok.encode(text,add_special_tokens=False)
            if len(ids)==1 and tok.decode(ids)==text:
                result[ids[0]] = text
    if not result:
        raise ValueError(f'No exact one-token variant of {word}')
    return result


@torch.inference_mode()
def observe(p,seqs,geometry=False):
    """No chat wrapper for geometry. Capture every post-block residual before final norm."""
    width = max(map(len,seqs))
    x = torch.tensor([[p.tok.pad_token_id]*(width-len(v))+v for v in seqs],device=p.device)
    mask = torch.tensor([[0]*(width-len(v))+[1]*len(v) for v in seqs],device=p.device)
    stash = {}
    with ExitStack() as stack:
        if geometry:
            for i,block in enumerate(p.layers):
                def head(m,a,i=i):
                    stash[i,'head'] = a[0][:,-1].clone()
                def res(m,a,y,i=i):
                    stash[i,'res'] = y[:,-1].clone()
                stack.callback(block.self_attn.o_proj.register_forward_pre_hook(head).remove)
                stack.callback(block.register_forward_hook(res).remove)
        z = p.model.model(input_ids=x,attention_mask=mask,
                          position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
        if geometry:
            return {k:torch.stack([stash[i,k] for i in range(len(p.layers))],1).float().cpu()
                    for k in ('head','res')}
        return p.model.lm_head(z.last_hidden_state[:,-1]).float()
