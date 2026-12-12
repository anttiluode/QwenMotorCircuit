"""Behavior before representation. Run with python round3.py."""
import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from probe import Probe, variants, observe
from tasks import FORMS, OBJECTS, diagnostic_cases, declarations, statement
from run import save

OFFSETS = (0,1,2,4,8,12,16)
DIRECTION = re.compile(r'\b(left|right)\b',re.I)
SCAFFOLD = 'Considering the position of the object relative to my body and the instruction, the direction I should choose is'
NEUTRAL = 'This is a short description of the situation and some additional details about the example under consideration in this question.'
ENDING = ' Explain briefly, then finish with a separate line saying Final: left or Final: right.'


def parse(text):
    """Only explicit final lines or a single standalone direction count."""
    clean = re.sub(r'[*_`#]','',text).strip().lower()
    m = re.search(r'(?:^|\n)\s*(?:final(?: answer)?\s*[:=-]\s*)?(left|right)[.!]?\s*$',clean)
    return int(m[1]=='right') if m else None


def experiments():
    yield 'copy', [dict(prompt=c.prompt,answer=c.correct) for c in diagnostic_cases('side','direct',1,'chat')]
    for form in FORMS:
        group = []
        for i in range(32 if form=='compass' else 8):
            f = i%8
            obj = OBJECTS[8+(f+i//8)%8]
            for side in range(2):
                prompt = statement(form,obj,side,f)+f' Which way must I turn to face the {obj}?'
                group.append(dict(prompt=prompt+ENDING,answer=side))
        yield form,group
    group = []
    for i,obj in enumerate(OBJECTS):
        for pos in range(2):
            for goal in range(2):
                if i<8:
                    s = statement('side',obj,pos,0)
                    q = f'{s} My goal is to {("approach","avoid")[goal]} the {obj}.'
                else:
                    s = statement('literal',obj,pos,0)
                    q = f'I want to move {("closer to","farther from")[goal]} the {obj}. {s}'
                q += ' I can take one small sideways step. Which direction should I step?'
                group.append(dict(prompt=q+ENDING,answer=pos^goal,position=pos,goal=goal,obj=obj))
    yield 'action',group


def chat(tok,row):
    return tok.apply_chat_template([dict(role='user',content=row['prompt'])],
        tokenize=True,add_generation_prompt=True,enable_thinking=False)


def pad(p,seqs):
    width=max(map(len,seqs))
    x=torch.tensor([[p.tok.pad_token_id]*(width-len(v))+v for v in seqs],device=p.device)
    mask=torch.tensor([[0]*(width-len(v))+[1]*len(v) for v in seqs],device=p.device)
    return x,mask


@torch.inference_mode()
def generate(p,rows,b,limit=64):
    stops=p.model.generation_config.eos_token_id
    stops=set(stops if isinstance(stops,list) else [stops])
    for j in range(0,len(rows),b):
        chunk=rows[j:j+b]
        x,mask=pad(p,[chat(p.tok,r) for r in chunk])
        y=p.model.generate(input_ids=x,attention_mask=mask,do_sample=False,
            max_new_tokens=limit,pad_token_id=p.tok.pad_token_id,use_cache=True)
        for r,ids in zip(chunk,y[:,x.shape[1]:].tolist()):
            n=next((k for k,t in enumerate(ids) if t in stops),len(ids))
            ended=n<len(ids)
            ids=ids[:n]
            text=p.tok.decode(ids)
            pred=parse(text)
            # Never include the first directional mention or anything after it.
            cut=next((k for k in range(n) if DIRECTION.search(p.tok.decode(ids[:k+1]))),n)
            r.update(reply=text,prediction=pred,correct=pred==r['answer'],ended=ended,
                     prefix=ids[:cut],tokens=n)
        print(f'  {min(j+b,len(rows))}/{len(rows)}',flush=True)


def behavior(rows):
    n=len(rows)
    ok=[r['correct'] for r in rows]
    result=dict(n=n,parsed=sum(r['prediction'] is not None for r in rows),
                correct=sum(ok),accuracy=sum(ok)/n,capped=sum(not r['ended'] for r in rows))
    if 'goal' in rows[0]:
        result['quartets']=sum(all(ok[j:j+4]) for j in range(0,n,4))
        for g in (0,1):
            result[['approach','avoid'][g]]=sum(ok[g::2])/(n//2)
    else:
        result['pairs']=sum(a and b for a,b in zip(ok[::2],ok[1::2]))
    return result


@torch.inference_mode()
def replay(p,rows,arm,b):
    # Gather all offsets in one causal pass per batch. Mask unavailable cells later.
    suffix = [] if arm=='natural' else p.tok.encode(
        SCAFFOLD if arm=='scaffold' else NEUTRAL,add_special_tokens=False)
    if arm!='natural' and len(suffix)<max(OFFSETS):
        raise ValueError('Forced text too short for the offset grid')
    aliases=[list(variants(p.tok,w)) for w in ('left','right')]
    values,valid,margins=[],[],[]
    for j in range(0,len(rows),b):
        chunk=rows[j:j+b]
        prefixes=[(r['prefix'] if arm=='natural' else suffix)[:max(OFFSETS)] for r in chunk]
        x,mask=pad(p,[chat(p.tok,r)+v for r,v in zip(chunk,prefixes)])
        lengths=torch.tensor(list(map(len,prefixes)),device=p.device)[:,None]
        offsets=torch.tensor(OFFSETS,device=p.device)[None,:]
        valid.append((offsets<=lengths).cpu())
        col=(x.shape[1]-1-lengths+offsets).clamp_max(x.shape[1]-1)
        ix=torch.arange(len(chunk),device=p.device)[:,None]
        states=[]
        def record(m,a,y):
            states.append(y[ix,col])
        with ExitStack() as stack:
            for layer in p.layers:
                stack.callback(layer.register_forward_hook(record).remove)
            z=p.model.model(input_ids=x,attention_mask=mask,
                position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False).last_hidden_state[ix,col]
        values.append(torch.stack(states,2).float().cpu())
        logits=p.model.lm_head(z).float()
        l,r=[logits[:,:,idx].logsumexp(-1) for idx in aliases]
        margins.append((r-l).cpu())
    return torch.cat(values),torch.cat(valid),torch.cat(margins)


def contrasts(x):
    # Order: left approach, left avoid, right approach, right avoid.
    la,lv,ra,rv=x.unbind(1)
    return dict(position=(ra+rv-la-lv)/4,goal=(lv+rv-la-ra)/4,action=(ra+lv-la-rv)/4)


def alignment(x,axis):
    cos=F.cosine_similarity(x,axis,dim=-1)
    return dict(mean_cos=cos.mean(0).tolist(),positive=(cos>0).sum(0).tolist())


def analyze(values,valid,margins,axis,action=False):
    width=4 if action else 2
    table={}
    for k,t in enumerate(OFFSETS):
        keep=valid[:,k].reshape(-1,width).all(1)
        cell=table[str(t)]=dict(n=int(keep.sum()))
        if not keep.any():
            continue
        x=values[:,k].reshape(-1,width,*values.shape[2:])[keep]
        m=margins[:,k].reshape(-1,width)[keep]
        if not action:
            cell.update(alignment(x[:,1]-x[:,0],axis))
            start=values[:,0].reshape(-1,width,*values.shape[2:])[keep]
            initial=F.cosine_similarity(start[:,1]-start[:,0],axis,dim=-1)
            current=F.cosine_similarity(x[:,1]-x[:,0],axis,dim=-1)
            cell['same_pairs_start_cos']=initial.mean(0).tolist()
            cell['negative_to_positive']=((initial<0)&(current>0)).sum(0).tolist()
            cell['positive_to_negative']=((initial>0)&(current<0)).sum(0).tolist()
            cell['shift']=(m[:,1]-m[:,0]).mean().item()
            cell['both']=int(((m[:,0]<0)&(m[:,1]>0)).sum())
            continue
        parts=contrasts(x)
        train=torch.arange(len(keep))[keep]<8
        cell.update(train=int(train.sum()),test=int((~train).sum()),
                    approach_shift=(m[:,2]-m[:,0]).mean().item(),
                    avoid_shift=(m[:,3]-m[:,1]).mean().item(),
                    interaction=contrasts(m)['action'].mean().item(),
                    quartet_correct=int(((m*torch.tensor([-1,1,1,-1]))>0).all(1).sum()))
        if train.any() and (~train).any():
            for name,d in parts.items():
                cell[name]=alignment(d[~train],d[train].mean(0))
            cell['action_vs_copy']=alignment(parts['action'][~train],axis)
            # Predict individual unseen actions from the fitted interaction axis.
            direction=F.normalize(parts['action'][train].mean(0),dim=-1)
            scores=((x[~train]-x[train].mean((0,1)))*direction).sum(-1)
            correct=scores*torch.tensor([-1,1,1,-1])[None,:,None]>0
            cell['accuracy']=correct.float().mean((0,1)).tolist()
            cell['all_four']=correct.all(1).sum(0).tolist()
    return table


def summarize(out,stats,grids):
    lines=['P49 / P51 greedy answers | unparsed count as incorrect']
    for name,r in stats.items():
        lines.append(f"{name:10} {r['correct']}/{r['n']} correct, {r['parsed']} parsed, {r['capped']} capped, "+
                     (f"{r['pairs']} complete pairs" if 'pairs' in r else
                      f"{r['quartets']} quartets, approach {r['approach']:.1%}, avoid {r['avoid']:.1%}"))
    lines.append('Offsets in tokens. P49 cosine at blocks 14,22,27. P51 accuracy on new quartets at those blocks.')
    for key,table in grids.items():
        lines.append(key)
        for t,c in table.items():
            if not c['n']:
                lines.append(f'  {t} unavailable')
                continue
            field='accuracy' if 'interaction' in c else 'mean_cos'
            vals=c.get(field,[])
            shown=' '.join(f'{vals[i]:+.3f}' for i in (14,22,27) if i<len(vals))
            info=(f" approach={c['approach_shift']:+.2f} avoid={c['avoid_shift']:+.2f} "+
                  f"interaction={c['interaction']:+.2f} train/test={c['train']}/{c['test']}"
                  if 'interaction' in c else f" shift={c['shift']:+.2f}")
            if 'same_pairs_start_cos' in c:
                shown+=' | same pairs at 0: '+' '.join(f'{c["same_pairs_start_cos"][i]:+.3f}' for i in (14,22,27) if i<len(vals))
            lines.append(f"  {t:>2} n={c['n']} {shown}"+info)
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')


def run(p,out,b,all_forms=False):
    stats={}
    groups=dict(experiments())
    for name,rows in groups.items():
        file=out/(name+'.json')
        if file.exists():
            loaded=json.loads(file.read_text(encoding='utf8'))
            if len(rows)!=len(loaded) or any(r[k]!=s.get(k) for r,s in zip(rows,loaded) for k in r):
                raise ValueError('Prompt mismatch. Use a fresh --out.')
            groups[name]=rows=loaded
        else:
            print('Generating',name,flush=True)
            generate(p,rows,b)
            save(file,rows)
        stats[name]=behavior(rows)
        print(name,stats[name],flush=True)
        save(out/'behavior.json',stats)
        summarize(out,stats,{})
    # Fixed independent v2 lexical reference, never fitted on generated tokens.
    seqs=[p.tok.encode(s,add_special_tokens=False) for form,_,_,s in declarations() if form=='fit']
    res=torch.cat([observe(p,seqs[j:j+b],True)['res'] for j in range(0,len(seqs),b)])
    axis=(res[1::2]-res[::2]).mean(0)
    grids={}
    for name in ['action','copy','clock','rotation']+[k for k in groups if k not in ('action','copy','clock','rotation')]:
        r=stats[name]
        if not (all_forms or name in ('action','copy','clock','rotation') or
                (r['accuracy']>=.75 and r['pairs']>=r['n']/4)):
            continue
        for arm in ('natural','scaffold','neutral'):
            key=name+'_'+arm
            path=out/(key+'.json')
            if path.exists():
                grids[key]=json.loads(path.read_text(encoding='utf8'))
            else:
                print('Replaying',key,flush=True)
                grids[key]=analyze(*replay(p,groups[name],arm,b),axis,action=name=='action')
                save(path,grids[key])
            summarize(out,stats,grids)
    print('Finished. See',out/'summary.txt')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--out',type=Path,default=Path('results_v3'))
    parser.add_argument('--all',action='store_true',help='Replay every task')
    parser.add_argument('--model',default='Qwen/Qwen3-1.7B')
    args=parser.parse_args()
    if args.batch<1:
        parser.error('Choose a positive batch size')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=='cuda' else torch.float32
    print(args.model,device,dtype,flush=True)
    tok=transformers.AutoTokenizer.from_pretrained(args.model)
    model=transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype,attn_implementation='sdpa').to(device)
    cfg=dict(protocol=3,model=args.model,revision=getattr(model.config,'_commit_hash',None),
             dtype=str(dtype),device=device,batch=args.batch,torch=str(torch.__version__),
             transformers=str(transformers.__version__),all_forms=args.all)
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'config.json'
    if any(args.out.iterdir()):
        if not path.exists() or json.loads(path.read_text())!=cfg:
            parser.error('Settings differ. Choose a fresh --out directory.')
    else:
        save(path,cfg)
    run(Probe(model,tok),args.out,args.batch,args.all)


if __name__=='__main__':
    main()
