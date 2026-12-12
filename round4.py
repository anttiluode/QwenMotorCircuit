"""Logit lens at the saved Round 3 decision boundaries. No generation."""
import argparse
from contextlib import ExitStack
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import torch
import transformers
from probe import Probe, variants
from round3 import chat, pad, DIRECTION
from run import save

# One-based left/right mention giving the first explicit movement recommendation.
# Manually reviewed in the committed action.json, indexed by original row.
MOVE = [2,1,3,1, 2,2,2,2, 3,2,2,2, 2,3,4,2,
        2,1,2,2, 3,2,3,2, 3,1,3,2, 3,1,3,1,
        1,1,1,2, 1,2,1,2, 2,1,2,2, 1,1,1,1,
        1,2,2,2, 1,1,1,2, 2,1,2,1, 1,1,1,1]
ACTION_SHA='b3309bd8cb335e92c7097917b88621782cb785feb38702be67bbd3a84d234a0a'


def load_data(root):
    data={}
    for task in ('copy','side','action'):
        text=(root/(task+'.json')).read_text(encoding='utf8')
        if task=='action' and hashlib.sha256(text.encode()).hexdigest()!=ACTION_SHA:
            raise ValueError('Movement annotations require the original Round 3 action.json')
        data[task]=json.loads(text)
    return data


def boundary(tok,row,index):
    # Round 3 saved exact IDs before mention one, decoded text only thereafter.
    match=list(DIRECTION.finditer(row['reply']))[index-1]
    before=row['reply'][:match.start()].rstrip(' ')
    if index==1:
        ids=row['prefix']
        if tok.decode(ids).rstrip(' ')!=before:
            raise ValueError('Saved prefix does not match the first word boundary')
    else:
        ids=tok.encode(before,add_special_tokens=False)
        if tok.decode(ids)!=before:
            raise ValueError('Reconstructed movement prefix failed round trip')
    return ids,int(match[0].lower()=='right')


def cases(tok,data):
    for task,rows in data.items():
        for i,r in enumerate(rows):
            indices=[(task,1)] if task!='action' else [('action_first',1),('action_move',MOVE[i])]
            for group,index in indices:
                prefix,word=boundary(tok,r,index)
                yield dict(group=group,row=i,answer=r['answer'],word=word,mention=index,
                           prefix=tok.decode(prefix),ids=chat(tok,r)+prefix)
    # Same 16 scenes, crossed instructions and forced pre-answer prefixes.
    for i,r in enumerate(data['side']):
        stem=r['prompt'].split(' Explain briefly,')[0]
        for instruction,prompt in [('short',stem+' Answer left or right. One word only.'),
                                   ('explain',r['prompt'])]:
            for mode,prefix in [('empty',[]),('prefill',r['prefix'])]:
                yield dict(group=instruction+'_'+mode,row=i,answer=r['answer'],word=None,
                           mention=None,prefix=tok.decode(prefix),ids=chat(tok,dict(prompt=prompt))+prefix)


def verify_readout(check,native,dtype):
    # Compare float32 views using the actual model precision. Near zero,
    # relative errors alone are misleading. Always reject nonfinite logits.
    atol={torch.bfloat16:0.25,torch.float16:0.03125}.get(dtype,1e-4)
    gap=(check-native).abs().max().item()
    if not gap<=atol:
        raise AssertionError(f'Final readout max gap {gap} exceeds {atol} ({dtype}) or is nonfinite')
    return gap


def retryable(out):
    # Permit the two metadata files left by an interrupted Round 4 scan.
    if not out.exists():
        return True
    files={p.name for p in out.iterdir()}
    if not files:
        return True
    if files not in ({'config.json'}, {'config.json','tokens.json'}):
        return False
    try:
        cfg=json.loads((out/'config.json').read_text(encoding='utf8'))
        return isinstance(cfg,dict) and {'model','revision','batch','dtype','transformers','torch','device'}==set(cfg)
    except (OSError,ValueError):
        return False


@torch.inference_mode()
def lens(p,seqs,aliases,chunk=32):
    x,mask=pad(p,seqs)
    states=[]
    def record(module,args,y):
        states.append(y[:,-1].clone())
    with ExitStack() as stack:
        for block in p.layers:
            stack.callback(block.register_forward_hook(record).remove)
        native=p.model(input_ids=x,attention_mask=mask,use_cache=False,logits_to_keep=1,
                       position_ids=(mask.cumsum(-1)-1).clamp_min(0)).logits[:,-1].float()
    # Read pre-final-norm block outputs, exactly one RMSNorm per readout.
    states=torch.stack(states,1)
    norm=p.model.model.norm
    head=p.model.lm_head
    check=head(norm(states[:,-1:,:].contiguous()))[:,0].float()
    gap=verify_readout(check,native,states.dtype)
    if gap:
        print(f'Final readout max gap {gap:g} ({states.dtype}), using native final scores')
    collected=[]
    winners=[]
    for part in states.flatten(0,1).split(chunk):
        logits=head(norm(part)).float()
        winners.append(logits.argmax(-1))
        collected.append(logits[:,aliases[0]+aliases[1]])
    raw=torch.cat(collected).reshape(len(seqs),len(p.layers),-1)
    # Pin last scores to native output even if a different GEMM batch rounds differently.
    raw[:,-1]=native[:,aliases[0]+aliases[1]]
    l,r=raw.split([len(v) for v in aliases],dim=-1)
    margin=l.logsumexp(-1)-r.logsumexp(-1)
    top=torch.cat(winners).reshape(len(seqs),len(p.layers))
    top[:,-1]=native.argmax(-1)
    return margin.tolist(),raw.tolist(),top.tolist()


def summarize(group):
    result=[]
    for layer in range(len(group[0]['margin'])):
        scores=[r['margin'][layer]*(1-2*r['answer']) for r in group]
        final=[r['margin'][-1]*(1-2*r['answer']) for r in group]
        out=dict(block=layer,n=len(scores),native_correct=sum(r["native_layers"][layer]==r["answer"] for r in group),correct=sum(s>0 for s in scores),
                 ties=sum(s==0 for s in scores),mean_signed=sum(scores)/len(scores),
                 lost=sum(s>0 and f<0 for s,f in zip(scores,final)),
                 gained=sum(s<0 and f>0 for s,f in zip(scores,final)))
        if 'action' in group[0]['group']:
            out['quartets']=sum(min(scores[i:i+4])>0 for i in range(0,len(scores),4))
            out['cells']=[sum(v>0 for v in scores[i::4]) for i in range(4)]
        else:
            out['pairs']=sum(a>0 and b>0 for a,b in zip(scores[::2],scores[1::2]))
        result.append(out)
    return result


def report(out,rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    curves={k:summarize(v) for k,v in groups.items()}
    lines=['Correct counts by zero-based block. L/R scores use log-summed token variants.',
           'copy, side and crossed arms /16. movement /64. cells /16 (left approach, left avoid, right approach, right avoid).',
           'lost/gained: correct here then wrong at final / wrong here then correct at final.',
           'block copy side pairs lost gained nativeSide | short0 shortPrefix explain0 explainPrefix | move cells quartets']
    for i,s in enumerate(curves['side']):
        def count(k):
            return curves[k][i]['correct']
        m=curves['action_move'][i]
        lines.append(f"{i:2}  {count('copy'):2}  {s['correct']:2}  {s['pairs']}  {s['lost']:2}  {s['gained']:2} {s['native_correct']:2} | "
                     +' '.join(f'{count(k):3}' for k in ('short_empty','short_prefill','explain_empty','explain_prefill'))
                     +f" | {m['correct']:2} {m['cells']} {m['quartets']}")
    for k in ('copy','side','action_first','action_move'):
        v=groups[k]
        lines.append(f"{k}: saved mention correct {sum(r['word']==r['answer'] for r in v)}/{len(v)}, "
                     f"native top-1 matches saved direction {sum(r['native']==r['word'] for r in v)}/{len(v)}")
    lines.append('Action first mentions can be locations. Use action_move to assess movement.')
    lines.append('Native final-logit parity passed. Intermediate scores are probes, not causal effects.')
    save(out/'curves.json',curves)
    save(out/'trials.json',rows)
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))


def run(p,data,out,batch):
    records=list(cases(p.tok,data))
    aliases=[variants(p.tok,w) for w in ('left','right')]
    ids=[list(a) for a in aliases]
    save(out/'tokens.json',aliases)
    # Identical inputs share a single measurement even across report groups.
    unique=list(dict.fromkeys(tuple(r['ids']) for r in records))
    cache={}
    for j in range(0,len(unique),batch):
        part=unique[j:j+batch]
        result=lens(p,[list(s) for s in part],ids)
        cache.update(zip(part,zip(*result)))
        print(f'{min(j+batch,len(unique))}/{len(unique)} prefixes',flush=True)
    for r in records:
        margin,raw,tops=cache[tuple(r.pop('ids'))]
        native=[next((k for k,a in enumerate(aliases) if best in a),None) for best in tops]
        r.update(margin=margin,variant_logits=raw,top_tokens=[p.tok.decode([v]) for v in tops],
                 native_layers=native,native=native[-1])
    report(out,records)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--out',type=Path,default=Path('results_v4'))
    args=parser.parse_args()
    if args.batch<1 or not retryable(args.out):
        parser.error('Choose a positive batch size and a fresh output folder')
    src=Path(__file__).resolve().parent/'results_v3'
    data=load_data(src)
    cfg=json.loads((src/'config.json').read_text())
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev=='cuda' else torch.float32
    print(cfg['model'],cfg['revision'],dev,dtype,flush=True)
    tok=transformers.AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'])
    model=transformers.AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],
                  dtype=dtype,attn_implementation='sdpa').to(dev)
    args.out.mkdir(parents=True,exist_ok=True)
    save(args.out/'config.json',dict(model=cfg['model'],revision=cfg['revision'],device=dev,
         dtype=str(dtype),transformers=transformers.__version__,torch=str(torch.__version__),batch=args.batch))
    run(Probe(model,tok),data,args.out,args.batch)


if __name__=='__main__':
    main()
