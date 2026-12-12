"""Run behavior and geometry independently with one frozen model load."""
import argparse
import json
from pathlib import Path
from statistics import mean
import torch
import transformers
from probe import Probe,observe,variants,RELAY
from tasks import diagnostic_cases,declarations,CODES,FORMS
from run import save


def paired(margins):
    left,right = margins[::2],margins[1::2]
    shifts = [b-a for a,b in zip(left,right)]
    # For each pair estimate an intercept using all OTHER balanced pairs.
    mid = [(a+b)/2 for a,b in zip(left,right)]
    centered = [v-(sum(mid)-mid[i//2])/(len(mid)-1) for i,v in enumerate(margins)]
    def scores(xs):
        correct = [v>0 if i%2 else v<0 for i,v in enumerate(xs)]
        return dict(accuracy=mean(correct),both=sum(a and b for a,b in zip(correct[::2],correct[1::2])))
    return dict(pairs=len(mid),positive=sum(x>0 for x in shifts),ties=shifts.count(0),
                shift=mean(shifts),min=min(shifts),max=max(shifts),bias=mean(mid),
                raw=scores(margins),centered=scores(centered))


def behavior(p,b,out,forms=FORMS):
    tok = p.tok
    aliases = {w:variants(tok,w) for pair in CODES.values() for w in pair}
    save(out/'tokens.json',aliases)
    report = {}
    with (out/'behavior.jsonl').open('w',encoding='utf8') as stream:
        for form in forms:
            for style in ('chat','two','completion'):
                for code,labels in CODES.items():
                    key = '/'.join((form,style,code))
                    ids = [list(aliases[w]) for w in labels]
                    exact = [next(i for i,s in aliases[w].items() if s==w) for w in labels]
                    orders = []
                    for order in (1,-1):
                        rows = list(diagnostic_cases(form,code,order,style))
                        raw,combined,native = [],[],[]
                        for j in range(0,len(rows),b):
                            group = rows[j:j+b]
                            seqs = [tok.encode(c.prompt,add_special_tokens=False) if style=='completion'
                                    else tok.apply_chat_template([dict(role='user',content=c.prompt)],
                                         tokenize=True,add_generation_prompt=True,enable_thinking=False)
                                    for c in group]
                            logits = observe(p,seqs)
                            totals = torch.stack([logits[:,idx].logsumexp(1) for idx in ids],1).tolist()
                            scores = logits[:,ids[0]+ids[1]].tolist()
                            vals,indices = logits.topk(10)
                            for c,ab,v,top,t in zip(group,totals,scores,indices.tolist(),vals.tolist()):
                                by_id = dict(zip(ids[0]+ids[1],v))
                                raw.append(by_id[exact[1]]-by_id[exact[0]])
                                combined.append(ab[1]-ab[0])
                                native.append(top[0] in ids[c.correct])
                                record = dict(key=key,order=order,pair=c.scene,side=c.correct,
                                    prompt=c.prompt,logits=by_id,margin=combined[-1],exact_margin=raw[-1],
                                    top10=[[i,tok.decode([i]),value] for i,value in zip(top,t)])
                                stream.write(json.dumps(record)+'\n')
                        orders.append((raw,combined,native))
                    report[key] = {name:dict(exact=paired(a),variants=paired(v),native=mean(n))
                                   for name,(a,v,n) in zip(('left_first','right_first'),orders)}
                    report[key]['balanced'] = paired([(x+y)/2 for x,y in zip(orders[0][1],orders[1][1])])
            save(out/'behavior.json',report)
            print('Behavior complete:',form,flush=True)
    return report


def transfer(x,labels):
    # x is [sentence, layer, ... , feature]. Left and right are adjacent.
    diffs = (x[1::2]-x[::2]).reshape(len(labels),8,*x.shape[1:])
    axis = diffs[0].mean(0)
    unit = torch.nn.functional.normalize(axis,dim=-1)
    projections = (diffs*unit).sum(-1)
    cos = (torch.nn.functional.normalize(diffs,dim=-1)*unit).sum(-1)
    result = {}
    for i,key in enumerate(labels):
        if i:
            result[key] = dict(mean_projection=projections[i].mean(0).tolist(),
                               positive=(projections[i]>0).sum(0).tolist(),
                               mean_cos=cos[i].mean(0).tolist(),per_pair=projections[i].tolist())
    for a,b in [('north','south'),('east','west')]:
        u,v = projections[labels.index(a)],projections[labels.index(b)]
        result[a+'_'+b] = dict(both_positive=((u>0)&(v>0)).sum(0).tolist(),
                               relative=((u+v)/2).mean(0).tolist(),
                               absolute=((u-v)/2).mean(0).tolist())
    return result,axis


def geometry(p,b,out,pack=None):
    rows = list(declarations())
    labels = list(dict.fromkeys(r[0] for r in rows))
    seqs = [p.tok.encode(s,add_special_tokens=False) for _,_,_,s in rows]
    if len({s[-1] for s in seqs})!=1 or p.tok.decode([seqs[0][-1]])!='.':
        raise ValueError('Expected the same standalone final period in every sentence')
    save(out/'sentences.json',rows)
    blocks = [observe(p,seqs[j:j+b],True) for j in range(0,len(seqs),b)]
    res = torch.cat([z['res'] for z in blocks])
    heads = torch.cat([z['head'] for z in blocks]).reshape(len(rows),len(p.layers),p.H,-1)
    result,d = transfer(res,labels)
    head_report,hd = transfer(heads,labels)
    save(out/'heads.json',head_report)
    save(out/'residual.json',result)
    torch.save(dict(residual=d,heads=hd),out/'axes.pt')
    if pack:
        lens = torch.load(pack,map_location='cpu',weights_only=True)
        layer = int(lens['l_read'])
        if not 1<=layer<len(p.layers) or lens['V'].shape[1]!=res.shape[-1]:
            raise ValueError('Incompatible lens pack')
        z = (res[:,layer-1]@lens['V'].float().T-lens['mu'].float())/lens['sd'].float().clamp_min(1e-8)
        readings,_ = transfer(z[:,None,:],labels)
        save(out/'lens.json',dict(depth=layer,transfer=readings))
    print('Geometry complete',flush=True)
    return result,head_report


@torch.inference_mode()
def samples(p,out,forms):
    rows = []
    for form in forms:
        for c in list(diagnostic_cases(form,'direct',1,'chat'))[:2]:
            seq = p.tok.apply_chat_template([dict(role='user',content=c.prompt)],
                       tokenize=True,add_generation_prompt=True,enable_thinking=False)
            x = torch.tensor([seq],device=p.device)
            result = p.model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=12,
                                      do_sample=False,pad_token_id=p.tok.pad_token_id)
            rows.append(dict(form=form,prompt=c.prompt,reply=p.tok.decode(result[0,len(seq):].tolist())))
    save(out/'samples.json',rows)
    return rows


def summary(out,a,g,heads,replies):
    lines = ['Geometry | positive pairs out of 8 | zero-based post-block residuals',
             'block explicit side clock words port rotation north south east west number NS-both EW-both']
    for i in range(len(g['explicit']['positive'])):
        counts = [v['positive'][i] if 'positive' in v else v['both_positive'][i] for v in g.values()]
        lines.append(f'{i:3}   '+' '.join(str(v) for v in counts))
    lines += ['P37 heads | north/south both, east/west both']
    for i,h in RELAY:
        if i<len(heads['explicit']['positive']) and h<len(heads['explicit']['positive'][i]):
            lines.append(f"L{i}H{h} {heads['north_south']['both_positive'][i][h]} {heads['east_west']['both_positive'][i][h]}")
    lines += ['Greedy chat samples']+[r['form']+' '+ascii(r['reply']) for r in replies]
    lines += ['Behavior | order-averaged variant logits | native averaged over orders',
              'task/format/code  exact-L-first-shift shift positive raw centered native']
    for name,r in a.items():
        v = r['balanced']
        native = (r['left_first']['native']+r['right_first']['native'])/2
        lines.append(f"{name:28} {r['left_first']['exact']['shift']:+.2f} {v['shift']:+.2f} "
                     f"{v['positive']}/{v['pairs']} {v['raw']['accuracy']:.1%} "
                     f"{v['centered']['accuracy']:.1%} {native:.1%}")
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--out',type=Path,default=Path('results_v2'))
    parser.add_argument('--model',default='Qwen/Qwen3-1.7B')
    parser.add_argument('--lens',help='Experiment6 pack path or cached')
    args = parser.parse_args()
    if args.batch<1 or (args.out.exists() and any(args.out.iterdir())):
        parser.error('Choose a positive batch size and a fresh --out folder')
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=='cuda' else torch.float32
    print(args.model,device,dtype,flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype,
        attn_implementation='sdpa').to(device)
    p = Probe(model,tok)
    save(out/'config.json',dict(model=args.model,revision=getattr(model.config,'_commit_hash',None),
         torch=torch.__version__,transformers=transformers.__version__,device=device,dtype=str(dtype),
         batch=args.batch,lens=args.lens))
    pack = args.lens
    if pack=='cached':
        from huggingface_hub import try_to_load_from_cache
        pack = try_to_load_from_cache('Aluode/LilBuddyLenses','Qwen3-1.7B.pack.pt')
        if not isinstance(pack,str):
            pack = None
            print('No cached pack. Skipping optional J-lens readout.')
    g,h = geometry(p,args.batch,out,pack)
    a = behavior(p,args.batch,out)
    replies = samples(p,out,FORMS)
    summary(out,a,g,h,replies)
    print('Saved',out/'summary.txt')


if __name__=='__main__':
    main()
