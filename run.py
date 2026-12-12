import argparse
import json
import random
from pathlib import Path
from dataclasses import asdict
import torch
import transformers
from report import summarize
from tasks import multi,binary
from probe import Probe,RELAY,metrics,collect,effect,directions,steer


def save(path,data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def score(p,cases,b):
    rows = []
    for j in range(0,len(cases),b):
        chunk = cases[j:j+b]
        batch = p.encode(chunk)
        scores,_,top = p.run(batch)
        for c,s,t,labels in zip(chunk,scores.tolist(),top.tolist(),batch[2].tolist()):
            rows.append(dict(**asdict(c),scores=s,ok=s[c.correct]>max(
                v for k,v in enumerate(s) if k!=c.correct),free=t==labels[c.correct]))
    return rows


def gate1(p,b,out):
    summary = {}
    with (out/'trials.jsonl').open('w',encoding='utf8') as stream:
        for kind in ['compass','clock','literal']:
            for n in ([] if kind=='literal' else [4,8])+[2]:
                cases = list(binary(kind)) if n==2 else list(multi(kind,n))
                rows = score(p,cases,b)
                for r in rows:
                    stream.write(json.dumps(r)+'\n')
                for code in sorted(set(r['code'] for r in rows)):
                    group = [r for r in rows if r['code']==code]
                    stats = {k:sum(r[k] for r in group)/len(group) for k in ['ok','free']}
                    if n==2:
                        stats['both_correct'] = sum(a['ok'] and z['ok']
                                                  for a,z in zip(group[::2],group[1::2]))
                    stats['n'] = len(group)
                    key = f'{kind}/{code}'
                    summary[key] = stats
                    print(key,stats,flush=True)
                save(out/'gate1.json',summary)
    return summary


def eligible(p,kind,test,b):
    groups = {}
    cases = list(binary(kind,test))
    rows = score(p,cases,b)
    for c,r in zip(cases,rows):
        groups.setdefault(c.code,[]).append((c,r['ok']))
    return {key:{a.scene:(a,z) for (a,x),(z,y) in zip(v[::2],v[1::2]) if x and y}
            for key,v in groups.items()}


def gate2(p,kind,b,out,controls,minimum=6):
    train = eligible(p,kind,False,b)
    test = eligible(p,kind,True,b)
    report = dict(task=kind,eligible={k:len(v) for k,v in train.items()},
                  heldout={k:len(v) for k,v in test.items()},tests={})
    path = out/'gate2.json'
    save(path,report)
    def flatten(pairs):
        return [c for pair in pairs for c in pair]
    cases = flatten(train['direct'].values())
    if len(cases)<2*minimum:
        print('Insufficient both-correct discovery pairs',report['eligible'])
        return
    base,cache = collect(p,cases,b,True)
    clean = metrics(base)
    means = {k:v.float().mean(0).to(v.dtype) for k,v in cache.items() if k[1] in ('head','mlp')}
    ranking,mlps = [],[]
    report.update(discovery=clean,heads=ranking,mlps=mlps)
    for i in range(len(p.layers)):
        for h in list(range(p.H))+[None]:
            stat = effect(p,cases,cache,[(i,h)],b)
            (ranking if h is not None else mlps).append(
                dict(layer=i,head=h,loss=clean['margin']-stat['margin'],**stat))
        save(path,report)
        print('Scanned block',i,flush=True)
    ranking.sort(key=lambda r:-r['loss'])
    mlps.sort(key=lambda r:-r['loss'])
    chosen = [(r['layer'],r['head']) for r in ranking[:min(8,p.H//2)]]
    relay = RELAY if len(p.layers)==28 and p.H==16 else []
    report.update(selected=chosen,relay_overlap=sorted(set(chosen)&set(relay)))
    print('Selected',chosen,'P37 overlap',report['relay_overlap'],flush=True)
    rng = random.Random(37)
    sets = {'top'+str(k):chosen[:k] for k in (1,2,4,8) if k<=len(chosen)}
    sets['best_mlp'] = [(mlps[0]['layer'],None)]
    if relay:
        sets['P37'] = relay
    for j in range(controls):
        group = []
        for i,_ in chosen:
            pool = [h for h in range(p.H) if (i,h) not in chosen+group]
            group.append((i,rng.choice(pool)))
        sets['random'+str(j)] = group
    report['groups'] = sets
    save(path,report)
    for code,group in test.items():
        dest = flatten(group.values())
        if len(dest)<2*minimum:
            print(code,'skipped, both-correct pairs:',len(group))
            continue
        scores,data = collect(p,dest,b)
        curves,vectors = directions(p,cache,data)
        if code=='direct':
            torch.save(vectors,out/'directions.pt')
        result = dict(clean=metrics(scores),steering=steer(p,dest,vectors,b),directions=curves,interventions={})
        report['tests'][code] = result
        for name,components in sets.items():
            result['interventions'][name] = {
                mode:effect(p,dest,data,components,b,mode,means) for mode in ('swap','mean')}
        # Opposite turn + reversed codebook gives identical correct answer token.
        other = {'AB':'BA','BA':'AB','colors':'reverse','reverse':'colors'}.get(code)
        if other:
            keys = sorted(group.keys() & test[other].keys())
            result['same_token_pairs'] = len(keys)
            if len(keys)>=minimum:
                dst = flatten(group[k] for k in keys)
                src = flatten(test[other][k] for k in keys)
                _,donor = collect(p,src,b)
                result['same_token'] = {name:effect(p,dst,donor,cs,b) for name,cs in sets.items()}
                result['same_token']['clean'] = metrics(collect(p,dst,b)[0])
        print(code,'clean',result['clean'],'selected',result['interventions']['top'+str(len(chosen))],flush=True)
        save(path,report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--task',choices=['compass','clock','literal'],default='compass')
    parser.add_argument('--gate1-only',action='store_true')
    parser.add_argument('--controls',type=int,default=10)
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--model',default='Qwen/Qwen3-1.7B')
    args = parser.parse_args()
    if args.batch<2 or args.batch%2 or args.controls<1:
        parser.error('Choose an even batch >=2 and positive controls')
    out = args.out/args.task
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        parser.error('Output directory occupied. Choose a fresh --out name.')
    torch.manual_seed(37)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=='cuda' else torch.float32
    print(device,dtype,flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype,
        attn_implementation='sdpa').to(device)
    p = Probe(model,tok)
    save(out/'config.json',dict(model=args.model,revision=getattr(model.config,'_commit_hash',None),
        torch=torch.__version__,transformers=transformers.__version__,device=device,dtype=str(dtype),
        batch=args.batch,controls=args.controls,task=args.task))
    s = gate1(p,args.batch,out)
    summarize(out)
    if args.gate1_only:
        return
    if s[args.task+'/direct']['ok']<.85:
        print('Gate 2 stopped: direct binary accuracy below 85% for',args.task)
        return
    gate2(p,args.task,args.batch,out,args.controls)
    summarize(out)
    print('Results:',out)


if __name__=='__main__':
    main()
