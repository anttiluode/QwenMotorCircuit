"""Round 5. Frozen Qwen3, no generation. See README for the control design."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from probe import Probe,variants
from round4 import load_data
from round3 import chat
from run import save
from r5tasks import NEW,OBJECTS,original,factorial,additional,color_cases,match
from r5probe import Runner,metric,head_edit,replace_by,remove

ROOT=Path(__file__).resolve().parent
ZERO=lambda x,start:torch.zeros_like(x)



def score(r,rows,edits=None,aliases=None):
    return metric(rows,r.run(rows,edits=edits,aliases=aliases))


def random_like(v,seed):
    g=torch.Generator(device=v.device).manual_seed(seed)
    return F.normalize(torch.randn(v.shape,device=v.device,generator=g),dim=-1)*v.norm(dim=-1,keepdim=True)


def function_vector(r,selected,positive,negative):
    # Sum head contributions in residual coordinates. The donors are balanced over side.
    delta=0
    for i,h in selected:
        W=r.p.layers[i].self_attn.o_proj.weight.float()
        diff=(positive['head'][:,i].float()-negative['head'][:,i].float()).mean(0)
        v=diff.reshape(r.p.H,-1)[h].to(W.device)
        delta=delta+W.view(W.shape[0],r.p.H,-1)[:,h]@v
    return delta


def backpatch(r,rows,late,early):
    # All rows use the same answer scaffold. No generated direction in the donor.
    c=r.run(rows,capture=True)
    state=c['res'][:,late].float()
    ix=torch.arange(len(rows))
    effects={'clean':metric(rows,c)}
    for dest in early:
        orig=c['res'][:,dest].float()
        scale=orig.norm(dim=1,keepdim=True)
        for label,v in [('same',state),('goal_swap',state[ix^1]),('random',random_like(state,93))]:
            target=F.normalize(v,dim=-1)*scale
            effects[f'{dest}_{label}']=score(r,rows,{('res',dest):replace_by(target)})
        # Cross-fit a goal-only difference from the other half. One row per position and goal.
        halves=state.reshape(2,-1,2,state.shape[-1])
        d=(halves[:,:,1]-halves[:,:,0]).mean(1).flip(0)
        delta=d.repeat_interleave(len(rows)//2,0)*((ix%2)*2-1)[:,None]
        delta=F.normalize(delta,dim=1)*scale*.1
        for label,v in [('goal',delta),('reverse',-delta),('noise',random_like(delta,94))]:
            effects[f'{dest}_{label}']=score(r,rows,{('res',dest):replace_by(orig+v)})
    return effects


def experiment(r,data,out,blocks,mid,early,late,controls=3):
    p=r.p
    tok=p.tok
    colors=[list(variants(tok,w)) for w in ('red','blue','green')]
    original_sets=original(tok,data,r.alias)
    side=original_sets['side']
    def checkpoint(name,value):
        save(out/(name+'.json'),value)
        print('Saved',name,flush=True)
    print('P55 prefix comparisons',flush=True)
    arms=factorial(tok,OBJECTS[8:])
    held=factorial(tok,NEW)
    extra=additional(tok,NEW)
    color=color_cases(tok,NEW)
    table={k:score(r,v) for k,v in arms.items()}
    choice=match(arms,table)
    check=dict(prefix=table,choice=choice,controls={k:score(r,v) for k,v in extra.items()},
               colors=score(r,color,aliases=colors),
               prompts={k:[v[0]['prompt'],v[0]['prefix']] for k,v in {**arms,**extra}.items()},
               lengths={k:[len(x['ids']) for x in v] for k,v in arms.items()})
    if choice:
        _,_,a,b=choice
        check['replication']={k:score(r,held[k]) for k in (a,b)}
    checkpoint('p55',check)
    print('P56 fixed scale attribution',flush=True)
    caches={}
    details=[]
    clean={}
    for key in ['side','copy','short_empty','short_prefill','explain_empty','action_move']:
        rows=original_sets[key]
        cache=r.run(rows,capture=True,trace=True)
        clean[key]=metric(rows,cache)
        result=r.dla(rows,cache)
        checkpoint('dla_'+key,result)
        means=result['means']
        details.append(f"{key} max native reconstruction gap {result['max_final_error']:.5g}, head sum gap {result['max_head_sum_error']:.5g}")
        details.append('block mean_scale fixed_copy-minus-alt attention(copy,alt) mlp(copy,alt)')
        for j in range(len(p.layers)):
            scale=sum(v[j] for v in result['scale'])/len(rows)
            m=means['fixed']
            parts=' '.join(f"{means[part]['copy'][j]:+.3f},{means[part]['alternative'][j]:+.3f}" for part in ('attention','mlp'))
            details.append(f"{j:2} {scale:.4f} {m['copy'][j]-m['alternative'][j]:+.3f} {parts}")
        (out/'attribution.txt').write_text('\n'.join(details)+'\n',encoding='utf8')
        if key in ('side','short_empty','short_prefill','explain_empty'):
            caches[key]=cache
    checkpoint('baseline',clean)
    print('P57 attention and MLP removal',flush=True)
    ablations={}
    for i in blocks:
        for kind in ('attn','mlp','both'):
            edit={(part,i):ZERO for part in (('attn','mlp') if kind=='both' else (kind,))}
            ablations[f'{i}_{kind}']={key:score(r,original_sets[key],edit)
                                      for key in ('side','copy','action_move')}
        checkpoint('p57',ablations)
    print('P58 head screen',flush=True)
    sweep=[]
    for i in blocks:
        for h in range(p.H):
            test=score(r,side,{('head',i):head_edit(p.H,h)})
            sweep.append(dict(block=i,head=h,gain=test['margin']-clean['side']['margin'],**test))
        checkpoint('heads',sweep)
    ranked=sorted(sweep,key=lambda t:-t['gain'])
    top=[(v['block'],v['head']) for v in ranked if v['block'] in mid][:min(4,p.H)]
    if choice:
        donor=r.run(held[a],capture=True)
        matched={}
        for i in blocks:
            for part in ('attn','mlp','res'):
                matched[f'{i}_{part}']=score(r,held[b],{(part,i):replace_by(donor[part][:,i])})
            for h in range(p.H):
                matched[f'{i}_H{h}']=score(r,held[b],{('head',i):head_edit(p.H,h,donor['head'][:,i])})
        checkpoint('matched',matched)
    # P59. Compare balanced mean task vectors, within-instruction directions and controls.
    print('P59 transfer and opposite projection',flush=True)
    vectors={'combined':function_vector(r,top,caches['side'],caches['short_empty']),
             'prefix_only':function_vector(r,top,caches['side'],caches['explain_empty']),
             'short_prefix':function_vector(r,top,caches['short_prefill'],caches['short_empty'])}
    for seed in range(controls):
        # Same-layer replacement heads. Match the norm of the selected contrast.
        alt=[]
        for i,h in top:
            pool=[j for j in range(p.H) if (i,j) not in top+alt]
            if pool:
                alt.append((i,pool[(seed+h)%len(pool)]))
        if len(alt)==len(top):
            other=function_vector(r,alt,caches['side'],caches['short_empty'])
            vectors['matched_heads'+str(seed)]=F.normalize(other,dim=0)*vectors['combined'].norm()
        vectors['random'+str(seed)]=random_like(vectors['combined'],seed+40)
    transfer={'selected':top,'norms':{k:v.norm().item() for k,v in vectors.items()}}
    for dest in sorted(set([mid[0],mid[len(mid)//2],mid[-1]])):
        for name,v in vectors.items():
            for sign in (-1,1):
                edit={('res',dest):lambda x,j:x+sign*v}
                transfer[f'{dest}_{name}_{sign}']=dict(copy=score(r,original_sets['copy'],edit),
                    side=score(r,side,edit),colors=score(r,color,edit,colors))
    checkpoint('transfer',transfer)
    tests={'opposite':None,**{f'noise{j}':random_like(r.axis,100+j) for j in range(controls)}}
    projections={}
    for name,v in tests.items():
        edits={('res',i):remove(r.axis,v) for i in mid}
        projections[name]={key:score(r,original_sets[key],edits) for key in ('side','copy','action_move')}
    checkpoint('projection',projections)
    print('P60 controls and goal feedback',flush=True)
    test_sets={'copy':original_sets['copy'],'side':side,'move':original_sets['action_move'],
               'fresh':held['you|face| to the|**'],**{k:extra[k] for k in ('goal','since','if')}}
    def assess(edit):
        return {**{k:score(r,v,edit) for k,v in test_sets.items()},'colors':score(r,color,edit,colors)}
    select={'baseline':assess({})}
    for v in ranked[:4]:
        i,h=v['block'],v['head']
        select[f'{i}_H{h}']=assess({('head',i):head_edit(p.H,h)})
    for i in sorted(blocks,key=lambda i:-ablations[f'{i}_mlp']['side']['margin'])[:2]:
        select[f'{i}_mlp']=assess({('mlp',i):ZERO})
    checkpoint('selectivity',select)
    actions=[]
    for row in data['action']:
        actions.append(dict(row,ids=chat(tok,row)+tok.encode('I should step',add_special_tokens=False)))
    bp=backpatch(r,actions,late,early)
    checkpoint('backpatch',bp)
    lines=['P55 equal-length contrast '+str(choice)]
    def line(key,v):
        text=f"{key} {v['correct']}/{v['n']} native={v['native_correct']} signed={v['margin']:+.3f}"
        if 'cells' in v:
            text+=f" cells={v['cells']} quartets={v['quartets']}"
        if 'both' in v:
            text+=f" both={v['both']}"
        lines.append(text)
    for k,v in check.get('replication',{}).items(): line('fresh '+k,v)
    for k,v in check['controls'].items(): line(k,v)
    for k,v in clean.items(): line(k,v)
    if choice:
        for k,v in matched.items():
            if '_H' not in k: line('matched '+k,v)
    for k,v in ablations.items(): line(k,v['side'])
    for v in ranked[:10]: line(f"L{v['block']}H{v['head']}",v)
    for k,v in transfer.items():
        if 'copy' in v: line(k,v['copy'])
    for k,v in projections.items(): line(k,v['side'])
    for k,v in select.items():
        for name,stats in v.items(): line(k+' '+name,stats)
    for k,v in bp.items(): line('backpatch '+k,v)
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Finished',out/'summary.txt')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--out',type=Path,default=Path('results_v5'))
    args=parser.parse_args()
    if args.batch<1 or (args.out.exists() and any(args.out.iterdir())):
        parser.error('Choose a positive batch size and a fresh output directory')
    src=ROOT/'results_v3'
    data=load_data(src)
    cfg=json.loads((src/'config.json').read_text())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=='cuda' else torch.float32
    print(cfg['model'],device,dtype,flush=True)
    tok=transformers.AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'])
    model=transformers.AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],
                       attn_implementation='eager',dtype=dtype).to(device)
    args.out.mkdir(exist_ok=True,parents=True)
    save(args.out/'config.json',dict(model=cfg['model'],revision=cfg['revision'],torch=str(torch.__version__),
         transformers=transformers.__version__,batch=args.batch,device=device,dtype=str(dtype),attention='eager'))
    experiment(Runner(Probe(model,tok),args.batch),data,args.out,list(range(15,24)),list(range(15,20)),[4,6,8],22)


if __name__=='__main__':
    main()
