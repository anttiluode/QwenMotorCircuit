"""Condense the saved raw results, including the matched random baseline."""
import json
import statistics
import sys
from pathlib import Path


def summarize(out):
    gate = json.loads((out/'gate1.json').read_text())
    lines = ['P41 / P46    forced   native top-1    both-correct pairs']
    for key,r in gate.items():
        lines.append(f"{key:18} {r['ok']:5.1%}   {r['free']:5.1%}    {r.get('both_correct','-')}")
    if (out/'gate2.json').exists():
        data = json.loads((out/'gate2.json').read_text())
        lines += ['Selected '+str(data.get('selected',[])), 'P37 overlap '+str(data.get('relay_overlap',[])),
                  'Eligible test pairs '+str(data['heldout'])]
        for code,r in data['tests'].items():
            lines.append(f"\n{code}: signed logit margin (lower = more disruption)")
            lines.append('Clean %.3f, opposite d %.3f, permuted d %.3f' %
                         (r['clean']['margin'],r['steering']['turn']['margin'],r['steering']['permuted']['margin']))
            for mode in ['swap','mean','same_token']:
                if mode=='same_token':
                    if mode not in r:
                        continue
                    groups=r[mode]
                else:
                    groups={k:v[mode] for k,v in r['interventions'].items()}
                rand=[v['margin'] for k,v in groups.items() if k.startswith('random')]
                lines.append(mode+' '+' '.join(f"{k}={v['margin']:.3f}" for k,v in groups.items()
                                                if not k.startswith('random'))+
                             f' random median={statistics.median(rand):.3f}')
            mid=r['directions'][len(r['directions'])//2]
            lines.append('Middle block paired d %.1f%%, g %.1f%%' % (100*mid['d_paired'],100*mid['g_paired']))
    text='\n'.join(lines)
    print(text)
    (out/'summary.txt').write_text(text+'\n',encoding='utf8')


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
