import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from probe import Probe
from r5probe import Runner, head_edit, metric, remove
from r5tasks import factorial,match
from round5 import experiment


class Tiny:
    pad_token_id=0
    words=[pre+w for pre in ('',' ') for w in
           'left Left right Right red Red blue Blue green Green opposite'.split()]
    def encode(self,s,**kwargs):
        if s in self.words:
            return [self.words.index(s)+1]
        return [self.words.index(w)+1 if w in self.words else 24+sum(map(ord,w))%36
                for w in re.findall(r' ?\w+|[^\w ]',s)]
    def decode(self,ids):
        return ''.join(self.words[i-1] if 1<=i<=len(self.words) else '?' for i in ids)
    def apply_chat_template(self,chat,**kw):
        return self.encode(chat[0]['content'])+[61]


class Round5(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=48,
             num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=12)
        cfg._attn_implementation='eager'
        self.r=Runner(Probe(Qwen3ForCausalLM(cfg),Tiny()),8)
        self.rows=[dict(ids=[31,12+i,42,61],answer=i,src=1) for i in (0,1)]

    def test_accounting(self):
        c=self.r.run(self.rows,capture=True,trace=True)
        a=self.r.dla(self.rows,c)
        self.assertLess(a['max_final_error'],1e-5)
        self.assertLess(a['max_head_sum_error'],1e-5)
        self.assertLess(a['max_addition_error'],1e-5)
        self.assertEqual(torch.tensor(a['source_heads']).shape,(2,3,4,8))
        same=self.r.run(self.rows,{('head',1):head_edit(4,2,c['head'][:,1])})
        torch.testing.assert_close(c['scores'],same['scores'])
        changed=self.r.run(self.rows,{('head',1):head_edit(4,2)})
        self.assertFalse(torch.allclose(changed['scores'],same['scores']))
        self.assertFalse(self.r.p.layers[1].self_attn.o_proj._forward_pre_hooks)

    def test_selection(self):
        arms=factorial(Tiny(),['tree'])
        info={k:dict(margin=float(i)) for i,k in enumerate(arms)}
        _,_,a,b=match(arms,info)
        self.assertEqual(len(arms[a][0]['ids']),len(arms[b][0]['ids']))
        self.assertEqual(sum(x!=y for x,y in zip(a.split('|'),b.split('|'))),1)
        x=torch.randn(3,32)
        self.assertLess((remove(self.r.axis)(x,0)@self.r.axis).abs().max(),1e-5)

    def test_workflow(self):
        sets={k:self.rows*2 for k in ['side','copy','short_empty','short_prefill','explain_empty']}
        actions=[dict(self.rows[pos],answer=pos^goal,position=pos,goal=goal,prompt='test')
                 for _ in range(2) for pos in (0,1) for goal in (0,1)]
        sets['action_move']=actions
        with tempfile.TemporaryDirectory() as d,patch('round5.original',return_value=sets),patch('round5.NEW',['fox','cat']):
            out=Path(d)
            experiment(self.r,dict(action=actions),out,[0,1],[0,1],[0],2,1)
            self.assertTrue((out/'summary.txt').exists())
            self.assertTrue((out/'matched.json').exists())
            self.assertEqual(len(json.loads((out/'heads.json').read_text())),8)
