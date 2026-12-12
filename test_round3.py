import unittest
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_diagnostics import Tiny
from compass import Compass
from probe import Probe,observe
from round3 import parse,experiments,analyze,OFFSETS,run,generate,replay,chat


class Round3(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse('Right is wrong.\n**Final: Left.**'),0)
        self.assertEqual(parse('RIGHT!'),1)
        for s in ['Turn left or right','On my right side','Final: left or right','']:
            self.assertIsNone(parse(s))

    def test_compass(self):
        c=Compass()
        c.observe('cow',0,4)
        for expected in ['ahead','left','behind','right']:
            self.assertEqual(c.read('cow')['slot'],expected)
            c.advance(pi/2,0)
        c.advance(0,4)
        self.assertEqual(c.read('cow')['slot'],'here')

    def test_interaction(self):
        n=len(OFFSETS)
        y=torch.tensor([-1.,1.,1.,-1.]*16)[:,None].expand(-1,n)
        pos=torch.tensor([-1.,-1.,1.,1.]*16)[:,None].expand(-1,n)
        x=torch.stack([y,pos],dim=-1).unsqueeze(2)
        mask=torch.ones_like(y,dtype=torch.bool)
        mask[0,-1]=False
        result=analyze(x,mask,y,torch.tensor([[0.,1.]]),True)
        self.assertEqual(result['0']['all_four'],[8])
        self.assertEqual(result['16']['train'],7)
        self.assertEqual(result['0']['interaction'],1)
        self.assertEqual(result['0']['action_vs_copy']['mean_cos'],[0.])
        self.assertEqual(analyze(x,mask,pos,torch.ones(1,2),True)['0']['interaction'],0)

    def test_pipeline(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        p=Probe(Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=48,
             num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=12)),Tiny())
        groups=dict(experiments())
        rows=groups['copy'][:2]
        generate(p,rows,2,limit=3)
        rows[0]['prefix']=[25,26]
        rows[1]['prefix']=[]
        values,valid,_=replay(p,rows,'natural',2)
        self.assertEqual(valid.sum(1).tolist(),[3,1])
        ref=observe(p,[chat(p.tok,rows[0])+[25]],True)['res']
        torch.testing.assert_close(values[0,1],ref[0],atol=1e-5,rtol=1e-5)
        def fake(p,rows,b):
            for r in rows:
                r.update(ended=True,correct=True,prediction=r['answer'],prefix=[25,26])
        with TemporaryDirectory() as d,patch('round3.generate',fake):
            out=Path(d)
            run(p,out,8)
            self.assertTrue((out/'action_scaffold.json').exists())
            with patch('round3.generate',side_effect=AssertionError):
                run(p,out,8)
