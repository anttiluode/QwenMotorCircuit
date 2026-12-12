import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from probe import Probe,collect,effect,metrics
from tasks import binary,multi
from run import gate1,gate2
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import json


class Fake:
    pad_token_id=0
    words=['A','B','C','D','E','F','G','H','left','right','blue','yellow']
    def encode(self,w,**kw): return [self.words.index(w)+1]
    def decode(self,t): return self.words[t[0]-1]
    def apply_chat_template(self,msg,**kw):
        return [13]+[14+ord(c)%16 for c in msg[0]['content']]+[30]


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)
        self.p=Probe(Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=32,
             intermediate_size=48,num_hidden_layers=2,num_attention_heads=4,
             num_key_value_heads=2,head_dim=12)),Fake())

    def test_scenes(self):
        for k in ['clock','compass','literal']:
            tr=list(binary(k))
            self.assertEqual(len(set(c.prompt for c in tr)),len(tr))
            self.assertFalse(set(c.prompt for c in tr)&set(c.prompt for c in binary(k,True)))
            self.assertEqual(tr[2].labels[0],tr[5].labels[1])
        for n in [4,8]:
            self.assertEqual([c.correct for c in multi('compass',n)],list(range(n))*8)

    def test_hooks(self):
        p=self.p
        cases=list(binary('clock'))[:2]
        x,mask,labels=p.encode(cases)
        s,data=collect(p,cases,2,True)
        expected=p.model(x,attention_mask=mask).logits[:,-1].gather(1,labels)
        torch.testing.assert_close(s,expected)
        self.assertGreater(data[0,'grad'].norm(),0)
        self.assertFalse(torch.allclose(s,s.flip(0)))
        self.assertNotEqual(effect(p,cases,data,[(0,1)],2),metrics(s))
        self.assertEqual(data[0,'head'].shape,(2,48))
        swapped=p.run((x,mask,labels),patches=[(1,'res',None,data[1,'res'].flip(0))])[0]
        torch.testing.assert_close(swapped,s.flip(0))
        self.assertEqual(effect(p,cases,data,[(0,1)],2,'self'),metrics(s))
        self.assertFalse(p.layers[0].self_attn.o_proj._forward_pre_hooks)

    def test_pipeline(self):
        with TemporaryDirectory() as d:
            out=Path(d)
            gate1(self.p,32,out)
            def passed(p,cs,b): return [{'ok':True} for c in cs]
            with patch('run.score',passed):
                gate2(self.p,'clock',16,out,1)
            from report import summarize
            summarize(out)
            r=json.loads((out/'gate2.json').read_text())
            self.assertEqual(len(r['heads']),8)
            self.assertIn('same_token',r['tests']['BA'])
            self.assertEqual(len(r['mlps']),2)
