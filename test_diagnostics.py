import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from tasks import declarations,diagnostic_cases,binary
from probe import Probe
from diagnostics import behavior,geometry,paired,transfer,summary,samples


class Tiny:
    pad_token_id = 0
    words = ['.']+[prefix+w for w in 'left right Left Right A B blue yellow Blue Yellow'.split()
                   for prefix in ('',' ')]
    def encode(self,text,**kw):
        if text in self.words:
            return [self.words.index(text)+1]
        return [22+ord(c)%38 if c!='.' else 1 for c in text]
    def decode(self,ids):
        return ''.join(self.words[i-1] if 1<=i<=len(self.words) else '?' for i in ids)
    def apply_chat_template(self,chat,**kw):
        return self.encode(chat[0]['content'])+[61]


class Diagnostics(unittest.TestCase):
    def test_pairing(self):
        for kind in ('literal','clock','compass'):
            for code in ('AB','BA','colors','reverse','direct'):
                self.assertEqual([x.prompt for x in binary(kind) if x.code==code],
                                 [x.prompt for x in diagnostic_cases(kind,code,1,'chat')])
        self.assertEqual(paired([4,8]*8)['centered']['both'],8)
        self.assertEqual(paired([4,8]*8)['raw']['both'],0)

    def test_reversal(self):
        labels = ['fit','north','south','east','west']
        x = torch.zeros(80,1,1)
        x[1::2]=1
        x[33:48:2]=-1
        g,_=transfer(x,labels)
        self.assertEqual(g['north_south']['both_positive'],[0])
        self.assertEqual(g['east_west']['both_positive'],[8])
        self.assertEqual(g['north_south']['relative'],[0.0])

    def test_end_to_end(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        p=Probe(Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=48,
             num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=12)),Tiny())
        with TemporaryDirectory() as d:
            out=Path(d)
            torch.save(dict(l_read=1,V=torch.randn(8,32),mu=torch.zeros(8),sd=torch.ones(8)),out/'lens.pt')
            g,h=geometry(p,7,out,out/'lens.pt')
            a=behavior(p,7,out,['literal'])
            replies=samples(p,out,['literal'])
            summary(out,a,g,h,replies)
            self.assertEqual(len(replies),2)
            self.assertEqual(len(a),15)
            rows=[json.loads(line) for line in (out/'behavior.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),480)
            self.assertTrue(all(len(r['top10'])==10 for r in rows))
            self.assertEqual(len(g['north']['positive']),2)
            self.assertTrue((out/'lens.json').exists())
            self.assertFalse(p.layers[0]._forward_hooks)
