from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_diagnostics import Tiny
from round4 import load_data, MOVE, DIRECTION, lens, run, Probe, variants


class Round4(unittest.TestCase):
    def test_annotations(self):
        data=load_data(Path(__file__).parent/'results_v3')
        self.assertEqual(len(MOVE),len(data['action']))
        words=[int(DIRECTION.findall(r['reply'])[i-1].lower()=='right')
               for r,i in zip(data['action'],MOVE)]
        self.assertEqual([i for i,r in enumerate(data['action']) if words[i]!=r['prediction']],[16,17])
        for a,b in zip(data['side'][::2],data['side'][1::2]):
            self.assertEqual(a['prefix'],b['prefix'])

    def test_replay(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        p=Probe(Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=48,
             num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=12)),Tiny())
        aliases=[list(variants(p.tok,w)) for w in ('left','right')]
        seq=[22,25,26]
        margins,raw,tops=lens(p,[seq,[28,25]],aliases,chunk=2)
        with torch.no_grad():
            native=p.model(torch.tensor([seq])).logits[0,-1]
        torch.testing.assert_close(torch.tensor(raw[0][-1]),native[aliases[0]+aliases[1]])
        self.assertEqual(tops[0][-1],int(native.argmax()))
        self.assertFalse(p.layers[0]._forward_hooks)
        def row(i):
            return dict(prompt='Is it left? Explain briefly, now.',prefix=[],answer=i,reply='left' if i==0 else 'right')
        data=dict(copy=[row(0),row(1)],side=[row(0),row(1)],
                  action=[dict(row(i),reply='left right right left') for i in [0,1,1,0]])
        p.tok.words=Tiny.words+['left right']
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(p,data,out,3)
            curves=json.loads((out/'curves.json').read_text())
            self.assertEqual(len(curves['side']),3)
            self.assertEqual(curves['side'],curves['explain_prefill'])
            self.assertEqual(curves['action_move'][0]['n'],4)
