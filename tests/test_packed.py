import os
from contextlib import closing
from unittest import TestCase, mock
import torch
from aria.memory import Memory
from aria.learning import Learner
from aria.learning.scan import scan
from aria.learning.packed import packed_scan
from aria.cognition import initialize


class PackedTest(TestCase):
    def test_gradients(self):
        torch.set_num_threads(1)
        for heads,limit,n,m,d in [(1,7,16,0,32),(4,64,24,0,64),(4,16,20,16,64),
                                  (4,64,2,64,128),(2,8,1,7,32),(4,64,67,12,64)]:
            with closing(Memory(":memory:")) as mem,mem.batch("trial",0,1):
                initialize(mem.frequency.guard)
                torch.manual_seed(305)
                model=Learner(mem,blocks=2,width=d,history_heads=heads,history_limit=limit,
                              architecture="graph_gru_v3").double()
                inp,past,initial=[torch.randn(shape,dtype=torch.double,requires_grad=True)
                                  for shape in [(n,d),(m,d),(d,)]]
                cell=model.blocks[0].sequence
                params=(inp,past,initial,model.history_gain,model.history_query.weight,
                        model.history_gate.weight,model.history_gate.bias,*cell.parameters())
                with mock.patch.dict(os.environ,ARIA_SCAN="native"):
                    ref=scan(model,inp,past,initial)
                got=packed_scan(model,inp,past,initial)
                delta=tuple(torch.randn_like(x) for x in ref)
                def gradients(pair):
                    return torch.autograd.grad(pair,params,grad_outputs=delta,allow_unused=True)
                for a,b in zip((*ref,*gradients(ref)),(*got,*gradients(got))):
                    if a is None:
                        self.assertEqual(b.numel(),0)
                    else:
                        torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-9)

    def test_trial_resume_no_source_writes(self):
        import tempfile
        from pathlib import Path
        from aria3 import fresh,train,digest
        from benchmarks.tune_resume import calibrate,compatible
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            db=root/"model.db"
            fresh(db,blocks=3,width=64)
            (root/"data.txt").write_text("cats and dogs\nbirds and bees\n"*8)
            spec=root/"manifest.json"
            spec.write_text('[{"path":"data.txt","kind":"text"}]')
            train(db,spec,devices="cpu",engine="stream",weight_aware=True,limit_rows=4)
            before=digest(db)
            with mock.patch("torch.cuda.device_count",return_value=0):
                report=calibrate(db,spec,rows=10)
            self.assertEqual(digest(db),before)
            a,b=report["trials"]
            self.assertTrue(compatible(a,b))
            self.assertFalse(compatible(a,dict(b,targets=0)))
            self.assertFalse(compatible(a,dict(b,retries=1)))
            self.assertFalse(compatible(a,dict(b,batches=[(*b["batches"][0][:-1],99)])))
            self.assertEqual(b["rows"],10)
            self.assertGreater(b["batches"][0][1],0)
            self.assertEqual(b["batches"][0][-2],1)
            self.assertEqual(train(db,spec,devices="cpu",engine="stream",weight_aware=True)["rows"],12)
