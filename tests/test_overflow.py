"""An overflow retry must not alter views, BatchNorm state or update count."""
import unittest
from tests._util import needs_ml

@needs_ml
class OverflowTests(unittest.TestCase):
    def test_retry_reuses_forward_graph_and_matches_unscaled_update(self):
        import copy
        import torch
        from mo433.train.loop import apply_update, optimizer_applied_steps
        class RejectFirst:
            def __init__(self): self.value = 2.0; self.rejected = False
            def get_scale(self): return self.value
            def is_enabled(self): return True
            def scale(self, loss): return loss  # CPU test: rejection is injected
            def step(self, opt):
                if self.rejected: opt.step()
            def update(self):
                if not self.rejected: self.value = 1.0; self.rejected = True
        torch.manual_seed(7)
        m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
        ref = copy.deepcopy(m)
        x = torch.randn(8, 3); target = torch.randn(8, 4)
        opt = torch.optim.AdamW(m.parameters(), lr=.001)
        ropt = torch.optim.AdamW(ref.parameters(), lr=.001)
        loss = (m(x) - target).square().mean()
        self.assertEqual(apply_update(loss, opt, RejectFirst()), 1)
        ((ref(x)-target).square().mean()).backward(); ropt.step()
        self.assertEqual(optimizer_applied_steps(opt), 1)
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(v, ref.state_dict()[k]), k)

class BudgetGateTests(unittest.TestCase):
    def test_gate_rejects_skipped_updates_even_when_scheduled_batches_match(self):
        import json
        from tests._util import load_cfg, scratch
        from tests.synthetic_records import write_synthetic_outputs
        from mo433.pipeline.manifest import verify_study, IncompleteStudyError
        cfg=load_cfg(); root=scratch('overflow_gate')/'outputs'
        write_synthetic_outputs(cfg,root,'c_wins')
        p=root/'runs/full_small_B_s17/complete.json'
        r=json.loads(p.read_text()); r['optimizer_steps_applied']-=1
        p.write_text(json.dumps(r))
        with self.assertRaises(IncompleteStudyError) as caught:
            verify_study(cfg,root,require_real=False)
        self.assertIn('applied optimizer updates differ',str(caught.exception))
