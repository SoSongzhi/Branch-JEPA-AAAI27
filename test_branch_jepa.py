import unittest

import torch

from branch_jepa import BranchJEPA, energy_score, prediction_loss


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4949)
        self.model = BranchJEPA(16, 6, 60)
        self.h = torch.randn(3, 16)
        self.target = torch.randn_like(self.h, requires_grad=True)
        self.future = torch.randn(3, 60, 2)

    def test_output_and_gradients(self):
        for mode, expected in (("wta", 1), ("full_set", 6)):
            out = self.model(self.h)
            z, logits, paths = out
            self.assertEqual(paths.shape, (3, 6, 60, 2))
            z.retain_grad()
            self.model.zero_grad(set_to_none=True)
            prediction_loss(out, self.target, self.future, mode).backward()
            self.assertEqual((z.grad.norm(dim=-1) > 0).sum(1).tolist(), [expected] * 3)
            self.assertIsNone(self.target.grad)
            for p in self.model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_singleton_is_distance(self):
        z = torch.randn(5, 1, 3)
        y = torch.randn(5, 3)
        torch.testing.assert_close(energy_score(z, torch.ones(5, 1), y), (z[:, 0] - y).norm(dim=1))

    def test_symmetric_two_point_distribution(self):
        # Two equally likely outcomes at -1 and +1. ES at +1 is 1 - 0.5 = 0.5.
        z = torch.tensor([[[-1.], [1.]]])
        p = torch.tensor([[0.5, 0.5]])
        torch.testing.assert_close(energy_score(z, p, torch.ones(1, 1)), torch.tensor([0.5]))

    def test_joint_permutation(self):
        out = self.model(self.h)
        idx = torch.tensor([5, 1, 2, 3, 0, 4])
        for mode in ("wta", "full_set"):
            permuted = [a[:, idx] for a in out]
            torch.testing.assert_close(prediction_loss(out, self.target, self.future, mode),
                                       prediction_loss(permuted, self.target, self.future, mode))


if __name__ == "__main__":
    unittest.main()
