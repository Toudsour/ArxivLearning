"""第 01 篇：不训练也可以检查因果性和缓存。"""

import unittest

import torch

from mini_gpt import Config, GPT, TRAIN, make_batch


class MiniGPTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x, self.y = make_batch(TRAIN)
        self.model = GPT(Config(dropout=0.1, block_size=self.x.size(1))).eval()

    @torch.no_grad()
    def test_causal_mask_no_leak(self):
        # 改写“带”之后的字，不应影响“带”及之前任何位置的预测。
        changed = self.x.clone()
        changed[:, 10:] = changed[:, 10:].roll(1, dims=0)
        original, _ = self.model(self.x)
        modified, _ = self.model(changed)
        torch.testing.assert_close(original[:, :10], modified[:, :10])

    @torch.no_grad()
    def test_kv_cache_equivalence(self):
        full, _ = self.model(self.x)
        for sizes in ([10, 1, 1], [3, 4, 5]):
            with self.subTest(sizes=sizes):
                cache = None
                pieces = []
                for chunk in self.x.split(sizes, dim=1):
                    logits, cache = self.model(chunk, past_kv=cache, use_cache=True)
                    pieces.append(logits)
                torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_cache_counts_toward_position_limit(self):
        _, cache = self.model(self.x, use_cache=True)
        with self.assertRaisesRegex(ValueError, "位置表"):
            self.model(self.y[:, -1:], past_kv=cache, use_cache=True)


if __name__ == "__main__":
    unittest.main()
