import unittest
import torch
import torch_flux


class Embedding(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(909)

    def test_gather(self):
        x = torch.randn(5, 7, 9)
        for axis in (-1, 0, 1):
            for idx in (torch.tensor([3, 0, 3]), torch.tensor(2),
                        torch.tensor([], dtype=torch.int32)):
                expected = x.transpose(0, 2).index_select(axis, idx)
                result = x.to("flux").transpose(0, 2).index_select(axis, idx.to("flux"))
                torch.testing.assert_close(result.cpu(), expected)
        for i in (-1, 5, 2**32 + 1):
            with self.assertRaisesRegex(RuntimeError, "index out of range"):
                x.to("flux").index_select(0, torch.tensor([i]).to("flux"))

    def test_dense_embedding(self):
        weight = torch.randn(31, 17)
        for count, dtype in [(0, torch.int32), (1, torch.int64), (513, torch.int32),
                             (1025, torch.int64)]:
            tokens = torch.randint(0, 31, (2, count), dtype=dtype)
            upstream = torch.randn(2, count, 17)
            for freq in (False, True):
                def run(dev):
                    w = weight.to(dev).detach().requires_grad_()
                    ids = tokens.to(dev).T
                    y = torch.nn.functional.embedding(ids, w, padding_idx=3, scale_grad_by_freq=freq)
                    grad, = torch.autograd.grad(y, w, upstream.to(dev).transpose(0, 1))
                    return y.detach().cpu(), grad.cpu()
                with self.subTest(count=count, freq=freq):
                    torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=3e-6)

    def test_upload_alias(self):
        x = torch.randn(5, 3).to("flux")
        ids = torch.tensor([0, 3]).to("flux")
        alias = ids.view(2)
        x.index_select(0, ids)
        alias.copy_(torch.tensor([1, 9]))
        with self.assertRaisesRegex(RuntimeError, "index out of range"):
            x.index_select(0, ids)
        alias.copy_(torch.tensor([3, 4]))
        with self.assertRaisesRegex(RuntimeError, "index out of range"):
            x[:3].index_select(0, alias)

    def test_sparse_rows(self):
        ids = torch.arange(387) % 23
        grad = torch.randn(387, 19)
        for freq in (True, False):
            def run(device):
                return torch.ops.aten.embedding_dense_backward(
                    grad.to(device), ids.to(device), 2048, 7, freq).cpu()
            torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=2e-6)

    def test_token_encoder(self):
        import copy
        net = torch.nn.Sequential(
            torch.nn.Embedding(127, 32, padding_idx=0),
            torch.nn.TransformerEncoderLayer(32, 4, 64, activation="gelu",
                                             batch_first=True, dropout=0.),
            torch.nn.Linear(32, 8))
        batches = [(torch.randint(0, 15, (2, n)), torch.randn(2, n, 8)) for n in (9, 17)]
        def train(device):
            model = copy.deepcopy(net).to(device)
            opt = torch.optim.AdamW(model.parameters(), foreach=False, fused=False)
            trace = []
            for ids, target in batches:
                opt.zero_grad(set_to_none=True)
                y = model(ids.to(device))
                diff = y - target.to(device)
                loss = (diff * diff).mean()
                loss.backward()
                trace.extend([y.detach(), model[0].weight.grad])
                opt.step()
            return [t.detach().cpu() for t in [*trace, model[0].weight]]
        torch.testing.assert_close(train("flux"), train("cpu"), rtol=2e-4, atol=3e-5)
