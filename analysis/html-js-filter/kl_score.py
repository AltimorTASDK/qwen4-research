"""Full-vocabulary conditional divergences. No top-k approximation or tail bucket."""

import torch

# Columns stored for every next-token distribution on the pod.
COLUMNS = "forward reverse base_lp edit_lp base_top edit_top base_max edit_max base_at_edit edit_at_base gain fp32_fwd fp32_rev fp32_base fp32_edit fp32_nll".split()


def score(log_p, log_q, target, gain):
    """Compute in fp32 with a nonnegative per-class divergence for close probabilities."""
    p, q = log_p.exp(), log_q.exp()
    d = log_p - log_q
    # sum p - sum q vanishes. The per-class form cancels its linear term.
    fwd = (p * d + (q - p)).sum(-1)
    rev = ((p - q) - q * d).sum(-1)
    del p, q, d
    a, i = log_p.max(-1)
    b, j = log_q.max(-1)
    r = torch.arange(len(i), device=i.device)
    return torch.stack(
        (
            fwd,
            rev,
            log_p[r, target],
            log_q[r, target],
            i.float(),
            j.float(),
            a,
            b,
            log_p[r, j],
            log_q[r, i],
            gain,
        ),
        1,
    )


def normalize(logits):
    centered = logits.float() - logits.amax(-1, keepdim=True).float()
    return centered - centered.exp().sum(-1, keepdim=True).log()


def compare(base, edit, weight, target, gain, batch=512):
    assert base.shape == edit.shape and base.shape[0] == len(target)
    result = []
    for start in range(0, len(base), batch):
        s = slice(start, start + batch)
        assert base.dtype == edit.dtype == weight.dtype == torch.bfloat16
        a = torch.mm(base[s], weight.T, out_dtype=torch.float32)
        b = torch.mm(edit[s], weight.T, out_dtype=torch.float32)
        # The pinned server rounds LM head outputs to BF16. Also measure the
        # same distributions immediately before that final rounding.
        pre = score(normalize(a), normalize(b), target[s], gain[s])
        ar, br = a.bfloat16(), b.bfloat16()
        del a, b
        row = score(normalize(ar), normalize(br), target[s], gain[s])
        del ar, br
        result.append(torch.cat([row, pre[:, [0, 1, 4, 5]], pre[:, 2:3] - pre[:, 3:4]], dim=1))
    return torch.cat(result).cpu().numpy()


def test():
    torch.manual_seed(5)
    for scale in [0, 0.001, 0.1, 1, 8]:
        a = torch.randn(13, 248320) * 4
        b = a + scale * torch.randn_like(a)
        z = score(normalize(a), normalize(b), torch.arange(13), torch.ones(13))
        x, y = a.double().log_softmax(-1), b.double().log_softmax(-1)
        gold = torch.stack(((x.exp() * (x - y)).sum(1), (y.exp() * (y - x)).sum(1)), 1)
        torch.testing.assert_close(z[:, :2].double(), gold, rtol=1e-5, atol=2e-6)
        if scale == 0:
            assert torch.equal(z[:, 0], torch.zeros_like(z[:, 0]))
    print("Full vocabulary KL agrees with float64 reference.")


if __name__ == "__main__":
    test()
