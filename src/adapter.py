"""FiLM-conditioned residual adapter (A_out).

h  = GeLU(W1 x + b1)            # dim → bottleneck
γ,β = FiLM(cond)                # cond_dim → 2*bottleneck
h  = γ · h + β
out = W2 h + b2                 # bottleneck → dim
return x + out                  # residual

Init: W2 weight + bias zero, FiLM proj weight zero, FiLM bias [1..1, 0..0]
(γ=1, β=0). So at step 0 the adapter is the identity map. Trains away from
identity via gradient.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FiLMAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 512, cond_dim: int = 20):
        super().__init__()
        self.dim = dim
        self.bottleneck = bottleneck
        self.cond_dim = cond_dim
        self.w1 = nn.Linear(dim, bottleneck)
        self.w2 = nn.Linear(bottleneck, dim)
        self.film = nn.Linear(cond_dim, 2 * bottleneck)

        # identity init: W2 zero → residual pass-through
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)
        # FiLM identity: γ=1, β=0 at step 0
        nn.init.zeros_(self.film.weight)
        with torch.no_grad():
            self.film.bias[:bottleneck].fill_(1.0)
            self.film.bias[bottleneck:].zero_()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = F.gelu(self.w1(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = gamma * h + beta
        out = self.w2(h)
        return x + out


def _causal_mask(T: int, device: torch.device) -> Tensor:
    """Upper-triangular boolean mask for causal attention."""
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)


class TransformerAdapter(nn.Module):
    """Trainable transformer encoder on top of frozen backbone output.

    Projects ``input_dim`` → ``adapter_dim``, runs a causal
    ``TransformerEncoder``, outputs ``[B, T, adapter_dim]``.

    Replaces FiLM + NTM with a fully parallel, higher-capacity interface
    that can re-mix and re-weight the frozen feature stream via
    self-attention.
    """

    def __init__(
        self,
        input_dim: int,
        adapter_dim: int = 768,
        num_layers: int = 8,
        nhead: int = 12,
        dim_feedforward: int = 3072,
    ):
        super().__init__()
        assert adapter_dim % nhead == 0
        self.input_dim = input_dim
        self.output_dim = adapter_dim
        self.proj_down = nn.Linear(input_dim, adapter_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=adapter_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj_down(x)
        T = h.shape[1]
        return self.encoder(h, mask=_causal_mask(T, h.device))


if __name__ == "__main__":
    torch.manual_seed(0)
    DIM, BOT, COND, B = 5376, 512, 20, 4
    a = FiLMAdapter(dim=DIM, bottleneck=BOT, cond_dim=COND)

    x = torch.randn(B, DIM)
    cond = torch.randn(B, COND)
    y = a(x, cond)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=0.0), \
        f"identity init broken: max diff {(y - x).abs().max().item()}"
    print("identity init: OK  (y == x bit-for-bit)")

    # FiLM bias split check
    assert torch.allclose(a.film.bias[:BOT], torch.ones(BOT))
    assert torch.allclose(a.film.bias[BOT:], torch.zeros(BOT))
    print("FiLM bias split γ=1 β=0: OK")

    # after perturbing W2 → output differs from x
    with torch.no_grad():
        a.w2.weight.normal_(std=0.01)
    y2 = a(x, cond)
    assert not torch.allclose(y2, x)
    print("perturb W2 → non-identity: OK")

    # grads flow through all params (need non-zero W2 for w1/film to see grad)
    a.zero_grad(set_to_none=True)
    y2.sum().backward()
    for name, p in a.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"{name} zero grad"
    print("grads flow: OK")

    n = sum(p.numel() for p in a.parameters())
    print(f"total params: {n:,}  (dim={DIM}, bottleneck={BOT}, cond={COND})")
