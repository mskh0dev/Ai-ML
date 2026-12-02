"""A small, modern decoder-only transformer with the 2026 speedrun tricks.

Baseline: RMSNorm, RoPE, GQA, QK-norm, SwiGLU, tied embeddings, z-loss -- the
architecture frontier labs converged on for pretraining in 2025-2026, because each
one buys loss per unit of compute or training stability.

The residual-stream tricks below are the ones that measurably lowered loss per
unit of compute in Keller Jordan's nanoGPT speedrun
(`github.com/KellerJordan/modded-nanogpt`), roughly in the order they landed
there. Each is a *scalar or a gate* on an existing path, so it costs almost no
FLOPs; the wins come from better gradient flow and from giving the model cheap
ways to carry information past the residual bottleneck:

  * per-sublayer residual scaling, "exponential decay of the residual stream":
    x <- c * x + f(x) with c learned, 1.1**0.5 per sublayer. Every block adds
    relatively less signal than the last, which keeps the stream from being
    dominated by its first few blocks.
  * U-Net skip connections (PR #125): the first half of the blocks writes its
    output into a stack, the second half pulls one out and adds
    sigmoid(gate) * saved. The gate is initialised at sigmoid(-1.5) ~ 0.18 so it
    starts passive. This is the "hidden state residual connection" idea.
  * value embeddings (Zhou et al. 2024, "Value Residual Learning", tuned by
    PR #218) -- the "value residual": a token-embedding-like table added to V on
    every other block, gated by a sigmoid over the first 6 channels of both the
    normed input and the embedding. It costs one gather, not FLOPs, and it lets
    the value path see the raw token instead of only the stream.
  * smear, 1-token lookback (PR #130): x_t += smear_lambda * sigmoid(gate(x_t
    [:12])) * x_{t-1}. Heads otherwise learn to attend to the previous token
    through the expensive attention path; this is the same information for free.
  * gated exclusive self-attention, XSA (PR #264, Zhai 2025): a per-(layer, head)
    gate that removes the v-aligned (self) part of the attention output,
    y <- y - g * <y, v_hat> * v_hat, so attention only passes along information
    from *other* tokens. Zero-initialised: a strict superset of the baseline at
    step 0.
  * backout before the head (Sebastian Mueller, LessWrong "backout"): save the
    stream after ~2/3 of the blocks and subtract backout_lambda * that before
    lm_head, which lets context and next-token prediction use different views of
    the stream. Zero-initialised here so it starts as a no-op.
  * zero-init output projections (muP-like): o_proj and down start at zero, so at
    step 0 the stream is pure embeddings and each sublayer writes in from zero.
    (modded-nanogpt records "initialization of projections to zero".)

Every trick is behind ModelConfig.tricks, so `python train.py --no-tricks` is
the plain baseline for an A/B at the same compute. Checkpoints record the choice
and sample.py restores it.

It is deliberately plain PyTorch: no flash-attn build, no custom CUDA kernels, so
it runs unmodified on a laptop GPU (RTX 3050, 4 GB) under Windows or Linux.
Training requires CUDA (train.py and posttrain.py refuse to start without it);
only sample.py can fall back to the CPU.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    n_layers: int = 8
    dim: int = 384
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden: int = 1152
    seq_len: int = 512
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    z_loss: float = 1e-4

    # residual-stream tricks (see the module docstring for what each one is)
    tricks: bool = True
    resid_scale: float = 1.1        # cumulative per-layer growth; per-sublayer sqrt
    skip_gate_init: float = -1.5    # sigmoid(-1.5) ~ 0.18, "starts passive"
    ve_layers: str = "odd"          # "odd" = every other layer, "none"
    ve_init_std: float = 0.01       # low-variance init for the value embeddings
    zero_init_out: bool = True      # muP-like zero init of o_proj / down

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.ve_layers not in ("odd", "none"):
            raise ValueError(f"unknown ve_layers {self.ve_layers!r}")


class RMSNorm(nn.Module):
    """Root-mean-square norm, computed in fp32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def require_cuda(tag: str) -> None:
    """Exit with a useful message when training cannot use a GPU.

    The most common failure by far is a CPU-only torch wheel: `pip install torch`
    from PyPI installs a build with no CUDA runtime even though `nvidia-smi`
    shows a GPU, and a later `pip install torch --index-url ...` then just says
    "Requirement already satisfied" and leaves the CPU build in place. Say which
    of those it is, and give the command that actually replaces the wheel.
    """
    if torch.cuda.is_available():
        return
    if torch.version.cuda is None:
        found = "CPU-only torch build (no CUDA runtime compiled in)"
    else:
        found = (f"torch {torch.__version__} with CUDA {torch.version.cuda}, "
                 f"but no usable CUDA device")
    raise SystemExit(
        f"[{tag}] CUDA is required: training has no CPU mode\n"
        f"      found: {found}\n"
        f"      plain `pip install torch` from PyPI is a CPU-only build, and a\n"
        f"      later `pip install torch --index-url ...` says 'already satisfied'\n"
        f"      and leaves it in place. Replace the wheel; pick the index that has\n"
        f"      a build for Python {sys.version_info.major}.{sys.version_info.minor}\n"
        f"      (Python 3.14: cu130 or cu126 -- cu128 has no cp314 build):\n"
        f"        pip install --force-reinstall torch --index-url "
        f"https://download.pytorch.org/whl/cu130\n"
        f"        python -c \"import torch, sys; print(torch.__version__, torch.cuda.is_available())\"\n"
        f"      the version must end in +cuNNN and print True"
    )


def state_has_tricks(state: dict) -> bool:
    """Whether a saved state_dict was trained with the residual-stream tricks.

    The value of a checkpoint's `tricks` flag is not the flag to trust: an older
    checkpoint has no such key and must load as the plain baseline, while a
    checkpoint trained with the tricks has `resid_lambdas`. `sample.py`,
    `train.py --resume` and the tests all ask this one question.
    """
    return "resid_lambdas" in state


def build_rope(dim: int, seq_len: int, theta: float, device=None):
    """cos/sin tables for interleaved (GPT-NeoX style) rotary embeddings."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, head_dim) with head_dim even
    t = x.size(-2)
    cos = cos[:t].unsqueeze(0).unsqueeze(0)
    sin = sin[:t].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _value_embed_layers(n_layers: int, spec: str) -> tuple[int, ...]:
    """Which blocks get a value embedding ("odd" = every other block)."""
    if spec == "none":
        return ()
    return tuple(range(1, n_layers, 2))


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # gated exclusive self-attention: one gate per head, zero at step 0
        self.xsa_gate = nn.Parameter(torch.zeros(cfg.n_heads)) if cfg.tricks else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                ve: torch.Tensor | None = None, ve_gate: torch.Tensor | None = None,
                ) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # value embeddings are added into V, gated by a cheap sigmoid gate whose
        # input is the first 6 channels of the normed input and of the embedding
        if ve is not None and ve_gate is not None:
            # the embedding is (b, t, kv_dim); V is (b, kv_heads, t, head_dim)
            ve_t = ve.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            gate_t = ve_gate.unsqueeze(1)  # (b, t, 1) -> (b, 1, t, 1)
            v = v + gate_t * ve_t

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # XSA: remove the component of each attention output that is aligned with
        # that token's own value vector, so only other-token info flows through
        if self.xsa_gate is not None:
            v_hat = F.normalize(v, dim=-1, eps=1e-6)
            y = y - self.xsa_gate.view(1, -1, 1, 1) * (y * v_hat).sum(-1, keepdim=True) * v_hat

        y = y.transpose(1, 2).reshape(b, t, c)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, has_value_embed: bool = False) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg)
        self.norm_2 = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg.dim, cfg.ffn_hidden)

        # per-layer gate for the value embedding, zero-init: at step 0 it reads
        # as sigmoid(0) = 0.5, but the embedding itself is N(0, 0.01) so the
        # change to V is a fraction of a percent
        self.ve_gate = nn.Linear(12, 1, bias=False) if (cfg.tricks and has_value_embed) else None
        if self.ve_gate is not None:
            nn.init.zeros_(self.ve_gate.weight)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                resid: torch.Tensor | None = None, ve: torch.Tensor | None = None,
                ) -> torch.Tensor:
        a = self.norm_1(x)
        gate = None
        if self.ve_gate is not None and ve is not None:
            gate = torch.sigmoid(self.ve_gate(torch.cat([a[..., :6], ve[..., :6]], dim=-1)))
        out = self.attn(a, cos, sin, ve=ve, ve_gate=gate)
        x = resid[0] * x + out if resid is not None else x + out

        h = self.norm_2(x)
        m = self.mlp(h)
        x = resid[1] * x + m if resid is not None else x + m
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        kv_dim = cfg.n_kv_heads * (cfg.dim // cfg.n_heads)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg, has_value_embed=False) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        self._build_rope(cfg.seq_len, cfg.rope_theta, torch.device("cpu"))

        self.apply(self._init_weights)
        # scale down the projections that write into the residual stream
        scale = 1.0 / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 * scale)

        # ---- residual-stream tricks --------------------------------------------
        self._ve_lookup: dict[int, int] = {}
        self.value_embeds: nn.ModuleList | None = None
        if cfg.tricks:
            assert cfg.dim >= 12 and kv_dim >= 6
            # c per sublayer such that each block multiplies the stream by resid_scale
            self.resid_lambdas = nn.Parameter(
                torch.full((cfg.n_layers, 2), float(cfg.resid_scale) ** 0.5))
            n_half = cfg.n_layers // 2
            self.skip_gates = nn.Parameter(torch.full((n_half,), cfg.skip_gate_init))
            self.smear_gate = nn.Linear(12, 1, bias=False)
            nn.init.zeros_(self.smear_gate.weight)
            self.smear_lambda = nn.Parameter(torch.zeros(1))
            self.backout_lambda = nn.Parameter(torch.zeros(1))

            planes = _value_embed_layers(cfg.n_layers, cfg.ve_layers)
            if planes:
                self.value_embeds = nn.ModuleList(
                    [nn.Embedding(cfg.vocab_size, kv_dim) for _ in planes])
                for emb in self.value_embeds:
                    nn.init.normal_(emb.weight, mean=0.0, std=cfg.ve_init_std)
                self._ve_lookup = {layer: plane for plane, layer in enumerate(planes)}
                # the gauge of the gate reads the normed input; the block must
                # know which layers actually carry an embedding
                for i, b in enumerate(self.blocks):
                    if i in self._ve_lookup:
                        b.ve_gate = nn.Linear(12, 1, bias=False)
                        nn.init.zeros_(b.ve_gate.weight)

        if cfg.tricks and cfg.zero_init_out:
            for name, p in self.named_parameters():
                if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                    nn.init.zeros_(p)

    def _build_rope(self, seq_len: int, theta: float, device) -> None:
        cos, sin = build_rope(self.cfg.dim // self.cfg.n_heads, seq_len, theta, device)
        self.rope_cos = cos
        self.rope_sin = sin

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        b, t = idx.shape
        if t > self.rope_cos.size(0):
            self._build_rope(t, self.cfg.rope_theta, idx.device)

        x = self.tok_emb(idx)

        # smear: let every token peek one position back for free
        if self.cfg.tricks:
            prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
            gate = torch.sigmoid(self.smear_gate(x[..., :12]))
            x = x + self.smear_lambda * gate * prev

        n_half = self.cfg.n_layers // 2
        backout_after = (2 * self.cfg.n_layers) // 3 - 1
        skips: list[torch.Tensor] = []
        saved: torch.Tensor | None = None

        for i, block in enumerate(self.blocks):
            ve = None
            if self.cfg.tricks and i in self._ve_lookup:
                ve = self.value_embeds[self._ve_lookup[i]](idx)
            resid = self.resid_lambdas[i] if self.cfg.tricks else None
            x = block(x, self.rope_cos, self.rope_sin, resid=resid, ve=ve)

            # U-Net skips: first half caches, second half adds back with a
            # sigmoid gate (one gate per skip)
            if self.cfg.tricks:
                if i < n_half:
                    skips.append(x)
                elif skips:
                    x = x + torch.sigmoid(self.skip_gates[n_half - len(skips)]) * skips.pop()
                if i == backout_after:
                    saved = x

        # backout: subtract the mid-depth stream before the head
        if self.cfg.tricks and saved is not None:
            x = x - self.backout_lambda * saved

        x = self.norm_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return None, logits

        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
        )
        if self.cfg.z_loss > 0:
            lse = torch.logsumexp(logits, dim=-1)
            loss = loss + self.cfg.z_loss * (lse.float() ** 2).mean()
        return loss, None

    def n_params(self, non_embedding: bool = False) -> int:
        """Total parameters, or the block/attention parameters only.

        `non_embedding` excludes the token embedding *and* the value embeddings:
        both are lookups that cost no matmul FLOPs, which is the comparison
        "like for like" against a model that has no value embeddings at all.
        """
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.value_embeds is not None:
                n -= sum(e.weight.numel() for e in self.value_embeds)
        return n

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = 50, top_p: float = 1.0) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.seq_len:]
            _, logits = self(ctx)
            logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            if top_k:
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k).values[:, -1:]
                logits = logits.masked_fill(logits < thresh, float("-inf"))
            # nucleus sampling: keep the smallest set of tokens whose probability
            # reaches top_p (at least one token), which trims the long tail that
            # top_k alone leaves in place
            if top_p < 1.0:
                values, positions = torch.sort(logits, descending=True, dim=-1)
                cumulative = F.softmax(values, dim=-1).cumsum(dim=-1)
                cut = (cumulative - F.softmax(values, dim=-1)) > top_p
                values = values.masked_fill(cut, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(1, positions, values)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# --------------------------------------------------------------------------------------
# Muon: the optimizer behind most 2026 frontier pretraining runs.
#
# Plain AdamW takes a per-coordinate step. Muon instead takes the gradient of each
# 2-D weight matrix and orthogonalises it with Newton-Schulz iterations, so every
# weight matrix moves with the "same size" step regardless of how skewed its
# singular values are. In published ablations it reaches a given loss in roughly
# 0.6-0.8x the steps of a well-tuned AdamW at these model sizes. Embeddings,
# norms and the head stay on AdamW, which is what everyone does.
# --------------------------------------------------------------------------------------

def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.bfloat16) if g.dtype == torch.bfloat16 else g.to(torch.float32)
    x = x / (x.norm() + eps)
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        a_ = x @ x.T
        b_ = b * a_ + c * (a_ @ a_)
        x = a * x + b_ @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalisation, for 2-D hidden weight matrices only."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 0.0):
        if lr < 0:
            raise ValueError(f"invalid lr {lr}")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim > 2:
                    g = g.view(g.size(0), -1)
                state = self.state[p]
                if "mom" not in state:
                    state["mom"] = torch.zeros_like(g)
                buf = state["mom"]
                buf.mul_(mom).add_(g)
                update = g.add(buf, alpha=mom) if group["nesterov"] else buf
                update = zeropower_via_newtonschulz5(update, group["ns_steps"])
                update = update * max(1.0, update.size(0) / update.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])
                p.add_(update.reshape(p.shape), alpha=-lr)
        return loss
