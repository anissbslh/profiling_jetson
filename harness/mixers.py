"""MixScope v2 -- one fixed backbone, only the token mixer changes.

Ops (8): gqa, swa                          -> softmax attention (FlashAttention 2 / 3 / 4, preallocated KV cache)
         mamba2                            -> SSM family     (fla Mamba2 layer calling mamba_ssm Triton kernels)
         mamba3, mamba3_mimo               -> SSM family     (mamba_ssm reference Mamba3: Triton / TileLang / CuTe)
         gdn, kda, gdn2                    -> delta-rule family (fla layers / Triton kernels)

Levels, all built as a Stack:
  op    : n independent copies of the mixer, same input, no norm/MLP  (n copies => weights are not L2-resident)
  block : n chained blocks  x + mixer(norm(x)) ; x + mlp(norm(x))
  model : embedding + n_layers blocks (layout) + final norm + tied lm_head (last position only)

v2 additions: attention backend switch (Cfg.attn_backend), Mamba-3 SISO and MIMO, design-space knobs
(Cfg.set / --set key=value), NVTX ranges per sub-operation (enable_nvtx), keyword filtering against the
installed fla layer signatures (dropped keywords are recorded in LAYER_NOTES and written to env json).
"""
import contextlib
import inspect
from dataclasses import dataclass, fields, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # fused Triton RMSNorm, same kernel for every op
    from fla.modules import RMSNorm
except ImportError:
    RMSNorm = None


@dataclass
class Cfg:
    d_model: int = 2048       # Qwen3-1.7B backbone
    n_layers: int = 28
    d_ff: int = 6144
    vocab: int = 151936
    # softmax attention (GQA as in Qwen3-1.7B)
    n_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128
    window: int = 2048        # SWA window
    rope_base: float = 1e6
    attn_backend: str = "fa2"  # fa2 | fa3 | fa4
    # delta-rule family: GDN, KDA, GDN-2 share heads and state shape (16 x 128 x 128)
    lin_heads: int = 16
    lin_head_dim: int = 128
    lin_expand_v: float = 1.0
    # SSM family: Mamba-2, Mamba-3 canonical config (expand 2, headdim 64, N=128)
    ssm_state: int = 128
    ssm_head_dim: int = 64
    ssm_expand: int = 2
    ssm_chunk: int = 256      # Mamba-2 chunk size
    m3_chunk: int = 64        # Mamba-3 SISO chunk size
    m3_mimo_chunk: int = 16   # Mamba-3 MIMO chunk size
    mimo_rank: int = 4


def cfg_set(cfg, pairs):
    """Apply 'key=value' overrides (design-space sweep), casting to each field's type."""
    types = {f.name: f.type for f in fields(cfg)}
    kw = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        if k not in types:
            raise KeyError(f"unknown Cfg field {k}; have {sorted(types)}")
        t = types[k]
        kw[k] = int(float(v)) if t is int else t(v)
    return replace(cfg, **kw)


ATTN = ("gqa", "swa")
LINEAR = ("mamba2", "mamba3", "mamba3_mimo", "gdn", "kda", "gdn2")
OPS = ("gqa", "swa", "mamba2", "mamba3", "gdn", "kda", "gdn2", "mamba3_mimo")
LAYER_NOTES = {}  # kind -> {"class":..., "dropped": [...], "kwargs": {...}}

# ---------------------------------------------------------------------------------------------------------------
# NVTX: off by default (zero cost); bench.py --nvtx turns it on for Nsight Systems runs only.
_NVTX = False


def set_nvtx(on):
    global _NVTX
    _NVTX = bool(on)


_NULL = contextlib.nullcontext()


class _Range:
    __slots__ = ("n",)

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        torch.cuda.nvtx.range_push(self.n)

    def __exit__(self, *a):
        torch.cuda.nvtx.range_pop()


def rng(name):
    """NVTX range when enabled; a shared no-op context otherwise (keeps eager CPU overhead at v1 level)."""
    return _Range(name) if _NVTX else _NULL


def _nvtx_pre(name):
    def hook(m, a):
        if _NVTX:
            torch.cuda.nvtx.range_push(name)
        # returns None: a non-None value would replace the module's inputs
    return hook


def _nvtx_post(m, a, o):
    if _NVTX:
        torch.cuda.nvtx.range_pop()
    # returns None: a non-None value would replace the module's output


def enable_nvtx(model):
    """Ranges around every direct child module of each fla layer (projections, short convs, norms, gates).
    Time inside 'mixer' not covered by a child range is the recurrence core plus its glue kernels.
    The hooks follow set_nvtx(), so no range is pushed while a CUDA graph is captured."""
    set_nvtx(True)
    handles = []
    for mod in model.modules():
        if isinstance(mod, (FlaMixer, RefMamba3)):
            for cname, child in mod.m.named_children():
                handles.append(child.register_forward_pre_hook(_nvtx_pre(cname)))
                handles.append(child.register_forward_hook(_nvtx_post))
    return handles


def norm(d, eps=1e-6):
    return RMSNorm(d, eps=eps) if RMSNorm is not None else nn.RMSNorm(d, eps=eps)


def new_fla_cache():
    try:
        from fla.models.utils import Cache
    except ImportError:
        return None
    try:
        return Cache()
    except TypeError:
        return Cache.from_legacy_cache(None)


class SSMParams:
    """The two fields of mamba_ssm's InferenceParams that its Mamba3 module reads."""

    def __init__(self):
        self.seqlen_offset = 0
        self.key_value_memory_dict = {}


class InferState:
    """What one forward reads/writes. ctx = number of past tokens a decode step attends to."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.kv = {}               # attention layer idx -> (k_cache, v_cache, cache_seqlens)
        self.fla = new_fla_cache()  # recurrent + conv states of every fla linear layer
        self.ssm = SSMParams()     # Mamba-3 states (mamba_ssm reference module)


_ROPE = {}


def rope_tables(dim, need, base, device, dtype):
    n = 1 << max(need - 1, 1).bit_length()  # round up to a power of two so tables are reused
    key = (dim, n, base, device, dtype)
    if key not in _ROPE:
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        f = torch.outer(torch.arange(n, device=device, dtype=torch.float32), inv)
        _ROPE[key] = (f.cos().to(dtype), f.sin().to(dtype))
    return _ROPE[key]


def attn_fns(backend):
    """(prefill fn, decode-with-kvcache fn or None) for a FlashAttention backend."""
    if backend == "fa2":
        from flash_attn import flash_attn_func, flash_attn_with_kvcache
        return flash_attn_func, flash_attn_with_kvcache
    if backend == "fa3":
        from flash_attn_interface import flash_attn_func, flash_attn_with_kvcache
        return flash_attn_func, flash_attn_with_kvcache
    if backend == "fa4":
        from flash_attn.cute import flash_attn_func
        return flash_attn_func, None
    raise ValueError(backend)


def _out(o):
    return o[0] if isinstance(o, (tuple, list)) else o


class Attention(nn.Module):
    """Qwen3-style GQA (fused QKV, q/k RMSNorm, RoPE). window=None -> full causal, else sliding window.
    Prefill: flash-attn forward + KV written into a preallocated cache.
    Decode : fa2/fa3 flash_attn_with_kvcache (split-KV kernel, RoPE + cache append fused);
             fa4 has no kvcache entry point: RoPE kernel + cache write + flash_attn_func over the cache."""

    def __init__(self, cfg, idx, window=None):
        super().__init__()
        self.idx, self.window, self.backend = idx, window, cfg.attn_backend
        self.H, self.Hk, self.D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.base = cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, (self.H + 2 * self.Hk) * self.D, bias=False)
        self.o = nn.Linear(self.H * self.D, cfg.d_model, bias=False)
        self.q_norm, self.k_norm = norm(self.D), norm(self.D)
        if self.backend == "fa4":
            self.win = (window - 1, 0) if window else (None, None)
        else:
            self.win = (window - 1, 0) if window else (-1, -1)
        attn_fns(self.backend)  # fail at build time if the backend is missing

    def forward(self, x, st):
        from flash_attn.layers.rotary import apply_rotary_emb
        fwd, kvfn = attn_fns(self.backend)
        B, S, _ = x.shape
        with rng("qkv_proj"):
            q, k, v = self.qkv(x).view(B, S, self.H + 2 * self.Hk, self.D).split([self.H, self.Hk, self.Hk], dim=2)
        with rng("qk_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        eff = min(st.ctx, self.window) if self.window else st.ctx  # tokens kept in the cache
        cos, sin = rope_tables(self.D, max(st.ctx, S) + 2, self.base, x.device, x.dtype)
        if S > 1:  # prefill from position 0, then write the cache
            with rng("rope"):
                q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
            with rng("attn_core"):
                o = _out(fwd(q, k, v, causal=True, window_size=self.win))
            with rng("kv_write"):
                kc = torch.empty(B, eff + 1, self.Hk, self.D, device=x.device, dtype=x.dtype)
                vc = torch.empty_like(kc)
                n = min(S, eff)
                kc[:, :n].copy_(k[:, S - n:])
                vc[:, :n].copy_(v[:, S - n:])
            st.kv[self.idx] = (kc, vc, torch.full((B,), eff, dtype=torch.int32, device=x.device))
        else:      # one new token (absolute position ctx) attending to `eff` cached tokens
            kc, vc, seqlens = st.kv[self.idx]
            off = st.ctx - eff  # SWA ring: slot eff holds position ctx -> shift the RoPE tables, same fused kernel
            if kvfn is not None:
                with rng("attn_core"):
                    o = _out(kvfn(q, kc, vc, k=k, v=v, rotary_cos=cos[off:], rotary_sin=sin[off:],
                                  cache_seqlens=seqlens, causal=True, window_size=self.win,
                                  rotary_interleaved=False))
            else:
                with rng("rope"):
                    q = apply_rotary_emb(q, cos, sin, seqlen_offsets=st.ctx)
                    k = apply_rotary_emb(k, cos, sin, seqlen_offsets=st.ctx)
                with rng("kv_write"):
                    kc[:, eff:eff + 1].copy_(k)
                    vc[:, eff:eff + 1].copy_(v)
                # window (w-1, 0): the new token sees itself and the w-1 tokens before it
                s = max(0, eff - (self.window - 1)) if self.window else 0
                with rng("attn_core"):
                    o = _out(fwd(q, kc[:, s:eff + 1], vc[:, s:eff + 1], causal=False))
        with rng("o_proj"):
            return self.o(o.reshape(B, S, self.H * self.D))


def _make(kind, cls, **kw):
    """Instantiate an fla layer with the keywords its installed version accepts; record what was dropped."""
    sig = inspect.signature(cls.__init__).parameters
    has_var = any(p.kind == p.VAR_KEYWORD for p in sig.values())
    keep = {k: v for k, v in kw.items() if k in sig or has_var}
    dropped = sorted(set(kw) - set(keep))
    LAYER_NOTES[kind] = dict(cls=f"{cls.__module__}.{cls.__name__}", dropped=dropped,
                             kwargs={k: v for k, v in keep.items() if k != "layer_idx"})
    return cls(**keep)


# keywords whose loss would silently change the mixer: refuse to build without them
_REQUIRED = {"mamba2": ("state_size", "head_dim", "expand"), "mamba3": ("state_size", "head_dim", "expand"),
             "mamba3_mimo": ("state_size", "head_dim", "expand", "is_mimo"),
             "gdn": ("num_heads", "head_dim"), "kda": ("num_heads", "head_dim"), "gdn2": ("num_heads", "head_dim")}


class FlaMixer(nn.Module):
    """Linear mixers through flash-linear-attention layers; their cache lives in st.fla."""

    def __init__(self, kind, cfg, idx):
        super().__init__()
        import fla.layers as L
        d = cfg.d_model
        if kind == "mamba2":
            m = _make(kind, L.Mamba2, hidden_size=d, state_size=cfg.ssm_state, head_dim=cfg.ssm_head_dim,
                      expand=cfg.ssm_expand, chunk_size=cfg.ssm_chunk, layer_idx=idx)
        elif kind == "gdn":
            m = _make(kind, L.GatedDeltaNet, hidden_size=d, num_heads=cfg.lin_heads, head_dim=cfg.lin_head_dim,
                      expand_v=cfg.lin_expand_v, layer_idx=idx)
        elif kind == "kda":
            m = _make(kind, L.KimiDeltaAttention, hidden_size=d, num_heads=cfg.lin_heads, head_dim=cfg.lin_head_dim,
                      expand_v=cfg.lin_expand_v, layer_idx=idx)
        elif kind == "gdn2":
            m = _make(kind, L.GatedDeltaNet2, hidden_size=d, num_heads=cfg.lin_heads, head_dim=cfg.lin_head_dim,
                      expand_v=cfg.lin_expand_v, layer_idx=idx)
        else:
            raise ValueError(kind)
        lost = [k for k in _REQUIRED[kind] if k in LAYER_NOTES[kind]["dropped"]]
        if lost:
            raise TypeError(f"{kind}: installed fla layer does not accept {lost}")
        self.kind, self.m = kind, m

    def forward(self, x, st):
        return self.m(hidden_states=x, past_key_values=st.fla, use_cache=True)[0]


class RefMamba3(nn.Module):
    """Mamba-3 (SISO or MIMO) through the authors' reference module mamba_ssm.modules.mamba3.Mamba3.
    Prefill: Triton SISO / TileLang MIMO chunked kernels; the final states are copied into preallocated cache
    buffers (model dtype for K/V, fp32 for angle/SSM state). Decode: Mamba3.step = rotary step kernel + CuTe DSL
    mamba3_step_fn. (fla 0.6.2's Mamba3 layer stores the prefill states in the kernel's fp32 output dtype, which the
    CuTe step kernel of mamba-ssm e9594ce rejects, so v2 uses the reference module.)"""

    def __init__(self, kind, cfg, idx):
        super().__init__()
        from mamba_ssm.modules.mamba3 import Mamba3
        mimo = kind == "mamba3_mimo"
        self.kind = kind
        self.m = _make(kind, Mamba3, d_model=cfg.d_model, d_state=cfg.ssm_state, expand=cfg.ssm_expand,
                       headdim=cfg.ssm_head_dim, is_mimo=mimo, mimo_rank=cfg.mimo_rank,
                       chunk_size=cfg.m3_mimo_chunk if mimo else cfg.m3_chunk, layer_idx=idx)

    FP32 = ("B_bias", "C_bias", "D", "dt_bias", "mimo_x", "mimo_z", "mimo_o")

    def keep_fp32(self):
        """The reference kernels take these per-head parameters in fp32 (Mamba3 creates B/C biases as fp32;
        the TileLang MIMO kernel declares Q/K bias, D, MIMO_V/Z/O and the output-norm weight as float32)."""
        with torch.no_grad():
            for n in self.FP32:
                p = getattr(self.m, n, None)
                if isinstance(p, nn.Parameter):
                    p.data = p.data.float()
            for n in ("B_bias", "C_bias"):  # their initial value (1), not the generic N(0, 0.02) of build()
                p = getattr(self.m, n, None)
                if isinstance(p, nn.Parameter):
                    p.data.fill_(1.0)
            w = getattr(getattr(self.m, "norm", None), "weight", None)
            if isinstance(w, nn.Parameter):
                w.data = w.data.float()

    def forward(self, x, st):
        if x.shape[1] > 1:   # prefill from an empty state: allocates and fills this layer's cache entry
            st.ssm.seqlen_offset = 0
            return self.m(x, inference_params=st.ssm)
        states = st.ssm.key_value_memory_dict[self.m.layer_idx]
        return self.m.step(x.squeeze(1), *states)[0].unsqueeze(1)


def make_mixer(kind, cfg, idx):
    if kind == "gqa":
        return Attention(cfg, idx)
    if kind == "swa":
        return Attention(cfg, idx, window=cfg.window)
    if kind in ("mamba3", "mamba3_mimo"):
        return RefMamba3(kind, cfg, idx)
    return FlaMixer(kind, cfg, idx)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, kind, cfg, idx):
        super().__init__()
        self.n1, self.mixer = norm(cfg.d_model), make_mixer(kind, cfg, idx)
        self.n2, self.mlp = norm(cfg.d_model), MLP(cfg)

    def forward(self, x, st):
        with rng("norm1"):
            h = self.n1(x)
        with rng("mixer"):
            x = x + self.mixer(h, st)
        with rng("norm2"):
            h = self.n2(x)
        with rng("mlp"):
            return x + self.mlp(h)


class Stack(nn.Module):
    def __init__(self, level, kinds, cfg):
        super().__init__()
        self.level, self.kinds = level, list(kinds)
        units, fla_i = [], 0
        for i, k in enumerate(kinds):
            # attention caches are keyed by position; fla layers need contiguous indices 0..k-1
            if k in ATTN:
                idx = i
            else:
                idx, fla_i = fla_i, fla_i + 1
            units.append(make_mixer(k, cfg, idx) if level == "op" else Block(k, cfg, idx))
        self.units = nn.ModuleList(units)
        if level == "model":
            self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
            self.norm = norm(cfg.d_model)

    def forward(self, x, st):
        if self.level == "op":
            for u in self.units:
                with rng("mixer"):
                    y = u(x, st)
            return y
        if self.level == "model":
            with rng("embed"):
                x = self.embed(x)
        for u in self.units:
            x = u(x, st)
        if self.level == "model":
            with rng("lm_head"):
                return F.linear(self.norm(x[:, -1:]), self.embed.weight)  # logits for the last position only
        return x


def layout(op, ratio, n_layers):
    """ratio r -> r linear layers per GQA layer (layer i is GQA if i % (r+1) == r). r=0 -> pure op."""
    if op in ATTN or ratio == 0:
        return [op] * n_layers
    return ["gqa" if i % (ratio + 1) == ratio else op for i in range(n_layers)]


def build(level, kinds, cfg, device="cuda", dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    m = Stack(level, kinds, cfg).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.02)
    for mod in m.modules():
        if isinstance(mod, RefMamba3):
            mod.keep_fp32()
    return m


def make_input(level, cfg, B, S, device="cuda", dtype=torch.bfloat16):
    if level == "model":
        return torch.randint(0, cfg.vocab, (B, S), device=device)
    return torch.randn(B, S, cfg.d_model, device=device, dtype=dtype)


def param_bytes(module):
    return sum(p.numel() * p.element_size() for p in module.parameters())


def mixer_param_bytes(stack):
    tot = 0
    for u in stack.units:
        tot += param_bytes(u.mixer if isinstance(u, Block) else u)
    return tot


def tensor_bytes(obj, seen=None, depth=0):
    """Bytes of every distinct CUDA storage reachable from obj (dicts, lists, objects)."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        s = obj.untyped_storage()
        if s.data_ptr() in seen or s.nbytes() == 0:
            return 0
        seen.add(s.data_ptr())
        return s.nbytes()
    if depth > 6 or obj is None or isinstance(obj, (int, float, str, bool)):
        return 0
    if isinstance(obj, dict):
        return sum(tensor_bytes(v, seen, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(tensor_bytes(v, seen, depth + 1) for v in obj)
    if hasattr(obj, "__dict__"):
        return tensor_bytes(vars(obj), seen, depth + 1)
    return 0


def state_bytes(st):
    """(KV-cache bytes, recurrent+conv state bytes)."""
    return tensor_bytes(st.kv), tensor_bytes(st.fla) + tensor_bytes(st.ssm.key_value_memory_dict)
