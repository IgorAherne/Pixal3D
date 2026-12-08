"""How each card class runs Direct3D-V3's networks (staged/direct3d.py builds them, staged/direct3d_memory.py counts
what they take): which kernels a class gets (`kernels`), the attention it installs (`CardClass.install`) and DINOv3's
form on it (`CardClass.encoder`).

The int8 kernels run wherever they pass their checks, as Hi3D's do: the token-sized linears built from the file's own
int8 weights (`int8_from_file`), the attention as int8 Q.K^T. They move a refine's mesh 3 to 10 times less than another
seed does and make a step about 40 % shorter. Pixal3D's vetoes turn their halves off: PIXAL3D_INT8 off keeps the
linears fp16, PIXAL3D_SAGE off keeps flash-attn; with both off the stages run as the checkpoint's own pipeline does
(the exact path: fp16, flash-attn through direct3d/models/attention_kernels.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from . import hi3d

DTYPE = torch.float16                           # the networks' weights and activations
INT8_SKIPS = ("attn2.to_k", "attn2.to_v")       # the context's keys and values: 9,221 rows, made once a block


@dataclass(frozen=True)
class Kernels:
    """Which of the int8 kernels the stages run in this process; the loading and the memory rule go by it."""
    linears: bool           # the token-sized linears as int8 GEMMs (`int8_from_file`)
    attention: bool         # the self- and cross-attention as int8 Q.K^T (the card class's kernel)
    card: str = "ampere"    # the card's class (`card_class`), whose kernels these are (CARDS)

    @property
    def exact(self) -> bool:
        """Both int8 halves off: the checkpoint's own arithmetic, kept bit for bit."""
        return not (self.linears or self.attention)


_checked: dict[str, tuple[bool, str]] = {}       # the int8 attention's check per card, once a process


def card_class() -> str:
    """The card's class, as modules/precision.py's profile names it (PIXAL3D_CARD_SM names another card in tests):
    "ampere" (sm_80 on: RTX 30xx and later), "turing" (sm_7x: RTX 20xx), "pascal" (GTX 10xx)."""
    from ..modules import precision

    return precision.profile().name


def kernels(device: torch.device) -> Kernels:
    """The kernels on `device`, decided by the card's class alone (CARDS; a class without its own: OtherCard): each
    int8 half where its veto is not set, Hi3D's code (sparc3d, which holds the int8 layers) is on the path and the
    card passes the kernel's check; none off the card."""
    device, card = torch.device(device), card_class()
    if device.type != "cuda" or _int8_kernels() is None:
        return Kernels(False, False, card)
    return CARDS.get(card, OtherCard).kernels(device)


def on_card(model: Any) -> Any:
    """A stage's network once `int8_from_file` built its linears: the attention its card class installs for what
    `kernels` says (direct3d.models.attention_kernels' functions)."""
    device = next(model.parameters()).device
    use = kernels(device)
    CARDS.get(use.card, OtherCard).install(model, device, use)
    if use.linears:
        from ..modules import int8mm
        count = sum(isinstance(layer, _int8_kernels().Int8Linear) for layer in model.modules())
        print(f"[D3D] Direct3D-V3's {count} token-sized linears as int8 GEMMs made from the file's int8 weights "
              f"({int8mm.kernel_name()})", flush=True)
    return model


def encoder(model: Any) -> None:
    """DINOv3 as the card's class runs it."""
    CARDS.get(card_class(), OtherCard).encoder(model)


def _int8_kernels() -> Any:
    """sparc3d.nn.int8_linear (Hi3D's code, on the path once the engine registered Hi3D), or None where Hi3D's code
    is not there."""
    try:
        from sparc3d.nn import int8_linear
    except ImportError:
        if "sparc3d" not in _checked:
            _checked["sparc3d"] = (False, "")
            print("[D3D] the int8 kernels need Hi3D's code: Direct3D-V3 runs in fp16", flush=True)
        return None
    return int8_linear


def _int8_linears(device: torch.device) -> bool:
    """Whether the linears run as int8 GEMMs (PIXAL3D_INT8 not off, the card runs int8mm), with the GEMMs the card
    runs installed for the layers: int8mm itself where its GEMM is Triton's (sm_80 on), else OldCardGemms."""
    from ..modules import int8, int8mm

    if int8.policy() is None or not int8.available(device):
        return False
    gemms = int8mm if int8mm.gemm_path() == "triton" else OldCardGemms
    if _int8_kernels().KERNELS is not gemms:
        _int8_kernels().install(gemms)
    return True


class OldCardGemms(hi3d.OldCardGemms):
    """int8mm's GEMM on a card before the RTX 30xx as sparc3d's int8 layers take it, checked at Direct3D-V3's widths."""

    # (K, N) of the linears int8_layer names: the blocks' attention, MLP, modulation and skips, the decoder's attention
    # and compaction
    WIDTHS = ((1536, 1536), (1536, 6144), (6144, 1536), (1536, 9216), (3072, 1536), (4096, 1536), (1536, 4096))


def int8_layer(name: str, out_features: int, in_features: int) -> bool:
    """Whether the linear `name` runs as an int8 GEMM: the token-sized linears of the blocks and of the decoder's
    attention and compaction (not the context's keys and values, nor the decoder's modulation, which lean.prepare
    reorders); the GEMMs want both sizes in multiples of 16."""
    return (name.startswith(("blocks.", "decoder.res_blocks.")) and not name.endswith(INT8_SKIPS)
            and not (name.startswith("decoder.") and ".adaLN_modulation." in name)
            and out_features % 16 == 0 and in_features % 16 == 0)


def int8_from_file(name: str, q: torch.Tensor, s: torch.Tensor, bias: torch.Tensor | None) -> Any:
    """load_denoiser's hook: the linear `name`, where `int8_layer` names it, as an int8 GEMM with one scale per output
    channel made from the file's own int8 weights (w8g32: int8 and a scale per 32 inputs), one layer at a time: the
    fp16 model is never on the card, so its copies leave no holes in the card's pool (~700 MiB less reserved). The
    weight passes through its fp16 value, as the fp16 model's would: the same int8 GEMMs (through fp32 instead, the
    meshes were no closer to the exact ones). None for any other layer."""
    from direct3d.models.checkpoint import dequantize_w8g32

    if not int8_layer(name, *q.shape):
        return None
    source = torch.nn.Linear(q.shape[1], q.shape[0], bias=bias is not None, device="meta", dtype=DTYPE)
    source.weight = torch.nn.Parameter(dequantize_w8g32(q, s, DTYPE), requires_grad=False)
    source.bias = torch.nn.Parameter(bias, requires_grad=False) if bias is not None else None
    return _int8_kernels().Int8Linear(source, "rows")


# =====================================================================================================================
# The card classes: each decides its kernels (`kernels`) and installs its attention (`install`)
# =====================================================================================================================

class CardClass:
    """What every card class gives: `kernels(device)`, `install(model, device, use)` and `encoder(model)` (DINOv3 as
    the checkpoint runs it, unless the class says otherwise). Its memory figures are direct3d_memory's."""

    @staticmethod
    def encoder(model: Any) -> None:
        """DINOv3 as the checkpoint runs it."""


class Ampere(CardClass):
    """An RTX 30xx or later: sparc3d's int8 Q.K^T kernel (sm_80 on) and the linears on int8mm's Triton GEMM; the exact
    path the checkpoint's flash-attn and fp16 linears."""

    @staticmethod
    def kernels(device: torch.device) -> Kernels:
        from ..modules import sage

        linears, attention = _int8_linears(device), False
        if sage.from_env():
            key = str(device)
            if key not in _checked:
                from sparc3d.nn.sparse.attention import int8_attention as kernel
                _checked[key] = kernel.self_check(device)
                if not _checked[key][0]:
                    print(f"[D3D] int8 attention is off on this card: {_checked[key][1]}", flush=True)
            attention = _checked[key][0]
        return Kernels(linears, attention, "ampere")

    @staticmethod
    def install(model: Any, device: torch.device, use: Kernels) -> None:
        if use.attention:
            int8_attention(device)


class Turing(CardClass):
    """An RTX 20xx: no flash-attn kernels below sm_80 and no int8 Q.K^T of sparc3d's. The linears on int8mm's GEMM for
    the card (pixal3d_kernels' tensor-core kernel: OldCardGemms), the attention SageAttention's Turing kernel with the
    heads padded as Hi3D's (`old_card_attention`) where PIXAL3D_SAGE is on and the install's calibration ran the
    kernel on this card; the exact path fp16 linears and PyTorch's SDPA in fp16."""

    @staticmethod
    def kernels(device: torch.device) -> Kernels:
        from ..modules import sage

        return Kernels(_int8_linears(device), sage.from_env() and sage.ready(device), "turing")

    @staticmethod
    def install(model: Any, device: torch.device, use: Kernels) -> None:
        if use.attention:
            set_attention(old_card_attention, "SageAttention's kernel for the card, the heads padded 96 -> 128")
        else:
            set_attention(sdpa, "PyTorch's SDPA in fp16")


class OtherCard(CardClass):
    """A card class without kernels of its own here: fp16 linears and PyTorch's SDPA, which every card runs."""

    @staticmethod
    def kernels(device: torch.device) -> Kernels:
        return Kernels(False, False, card_class())

    @staticmethod
    def install(model: Any, device: torch.device, use: Kernels) -> None:
        set_attention(sdpa, "PyTorch's SDPA in fp16")


class Pascal(CardClass):
    """A GTX 10xx (sm_61), which computes fp16 at a sixty-fourth of its fp32 rate: the token-sized linears on int8mm's
    GEMM for the card (pixal3d_kernels' dp4a kernel: OldCardGemms), every other GEMM in fp32 with its weights kept
    fp16 (`fp32_gemms`: on the exact path a forward 8-12 % shorter than through cuBLAS's fp16 GEMMs, beside the int8
    linears the same seconds); the attention SageAttention's Pascal kernel with the heads padded as Hi3D's
    (`old_card_attention`) where PIXAL3D_SAGE is on and the install's calibration ran it here, PyTorch's SDPA in fp32
    otherwise (`fp32_attention`: with its fp16 SDPA a forward took ~13 times as long). The exact path
    (PIXAL3D_INT8=off PIXAL3D_SAGE=off): every GEMM and the attention in fp32. The activations stay fp16. DINOv3 the
    same way (`encoder`)."""

    @staticmethod
    def kernels(device: torch.device) -> Kernels:
        from ..modules import sage

        return Kernels(_int8_linears(device), sage.from_env() and sage.ready(device), "pascal")

    @staticmethod
    def install(model: Any, device: torch.device, use: Kernels) -> None:
        fp32_gemms(model)
        if use.attention:
            set_attention(pascal_attention, "SageAttention's Pascal kernel, the heads padded 96 -> 128")
        else:
            set_attention(fp32_attention, "PyTorch's SDPA in fp32")

    @staticmethod
    def encoder(model: Any) -> None:
        """DINOv3's GEMMs in fp32 (`fp32_gemms`, its weights kept fp16) and its attention by PyTorch's SDPA in fp32
        (`_fp32_sdpa`)."""
        from transformers import AttentionInterface

        fp32_gemms(model)
        AttentionInterface.register(FP32_SDPA, _fp32_sdpa)
        model.backbone.config._attn_implementation = FP32_SDPA


CARDS = {"ampere": Ampere, "turing": Turing, "pascal": Pascal}


# =====================================================================================================================
# The attention seams
# =====================================================================================================================

def set_attention(attend: Any, words: str) -> None:
    """Direct3D-V3's three attention seams (direct3d.models.attention_kernels, the whole process) through
    `attend(q, k, v)`, the attention of one sequence (q [N, H, D], k and v [L, H, D], fp16 -> [N, H, D]): the
    cross-attention's one sequence, and the windowed self-attention a window at a time."""
    global _attention_words
    from direct3d.models import attention_kernels

    def cross(q, kv, cu_seqlens_q, cu_seqlens_kv, max_q, max_kv):
        if len(cu_seqlens_q) != 2:
            raise ValueError("Direct3D-V3's cross-attention is asked for one sequence at a time")
        return attend(q, kv[:, 0], kv[:, 1])

    def windows_varlen(qkv, cu_seqlens, max_len):
        out = torch.empty_like(qkv[:, 0])
        bounds = cu_seqlens.tolist()            # (a few windows a call: 8 regular, 27 shifted at the 1536 grid)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if stop > start:
                out[start:stop] = attend(*qkv[start:stop].unbind(1))
        return out

    def windows(qkv):
        return torch.stack([attend(*window.unbind(1)) for window in qkv])

    attention_kernels.cross, attention_kernels.windows_varlen, attention_kernels.windows = cross, windows_varlen, windows
    if words != _attention_words:
        _attention_words = words
        print(f"[D3D] Direct3D-V3's attention: {words}", flush=True)


_attention_words = ""


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One sequence's attention by PyTorch's SDPA (on an RTX 20xx its memory-efficient kernel in fp16)."""
    out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return out[0].transpose(0, 1)


def old_card_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One sequence's attention by SageAttention's kernel for a card before the RTX 30xx, its heads of 96 channels
    padded to the kernel's 128 and q scaled as Hi3D's are (hi3d.old_card_attention); `sdpa` for a call that kernel
    cannot take."""
    out = hi3d.old_card_attention(q[None], k[None], v[None])
    return sdpa(q, k, v) if out is None else out[0]


def int8_attention(device: torch.device) -> None:
    """Direct3D-V3's self- and cross-attention as int8 Q.K^T with fp16 P.V at its own head size, 96 (sparc3d's
    kernel, sm_80 on); a window under the kernel's least row count keeps flash-attn. Sets
    direct3d.models.attention_kernels' functions (the whole process)."""
    from direct3d.models import attention_kernels
    from sparc3d.nn.sparse.attention import int8_attention as kernel

    flash = attention_kernels._flash

    def fits(q):
        return q.dtype == torch.float16 and q.shape[-1] == kernel.HEAD_DIM and len(q) >= kernel.MIN_TOKENS

    def cross(q, kv, cu_seqlens_q, cu_seqlens_kv, max_q, max_kv):
        if len(cu_seqlens_q) != 2 or not fits(q):
            return flash().flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_kv, max_q, max_kv)
        return kernel.attention(q, kv[:, 0], kv[:, 1])

    def windows_varlen(qkv, cu_seqlens, max_len):
        out = torch.empty_like(qkv[:, 0])
        bounds = cu_seqlens.tolist()            # (a few windows a call: 8 regular, 27 shifted at the 1536 grid)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            q, k, v = qkv[start:stop].unbind(1)
            if fits(q):
                out[start:stop] = kernel.attention(q, k, v)
            else:
                out[start:stop] = flash().flash_attn_func(q[None], k[None], v[None])[0]
        return out

    def windows(qkv):
        b, n = qkv.shape[:2]
        cu = torch.arange(0, (b + 1) * n, n, dtype=torch.int32, device=qkv.device)
        return windows_varlen(qkv.flatten(0, 1), cu, n).unflatten(0, (b, n))

    attention_kernels.cross, attention_kernels.windows_varlen, attention_kernels.windows = cross, windows_varlen, windows
    print("[D3D] Direct3D-V3's attention as int8 Q.K^T, fp16 P.V at head size 96", flush=True)


# =====================================================================================================================
# A GTX 10xx's own: fp32 arithmetic on fp16 tensors
# =====================================================================================================================

def pascal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One sequence's attention on a GTX 10xx: SageAttention's Pascal kernel (`old_card_attention`), or
    `fp32_attention` for a window under the kernel's least row count."""
    from ..modules import sage

    if min(len(q), len(k)) >= sage.MIN_TOKENS:
        return old_card_attention(q, k, v)
    return fp32_attention(q, k, v)


def fp32_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One sequence's attention, q [N, H, D], k and v [L, H, D], by PyTorch's SDPA on contiguous [1, H, N, D] fp32
    copies (its memory-efficient kernel wants four dimensions; strided views take ~2.6 times as long here), autocast
    held off (it would run SDPA in fp16, which crawls on a GTX 10xx): the answer in q's dtype and layout."""
    def heads(t):
        return t.transpose(0, 1)[None].to(torch.float32, memory_format=torch.contiguous_format)

    with torch.autocast("cuda", enabled=False):
        out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    return out[0].transpose(0, 1).to(q.dtype)


FP32_SLAB_VALUES = 4096 * 6144     # inputs or outputs a time through an fp32 GEMM (~100 MiB of fp32 copies)


def fp32_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """F.linear computed in fp32 on fp16 weights (cast at each call), in slabs of rows, the answer fp16: on a GTX 10xx
    cuBLAS's fp32 GEMM is faster than its fp16 one, which computes in fp32 inside all the same."""
    k, n = weight.shape[1], weight.shape[0]
    rows = x.reshape(-1, k)
    out = torch.empty((len(rows), n), dtype=DTYPE, device=x.device)
    slab = max(1, FP32_SLAB_VALUES // max(k, n))
    with torch.autocast("cuda", enabled=False):
        weight = weight.float()
        bias = None if bias is None else bias.float()
        for start in range(0, len(rows), slab):
            part = slice(start, start + slab)
            out[part] = F.linear(rows[part].float(), weight, bias)
    return out.view(*x.shape[:-1], n)


class Fp32Linear(torch.nn.Module):
    """An nn.Linear through `fp32_linear` (its weights stay as they are)."""

    def __init__(self, layer: torch.nn.Linear):
        super().__init__()
        self.weight, self.bias = layer.weight, layer.bias
        self.in_features, self.out_features = layer.in_features, layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp32_linear(x, self.weight, self.bias)


def fp32_gemms(model: Any) -> int:
    """Every nn.Linear of `model` as an Fp32Linear, and the decoder blocks' modulations (lean.Modulation, whose GEMMs
    are its own) through `fp32_linear`: a GTX 10xx's GEMMs where they are not int8. Returns how many layers."""
    count = 0
    for module in list(model.modules()):
        for child, layer in list(module.named_children()):
            if type(layer) is torch.nn.Linear:
                setattr(module, child, Fp32Linear(layer))
                count += 1
    decoder = getattr(model, "decoder", None)
    for block in getattr(decoder, "res_blocks", ()):
        modulation = block.adaLN_modulation
        if hasattr(modulation, "group") and hasattr(modulation, "cut"):
            modulation.group = lambda y, which, m=modulation: _fp32_modulation(m, y, which)
            count += 1
    return count


def _fp32_modulation(modulation: Any, y: torch.Tensor, which: int) -> tuple[torch.Tensor, ...]:
    """lean.Modulation.group through `fp32_linear`: the modulation group `which` of rows y (0: shift, scale; 1: gate,
    shift, scale, MLP gate), each [rows, patches, channels]."""
    columns = slice(0, modulation.cut) if which == 0 else slice(modulation.cut, None)
    out = fp32_linear(F.silu(y), modulation.weight[columns], modulation.bias[columns])
    return out.reshape(len(y), modulation.patches, -1, modulation.channels).unbind(dim=2)


FP32_SDPA = "spellcast_fp32_sdpa"       # transformers' name of `_fp32_sdpa` (AttentionInterface)


def _fp32_sdpa(module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: Any,
               scaling: float | None = None, dropout: float = 0.0, **kwargs: Any) -> tuple[torch.Tensor, None]:
    """transformers' attention function (q, k, v [B, H, N, D]) -> ([B, N, H, D], None), as its own SDPA's, on fp32
    copies with autocast held off; the answer in q's dtype."""
    with torch.autocast("cuda", enabled=False):
        out = F.scaled_dot_product_attention(
            query.float(), key.float(), value.float(),
            attn_mask=None if attention_mask is None else attention_mask.float(), scale=scaling)
    return out.to(query.dtype).transpose(1, 2).contiguous(), None
