"""Direct3D-V3 as the engine's third geometry: a refiner of a shape that exists (it makes none from a picture). Its
code is the `direct3d` package of its own checkout (Direct3DPaths.code); a Direct3D-V3 prop runs these parts where a
Pixal3D prop runs ss, cond_lr, lr, upsample and hr (parts.applies):

    d3d_cond    the stages planned (`plan`: the request's, or the highest stage alone whose tokens this card fits,
                foreseen by `stage_fits`), the given shape's tokens at the first one, and DINOv3 ViT-H+ on the front
                picture cut out at every stage's picture size
    d3d_sR      the stage at grid R (512, 1024, 1536): its flow sampled on the tokens, the surface extracted by
                marching cubes; voxelized again by the next stage, or handed on as the prop's mesh (refine.hand_over)
    d3d_r1024   the 1024 stage alone on the given shape, for a prop whose 1536 stage alone ran out of memory (the
                stage's tight rung gives it up: `retreat`)

then what both refiners share (staged/refine.py): mesh_encode, cond_hr, tex and finish, as for a Hi3D prop.

The stages work in the given shape's frame up to a scale and a shift: each fits the mesh it is given by its bounding
box into its grid (`tokens`), and the chain of those fits takes the last stage's surface back (`given_frame`). No
camera is assumed: the picture is cut to its outline and centred (prepare_image), the mesh to its bounding box, and
the cross-attention learnt which side faces the viewer - the front towards +Z, Y up, the engine's frame. A picture of
the shape's back is read with the shape turned half round (`from_back`), as for Hi3D.

The networks run through the checkpoint's lean forward (direct3d/models/lean.py: the bits of LEAN_ROWS-token row
blocks, the token table updated in place, the skips in page-locked RAM the store lends for the sampling), on int8
kernels wherever they run (`kernels`: the token-sized linears built from the file's own int8 weights, the attention
as int8 Q.K^T), else in fp16 as the checkpoint's own pipeline runs them (its w8g32 weights rebuilt to fp16, flash-attn
through direct3d/models/attention_kernels.py). Which kernels a card gets is decided by its class alone (`kernels`,
CARDS): a card without flash-attn's or the int8 Q.K^T kernel's (an RTX 20xx, a GTX 10xx) gets others.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import hi3d, refine
from .refine import half_turn

STAGES = (512, 1024, 1536)                  # the checkpoint's stages, each named by its grid
FALLBACK = 1024                             # the stage alone a 1536 stage alone retreats to
STAGE_PARTS = ("d3d_s512", "d3d_s1024", "d3d_s1536")
RETREAT_PART = "d3d_r1024"
PARTS = ("d3d_cond", *STAGE_PARTS, RETREAT_PART)
NETWORKS = dict(zip(STAGES, ("d3d_t512", "d3d_t1024", "d3d_t1536")))
ENCODER = "d3d_dino"
FACE_TARGET = 2_000_000                     # the faces the mesh is reduced to (the checkpoint pipeline's default)
DTYPE = torch.float16
LEAN_ROWS = 16_384                          # rows a time through the blocks' attention and MLPs (the same bits)
TIGHT_LEAN_ROWS = 4_096                     # ... on the ladder's tight rung of a stage that has no retreat
NO_TOKEN_LIMIT = 1 << 40                    # the stages never shrink a mesh to fewer tokens: the rule picks a stage
MIB = 1 << 20

ENTER = {"d3d_cond": (ENCODER,), **{part: (NETWORKS[stage],) for part, stage in zip(STAGE_PARTS, STAGES)},
         RETREAT_PART: (NETWORKS[FALLBACK],)}
WANTS = {part: ("d3d_cond",) for part in (*STAGE_PARTS, RETREAT_PART)}
PRODUCES = {"d3d_cond": ("d3d_cond",)}

# A stage part on the card, beside nothing else, as rules of the tokens (what PyTorch reserves at the peak of each
# phase), for the kernels `kernels` gives. The sampling: the weights (weights_mib), the contexts, the lean forward's
# row-block temporaries and its tables, and the int8 attention's per-window copies where it runs. Marching cubes and
# the hole filling: the sdf and tables that go by the faces (~115-140 a token), beside the weights where they fit
# there, else after the network is let go (`beside`). Measured in the engine on an RTX 3060 under a 7,168 MiB cap,
# sampling reserved at 55 k / 104 k / 131 k tokens: fp16 4,416 / 5,702 / 6,378 MiB; both int8 halves 3,514 / 4,974 /
# 5,114; int8 linears alone 4,974 and int8 attention alone 5,854 at 104 k. The surface: 4,429 MiB at 131 k tokens and
# 18.5 M faces. On a GTX 1080 (the Pascal class) the int8 + SageAttention path reserved 3,794 / 4,986 MiB at 55 k /
# 104 k tokens (1536 stage) and 6,018 at 131 k (the Tree's 1024 stage, whose windows hold more tokens): its padded
# heads' copies cost more than sparc3d's; its fp32 GEMMs where the linears are not int8 add their slabs. On an RTX
# 2060 SUPER (the Turing class, its real 8 GB) the int8 path reserved 3,540 / 4,562 / 5,340 and SDPA in fp16 4,596 /
# 5,668 / 6,344: the RTX 3060's rule holds there. Its padded SageAttention copies each window whole (q, k, v padded to
# 128 channels, v scaled, the output, the kernel's int8 copies): the four props' int8 peaks fit 2,036 MiB + 16.7 KiB a
# token + 19.9 KiB a token of the largest window to 3 MiB (Boy, mech, Ork, Knight, whose middle shifted window holds
# 69 % of its tokens): TURING_WINDOW_KIB_PER_TOKEN keeps the rule above that even for a prop whose tokens all sit in
# one window. On a GTX 10xx (the Pascal class, under the 8 GB cap) the 1536 stage's int8 + SageAttention peaks of
# four props fit 2,214 MiB + 25.1 KiB a token + 7.4 KiB a token of the largest window to 26 MiB (Boy, mech, Ork, a
# Knight whose largest window holds 67 % of its 119 k tokens: 3,780 / 5,084 / 5,828 / 5,710 MiB; the Tree's 1024
# stage reserved 6,036, under the rule too): PASCAL_WINDOW_KIB_PER_TOKEN is the part of that window term its
# per-token figure does not already cover, so the rule stays above the fit even for a prop whose tokens all sit in
# one window. sparc3d's int8 kernel
# (sm_80 on) copies q and k as int8 alone, counted per token. A class's
# own figures are its CardClass attributes. The surface does not gate a stage (_surface never loses a finished
# sampling); mesh_mib only says whether it is made beside the network. The RAM is the forward's page-locked skips
# (host_bytes), which the store lends where the PC can spare them (pinned_room).
SAMPLE_BASE_MIB = 769                       # without the weights
SAMPLE_KIB_PER_TOKEN = 25.5
INT8_ATTENTION_KIB_PER_TOKEN = 2.0          # ... more where the attention is int8
MESH_BASE_MIB = 400                         # without the weights
MESH_KIB_PER_TOKEN = 38.0                   # (the faces a token vary by half between props: Boy 115, Knight 173;
#                                             the Knight's surface reserved 37.6 KiB a token on an RTX 2060 SUPER)
TURING_WINDOW_KIB_PER_TOKEN = 9.0           # an RTX 20xx's SageAttention, per token of the largest window (below)
STAGE_WEIGHTS_MIB = 2_381                   # a stage's network in fp16
STAGE_LOAD_RAM_MIB = 900                    # what loading a stage's network leaves in the process's RAM (the pieces
#                                             read through the CPU stay in its heap: 814 MiB measured on an RTX 2060
#                                             SUPER under Linux), which pinned_room then no longer lends
INT8_WEIGHTS_SAVED_MIB = 700                # ... less with its linears as int8 GEMMs (allocated: 827 MiB less)
PASCAL_SAGE_KIB_PER_TOKEN = 1.7             # ... more on a GTX 10xx's SageAttention (the heads padded 96 -> 128)
PASCAL_WINDOW_KIB_PER_TOKEN = 3.3           # a GTX 10xx's SageAttention, per token of the largest window (above)
FP32_GEMMS_MIB = 250                        # ... more on a GTX 10xx whose linears are not int8 (fp32_linear's slabs
#                                             and weight casts; the exact Boy at 55 k reserved 4,586 against 4,528)


@dataclass(frozen=True)
class Direct3DPaths:
    code: Path              # the Direct3D-V3 checkout (direct3d/ inside), put on sys.path
    stages: Path            # model_index.json and shape_transformers_<grid>/ (config.json, model.safetensors)
    encoder: Path           # DINOv3 ViT-H+/16 (config.json, model.safetensors)
    shape_encoder: Path     # TRELLIS.2's ckpts/shape_enc_next_dc_f16c32_fp16, without its extension (mesh_encode)


# =====================================================================================================================
# The request
# =====================================================================================================================

def mesh_key(stage: int) -> str:
    """The store's item of a stage's mesh, which the next stage voxelizes again."""
    return f"d3d_mesh{stage}"


def asked(req: Any) -> tuple[int, ...]:
    """The stages the request names (PropRequest.refine_stages), rising; () leaves the choice to `plan`."""
    return tuple(int(stage) for stage in getattr(req, "refine_stages", ()) or ())


def stages_problem(stages: tuple[int, ...]) -> str | None:
    """What is wrong with a request's stages, or None: they rise through STAGES, each at most once."""
    if any(stage not in STAGES for stage in stages) or list(stages) != sorted(set(stages)):
        return f"the stages {list(stages)} are not rising grids of {list(STAGES)}"
    return None


def from_back(req: Any) -> bool:
    """Whether the cut-out shows the given shape's back (PropRequest.refine_from_back): the stages refine it turned
    half round, and hand_over turns the mesh back."""
    return bool(getattr(req, "refine_from_back", False))


def planned(prop: Any) -> tuple[int, ...]:
    """The prop's stages: as d3d_cond planned them (PropState.stages), before that the request's or the highest
    stage alone (what the read-ahead of the networks goes by)."""
    return tuple(prop.stages) or asked(prop.req) or (STAGES[-1],)


def applies(part: str, prop: Any) -> bool:
    if part in STAGE_PARTS:
        return STAGES[STAGE_PARTS.index(part)] in planned(prop)
    if part == RETREAT_PART:
        return bool(prop.retreated) and len(planned(prop)) == 1
    return True


def spent(part: str, prop: Any) -> tuple[str, ...]:
    """What nobody reads once `part` is over for this prop. "mesh_encode" is the shared part's (refine.py)."""
    if part == "d3d_cond":
        return ("cutout",)
    stages = planned(prop)
    if part in STAGE_PARTS:
        stage = STAGES[STAGE_PARTS.index(part)]
        index = stages.index(stage)
        read = ("d3d_coords",) if index == 0 else (mesh_key(stages[index - 1]),)
        if prop.retreated and len(stages) == 1:         # the retreat reads the given shape and its picture again
            return read
        if stage == stages[-1] or prop.retreated:
            return ("d3d_cond", refine.GIVEN, *read, *(("d3d_rng",) if index else ()))
        return read
    if part == RETREAT_PART:
        return ("d3d_cond", refine.GIVEN)
    if part == "mesh_encode":
        return ("rng_ss",)
    return ()


# =====================================================================================================================
# The networks
# =====================================================================================================================

def register(loader: Any, paths: Direct3DPaths) -> dict[int, dict]:
    """Tell the loader where Direct3D-V3's networks lie; their configs are read, no weights. Returns each stage's
    config (the engine keeps them: engine.direct3d_stages), of the stages on disk: one not downloaded (the 512 stage,
    which only a cascade reads) is left out, and a request that names it fails (`plan`)."""
    if str(paths.code) not in sys.path:
        sys.path.insert(0, str(paths.code))
    with open(paths.stages / "model_index.json", "r", encoding="utf-8") as handle:
        index = json.load(handle)
    configs = {}
    for stage in STAGES:
        folder = paths.stages / index[f"shape_transformers_{stage}"]
        file = folder / "model.safetensors"
        if not (folder / "config.json").is_file() or not file.is_file():
            continue
        with open(folder / "config.json", "r", encoding="utf-8") as handle:
            configs[stage] = config = json.load(handle)
        if config["resolution"] != stage:
            raise ValueError(f"{folder} holds the {config['resolution']} stage, not the {stage} one")
        loader.register_builder(NETWORKS[stage], lambda device, config=config, file=file: stage_network(
            config, file, device), file)
    loader.register_builder(ENCODER, lambda device: picture_encoder(paths.encoder, device),
                            paths.encoder / "model.safetensors")
    loader.register_checkpoint("shape_enc", paths.shape_encoder)
    return configs


def stage_network(config: dict, file: Path, device: str) -> Any:
    """A stage's flow on the card, read tensor by tensor from its file: the linears `int8_layer` names as int8 GEMMs
    made from the file's int8 weights where `kernels` says, every other weight in fp16 (w8g32 rebuilt to fp16, or
    fp16 or fp32 cast); its forward the lean one (with the layers lean.prepare reshapes for it)."""
    from direct3d.models import lean
    from direct3d.models.checkpoint import load_denoiser

    linears = kernels(torch.device(device)).linears
    model = lean.prepare(load_denoiser(file, config["denoiser"], DTYPE, device=device,
                                       w8g32_linear=int8_from_file if linears else None))
    model.lean_rows = LEAN_ROWS
    return on_card(model)


def picture_encoder(folder: Path, device: str) -> Any:
    """DINOv3 ViT-H+/16 in fp16 on the card, as the checkpoint's pipeline builds it; its attention as the card's
    class runs it (`encoder`)."""
    from direct3d.models.image_encoder import DINOv3FeatureExtractor

    encoder = DINOv3FeatureExtractor(str(folder), dtype=DTYPE, local_files_only=True).to(device)
    CARDS.get(card_class(), OtherCard).encoder(encoder)
    return encoder


def on_card(model: Any) -> Any:
    """The seam for the stages' kernels on this card, after `stage_network` built the linears `kernels` names: the
    attention the card's class installs for what `kernels` says (direct3d.models.attention_kernels' functions)."""
    device = next(model.parameters()).device
    use = kernels(device)
    CARDS.get(use.card, OtherCard).install(model, device, use)
    if use.linears:
        from ..modules import int8mm
        count = sum(isinstance(layer, _int8_kernels().Int8Linear) for layer in model.modules())
        print(f"[D3D] Direct3D-V3's {count} token-sized linears as int8 GEMMs made from the file's int8 weights "
              f"({int8mm.kernel_name()})", flush=True)
    return model


# =====================================================================================================================
# The int8 kernels: on by default wherever they run
# =====================================================================================================================
# They move a refine's mesh 5-7 times less than another seed does (judged in the Direct3D-V3 speed notes) and make a
# step ~40 % shorter, so they run as Hi3D's do, on every card where they pass their checks; Pixal3D's vetoes turn
# their halves off: PIXAL3D_INT8 off keeps the linears fp16, PIXAL3D_SAGE off keeps flash-attn (the exact path).

INT8_SKIPS = ("attn2.to_k", "attn2.to_v")       # the context's keys and values: 9,221 rows, made once a block


@dataclass(frozen=True)
class Kernels:
    """Which of the int8 kernels the stages run in this process; the loading and the memory rule go by it."""
    linears: bool           # the token-sized linears as int8 GEMMs (`int8_from_file`)
    attention: bool         # the self- and cross-attention as int8 Q.K^T (the card class's kernel)
    card: str = "ampere"    # the card's class (`card_class`), whose kernels these are (CARDS)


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


# ---- the card classes: each decides its kernels (`kernels`) and installs its attention (`install`) -----------------

class CardClass:
    """What every card class gives: `kernels(device)`, `install(model, device, use)`, `encoder(model)` (DINOv3 as the
    checkpoint runs it, unless the class says otherwise), and its own figures in the memory rule (`sample_mib`)."""

    ATTENTION_KIB_PER_TOKEN = INT8_ATTENTION_KIB_PER_TOKEN      # the int8 attention's copies, where it runs
    WINDOW_KIB_PER_TOKEN = 0.0                                  # ... per token of the largest window, where it copies
    FP32_SLABS_MIB = 0                                          # the GEMMs' fp32 slabs, where the linears are not int8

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

    WINDOW_KIB_PER_TOKEN = TURING_WINDOW_KIB_PER_TOKEN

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
    """A GTX 10xx (sm_61): no flash-attn kernels, fp16 arithmetic at a sixty-fourth of the fp32 rate where a kernel
    computes in fp16 (PyTorch's fp16 SDPA takes ~20 times as long as its fp32 one), and cuBLAS's fp16 GEMMs are not to
    be trusted here (`Fp32Linear`). The token-sized linears on int8mm's GEMM for the card (pixal3d_kernels' dp4a
    kernel: OldCardGemms), every other GEMM in fp32 with its weights kept fp16 (`fp32_gemms`); the attention
    SageAttention's Pascal kernel with the heads padded as Hi3D's (`old_card_attention`) where PIXAL3D_SAGE is on and
    the install's calibration ran it here, PyTorch's SDPA in fp32 otherwise (`fp32_attention`). The exact path
    (PIXAL3D_INT8=off PIXAL3D_SAGE=off): every GEMM and the attention in fp32. The activations stay fp16. DINOv3 the
    same way (`encoder`)."""

    ATTENTION_KIB_PER_TOKEN = INT8_ATTENTION_KIB_PER_TOKEN + PASCAL_SAGE_KIB_PER_TOKEN
    WINDOW_KIB_PER_TOKEN = PASCAL_WINDOW_KIB_PER_TOKEN
    FP32_SLABS_MIB = FP32_GEMMS_MIB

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


# ---- a GTX 10xx's own -----------------------------------------------------------------------------------------------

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
    """F.linear computed in fp32 on fp16 weights (cast at each call), in slabs of rows, the answer fp16. On a GTX 10xx
    cuBLAS's fp16 GEMM reads out of bounds at the blocks' MLP widths (maxwell_fp16_sgemm_fp16_32x128_tn: fc2's K 6,144
    into 1,536 at 8k - 16k rows, compute-sanitizer; cuBLAS 12.6 and 12.8, cuBLASLt too), which faults where its
    operand ends a memory segment, and was seen to write a stray NaN into the decoder's modulation; its fp32 GEMM
    reads in bounds, computes as the fp16 one does inside (fp32 products and sums), and is faster on this card."""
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
# The memory rule
# =====================================================================================================================

def weights_mib(use: Kernels) -> float:
    """A stage's network on the card, as `use` builds it."""
    return STAGE_WEIGHTS_MIB - (INT8_WEIGHTS_SAVED_MIB if use.linears else 0)


def sample_mib(tokens: int, use: Kernels, largest: int = 0) -> float:
    """What a stage's sampling of `tokens` tokens on the kernels `use` reserves on the card at its peak, its weights
    included; `largest`: the tokens of its largest attention window (`largest_window`), which a class whose int8
    attention copies a window whole counts too."""
    card = CARDS.get(use.card, OtherCard)
    per_token = SAMPLE_KIB_PER_TOKEN + (card.ATTENTION_KIB_PER_TOKEN if use.attention else 0)
    window = largest * card.WINDOW_KIB_PER_TOKEN / 1024 if use.attention else 0
    slabs = 0 if use.linears else card.FP32_SLABS_MIB
    return weights_mib(use) + SAMPLE_BASE_MIB + slabs + tokens * per_token / 1024 + window


def mesh_mib(tokens: int) -> float:
    """What the surface of `tokens` tokens' sdf reserves at its peak (marching cubes, the hole filling), weights not
    included."""
    return MESH_BASE_MIB + tokens * MESH_KIB_PER_TOKEN / 1024


def stage_mib(tokens: int, use: Kernels, largest: int = 0) -> float:
    """What a stage's part of `tokens` tokens (`largest` in its largest window) needs on the card to be made: its
    sampling's peak. Its surface is made whatever room is left (`_surface`)."""
    return sample_mib(tokens, use, largest)


def card_mib(ctx: Any) -> float | None:
    """The room the stage parts have on the card: the cap in force (theirs: the same native reserve as d3d_cond's),
    without a cap what the card has free for this process; None off the card."""
    cap = ctx.loader.stats().get("cap_mib")
    if not cap:
        cap = ctx.loader.headroom_mib() if hasattr(ctx.loader, "headroom_mib") else None
    return cap


def beside(ctx: Any, tokens: int) -> bool:
    """Whether the surface of `tokens` tokens is foreseen to fit beside the stage's network (kept for the next prop),
    or the network is let go first (loaded again by the next prop of the stage)."""
    cap = card_mib(ctx)
    return cap is None or mesh_mib(tokens) + weights_mib(kernels(ctx.device)) <= cap


@dataclass(frozen=True)
class Lack:
    """What a stage is foreseen to lack: "card" (video memory) or "ram" (the forward's page-locked RAM), in MiB."""
    by: str
    needed_mib: float
    free_mib: float

    @property
    def what(self) -> str:
        return "video memory" if self.by == "card" else "RAM"

    def words(self) -> str:
        """"6.0 GB of RAM and 5.9 GB was free": the need rounded up, the room down, so that they never read alike."""
        need, free = math.ceil(self.needed_mib / 102.4) / 10, math.floor(self.free_mib / 102.4) / 10
        return f"{need:.1f} GB of {self.what} and {free:.1f} GB was free"


def shortfall(ctx: Any, coords: torch.Tensor, config: dict, stage: int | None = None) -> Lack | None:
    """What a stage of the tokens `coords` is foreseen to lack, or None where it fits: room on the card (card_mib); in
    RAM, its forward's page-locked bytes within what the store can lend - less, where the stage's network is still to
    load (`stage` named and not loaded: the plan), what its load leaves in the process (STAGE_LOAD_RAM_MIB), so that
    the plan and the stage's own judgement at its start see the same room."""
    tokens = coords.shape[0]
    cap, needed = card_mib(ctx), stage_mib(tokens, kernels(ctx.device), largest_window(coords, config))
    if cap is not None and needed > cap:
        return Lack("card", needed, cap)
    room = ctx.store.pinned_room()
    if stage is not None and NETWORKS[stage] not in ctx.loader.loaded():
        room -= STAGE_LOAD_RAM_MIB * MIB
    needed = host_bytes(config, tokens)
    if needed > room:
        return Lack("ram", needed / MIB, max(room, 0) / MIB)
    return None


def stage_fits(ctx: Any, coords: torch.Tensor, config: dict) -> bool:
    return shortfall(ctx, coords, config) is None


def largest_window(coords: torch.Tensor, config: dict) -> int:
    """The tokens of the stage's most crowded attention window, regular or shifted (the forward's own partitions)."""
    from direct3d.models.sparse_atten import calc_window_partition

    denoiser = config["denoiser"]
    return max(max(calc_window_partition(coords.int(), denoiser["window_size"], shift)[2])
               for shift in (0, denoiser["shift_window"]))


# =====================================================================================================================
# The model calls (each one function: the engine's checks stand fakes in for them)
# =====================================================================================================================

def tokens(vertices: torch.Tensor, faces: torch.Tensor, stage: int, config: dict
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The stage's tokens of the mesh (on the card), never shrunk: (coords [N, 4] int64, the fit's centre [3] and
    factor []: grid point = (vertex - centre) * factor)."""
    from direct3d.utils.voxelization import mesh_patches

    coords, (center, factor) = mesh_patches(vertices, faces, stage, config["denoiser"]["patch_size"], NO_TOKEN_LIMIT,
                                            shrink=False)
    return coords, center, torch.as_tensor(factor, device=coords.device)


def host_bytes(config: dict, tokens: int) -> int:
    """Bytes of page-locked RAM the stage's forward needs for `tokens` tokens (the lean forward's skips)."""
    from direct3d.models import lean

    return lean.host_bytes(config["denoiser"], tokens)


def condition(encoder: Any, picture: Any, sizes: list[int]) -> dict[str, torch.Tensor]:
    """The cut-out front picture (RGBA) -> DINOv3's four block outputs at each picture size, {"c<size>": [1, T, 5120]}
    in fp16 on the card, framed as the checkpoint's prepare_image does."""
    from direct3d.utils.image import prepare_image

    pixels = prepare_image(picture)
    with torch.autocast("cuda", dtype=DTYPE):
        return {f"c{size}": encoder(pixels, size) for size in sizes}


def sample(denoiser: Any, coords: torch.Tensor, context: torch.Tensor, generator: torch.Generator, stage: int,
           config: dict, tick: Any) -> torch.Tensor:
    """The stage's signed distances on its tokens [N, patch^3] (the x0 sampler, the checkpoint's steps and guidance);
    `tick(step, steps)` after every step."""
    from direct3d.schedulers import sample_x0

    with torch.autocast("cuda", dtype=DTYPE):
        return sample_x0(denoiser, coords.int(), context, generator, patch_size=config["denoiser"]["patch_size"],
                         resolution=stage, on_sampling_step=lambda _stage, done, total: tick(done, total),
                         **config["sampling"])


def extract(sdf: torch.Tensor, coords: torch.Tensor, stage: int, config: dict, tables: str | None = None
            ) -> tuple[torch.Tensor, torch.Tensor]:
    """The surface of the signed distances by sparse marching cubes, its holes closed: (vertices [V, 3] in the
    stage's grid frame [-0.5, 0.5], faces [F, 3]), on the card; `tables` ("cpu"): its integer tables, which go with
    the face count, in RAM - the same surface."""
    from direct3d.utils.sparse_mc import sparse_mc_infer

    return sparse_mc_infer(sdf.float(), coords[:, 1:], stage, config["denoiser"]["patch_size"],
                           mc_threshold=config["mc_threshold"], tables=tables)


def given_frame(vertices: torch.Tensor, center: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """The last stage's vertices back in the given shape's frame, through the chain of the stages' fits."""
    return vertices / factor + center


# =====================================================================================================================
# The parts
# =====================================================================================================================

def _parts() -> Any:
    from . import parts

    return parts


def _given(ctx: Any, prop: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """The given shape on the card (float32 points, int32 faces), turned to face the picture where it shows its back."""
    given = ctx.store.get_large(prop.id, refine.GIVEN)
    vertices = given["vertices"]
    if from_back(prop.req):
        vertices = torch.from_numpy(half_turn(vertices.double().numpy()))
    return (vertices.to(device=ctx.device, dtype=torch.float32),
            given["faces"].to(device=ctx.device, dtype=torch.int32))


def too_large(stage: int, count: int, lack: Lack) -> str:
    """The words of a prop that no stage fits: below the 1024 stage a refinement rewrites the shape instead of
    sharpening it, and a mesh shrunk into fewer tokens comes out softer than the 1024 stage, so none is made."""
    return (f"This shape is too large to refine with Direct3D-V3 on this PC: its {count:,} tokens at {stage} "
            f"needed {lack.words()}. Hi3D can refine it.")


def gave_way_words(stage: int, lack: Lack | None, surface: bool = False) -> str:
    """Why a stage was given up, for the artist (the launcher's warning shows them): what it needed and what was
    free, or that it ran out of video memory as it ran - in its surface (`surface`: sampled, and no try of
    `_surface` could make it) or in its sampling."""
    if surface:
        return (f"Direct3D-V3's {stage} level was sampled, but its surface did not fit the video memory or the RAM "
                f"left: close other programs and refine again.")
    if lack is None:
        return f"Direct3D-V3's {stage} level ran out of video memory: close other programs and refine again."
    return f"Direct3D-V3's {stage} level needed {lack.words()}: close other programs and refine again."


def plan(ctx: Any, prop: Any, vertices: torch.Tensor, faces: torch.Tensor
         ) -> tuple[tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
    """The prop's stages and its tokens at the first one (coords, centre, factor): the request's stages as asked, or
    the highest stage alone whose tokens `stage_fits` foresees (1536, else 1024; never a mesh shrunk to fewer
    tokens). PropFailed (kind "oom") where not even the 1024 stage fits this PC (`too_large`)."""
    configs, request = ctx.engine.direct3d_stages, prop.req
    named = asked(request)
    if named:
        problem = stages_problem(named)
        if problem:
            raise _parts().PropFailed(f"Direct3D-V3: {problem}.", "input")
        absent = [stage for stage in named if stage not in configs]
        if absent:
            raise _parts().PropFailed(f"Direct3D-V3's {absent[0]} stage is not on this PC.", "missing_file")
        return (named, *tokens(vertices, faces, named[0], configs[named[0]]))
    for stage in (STAGES[-1], FALLBACK):
        found = tokens(vertices, faces, stage, configs[stage])
        lacks = shortfall(ctx, found[0], configs[stage], stage)
        if lacks is None:
            return ((stage,), *found)
        count = found[0].shape[0]
        del found
    raise _parts().PropFailed(too_large(FALLBACK, count, lacks), "oom")


def cond(ctx: Any, prop: Any, mode: str) -> None:
    """The plan, the first stage's tokens, and the picture's contexts at every planned stage's size - and at the
    fallback's where a 1536 stage alone may retreat to it."""
    store, configs = ctx.store, ctx.engine.direct3d_stages
    vertices, faces = _given(ctx, prop)
    stages, coords, center, factor = plan(ctx, prop, vertices, faces)
    del vertices, faces
    ctx.check()
    alone = stages == (STAGES[-1],)
    sizes = sorted({configs[stage]["image_size"] for stage in (*stages, *((FALLBACK,) if alone else ()))})
    with torch.inference_mode():
        contexts = condition(_parts()._network(ctx, ENCODER), store.get_small(prop.id, "cutout"), sizes)
    notes = store.get_small(prop.id, "notes")
    store.put_device(prop.id, "d3d_cond", contexts)
    store.put_small(prop.id, "d3d_coords", {"coords": coords.cpu(), "center": center.cpu(), "factor": factor.cpu()})
    store.put_small(prop.id, "notes", {**notes, "direct3d": {"stages": list(stages), "asked": list(asked(prop.req)),
                                                             "tokens": int(coords.shape[0])}})
    prop.stages = stages


def _run(ctx: Any, prop: Any, mode: str, part: str, stage: int, coords: torch.Tensor,
         generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """One stage's sampling and extraction on the tokens `coords` (on the card). The sampling borrows the forward's
    page-locked RAM from the store and gives it back as it ends, whichever way."""
    config = ctx.engine.direct3d_stages[stage]
    context = ctx.take(prop, "d3d_cond")[f"c{config['image_size']}"]
    denoiser = _parts()._network(ctx, NETWORKS[stage])
    denoiser.lean_rows = TIGHT_LEAN_ROWS if mode != "normal" else LEAN_ROWS
    host = denoiser.host_buffer = ctx.store.lend_pinned(host_bytes(config, coords.shape[0]))
    try:
        with torch.inference_mode():
            sdf = sample(denoiser, coords, context, generator, stage, config, _parts()._steps(ctx, prop, part, mode))
    finally:
        denoiser.lean_rows, denoiser.host_buffer = LEAN_ROWS, None
        ctx.store.give_back(host)
        del host
    del context, denoiser
    ctx.check()
    return _surface(ctx, prop, sdf, coords, stage, config)


SURFACE_TRIES = ("beside", "alone", "tables in RAM")


def _surface(ctx: Any, prop: Any, sdf: torch.Tensor, coords: torch.Tensor, stage: int, config: dict
             ) -> tuple[torch.Tensor, torch.Tensor]:
    """The surface of a finished sampling, never lost to the card's memory: made beside the stage's network where
    `beside` foresees the room (the next prop of the stage keeps it), else after it is let go; where the card runs out
    of memory, made again with the network and PyTorch's cached blocks let go, and then with its integer tables in
    RAM (`extract`'s tables). The same surface every way. Only a surface the RAM cannot hold either gives the stage
    up (the out-of-memory goes to the part's ladder)."""
    alone = not beside(ctx, coords.shape[0])
    for attempt in SURFACE_TRIES[1 if alone else 0:]:
        if attempt != "beside" and NETWORKS[stage] in ctx.loader.loaded():
            ctx.loader.drop(NETWORKS[stage])
        torch.cuda.empty_cache()        # the sampler's cached blocks: marching cubes' tables are of other sizes
        ran_out = None
        try:
            with torch.inference_mode():
                return extract(sdf, coords, stage, config, "cpu" if attempt == SURFACE_TRIES[-1] else None)
        except torch.OutOfMemoryError as error:
            if attempt == SURFACE_TRIES[-1]:
                notes = ctx.store.get_small(prop.id, "notes")
                noted = {**(notes.get("direct3d") or {}), "surface_lost": stage}
                ctx.store.put_small(prop.id, "notes", {**notes, "direct3d": noted})
                raise
            ran_out = str(error).splitlines()[0][:160]
        print(f"[D3D] {prop.id}: the {stage} level's surface ran out of video memory {attempt} ({ran_out}); made "
              f"again {SURFACE_TRIES[SURFACE_TRIES.index(attempt) + 1]}", flush=True)
    raise AssertionError("the last try returns or raises")


def _hand_over(ctx: Any, prop: Any, stage: int, vertices: torch.Tensor, faces: torch.Tensor,
               center: torch.Tensor, factor: torch.Tensor) -> None:
    size = getattr(ctx.loader, "size_mib", None)
    held = (size(NETWORKS[stage]) if size is not None else None) or weights_mib(kernels(ctx.device))
    vertices = given_frame(vertices, center, factor)
    refine.hand_over(ctx, prop, np.ascontiguousarray(vertices.double().cpu().numpy()),
                     np.ascontiguousarray(faces.long().cpu().numpy()), FACE_TARGET, from_back(prop.req), held)


def _note_retreat(ctx: Any, prop: Any, stage: int, kept: int | None, lack: Lack | None) -> None:
    """The prop's notes say that its `stage` was given up for the memory, why (`lack`: what was short, needed and
    free; None: it ran out of video memory as it ran) and which stage's mesh it has: `kept`, or the fallback's (None:
    d3d_r1024 makes it). One log line says the same."""
    store = ctx.store
    notes = store.get_small(prop.id, "notes")
    noted = dict(notes.get("direct3d") or {})
    to, why = kept or FALLBACK, gave_way_words(stage, lack, noted.pop("surface_lost", None) == stage)
    retreat = {"from": stage, "to": to, "by": lack.by if lack else "card", "why": why}
    if lack is not None:
        retreat.update(needed_mib=round(lack.needed_mib), free_mib=round(lack.free_mib))
    noted.update(retreat=retreat, stages=[s for s in noted.get("stages", []) if s < stage] or [FALLBACK])
    store.put_small(prop.id, "notes", {**notes, "direct3d": noted})
    print(f"[D3D] {prop.id}: {why} The {to} level is made instead.", flush=True)


def _stage(ctx: Any, prop: Any, mode: str, stage: int) -> None:
    """Stage `stage` of the prop's plan. Its tokens: d3d_cond's for the first stage, else the stage before's mesh
    voxelized again; a later stage foreseen not to fit keeps the stage before's mesh. The 1536 stage that ran out of
    memory (its tight rung), or asked for alone and foreseen not to fit, is given up the same way - for the fallback
    stage alone where it was alone (`retreat`)."""
    store, device, part = ctx.store, ctx.device, STAGE_PARTS[STAGES.index(stage)]
    stages = planned(prop)
    index = stages.index(stage)
    config = ctx.engine.direct3d_stages[stage]
    gives_up = mode != "normal" and stage == STAGES[-1]     # (an attempt at the full stage ran out of memory)
    generator = torch.Generator(device)
    if index == 0:
        stored = store.get_small(prop.id, "d3d_coords")
        coords, center, factor = (stored[key].to(device) for key in ("coords", "center", "factor"))
        lack = shortfall(ctx, coords, config) if stage == STAGES[-1] else None
        if gives_up or lack is not None:
            _note_retreat(ctx, prop, stage, None, lack)
            prop.retreated = True
            return
        generator.manual_seed(int(prop.req.seed))
    else:
        before = {key: value.to(device) for key, value in
                  store.get_large(prop.id, mesh_key(stages[index - 1])).items()}
        coords, c, f = tokens(before["vertices"], before["faces"], stage, config)
        lack = shortfall(ctx, coords, config)
        if gives_up or lack is not None:
            _hand_over(ctx, prop, stages[index - 1], **before)
            _note_retreat(ctx, prop, stage, stages[index - 1], lack)
            prop.retreated = True
            return
        center, factor = before["center"] + c / before["factor"], before["factor"] * f
        generator.set_state(store.get_small(prop.id, "d3d_rng")["state"])
    vertices, faces = _run(ctx, prop, mode, part, stage, coords, generator)
    if stage == stages[-1]:
        _hand_over(ctx, prop, stage, vertices, faces, center, factor)
        return
    store.put_device(prop.id, mesh_key(stage), {"vertices": vertices.cpu(), "faces": faces.cpu(),
                                                "center": center.cpu(), "factor": factor.cpu()})
    store.put_small(prop.id, "d3d_rng", {"state": generator.get_state()})


def retreat(ctx: Any, prop: Any, mode: str) -> None:
    """The fallback stage alone on the given shape, for a prop whose 1536 stage alone did not fit: its own tokens and
    seed, as when it is asked for alone."""
    config = ctx.engine.direct3d_stages[FALLBACK]
    vertices, faces = _given(ctx, prop)
    coords, center, factor = tokens(vertices, faces, FALLBACK, config)
    del vertices, faces
    lacks = shortfall(ctx, coords, config)
    if lacks is not None:
        raise _parts().PropFailed(too_large(FALLBACK, coords.shape[0], lacks), "oom")
    generator = torch.Generator(ctx.device).manual_seed(int(prop.req.seed))
    vertices, faces = _run(ctx, prop, mode, RETREAT_PART, FALLBACK, coords, generator)
    _hand_over(ctx, prop, FALLBACK, vertices, faces, center, factor)


TABLE = {"d3d_cond": cond, RETREAT_PART: retreat,
         **{part: (lambda stage: lambda ctx, prop, mode: _stage(ctx, prop, mode, stage))(stage)
            for part, stage in zip(STAGE_PARTS, STAGES)}}
