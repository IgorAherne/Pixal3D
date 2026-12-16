"""Hi3D v1.0 as the engine's second geometry: its refiner (the `sparc3d` package) makes the shape from the sparse
structure's coarse occupancy, and Pixal3D's texture flow paints it. A Hi3D prop runs these parts where a Pixal3D prop
runs cond_lr, lr, upsample and hr (parts.applies):

    ss           as for every prop; the occupancy at 64^3 is kept (Pixal3D's path pools it to 32^3)
    hi3d_cond    DINOv2-L and CLIP-L on the front picture cut out; the coarse mesh voxelized for the first pass
    hi3d_pK      pass K's latents: transformer_512 on the 64 grid, transformer_1024 on the 128 and 192 grids
    hi3d_dK      pass K decoded and its mesh extracted, then voxelized for the next pass or handed on as the prop's
                 mesh (the last pass: refine.hand_over, at Hi3D's face target)
then what both refiners share (staged/refine.py): mesh_encode, cond_hr (the texture's conditioning alone), tex and
finish as for a Pixal3D prop, the mesh being Hi3D's. A prop asked for without its texture makes nothing that the
texture alone reads: no dual grid, no mesh_encode, no cond_hr (parts.applies).

The sampler's kernels follow Pixal3D's switches (`accelerate`, `int8_convert`): PIXAL3D_FUSED the fused elementwise
chains, PIXAL3D_SAGE the int8 self-attention, PIXAL3D_INT8 the blocks' linears as int8 GEMMs (PIXAL3D_HI3D_INT8=off
turns Hi3D's alone off); spconv's kernel choices come from the install's calibration record
(`_restore_spconv_choices`); the blocks keep the picture's K/V through a pass where the cap has the room
(`_kv_cache_fits`; the same bits).

Frames: Pixal3D's voxels lie in [-0.5, 0.5]^3, Y up with the picture's front towards +Z (its GLB step's axis swap and
the launcher's GLB_ROTATION cancel out), which is the frame Hi3D was trained in. Every Hi3D pass fits its input mesh
into its own grid; the chain of those maps (`frames`) brings the last pass's mesh back into the coarse mesh's frame.
A shape refined by a picture of its back (`from_back`) goes through its passes turned half round about Y, so that
the picture is of its front as Hi3D expects, and is turned back with the last pass's mesh (`half_turn`).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import refine, unseen
from .refine import half_turn

STRUCTURES = (64, 128, 192)                 # each pass's structure grid; the decoder extracts at 8x
BUDGETS = (80_000, 90_000, 110_000)         # the voxels a pass takes at most (sparc3d's PASS_BUDGETS)
PASSES = {1024: 2, 1536: 3}                 # the request's resolution -> Hi3D's passes
STEPS = 25                                  # scheduler updates a pass (the checkpoint's scheduler_config) where the
#                                             request names none (steps_of)
SAMPLE_PARTS = ("hi3d_p1", "hi3d_p2", "hi3d_p3")
DECODE_PARTS = ("hi3d_d1", "hi3d_d2", "hi3d_d3")
PARTS = ("hi3d_cond", *[part for pair in zip(SAMPLE_PARTS, DECODE_PARTS) for part in pair])
TRANSFORMERS = ("hi3d_t512", "hi3d_t1024", "hi3d_t1024")
DECODER_MIB = 380           # the mesh decoder's weights (where the loader cannot tell: refine.hand_over's room)
DECODE_MARGIN_MIB = 300     # under the cap: the caching allocator reserves up to ~100 MiB above the decode's budget
TIGHT_SHARE = 0.8           # the budget on the ladder's tight rung (an attempt that ran out of memory)

ENTER = {"hi3d_cond": ("hi3d_dino", "hi3d_clip"),
         **{part: (net,) for part, net in zip(SAMPLE_PARTS, TRANSFORMERS)},
         **{part: ("hi3d_vae",) for part in DECODE_PARTS}}
WANTS = {part: ("hi3d_cond",) for part in SAMPLE_PARTS}
PRODUCES = {"hi3d_cond": ("hi3d_cond",)}


@dataclass(frozen=True)
class Hi3DPaths:
    code: Path              # the Hi3D checkout (sparc3d/ inside), put on sys.path
    weights: Path           # Hi3Dv1.0: transformer_512/, transformer_1024/, vae/, scheduler/
    dino: Path              # facebook/dinov2-large
    clip: Path              # openai/clip-vit-large-patch14
    encoder: Path           # TRELLIS.2's ckpts/shape_enc_next_dc_f16c32_fp16, without its extension


def passes(req: Any) -> int:
    return PASSES.get(int(req.resolution), 3)


def refining(req: Any) -> int:
    """How many passes refine a shape the caller gives (PropRequest.refine_passes, at most the request's passes); 0:
    the shape is made here, from the sparse structure."""
    return min(len(getattr(req, "refine_passes", None) or ()), passes(req))


def first_pass(req: Any) -> int:
    """The first pass that runs: 0, or the first of the last passes, those that refine a given shape."""
    return passes(req) - refining(req) if refining(req) else 0


def rung(req: Any, index: int) -> int:
    """Where on Hi3D's ladder (STRUCTURES, BUDGETS) pass `index` of the request works: its own place, or
    for a refining request the place of the grid that pass was asked at - so its finest pass can run twice."""
    asked = getattr(req, "refine_passes", None) or ()
    return PASSES[int(asked[index - first_pass(req)])] - 1 if refining(req) else index


def from_back(req: Any) -> bool:
    """Whether a refining request's picture shows the given shape's back (PropRequest.refine_from_back): `cond` hands
    the passes the shape turned half round, `_decoded` turns the last pass's mesh back."""
    return refining(req) > 0 and bool(getattr(req, "refine_from_back", False))


def applies(part: str, req: Any) -> bool:
    """Whether a Hi3D part runs for this request (the passes before a refining request's first and those after its
    last are skipped)."""
    if part in SAMPLE_PARTS:
        return first_pass(req) <= SAMPLE_PARTS.index(part) < passes(req)
    if part in DECODE_PARTS:
        return first_pass(req) <= DECODE_PARTS.index(part) < passes(req)
    return True


def spent(part: str, req: Any) -> tuple[str, ...]:
    """What nobody reads once `part` is over for this prop (a refining one was given its shape: it never had the
    sparse structure's items; one that keeps what its picture does not show reads its shape again as the last pass's
    mesh is handed over). "mesh_encode" is the shared part's (refine.py), where Hi3D's own leftovers go."""
    given = refining(req) > 0
    kept = given and unseen.keeps_unseen(req)
    if part == "hi3d_cond":
        if not given:
            return ("hi3d_ss64", "cutout")
        return ("cutout",) if kept else (refine.GIVEN, "cutout")
    if part in SAMPLE_PARTS and SAMPLE_PARTS.index(part) == passes(req) - 1:
        return ("hi3d_cond", "hi3d_coords")
    if part in DECODE_PARTS:
        return ("hi3d_lat", refine.GIVEN) if kept and DECODE_PARTS.index(part) == passes(req) - 1 else ("hi3d_lat",)
    if part == "mesh_encode":
        return ("hi3d_frames", "hi3d_rng", "rng_ss") if given else ("hi3d_frames", "hi3d_rng", "rng_ss", "coords_ss")
    return ()


def register(loader: Any, paths: Hi3DPaths) -> None:
    """Tell the loader where Hi3D's networks lie; nothing is read."""
    if str(paths.code) not in sys.path:
        sys.path.insert(0, str(paths.code))
    for name, folder in (("hi3d_t512", "transformer_512"), ("hi3d_t1024", "transformer_1024")):
        with open(paths.weights / folder / "config.json", "r", encoding="utf-8") as handle:
            args = json.load(handle)
        loader.register_checkpoint(name, paths.weights / folder / "model", on_card,
                                   config={"name": "sparc3d.models.transformers:Sparc3DTransformer", "args": args},
                                   file=paths.weights / folder / "model.safetensors")
    loader.register_builder("hi3d_vae", lambda device: _vae(paths, device), paths.weights / "vae" / "model.safetensors")
    # The picture's two encoders as the loader's own checkpoints (picture_encoder builds each from its config.json
    # alone): read ahead while the part before runs and straight onto the card, CLIP's vision tower only (1.1 of
    # its file's 1.6 GB) - transformers' from_pretrained read both files cold from the disk (19 s here) and built
    # them on the CPU first.
    for name, folder, kind in (("hi3d_dino", paths.dino, "dino"), ("hi3d_clip", paths.clip, "clip")):
        loader.register_checkpoint(name, folder / "model", file=folder / "model.safetensors",
                                   config={"name": "pixal3d.staged.hi3d:picture_encoder",
                                           "args": {"kind": kind, "folder": str(folder)}})
    loader.register_checkpoint("shape_enc", paths.encoder)


def picture_encoder(kind: str, folder: str) -> Any:
    """DINOv2-L ("dino") or CLIP-L's vision tower ("clip") built from the config.json in `folder`, no weights read:
    the loader's class for the two checkpoints (their state dicts are the files' tensors, CLIP's the vision_model
    ones), the weights its own read."""
    from transformers import CLIPVisionConfig, CLIPVisionModel, Dinov2Config, Dinov2Model

    if kind == "dino":
        return Dinov2Model(Dinov2Config.from_pretrained(folder))
    return CLIPVisionModel(CLIPVisionConfig.from_pretrained(folder))


def _vae(paths: Hi3DPaths, device: str) -> Any:
    from sparc3d.models.autoencoders.config import load_sparconv_vae

    vae = load_sparconv_vae(paths.weights / "vae", device=device)
    native_convolutions(vae)
    return vae


def scheduler(paths: Hi3DPaths) -> Any:
    from sparc3d.pipelines import loader

    return loader.load_scheduler(paths.weights)


# =====================================================================================================================
# Hi3D's kernels on this card
# =====================================================================================================================
# Each choice asks the module that owns it: spconv's algorithm conv_spconv.runs_products, the int8 GEMMs
# int8mm.gemm_path (settled by int8.available's check on the card), the attention the precision profile and
# modules/sage.py.

def on_card(model: Any) -> Any:
    """The loader's convert hook for Hi3D's two transformers (their weights on the card): the convolutions on the
    algorithm the card has kernels for (`native_convolutions`), the linears as int8 GEMMs (`int8_convert`)."""
    native_convolutions(model)
    return int8_convert(model)


def native_convolutions(model: Any) -> int:
    """Every spconv convolution of `model` on spconv's Native algorithm where the card's convolutions are
    conv_spconv's products on torch.mm (conv_spconv.runs_products: spconv has no GEMM kernels for the card), which
    then take each kernel offset's product, as for Pixal3D's own decoders. The weights' layout is the same for every
    algorithm. Returns how many were switched."""
    from ..modules.sparse.conv import conv_spconv

    if not conv_spconv.runs_products():
        return 0
    from spconv.pytorch import ConvAlgo
    from spconv.pytorch.conv import SparseConvolution

    count = 0
    for module in model.modules():
        if isinstance(module, SparseConvolution) and module.algo != ConvAlgo.Native:
            module.algo = ConvAlgo.Native
            count += 1
    return count


def int8_convert(model: Any) -> Any:
    """The loader's convert hook for Hi3D's two transformers: the blocks' token-sized linears as int8 tensor-core
    GEMMs (sparc3d.nn.int8_linear on Pixal3D's own int8mm kernels) where PIXAL3D_INT8 is on and the card runs them,
    as the flows' linears are converted (modules/int8.py); the model unchanged otherwise, or where PIXAL3D_HI3D_INT8
    says off (Hi3D's own veto, the flows' int8 untouched). Half the weights' bytes on the card, a guided step at the
    finest pass about a third faster; judged end to end like the other kernels.

    sparc3d's layers take int8mm itself where its GEMM is Triton's (sm_80 on); on an older card the GEMMs int8mm runs
    there (`OldCardGemms`), where those serve Hi3D's widths - else the linears stay fp16."""
    from ..modules import int8

    if int8.policy() is None or os.environ.get("PIXAL3D_HI3D_INT8", "").strip().lower() in int8._OFF:
        return model
    try:
        device = next(model.parameters()).device
    except StopIteration:
        return model
    if device.type != "cuda" or not int8.available(device):
        return model
    from ..modules import int8mm
    from sparc3d.nn import int8_linear

    int8_linear.install(int8mm if int8mm.gemm_path() == "triton" else OldCardGemms)
    before = int8._bytes(model)
    counts = int8_linear.convert(model, int8_linear.DEFAULT_POLICY)
    if counts:
        print(f"[INT8] Hi3D's {type(model).__name__} (policy {int8_linear.DEFAULT_POLICY}): "
              + ", ".join(f"{kind} x{count}" for kind, count in counts.items())
              + f" as int8 GEMMs ({int8mm.kernel_name()}; PIXAL3D_INT8), {before / 2**20:,.0f} -> "
              f"{int8._bytes(model) / 2**20:,.0f} MiB of weights", flush=True)
    return model


class OldCardGemms:
    """int8mm's kernels as sparc3d's int8 layers call them (sparc3d.nn.int8_linear.KERNELS), on a card whose int8
    GEMMs are not Triton's (an RTX 20xx, a GTX 10xx): the GEMM through int8mm.int8_linear, which takes the rows
    quantised and runs the card's kernel (int8mm.gemm_path: pixal3d_kernels' tensor-core or dp4a GEMM, else
    torch._int_mm) with the scales, the bias and GELU applied after the integer product. Per-row scales only (the
    "rows" policy): the "group" policy's int8 output of fc1 is an epilogue of the Triton GEMM. `ready` tries the
    kernels at Hi3D's widths first: a pixal3d_kernels build from before 0.2.2 has no form for 2112 (its GEMM wants K
    in multiples of 128, its quantiser had no team shape for a row of 2112)."""

    WIDTHS = ((2112, 2112), (8448, 2112), (2112, 8448))        # (K, N) of the blocks' linears

    quantize_rows = staticmethod(lambda x, group=0: _int8mm().quantize_rows(x, group))
    quantize_weight = staticmethod(lambda w: _int8mm().quantize_weight(w))
    dequantize_rows = staticmethod(lambda q, s: _int8mm().dequantize_rows(q, s))

    @staticmethod
    def gemm(xq: torch.Tensor, xs: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, bias: torch.Tensor | None, *,
             gelu: bool = False, out: str = "fp16", group: int = 0, cfg: Any = None) -> torch.Tensor:
        if out != "fp16" or group or xs.dim() != 1:
            raise ValueError(f"the old cards' int8 GEMM takes per-row scales and writes fp16, not {out} (group {group})")
        return _int8mm().int8_linear((xq, xs), w_q, w_s, bias, gelu=gelu, out_dtype=torch.float16)

    @classmethod
    @torch.no_grad()
    def ready(cls, device: torch.device) -> tuple[bool, str]:
        int8mm = _int8mm()
        ok, why = int8mm.ready(device)
        if not ok:
            return ok, why
        g = torch.Generator(device=device).manual_seed(0)
        for k, n in cls.WIDTHS:
            why = OldCardGemms._problem_at(int8mm, k, n, device, g)
            if why:
                return False, why
        return True, ""

    @staticmethod
    def _problem_at(int8mm: Any, k: int, n: int, device: torch.device, g: torch.Generator) -> str:
        """What is wrong at the layer width (K, N) on random rows from `g`: the quantiser against the torch
        reference, the GEMM against its bound (with and without GELU), its fp16 output against its fp32 output
        rounded; "" when nothing is."""
        x = torch.randn((300, k), device=device, generator=g).half()
        w = torch.randn((n, k), device=device, generator=g) * 0.05
        b = torch.randn((n,), device=device, generator=g)
        xq, xs = OldCardGemms.quantize_rows(x)
        rq, rs = int8mm.quantize_rows_torch(x)
        if not (torch.equal(xq, rq) and torch.equal(xs, rs)):
            return f"the quantiser differs from the torch reference at K = {k}"
        wq, ws = int8mm.quantize_weight(w)
        for gelu in (False, True):
            exact = int8mm.int8_linear((xq, xs), wq, ws, b, gelu=gelu, out_dtype=torch.float32)
            worst, _ = int8mm.within(exact, int8mm.reference(xq, xs, wq, ws, b, gelu),
                                     int8mm.reference_mag(xq, xs, wq, ws, b), gelu=gelu)
            if worst > 1.0:
                return f"the GEMM at K = {k}, N = {n} (gelu={gelu}) is {worst:.2f}x its bound off"
            if not torch.equal(OldCardGemms.gemm(xq, xs, wq, ws, b, gelu=gelu), exact.half()):
                return f"the GEMM's fp16 output at K = {k}, N = {n} is not its fp32 output rounded"
        return ""


def _int8mm() -> Any:
    from ..modules import int8mm

    return int8mm


_kernels_chosen = False


def _restore_spconv_choices(card: torch.device) -> None:
    """spconv's kernel choices from this install's calibration record (sparc3d.ops.spconv_tuning), so that no
    convolution of the first prop times its candidates and every session runs the same kernels."""
    try:
        from sparc3d.ops import spconv_tuning

        from .. import calibration

        restored = spconv_tuning.restore(calibration.section("spconv", card), card)
    except Exception as exc:        # noqa: BLE001 - a record that cannot be read: spconv tunes as it did
        print(f"[HI3D] spconv's kernel choices were not restored ({type(exc).__name__}: {str(exc)[:200]})", flush=True)
        return
    if restored:
        print(f"[HI3D] {restored} spconv kernel choices restored from the calibration record", flush=True)


def accelerate(device: str) -> None:
    """Hi3D's sampler kernels, chosen once a process at its first pass (and spconv's kernel choices restored from
    the calibration record), under Pixal3D's own switches as Pixal3D reads them: the fused elementwise chains
    (sparc3d's SPARC3D_FUSED kernels) where PIXAL3D_FUSED is its default "rounded" (modules.fused.MODE), the int8
    self- and cross-attention where PIXAL3D_SAGE is on (modules.sage.from_env): sparc3d's Triton kernel on sm_80+
    cards, SageAttention's kernel for the card below (`old_card_attention`). Each checks itself on the card first and
    stands down if that fails. The sampler's bit-identical savings (SPARC3D_FAST) are sparc3d's own default; the int8
    GEMMs are chosen at load (`int8_convert`)."""
    global _kernels_chosen
    if _kernels_chosen:
        return
    _kernels_chosen = True
    from sparc3d.nn import accel

    from ..modules import fused, precision

    accel.FUSED = fused.MODE == "rounded" and precision.profile().triton
    card = torch.device(device)
    _restore_spconv_choices(card)
    if card.type != "cuda":
        return
    if precision.profile().name != "ampere":
        _install_old_card_attention(accel, card)
    else:
        _install_int8_attention(card)


def _install_old_card_attention(accel: Any, card: torch.device) -> None:
    """The transformer's self- and cross-attention through `old_card_attention`, and one line naming its kernel."""
    from ..modules import sage

    accel.self_attention = accel.cross_attention = old_card_attention
    if sage.from_env() and sage.ready(card):
        kernel = f"SageAttention ({sage.KERNEL_INT8PV or sage.KERNEL}), the heads padded to {sage.HEAD_DIM} channels"
    else:
        kernel = "PyTorch's SDPA" + (" in fp32" if fp16_attention_crawls() else "")
    print(f"[HI3D] the transformer's attention: {kernel}", flush=True)


def _install_int8_attention(card: torch.device) -> None:
    """sparc3d's int8 self- and cross-attention (its Triton kernel, sm_80 on) where PIXAL3D_SAGE is on."""
    from ..modules import sage

    if not sage.from_env():
        return
    from sparc3d.nn.sparse.attention import int8_attention

    if int8_attention.install(device=card):
        print("[HI3D] the transformer's self- and cross-attention run int8 (q, k) with fp16 P.V (PIXAL3D_SAGE)",
              flush=True)
    else:
        print(f"[HI3D] int8 self-attention is off on this card: {int8_attention.state().get('why')}", flush=True)


def old_card_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """The attention of one sequence on a card before the RTX 30xx (q [1, N, H, D], k and v [1, L, H, D], fp16):
    SageAttention's kernel for the card (modules/sage.py; its P.V in int8 where the install's race chose that kernel)
    where PIXAL3D_SAGE is on and it passed its checks there, the heads padded from Hi3D's 96 channels to the kernel's
    sage.HEAD_DIM: zeros add nothing to q.k nor to the answer's first channels, and q carries sqrt(HEAD_DIM / 96), so
    that the kernel's 1 / sqrt(HEAD_DIM) is the network's 1 / sqrt(96). Without it, PyTorch's SDPA in fp32 where
    fp16 crawls (`fp32_attention`), elsewhere None: the transformer's own SDPA."""
    from ..modules import sage

    d = q.shape[-1]
    if (d <= sage.HEAD_DIM and min(q.shape[1], k.shape[1]) >= sage.MIN_TOKENS and sage.from_env()
            and sage.ready(q.device)):
        q_scale = (sage.HEAD_DIM / d) ** 0.5
        return sage.attention(_padded_heads(q, sage.HEAD_DIM, q_scale), _padded_heads(k, sage.HEAD_DIM),
                              _padded_heads(v, sage.HEAD_DIM), int8pv=True)[..., :d]
    return fp32_attention(q, k, v) if fp16_attention_crawls() else None


def _padded_heads(t: torch.Tensor, width: int, factor: float = 1.0) -> torch.Tensor:
    """t [..., d] times `factor` in the first d channels of a zero table [..., width]."""
    out = t.new_zeros((*t.shape[:-1], width))
    out[..., :t.shape[-1]] = t * factor if factor != 1.0 else t
    return out


def fp16_attention_crawls() -> bool:
    """Whether PyTorch's fp16 SDPA is far too slow on this card for Hi3D's attention (the pascal profile: a GTX 10xx
    computes fp16 in fp32), so that its fallback is SDPA in fp32 (`fp32_attention`)."""
    from ..modules import precision

    return precision.profile().name == "pascal"


def fp32_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The attention of one sequence (q [1, N, H, D], k and v [1, L, H, D], fp16) by PyTorch's SDPA in fp32, the answer
    in q's dtype: on a GTX 10xx its fp16 kernel takes about twenty times as long."""
    out = F.scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2),
                                         v.float().transpose(1, 2))
    return out.transpose(1, 2).to(q.dtype)


# =====================================================================================================================
# Frames
# =====================================================================================================================

def coarse_mesh(coords64: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The outer surface of the sparse structure's occupancy (its voxels, [N, 3] on the 64 grid, holes inside filled
    so that a shell gives one surface and not two), as voxel faces in Pixal3D's frame: (vertices [V, 3] float64,
    faces [F, 3] int64)."""
    from scipy import ndimage

    grid = np.zeros((66, 66, 66), dtype=bool)
    c = coords64.cpu().numpy().astype(np.int64) + 1
    grid[c[:, 0], c[:, 1], c[:, 2]] = True
    grid = ndimage.binary_fill_holes(grid)
    quads = []
    for axis in range(3):
        for step in (-1, 1):
            neighbour = np.roll(grid, -step, axis=axis)
            cells = np.argwhere(grid & ~neighbour)
            if len(cells) == 0:
                continue
            u, v = (axis + 1) % 3, (axis + 2) % 3          # u x v = +axis: the faces wound outwards
            base = cells.copy()
            base[:, axis] += 1 if step > 0 else 0
            corners = np.repeat(base[:, None, :], 4, axis=1)
            corners[:, 1, u] += 1
            corners[:, 2, u] += 1
            corners[:, 2, v] += 1
            corners[:, 3, v] += 1
            quads.append(corners if step > 0 else corners[:, ::-1])
    corners = np.concatenate(quads).reshape(-1, 3)
    unique, index = np.unique(corners, axis=0, return_inverse=True)
    index = index.reshape(-1, 4)
    faces = np.concatenate([index[:, [0, 1, 2]], index[:, [0, 2, 3]]])
    vertices = (unique - 1) / 64.0 - 0.5
    return vertices.astype(np.float64), faces.astype(np.int64)


def voxelize(vertices: np.ndarray, faces: np.ndarray, structure: int, budget: int,
             device: str) -> tuple[torch.Tensor, dict]:
    """sparc3d's adaptive_vox (a grid shrunk by 5 % at a time until at most `budget` voxels are occupied), also
    giving the fit that maps the grid back: {"center", "scale", "res"}."""
    from sparc3d.ops.voxelize import MeshVoxelizer

    v = torch.tensor(vertices, dtype=torch.float32, device=device)
    f = torch.tensor(faces, dtype=torch.int32, device=device)
    scale = 1.0
    while True:
        res = int(structure * scale)
        if res < 7:
            raise RuntimeError(f"the mesh does not fit {budget} voxels on any grid down to {res}")
        voxelizer = MeshVoxelizer(v, f, resolution=res)
        coords = voxelizer.voxelize()["voxel_coords"].to(dtype=torch.int32)
        if coords.shape[0] <= budget:
            break
        scale *= 0.95
    fit = {"center": voxelizer.center.double().cpu(), "scale": float(voxelizer.scale), "res": res}
    return coords, fit


def to_previous(vertices: np.ndarray, matrix: np.ndarray, fit: dict) -> np.ndarray:
    """A pass's extracted vertices (its decode's unit frame) -> the frame of the mesh that pass voxelized: through the
    decode's grid (8 fine cells to a structure cell) and the voxelizer's fit."""
    homogeneous = np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1)
    grid = (np.linalg.inv(matrix) @ homogeneous.T).T[:, :3] / 8.0
    return (grid - fit["res"] / 2.0) / fit["scale"] + np.asarray(fit["center"], dtype=np.float64)


def back_to_coarse(vertices: np.ndarray, frames: dict) -> np.ndarray:
    """The last pass's mesh -> the coarse mesh's frame, Pixal3D's. Row-major: the native code downstream (o_voxel,
    cumesh) reads the buffer as [V, 3] rows, and the matrix products leave a column-major array."""
    for k in reversed(range(len(frames["res"]))):
        fit = {"center": frames["center"][k].numpy(), "scale": float(frames["scale"][k]), "res": int(frames["res"][k])}
        vertices = to_previous(vertices, frames["matrix"][k].numpy(), fit)
    return np.ascontiguousarray(vertices)




def frames_with(frames: dict | None, fit: dict) -> dict:
    """The chain with one more pass's fit (its decode's matrix not known yet: zeros)."""
    row = {"center": fit["center"][None], "scale": torch.tensor([fit["scale"]], dtype=torch.float64),
           "res": torch.tensor([fit["res"]], dtype=torch.int64), "matrix": torch.zeros(1, 4, 4, dtype=torch.float64)}
    if frames is None:
        return row
    return {key: torch.cat([frames[key], row[key]]) for key in row}



# =====================================================================================================================
# The parts
# =====================================================================================================================

def _parts() -> Any:
    from . import parts

    return parts


def _pipeline(transformer: Any, steps: Any, device: str) -> Any:
    """sparc3d's pipeline around one transformer, for its sampling, decoding and extraction functions."""
    from sparc3d.pipelines.sparc3d_pipeline import Sparc3DPipeline

    transformer = transformer if transformer is not None else torch.nn.Identity()
    pipe = Sparc3DPipeline(transformer_512=transformer, vae=None, conditioner=None, scheduler=steps,
                           transformer_1024=transformer)
    pipe._device = torch.device(device)
    return pipe


# The model calls of the parts, each one function (the engine's checks stand fakes in for them).

def condition(dino: Any, clip: Any, picture: Any) -> torch.Tensor:
    """The cut-out front picture -> Hi3D's conditioning [1, 2917, 2048] from the two encoders on the card, framed as
    sparc3d's prepare_image does."""
    from sparc3d.models.conditioners.image import ImageConditioner
    from sparc3d.utils.image import prepare_image

    return ImageConditioner.from_encoders(dino, clip)(prepare_image(picture))


KV_CACHE_MIB = 24 * 2917 * 2 * 2112 * 2 / 2**20    # the context's K/V of the 24 blocks in fp16: 564 MiB
SAMPLE_KIB_PER_VOXEL = 32       # a pass's activations at their peak, per voxel (17-29 KiB on the knight's passes)
KV_CACHE_SLACK_MIB = 1024       # what stays free under the cap beside the model, the activations and the K/V


def _kv_cache_fits(ctx: Any, voxels: int) -> bool:
    """Whether a pass's blocks may keep the context's K/V (accel.KV_CACHE: the same bits, one projection of the 2917
    context rows a block and pass instead of one a forward - 15 % of a first-pass step, 1-3 % of the finer passes'):
    the cap in force has the room for them beside what the card holds, the pass's activations and a slack for the
    allocator's fragmentation (no cap: the card is not the limit)."""
    device = torch.device(ctx.device)
    if device.type != "cuda":
        return False
    cap = ctx.loader.stats().get("cap_mib")
    if not cap:
        return True
    held = torch.cuda.memory_allocated(device) / 2**20
    return held + voxels * SAMPLE_KIB_PER_VOXEL / 1024 + KV_CACHE_MIB + KV_CACHE_SLACK_MIB <= cap


def steps_of(request: Any) -> int:
    """The scheduler updates of each of the request's passes: its sampler_params["hi3d"]["steps"], else STEPS."""
    return int((request.sampler_params.get("hi3d") or {}).get("steps", STEPS))


def sample(transformer: Any, steps: Any, cond_tokens: torch.Tensor, coords: torch.Tensor, index: int, total: int,
           generator: torch.Generator, device: str, tick: Any, kv_cache: bool = False, count: int = STEPS
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass `index`'s latents on the voxels `coords` [N, 3]: (coords [N, 4], feats [N, 32] float32) on the CPU, in
    `count` updates of the scheduler `steps`. `tick(step, steps)` after every update; `kv_cache`: the blocks keep the
    context's K/V through the pass (_kv_cache_fits)."""
    from sparc3d.nn import accel

    accelerate(device)
    pipe = _pipeline(transformer, steps, device)
    pipe.progress_callback = lambda event: tick(event.step, event.num_inference_steps)
    accel.KV_CACHE = bool(kv_cache)
    try:
        latents = pipe._sample_latents(transformer, cond_tokens, coords, STRUCTURES[index], count, generator,
                                       pass_index=index, num_passes=total)
    finally:
        accel.KV_CACHE = False
    return latents.coords.cpu(), latents.feats.float().cpu()


def decode(vae: Any, coords: torch.Tensor, feats: torch.Tensor, index: int, device: str,
           budget_mib: float) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Pass `index`'s latents decoded and the mesh extracted within `budget_mib` of the card (sparc3d's streamed
    decode: what does not fit goes through page-locked RAM; on spconv's products, the pieces sized for the products'
    own memory too): (vertices [V, 3] float64 in the decode's unit frame, faces [F, 3] int64, the decode's
    grid-to-unit matrix [4, 4] float64)."""
    from sparc3d.pipelines.streamed_decode import decode_and_extract

    from ..modules.sparse.conv import conv_spconv

    mesh = decode_and_extract(vae, coords, feats, STRUCTURES[index], budget_mib=budget_mib, device=device,
                              products=conv_spconv.runs_products())
    print(f"[HI3D] pass {index + 1}: {mesh.decoded_points:,} points decoded in {mesh.seconds['decode']:.1f} s, "
          f"{len(mesh.faces):,} faces in {mesh.seconds['extract']:.1f} s (card {mesh.peak_reserved_mib:,.0f} MiB of "
          f"{budget_mib:,.0f}, page-locked RAM {mesh.host_mib:,.0f} MiB)", flush=True)
    return mesh.vertices.double().numpy(), mesh.faces.numpy(), mesh.matrix



def cond(ctx: Any, prop: Any, mode: str) -> None:
    """The picture's conditioning and the first pass's voxels: from the coarse occupancy, or for a refining request
    from the shape it was given - turned to face the picture where that shows its back (from_back) -, on the grid of
    the first pass that runs."""
    store, device, parts = ctx.store, ctx.device, _parts()
    tokens = condition(parts._network(ctx, "hi3d_dino"), parts._network(ctx, "hi3d_clip"),
                       store.get_small(prop.id, "cutout"))
    if refining(prop.req):
        given = store.get_large(prop.id, refine.GIVEN)
        vertices, faces = given["vertices"].double().numpy(), given["faces"].long().numpy()
        if from_back(prop.req):
            vertices = half_turn(vertices)
    else:
        vertices, faces = coarse_mesh(store.get_small(prop.id, "hi3d_ss64")["coords"])
    first = rung(prop.req, first_pass(prop.req))
    coords, fit = voxelize(vertices, faces, STRUCTURES[first], BUDGETS[first], device)
    generator = torch.Generator("cpu").manual_seed(int(prop.req.seed))
    store.put_device(prop.id, "hi3d_cond", {"c": tokens.half()})
    store.put_small(prop.id, "hi3d_coords", {"coords": coords.cpu()})
    store.put_small(prop.id, "hi3d_frames", frames_with(None, fit))
    store.put_small(prop.id, "hi3d_rng", {"state": generator.get_state()})


def _sample(ctx: Any, prop: Any, mode: str, index: int) -> None:
    store = ctx.store
    transformer = _parts()._network(ctx, TRANSFORMERS[index])
    generator = torch.Generator("cpu")
    generator.set_state(store.get_small(prop.id, "hi3d_rng")["state"])
    coords = store.get_small(prop.id, "hi3d_coords")["coords"]
    coords, feats = sample(transformer, ctx.engine.hi3d_scheduler, ctx.take(prop, "hi3d_cond")["c"], coords,
                           rung(prop.req, index), passes(prop.req), generator, ctx.device,
                           _parts()._steps(ctx, prop, SAMPLE_PARTS[index], mode),
                           kv_cache=_kv_cache_fits(ctx, int(coords.shape[0])), count=steps_of(prop.req))
    store.put_small(prop.id, "hi3d_lat", {"coords": coords, "feats": feats})
    store.put_small(prop.id, "hi3d_rng", {"state": generator.get_state()})


def decode_budget(ctx: Any, mode: str) -> float:
    """MiB the streamed decode may hold on the card: the cap in force (the VAE's weights inside it) less
    DECODE_MARGIN_MIB for the allocator's own reserve, TIGHT_SHARE of that on the ladder's tight rung; without a cap,
    what the card has free."""
    cap = ctx.loader.stats().get("cap_mib")
    device = torch.device(ctx.device)
    if not cap and device.type != "cuda":
        return float("inf")
    if not cap:
        free, _ = torch.cuda.mem_get_info(device)
        cap = (free >> 20) + torch.cuda.memory_reserved(device) / 2**20 - getattr(ctx.loader, "safety_mib", 300)
    budget = cap - DECODE_MARGIN_MIB
    return budget * TIGHT_SHARE if mode == "tight" else budget


def _decoded(ctx: Any, prop: Any, mode: str, index: int) -> Any:
    store, device, part = ctx.store, ctx.device, DECODE_PARTS[index]
    stored = store.get_small(prop.id, "hi3d_lat")
    vertices, faces, matrix = decode(_parts()._network(ctx, "hi3d_vae"), stored["coords"], stored["feats"],
                                     rung(prop.req, index), device, decode_budget(ctx, mode))
    ctx.emit(_parts().Event("step", part, prop.id, 1, 2))
    ctx.check()
    frames = {key: value.clone() for key, value in store.get_small(prop.id, "hi3d_frames").items()}
    frames["matrix"][index - first_pass(prop.req)] = matrix       # (the chain holds the passes that ran)
    steps = None                        # (the last pass's reduction, handed back to run beside the next prop)
    if index + 1 < passes(prop.req):
        following = rung(prop.req, index + 1)
        coords, fit = voxelize(vertices, faces, STRUCTURES[following], BUDGETS[following], device)
        store.put_small(prop.id, "hi3d_coords", {"coords": coords.cpu()})
        store.put_small(prop.id, "hi3d_frames", frames_with(frames, fit))
    else:
        size = getattr(ctx.loader, "size_mib", None)
        decoder = (size("hi3d_vae") if size is not None else None) or DECODER_MIB
        # (refined as its back's picture shows it: hand_over turns it into the given shape's frame again)
        steps = refine.hand_over(ctx, prop, back_to_coarse(vertices, frames), faces, from_back(prop.req), decoder,
                                 "hi3d_vae")
        store.put_small(prop.id, "hi3d_frames", frames)
    ctx.emit(_parts().Event("step", part, prop.id, 2, 2))
    return steps


TABLE = {"hi3d_cond": cond,
         **{part: (lambda index: lambda ctx, prop, mode: _sample(ctx, prop, mode, index))(i)
            for i, part in enumerate(SAMPLE_PARTS)},
         **{part: (lambda index: lambda ctx, prop, mode: _decoded(ctx, prop, mode, index))(i)
            for i, part in enumerate(DECODE_PARTS)}}
