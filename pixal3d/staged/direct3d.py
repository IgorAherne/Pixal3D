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

The networks run in fp16 as the checkpoint's own pipeline runs them (its w8g32 weights rebuilt to fp16 on the card),
through the checkpoint's lean forward (direct3d/models/lean.py: the bits of LEAN_ROWS-token row blocks, the token table
updated in place, the skips in page-locked RAM the store lends for the sampling). The attention kernels are
direct3d/models/attention_kernels.py's, the linears plain nn.Linear: `on_card` is where a card without flash-attn's
kernels or fp16 tensor cores gets other ones, and where the 3D panel's "Faster 3D generation" (`faster`) puts the
linears and the attention on int8 kernels - a result outside exact rounding, off unless asked.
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

from . import refine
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
# phase). The sampling: the weights (STAGE_WEIGHTS_MIB), the contexts, the lean forward's row-block temporaries and
# its tables. Marching cubes and the hole filling: the sdf and tables that go by the faces (~115-140 a token), beside
# the weights where they fit there, else after the network is let go (`beside`). Measured in the engine on an RTX 3060
# under a 7,168 MiB cap, reserved: sampling 4,416 / 5,654 / 6,330 MiB at 55 k / 104 k / 131 k tokens (allocated
# 17 KiB a token, the rest the allocator's blocks); the surface 4,429 MiB at 131 k tokens and 18.5 M faces. The RAM is
# the forward's page-locked skips (host_bytes), which the store lends where the PC can spare them (pinned_room).
SAMPLE_BASE_MIB = 3_150
SAMPLE_KIB_PER_TOKEN = 25.5
MESH_BASE_MIB = 400                         # without the weights
MESH_KIB_PER_TOKEN = 32.0
STAGE_WEIGHTS_MIB = 2_381                   # where the loader cannot tell (refine.hand_over's room)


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
    config (the engine keeps them: engine.direct3d_stages)."""
    if str(paths.code) not in sys.path:
        sys.path.insert(0, str(paths.code))
    with open(paths.stages / "model_index.json", "r", encoding="utf-8") as handle:
        index = json.load(handle)
    configs = {}
    for stage in STAGES:
        folder = paths.stages / index[f"shape_transformers_{stage}"]
        with open(folder / "config.json", "r", encoding="utf-8") as handle:
            configs[stage] = config = json.load(handle)
        if config["resolution"] != stage:
            raise ValueError(f"{folder} holds the {config['resolution']} stage, not the {stage} one")
        file = folder / "model.safetensors"
        loader.register_builder(NETWORKS[stage], lambda device, config=config, file=file: stage_network(
            config, file, device), file)
    loader.register_builder(ENCODER, lambda device: picture_encoder(paths.encoder, device),
                            paths.encoder / "model.safetensors")
    loader.register_checkpoint("shape_enc", paths.shape_encoder)
    return configs


def stage_network(config: dict, file: Path, device: str) -> Any:
    """A stage's flow on the card in fp16, read tensor by tensor from its file (w8g32 rebuilt to fp16, or fp16 or
    fp32 cast), its forward the lean one (with the layers lean.prepare reshapes for it)."""
    from direct3d.models import lean
    from direct3d.models.checkpoint import load_denoiser

    model = lean.prepare(load_denoiser(file, config["denoiser"], DTYPE, device=device))
    model.lean_rows = LEAN_ROWS
    return on_card(model)


def picture_encoder(folder: Path, device: str) -> Any:
    """DINOv3 ViT-H+/16 in fp16 on the card, as the checkpoint's pipeline builds it."""
    from direct3d.models.image_encoder import DINOv3FeatureExtractor

    return DINOv3FeatureExtractor(str(folder), dtype=DTYPE, local_files_only=True).to(device)


def on_card(model: Any) -> Any:
    """The seam for the stages' linears and attention on this card: on an RTX 30xx or later the checkpoint's own
    (fp16 nn.Linear, flash-attn through direct3d.models.attention_kernels), the model unchanged; where `faster` asks,
    int8 kernels (`int8_linears`, `int8_attention`). An older card's kernels go in here."""
    if faster():
        int8_linears(model)
        int8_attention(next(model.parameters()).device)
    return model


# =====================================================================================================================
# Kernels outside exact rounding: only where the artist asks for them
# =====================================================================================================================
# The int8 kernels move a refine's mesh as another seed would, by less (judged in the Direct3D-V3 speed notes), so
# they follow the 3D panel's "Faster 3D generation" (PIXAL3D_COARSE_EXACT off), on every card alike, and within it
# Pixal3D's own vetoes: PIXAL3D_INT8 off keeps the linears fp16, PIXAL3D_SAGE off keeps flash-attn.

INT8_SKIPS = ("attn2.to_k", "attn2.to_v")       # the context's keys and values: 9,221 rows, made once a block


def faster() -> bool:
    """Whether the artist asked for faster 3D generation outside exact rounding (PIXAL3D_COARSE_EXACT off)."""
    return os.environ.get("PIXAL3D_COARSE_EXACT", "").strip().lower() in ("0", "off", "false", "no")


def int8_linears(model: Any) -> int:
    """The token-sized linears of the blocks and of the decoder's attention as int8 GEMMs with one scale per token
    and output channel (sparc3d.nn.int8_linear on Pixal3D's int8mm kernels, the weights quantised from their fp16
    form: 1.3 GB on the card instead of 2.4), where PIXAL3D_INT8 is not off and the card runs them. Returns how many
    were converted."""
    from ..modules import int8, int8mm

    if int8.policy() is None or not int8.available(next(model.parameters()).device):
        return 0
    try:
        from sparc3d.nn import int8_linear      # Hi3D's code (on the path once the engine registered Hi3D)
    except ImportError:
        print("[D3D] the int8 linears need Hi3D's code: Direct3D-V3's linears stay fp16", flush=True)
        return 0
    int8_linear.install(int8mm)
    count = 0
    for name, module in list(model.named_modules()):
        if not name.startswith(("blocks.", "decoder.res_blocks.")):
            continue
        for child, layer in list(module.named_children()):
            path = f"{name}.{child}"
            if (isinstance(layer, torch.nn.Linear) and not path.endswith(INT8_SKIPS)
                    and layer.in_features % 16 == 0 and layer.out_features % 16 == 0):
                setattr(module, child, int8_linear.Int8Linear(layer, "rows"))
                count += 1
    torch.cuda.empty_cache()
    print(f"[D3D] Direct3D-V3's {count} token-sized linears as int8 GEMMs ({int8mm.kernel_name()}; Faster 3D "
          f"generation)", flush=True)
    return count


def int8_attention(device: torch.device) -> bool:
    """Direct3D-V3's self- and cross-attention as int8 Q.K^T with fp16 P.V at its own head size, 96 (sparc3d's
    kernel, sm_80 on) where PIXAL3D_SAGE is not off and the kernel passes its check; a window under the kernel's
    least row count keeps flash-attn. Sets direct3d.models.attention_kernels' functions (the whole process)."""
    from ..modules import sage

    if not sage.from_env():
        return False
    from direct3d.models import attention_kernels
    try:
        from sparc3d.nn.sparse.attention import int8_attention as kernel
    except ImportError:
        print("[D3D] the int8 attention needs Hi3D's code: Direct3D-V3's attention stays flash-attn", flush=True)
        return False

    ok, why = kernel.self_check(device)
    if not ok:
        print(f"[D3D] int8 attention is off on this card: {why}", flush=True)
        return False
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
    print("[D3D] Direct3D-V3's attention as int8 Q.K^T, fp16 P.V at head size 96 (Faster 3D generation)", flush=True)
    return True


# =====================================================================================================================
# The memory rule
# =====================================================================================================================

def sample_mib(tokens: int) -> float:
    """What a stage's sampling of `tokens` tokens reserves on the card at its peak, its weights included."""
    return SAMPLE_BASE_MIB + tokens * SAMPLE_KIB_PER_TOKEN / 1024


def mesh_mib(tokens: int) -> float:
    """What the surface of `tokens` tokens' sdf reserves at its peak (marching cubes, the hole filling), weights not
    included."""
    return MESH_BASE_MIB + tokens * MESH_KIB_PER_TOKEN / 1024


def stage_mib(tokens: int) -> float:
    """What a stage's part of `tokens` tokens reserves on the card at its peak: its sampling, or its surface where
    that is larger (made after the network is let go where it does not fit beside it)."""
    return max(sample_mib(tokens), mesh_mib(tokens))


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
    return cap is None or mesh_mib(tokens) + STAGE_WEIGHTS_MIB <= cap


def shortfall(ctx: Any, tokens: int, config: dict) -> str | None:
    """What a stage of `tokens` tokens is foreseen to lack, in words, or None where it fits: room on the card
    (card_mib); in RAM, its forward's page-locked bytes within what the store can lend."""
    cap = card_mib(ctx)
    if cap is not None and stage_mib(tokens) > cap:
        return f"{stage_mib(tokens):,.0f} MiB of video memory, {cap:,.0f} MiB free"
    needed, room = host_bytes(config, tokens), ctx.store.pinned_room()
    if needed > room:
        return f"{needed / MIB:,.0f} MiB of RAM, {room / MIB:,.0f} MiB free"
    return None


def stage_fits(ctx: Any, tokens: int, config: dict) -> bool:
    return shortfall(ctx, tokens, config) is None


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


def extract(sdf: torch.Tensor, coords: torch.Tensor, stage: int, config: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The surface of the signed distances by sparse marching cubes, its holes closed: (vertices [V, 3] in the
    stage's grid frame [-0.5, 0.5], faces [F, 3]), on the card."""
    from direct3d.utils.sparse_mc import sparse_mc_infer

    return sparse_mc_infer(sdf.float(), coords[:, 1:], stage, config["denoiser"]["patch_size"],
                           mc_threshold=config["mc_threshold"])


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


def too_large(stage: int, count: int, lacks: str) -> str:
    """The words of a prop that no stage fits: below the 1024 stage a refinement rewrites the shape instead of
    sharpening it, and a mesh shrunk into fewer tokens comes out softer than the 1024 stage, so none is made."""
    return (f"This shape is too large to refine with Direct3D-V3 on this PC: its {count:,} tokens at {stage} need "
            f"{lacks}. Hi3D can refine it.")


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
        return (named, *tokens(vertices, faces, named[0], configs[named[0]]))
    for stage in (STAGES[-1], FALLBACK):
        found = tokens(vertices, faces, stage, configs[stage])
        lacks = shortfall(ctx, found[0].shape[0], configs[stage])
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
    if not beside(ctx, coords.shape[0]):
        ctx.loader.drop(NETWORKS[stage])
    torch.cuda.empty_cache()            # the sampler's cached blocks: marching cubes' tables are of other sizes
    with torch.inference_mode():
        return extract(sdf, coords, stage, config)


def _hand_over(ctx: Any, prop: Any, stage: int, vertices: torch.Tensor, faces: torch.Tensor,
               center: torch.Tensor, factor: torch.Tensor) -> None:
    size = getattr(ctx.loader, "size_mib", None)
    held = (size(NETWORKS[stage]) if size is not None else None) or STAGE_WEIGHTS_MIB
    vertices = given_frame(vertices, center, factor)
    refine.hand_over(ctx, prop, np.ascontiguousarray(vertices.double().cpu().numpy()),
                     np.ascontiguousarray(faces.long().cpu().numpy()), FACE_TARGET, from_back(prop.req), held)


def _note_retreat(ctx: Any, prop: Any, stage: int, kept: int | None) -> None:
    """The prop's notes say that its `stage` was given up for the memory, and which stage's mesh it has: `kept`, or
    the fallback's (None: d3d_r1024 makes it)."""
    store = ctx.store
    notes = store.get_small(prop.id, "notes")
    noted = dict(notes.get("direct3d") or {})
    noted.update(retreat={"from": stage, "to": kept or FALLBACK, "by": "card"},
                 stages=[s for s in noted.get("stages", []) if s < stage] or [FALLBACK])
    store.put_small(prop.id, "notes", {**notes, "direct3d": noted})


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
        if gives_up or (stage == STAGES[-1] and not stage_fits(ctx, coords.shape[0], config)):
            _note_retreat(ctx, prop, stage, None)
            prop.retreated = True
            return
        generator.manual_seed(int(prop.req.seed))
    else:
        before = {key: value.to(device) for key, value in
                  store.get_large(prop.id, mesh_key(stages[index - 1])).items()}
        coords, c, f = tokens(before["vertices"], before["faces"], stage, config)
        if gives_up or not stage_fits(ctx, coords.shape[0], config):
            _hand_over(ctx, prop, stages[index - 1], **before)
            _note_retreat(ctx, prop, stage, stages[index - 1])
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
    lacks = shortfall(ctx, coords.shape[0], config)
    if lacks is not None:
        raise _parts().PropFailed(too_large(FALLBACK, coords.shape[0], lacks), "oom")
    generator = torch.Generator(ctx.device).manual_seed(int(prop.req.seed))
    vertices, faces = _run(ctx, prop, mode, RETREAT_PART, FALLBACK, coords, generator)
    _hand_over(ctx, prop, FALLBACK, vertices, faces, center, factor)


TABLE = {"d3d_cond": cond, RETREAT_PART: retreat,
         **{part: (lambda stage: lambda ctx, prop, mode: _stage(ctx, prop, mode, stage))(stage)
            for part, stage in zip(STAGE_PARTS, STAGES)}}
