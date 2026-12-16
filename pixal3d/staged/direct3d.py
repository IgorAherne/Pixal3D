"""Direct3D-V3 as the engine's third geometry: a refiner of a shape that exists (it makes none from a picture). Its
code is the `direct3d` package of its own checkout (Direct3DPaths.code); a Direct3D-V3 prop runs these parts where a
Pixal3D prop runs ss, cond_lr, lr, upsample and hr (parts.applies):

    d3d_cond    the plan (`plan`: the request's stages, rising), the first stage's tokens of the given shape, and
                DINOv3 ViT-H+ on the front picture cut out at every planned stage's picture size
    d3d_sR      the stage at grid R (512, 1024, 1536): its flow sampled on the tokens, the surface extracted by
                marching cubes; voxelized again by the next stage, or handed on as the prop's mesh (refine.hand_over)
    d3d_r1024   the 1024 stage alone on the given shape, for a prop whose 1536 stage alone gave way (`retreat`)

then what both refiners share (staged/refine.py): mesh_encode, cond_hr, tex and finish, as for a Hi3D prop.

A stage that does not fit this PC gives way (`way_back`): a later stage to the mesh of the stage before it, a 1536
stage alone to the 1024 stage alone; it gives way where its card or RAM is foreseen short (direct3d_memory.shortfall:
at the plan for the first stage, and again at each stage's start), or where it ran out of memory once (its tight
rung). A first stage with nowhere to go fails the prop as too large; it tries again in smaller row blocks first. The
prop's notes and the launcher's words say why (`gave_way_words`).

The stages work in the given shape's frame up to a scale and a shift: each fits the mesh it is given by its bounding
box into its grid (`tokens`), and the chain of those fits takes the last stage's surface back (`given_frame`). No
camera is assumed: the picture is cut to its outline and centred (prepare_image), the mesh to its bounding box, and
the cross-attention learnt which side faces the viewer - the front towards +Z, Y up, the engine's frame. A picture of
the shape's back is read with the shape turned half round (`from_back`), as for Hi3D.

The networks run through the checkpoint's lean forward (direct3d/models/lean.py: the bits of LEAN_ROWS-token row
blocks, the token table updated in place, the skips in page-locked RAM the store lends for the sampling), on the
kernels the card's class gives (staged/direct3d_cards.py).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import direct3d_cards as cards, direct3d_memory as memory, refine
from .refine import half_turn

STAGES = (512, 1024, 1536)                  # the checkpoint's stages, each named by its grid
FALLBACK = 1024                             # the stage alone a 1536 stage alone gives way to
STAGE_PARTS = ("d3d_s512", "d3d_s1024", "d3d_s1536")
RETREAT_PART = "d3d_r1024"
PARTS = ("d3d_cond", *STAGE_PARTS, RETREAT_PART)
NETWORKS = dict(zip(STAGES, ("d3d_t512", "d3d_t1024", "d3d_t1536")))
ENCODER = "d3d_dino"
LEAN_ROWS = 16_384                          # rows a time through the blocks' attention and MLPs (the same bits)
TIGHT_LEAN_ROWS = 4_096                     # ... on the tight rung of a stage that has nowhere to give way
NO_TOKEN_LIMIT = 1 << 40                    # the stages never shrink a mesh to fewer tokens

ENTER = {"d3d_cond": (ENCODER,), **{part: (NETWORKS[stage],) for part, stage in zip(STAGE_PARTS, STAGES)},
         RETREAT_PART: (NETWORKS[FALLBACK],)}
WANTS = {part: ("d3d_cond",) for part in (*STAGE_PARTS, RETREAT_PART)}
PRODUCES = {"d3d_cond": ("d3d_cond",)}


@dataclass(frozen=True)
class Direct3DPaths:
    code: Path              # the Direct3D-V3 checkout (direct3d/ inside), put on sys.path
    stages: Path            # model_index.json and shape_transformers_<grid>/ (config.json, model.safetensors)
    encoder: Path           # DINOv3 ViT-H+/16 (config.json, model.safetensors)
    shape_encoder: Path     # TRELLIS.2's ckpts/shape_enc_next_dc_f16c32_fp16, without its extension (mesh_encode)


# =====================================================================================================================
# The request and its plan
# =====================================================================================================================

def mesh_key(stage: int) -> str:
    """The store's item of a stage's mesh, which the next stage voxelizes again."""
    return f"d3d_mesh{stage}"


def asked(req: Any) -> tuple[int, ...]:
    """The stages the request names (PropRequest.refine_stages)."""
    return tuple(int(stage) for stage in req.refine_stages)


def refusal(req: Any, configs: dict[int, dict] | None) -> tuple[str, str] | None:
    """Why a request cannot be made with the stages on disk (`configs`: register's; None: Direct3D-V3 is not there),
    before any of its parts runs: (failure kind, words), or None."""
    if configs is None:
        return "missing_file", "Direct3D-V3's networks are not installed."
    stages = asked(req)
    if not stages or any(stage not in STAGES for stage in stages) or list(stages) != sorted(set(stages)):
        return "input", f"Direct3D-V3: the stages {list(stages)} are not rising grids of {list(STAGES)}."
    absent = [stage for stage in stages if stage not in configs]
    if absent:
        return "missing_file", f"Direct3D-V3's {absent[0]} stage is not on this PC."
    return None


def from_back(req: Any) -> bool:
    """Whether the cut-out shows the given shape's back (PropRequest.refine_from_back): the stages refine it turned
    half round, and hand_over turns the mesh back."""
    return bool(getattr(req, "refine_from_back", False))


def planned(prop: Any) -> tuple[int, ...]:
    """The prop's stages: as d3d_cond planned them (PropState.stages), before that the request's (what the read-ahead
    of the networks goes by)."""
    return tuple(prop.stages) or asked(prop.req)


def way_back(stages: tuple[int, ...], stage: int) -> str | None:
    """Where stage `stage` of the plan `stages` goes when it does not fit: "before" (a later stage: the mesh of the
    stage before it is handed over), "fallback" (a 1536 stage alone: the 1024 stage alone on the given shape), or None
    (any other first stage: below 1024 a refinement rewrites the shape instead of sharpening it)."""
    if stages.index(stage):
        return "before"
    return "fallback" if stages == (STAGES[-1],) else None


def applies(part: str, prop: Any) -> bool:
    """A planned stage until one gave way; the fallback where a stage alone gave way to it."""
    stages = planned(prop)
    if part in STAGE_PARTS:
        return STAGES[STAGE_PARTS.index(part)] in stages and not prop.retreated
    if part == RETREAT_PART:
        return prop.retreated and way_back(stages, stages[0]) == "fallback"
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
        if prop.retreated and way_back(stages, stage) == "fallback":    # it reads the given shape and picture again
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
    which only a cascade reads) is left out, and a request that names it is refused (`refusal`)."""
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
    """A stage's flow on the card, read tensor by tensor from its file: the linears direct3d_cards.int8_layer names
    as int8 GEMMs made from the file's int8 weights where the card's kernels say, every other weight in fp16 (w8g32
    rebuilt to fp16, or fp16 or fp32 cast); its forward the lean one (with the layers lean.prepare reshapes for it)."""
    from direct3d.models import lean
    from direct3d.models.checkpoint import load_denoiser

    linears = cards.kernels(torch.device(device)).linears
    model = lean.prepare(load_denoiser(file, config["denoiser"], cards.DTYPE, device=device,
                                       w8g32_linear=cards.int8_from_file if linears else None))
    model.lean_rows = LEAN_ROWS
    return cards.on_card(model)


def picture_encoder(folder: Path, device: str) -> Any:
    """DINOv3 ViT-H+/16 in fp16 on the card, as the checkpoint's pipeline builds it; as the card's class runs it."""
    from direct3d.models.image_encoder import DINOv3FeatureExtractor

    encoder = DINOv3FeatureExtractor(str(folder), dtype=cards.DTYPE, local_files_only=True).to(device)
    cards.encoder(encoder)
    return encoder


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


def condition(encoder: Any, picture: Any, sizes: list[int]) -> dict[str, torch.Tensor]:
    """The cut-out front picture (RGBA) -> DINOv3's four block outputs at each picture size, {"c<size>": [1, T, 5120]}
    in fp16 on the card, framed as the checkpoint's prepare_image does."""
    from direct3d.utils.image import prepare_image

    pixels = prepare_image(picture)
    with torch.autocast("cuda", dtype=cards.DTYPE):
        return {f"c{size}": encoder(pixels, size) for size in sizes}


def sampling_of(request: Any, config: dict) -> dict:
    """A stage's config with the request's sampler_params["direct3d"] (its "steps") laid over the checkpoint's
    sampling; the config itself where the request names none."""
    asked = request.sampler_params.get("direct3d") or {}
    return {**config, "sampling": {**config["sampling"], **asked}} if asked else config


def sample(denoiser: Any, coords: torch.Tensor, context: torch.Tensor, generator: torch.Generator, stage: int,
           config: dict, tick: Any, *, exact: bool) -> torch.Tensor:
    """The stage's signed distances on its tokens [N, patch^3] (the x0 sampler, config["sampling"]'s steps and
    guidance); `tick(step, steps)` after every step. Off the exact path (`exact`: the checkpoint's own arithmetic, kept
    bit for bit) a step outside the guidance interval, where the guidance scale is 1, skips the unconditional forward,
    which only adds rounding there (3 of the checkpoint's 15 steps)."""
    from direct3d.schedulers import sample_x0

    with torch.autocast("cuda", dtype=cards.DTYPE):
        return sample_x0(denoiser, coords.int(), context, generator, patch_size=config["denoiser"]["patch_size"],
                         resolution=stage, on_sampling_step=lambda _stage, done, total: tick(done, total),
                         unguided_forward=exact, **config["sampling"])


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


def too_large(stage: int, count: int, lack: memory.Lack) -> str:
    """The words of a prop whose first stage has nowhere to give way and does not fit."""
    return (f"This shape is too large to refine with Direct3D-V3 on this PC: its {count:,} tokens at {stage} "
            f"needed {lack.words()}. Hi3D can refine it.")


def gave_way_words(stage: int, lack: memory.Lack | None, surface: bool = False) -> str:
    """Why a stage was given up, for the artist (the launcher's warning shows them): what it needed and what was
    free, or that it ran out of video memory as it ran - in its surface (`surface`: sampled, and no try of
    `_surface` could make it) or in its sampling. RAM this process holds itself (`lack.own`) is not freed by closing
    other programs, but by starting the app again."""
    if surface:
        return (f"Direct3D-V3's {stage} level was sampled, but its surface did not fit the video memory or the RAM "
                f"left: close other programs and refine again.")
    if lack is None:
        return f"Direct3D-V3's {stage} level ran out of video memory: close other programs and refine again."
    if lack.own:
        return (f"Direct3D-V3's {stage} level needed {lack.words()} within the 3D tool's share of the PC's RAM: "
                f"restart Spellcast3D and refine again.")
    return f"Direct3D-V3's {stage} level needed {lack.words()}: close other programs and refine again."


def _retreat_note(stage: int, to: int, lack: memory.Lack | None, surface: bool = False) -> dict:
    """The notes' record of a stage given way: from, to, what was short ("card" for an out-of-memory as it ran), the
    artist's words, and the need and the room where they were foreseen."""
    note = {"from": stage, "to": to, "by": lack.by if lack else "card", "why": gave_way_words(stage, lack, surface)}
    if lack is not None:
        note.update(needed_mib=round(lack.needed_mib), free_mib=round(lack.free_mib))
    return note


def plan(ctx: Any, prop: Any, vertices: torch.Tensor, faces: torch.Tensor
         ) -> tuple[tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor, memory.Lack | None]:
    """The prop's stages and its tokens at the first one (coords, centre, factor): the request's, its first stage
    foreseen against this PC's card and RAM (direct3d_memory.shortfall) - a 1536 stage alone that would not fit gives
    way to the 1024 stage alone (what it lacked is returned); a first stage with nowhere to go fails the prop
    (PropFailed, kind "oom": `too_large`), as does a fallback that would not fit either. Never a mesh shrunk to fewer
    tokens."""
    configs, stages = ctx.engine.direct3d_stages, asked(prop.req)
    first = stages[0]
    found = tokens(vertices, faces, first, configs[first])
    lack = memory.shortfall(ctx, found[0], configs[first], NETWORKS[first] not in ctx.loader.loaded())
    if lack is None:
        return (stages, *found, None)
    if way_back(stages, first) != "fallback":
        raise _parts().PropFailed(too_large(first, found[0].shape[0], lack), "oom")
    del found
    found = tokens(vertices, faces, FALLBACK, configs[FALLBACK])
    lacks = memory.shortfall(ctx, found[0], configs[FALLBACK], NETWORKS[FALLBACK] not in ctx.loader.loaded())
    if lacks is not None:
        raise _parts().PropFailed(too_large(FALLBACK, found[0].shape[0], lacks), "oom")
    return ((FALLBACK,), *found, lack)


def cond(ctx: Any, prop: Any, mode: str) -> None:
    """The plan, the first stage's tokens, and the picture's contexts at every planned stage's size - and at the
    fallback's where a 1536 stage alone may give way to it."""
    store, configs = ctx.store, ctx.engine.direct3d_stages
    vertices, faces = _given(ctx, prop)
    stages, coords, center, factor, lack = plan(ctx, prop, vertices, faces)
    del vertices, faces
    ctx.check()
    later = (FALLBACK,) if way_back(stages, stages[0]) == "fallback" else ()
    sizes = sorted({configs[stage]["image_size"] for stage in (*stages, *later)})
    with torch.inference_mode():
        contexts = condition(_parts()._network(ctx, ENCODER), store.get_small(prop.id, "cutout"), sizes)
    noted = {"stages": list(stages), "asked": list(asked(prop.req)), "tokens": int(coords.shape[0])}
    if lack is not None:
        noted["retreat"] = _retreat_note(asked(prop.req)[0], FALLBACK, lack)
        print(f"[D3D] {prop.id}: {noted['retreat']['why']} The {FALLBACK} level is made instead.", flush=True)
    notes = store.get_small(prop.id, "notes")
    store.put_device(prop.id, "d3d_cond", contexts)
    store.put_small(prop.id, "d3d_coords", {"coords": coords.cpu(), "center": center.cpu(), "factor": factor.cpu()})
    store.put_small(prop.id, "notes", {**notes, "direct3d": noted})
    prop.stages = stages


def _run(ctx: Any, prop: Any, mode: str, part: str, stage: int, coords: torch.Tensor,
         generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """One stage's sampling and extraction on the tokens `coords` (on the card). The sampling borrows the forward's
    page-locked RAM from the store (memory.lend) and gives it back as it ends, whichever way."""
    config = sampling_of(prop.req, ctx.engine.direct3d_stages[stage])
    context = ctx.take(prop, "d3d_cond")[f"c{config['image_size']}"]
    denoiser = _parts()._network(ctx, NETWORKS[stage])
    denoiser.lean_rows = TIGHT_LEAN_ROWS if mode != "normal" else LEAN_ROWS
    host = denoiser.host_buffer = memory.lend(ctx, memory.host_bytes(config, coords.shape[0]))
    try:
        with torch.inference_mode():
            sdf = sample(denoiser, coords, context, generator, stage, config, _parts()._steps(ctx, prop, part, mode),
                         exact=cards.kernels(ctx.device).exact)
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
    alone = not memory.beside(ctx, coords.shape[0])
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
               center: torch.Tensor, factor: torch.Tensor) -> Any:
    size = getattr(ctx.loader, "size_mib", None)
    held = (size(NETWORKS[stage]) if size is not None else None) or memory.weights_mib(cards.kernels(ctx.device))
    vertices = given_frame(vertices, center, factor)
    return refine.hand_over(ctx, prop, np.ascontiguousarray(vertices.double().cpu().numpy()),
                            np.ascontiguousarray(faces.long().cpu().numpy()), from_back(prop.req), held,
                            NETWORKS[stage])


def _give_way(ctx: Any, prop: Any, stage: int, before: dict | None, lack: memory.Lack | None) -> Any:
    """Stage `stage` given up for the memory (`lack`: what was foreseen short; None: it ran out as it ran): the mesh
    of the stage before handed over where there is one (`before`), else the fallback follows (d3d_r1024). The prop's
    notes and one log line say why and which stage's mesh it has."""
    stages = planned(prop)
    kept = stages[stages.index(stage) - 1] if before is not None else None
    steps = _hand_over(ctx, prop, kept, **before) if before is not None else None
    store = ctx.store
    notes = store.get_small(prop.id, "notes")
    noted = dict(notes.get("direct3d") or {})
    retreat = _retreat_note(stage, kept or FALLBACK, lack, noted.pop("surface_lost", None) == stage)
    noted.update(retreat=retreat, stages=[s for s in noted.get("stages", []) if s < stage] or [FALLBACK])
    store.put_small(prop.id, "notes", {**notes, "direct3d": noted})
    print(f"[D3D] {prop.id}: {retreat['why']} The {retreat['to']} level is made instead.", flush=True)
    prop.retreated = True
    return steps


def _stage(ctx: Any, prop: Any, mode: str, stage: int) -> Any:
    """Stage `stage` of the prop's plan. Its tokens: d3d_coords for the first stage, else the stage before's mesh
    voxelized again. It gives way where it has somewhere to go (`way_back`) and is foreseen not to fit at its start or
    ran out of memory once; a stage with nowhere to go foreseen not to fit fails the prop (`too_large`)."""
    store, device, part = ctx.store, ctx.device, STAGE_PARTS[STAGES.index(stage)]
    stages = planned(prop)
    index = stages.index(stage)
    config = ctx.engine.direct3d_stages[stage]
    generator = torch.Generator(device)
    if index == 0:
        before = None
        stored = store.get_small(prop.id, "d3d_coords")
        coords, center, factor = (stored[key].to(device) for key in ("coords", "center", "factor"))
        generator.manual_seed(int(prop.req.seed))
    else:
        before = {key: value.to(device) for key, value in
                  store.get_large(prop.id, mesh_key(stages[index - 1])).items()}
        coords, c, f = tokens(before["vertices"], before["faces"], stage, config)
        center, factor = before["center"] + c / before["factor"], before["factor"] * f
        generator.set_state(store.get_small(prop.id, "d3d_rng")["state"])
    lack = memory.shortfall(ctx, coords, config, False)
    if way_back(stages, stage) is not None and (lack is not None or mode != "normal"):
        return _give_way(ctx, prop, stage, before, lack)
    if lack is not None:
        raise _parts().PropFailed(too_large(stage, coords.shape[0], lack), "oom")
    vertices, faces = _run(ctx, prop, mode, part, stage, coords, generator)
    if stage == stages[-1]:
        return _hand_over(ctx, prop, stage, vertices, faces, center, factor)
    store.put_device(prop.id, mesh_key(stage), {"vertices": vertices.cpu(), "faces": faces.cpu(),
                                                "center": center.cpu(), "factor": factor.cpu()})
    store.put_small(prop.id, "d3d_rng", {"state": generator.get_state()})
    return None


def retreat(ctx: Any, prop: Any, mode: str) -> Any:
    """The fallback stage alone on the given shape, for a prop whose 1536 stage alone gave way: its own tokens and
    seed, as when it is asked for alone."""
    config = ctx.engine.direct3d_stages[FALLBACK]
    vertices, faces = _given(ctx, prop)
    coords, center, factor = tokens(vertices, faces, FALLBACK, config)
    del vertices, faces
    lacks = memory.shortfall(ctx, coords, config, False)
    if lacks is not None:
        raise _parts().PropFailed(too_large(FALLBACK, coords.shape[0], lacks), "oom")
    generator = torch.Generator(ctx.device).manual_seed(int(prop.req.seed))
    vertices, faces = _run(ctx, prop, mode, RETREAT_PART, FALLBACK, coords, generator)
    return _hand_over(ctx, prop, FALLBACK, vertices, faces, center, factor)


TABLE = {"d3d_cond": cond, RETREAT_PART: retreat,
         **{part: (lambda stage: lambda ctx, prop, mode: _stage(ctx, prop, mode, stage))(stage)
            for part, stage in zip(STAGE_PARTS, STAGES)}}
