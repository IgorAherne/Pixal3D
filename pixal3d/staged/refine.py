"""What the engine's two refiners share - Hi3D (staged/hi3d.py) and Direct3D-V3 (staged/direct3d.py), the geometries
whose shape is a mesh one of them makes: the given shape in, the refined mesh handed on, and its texture's way.

    given_mesh     the shape a refining request starts from (parts.cutout puts it: Prepared.mesh, the engine's frame)
    refined_mesh   the refiner's last mesh: back in the given shape's frame (and turned back where the picture showed
                   its back: half_turn), the given shape's surface kept where the picture does not show it where the
                   request asks (`kept_unseen`, staged/unseen.py), reduced to the refiner's face target, fitted into
                   the cube with the fit's scale beside it (`hand_over`, `into_cube`)
    mesh_encode    the part: the mesh into TRELLIS.2's shape latent (the encoder paired with the shape decoder Pixal3D
                   ships, downloaded with Hi3D): the texture flow's input and tokens, and the texture decoder's guide
                   tables from the mesh's own voxels (mesh_subs); then cond_hr, tex and finish as for a Pixal3D prop

A refiner's mesh is one closed surface (Hi3D's extraction and Direct3D-V3's marching cubes close their holes):
DecodedMesh.closed says so to the caller, whose GLB step then simplifies it instead of remeshing it (CLOSED). The
mesh is handed over fitted into the cube for the texture's sake, and DecodedMesh.cube_scale tells the caller's GLB step
how to take it back out (into_cube).
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any

import numpy as np
import torch

from . import unseen

GEOMETRIES = ("hi3d", "direct3d")           # the geometries whose shape is a refiner's mesh (types.GEOMETRIES)
CLOSED = frozenset(GEOMETRIES)              # ... and whose mesh is one closed surface (DecodedMesh.closed)
GIVEN, MESH, SUBS = "given_mesh", "refined_mesh", "mesh_subs"       # the store's items (above)
CUBE_FIT = 0.499                            # the mesh's furthest vertex from the centre once fitted into the cube
LATENT_LEVELS = 4                           # the shape latent's grid is the texture resolution / 16


def makes_mesh(req: Any) -> bool:
    """Whether the request's shape is a refiner's mesh (Hi3D, Direct3D-V3) rather than Pixal3D's own latent."""
    return getattr(req, "geometry", "pixal3d") in GEOMETRIES


def hand_over(ctx: Any, prop: Any, vertices: np.ndarray, faces: np.ndarray, target: int, turned: bool,
              holding_mib: float, network: str | None = None) -> None:
    """The refiner's last mesh, in the given shape's frame (turned half round where `turned`: the picture showed its
    back), as the prop's `refined_mesh`: with the given shape's surface where the picture does not show it where the
    request keeps that (`kept_unseen`), turned back, reduced to `target` faces, fitted into the cube; and for a
    textured prop its dual grid started ahead at the resolution `mesh_encode` is foreseen to settle on (`holding_mib`:
    the refiner's network on the card now, `network`, where the shape encoder will stand)."""
    if unseen.keeps_unseen(prop.req):
        vertices, faces = kept_unseen(ctx, prop, vertices, faces, target, turned, network)
    began = time.perf_counter()
    if turned:
        vertices = half_turn(vertices)
    count = len(vertices)
    vertices, faces = simplified(vertices, faces, target, ctx.device)
    vertices, scale = into_cube(vertices)
    print(f"[REFINE] the mesh: {len(faces):,} faces of {count:,} points"
          + (f", scaled by {scale:.3f} into the cube" if scale < 1.0 else "")
          + f" ({time.perf_counter() - began:.1f} s)", flush=True)
    # a large item: the mesh (tens of MB) may go to the work folder while the prop waits for its texture
    ctx.store.put_device(prop.id, MESH, {"vertices": torch.from_numpy(vertices.astype(np.float32)),
                                         "faces": torch.from_numpy(faces.astype(np.int32)),
                                         "cube_scale": torch.tensor([scale], dtype=torch.float32)})
    if _parts().textured(prop):         # (the dual grid is the texture's)
        _grid_ahead(ctx.store, prop, _resolution_ahead(ctx, prop, vertices, faces, holding_mib))


def _parts() -> Any:
    from . import parts

    return parts


# The keep step's card memory (unseen.kept, its BVHs included): a part that goes with the grid and the band, and a part
# that goes with the faces of both meshes (BVH, columns, the meshes on the card). Measured on an 8 GB card: 2,124 MiB with
# a 0.3 M-face refined mesh and 5,376 MiB with the refiner's own 20 M faces, beside a 0.3 M-face given shape.
KEEP_FIXED_MIB = 2100
KEEP_BYTES_PER_FACE = 175
KEEP_TRIES = {"beside": "beside the refiner's network", "alone": "with the refiner's network let go",
              "reduced": "from the refiner's mesh reduced first, with its network let go"}


def keep_mib(faces: int) -> float:
    """The keep step's foreseen card peak for meshes of `faces` faces together."""
    return KEEP_FIXED_MIB + KEEP_BYTES_PER_FACE * faces / 2**20


def card_room_mib(ctx: Any) -> float | None:
    """MiB the card can give a step now: what the cap in force leaves PyTorch, and what the device has free beside
    PyTorch's cached blocks (cumesh's BVH takes the device's memory outside the cap); None off the card."""
    device = torch.device(ctx.device)
    if device.type != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    room = (free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)) / 2**20
    cap = ctx.loader.stats().get("cap_mib")
    return min(room, cap - torch.cuda.memory_allocated(device) / 2**20) if cap else room


def kept_unseen(ctx: Any, prop: Any, vertices: np.ndarray, faces: np.ndarray, target: int, turned: bool,
                network: str | None) -> tuple[np.ndarray, np.ndarray]:
    """The refiner's mesh with the given shape's surface where the picture does not show it (unseen.kept), in the
    picture's frame. Made from the refiner's mesh as it came - reduced first it would be reduced twice, and its
    finest relief goes -: beside the refiner's network where the card has room for it (keep_mib), else with the
    network let go; where even that is short, or the card runs out all the same, from the mesh reduced first, to what
    fits and at least to `target` faces, in smaller parts. The refinement is never lost to it: where it cannot be made
    (the card's memory, or any error) the refiner's mesh goes on as it came, and the prop's notes and the log say why
    (notes "keep_unseen")."""
    from .runner import classify, describe
    from .types import Cancelled

    began = time.perf_counter()
    given = ctx.store.get_large(prop.id, GIVEN)
    shape = given["vertices"].double().numpy()
    shape = (half_turn(shape) if turned else shape, given["faces"].long().numpy())
    cuda = torch.device(ctx.device).type == "cuda"
    room = card_room_mib(ctx)
    tries = list(KEEP_TRIES)
    if room is not None and keep_mib(len(faces) + len(shape[1])) > room / 1.1:      # (the shape encoder's margin)
        tries.remove("beside")
    made, noted = None, {}
    for attempt in tries:
        if attempt != "beside" and network is not None and network in ctx.loader.loaded():
            ctx.loader.drop(network)
        if cuda:
            torch.cuda.empty_cache()
        last, refined = attempt == tries[-1], (vertices, faces)
        if attempt == "reduced":
            refined = simplified(vertices, faces, target, ctx.device)
        elif attempt == "alone":
            room = card_room_mib(ctx)
            fits = len(faces) if room is None else \
                int((room / 1.1 - KEEP_FIXED_MIB) * 2**20 / KEEP_BYTES_PER_FACE) - len(shape[1])
            if fits < len(faces):
                attempt = "reduced"
                refined = simplified(vertices, faces, max(target, fits), ctx.device)
        try:
            with torch.inference_mode():
                made = unseen.kept(shape, refined, int(prop.req.resolution), ctx.device,
                                   unseen.PARENTS // 4 if attempt == "reduced" else unseen.PARENTS)
            break
        except Cancelled:
            raise
        except Exception as error:  # noqa: BLE001 - whatever it was, the refinement itself is finished
            kind = classify(error)
            noted = {"kept": False, "by": "card" if kind == "oom" else kind, "error": describe(error)[:300]}
            if kind != "oom" or last:
                break
        finally:
            del refined
    if cuda:
        torch.cuda.empty_cache()        # the step's BVHs and tables: the reduction and the texture come next
    seconds = round(time.perf_counter() - began, 1)
    notes = ctx.store.get_small(prop.id, "notes")
    if made is None:
        ctx.store.put_small(prop.id, "notes", {**notes, "keep_unseen": {**noted, "seconds": seconds}})
        print(f"[REFINE] {prop.id}: what the picture does not show could not be kept ({noted['error']}); the "
              f"refined surface is handed over everywhere ({seconds} s)", flush=True)
        return vertices, faces
    ctx.store.put_small(prop.id, "notes", {**notes, "keep_unseen": {"kept": True, "made": attempt,
                                                                     "seconds": seconds}})
    print(f"[REFINE] {prop.id}: the given surface kept where the picture does not show it: {len(made[1]):,} faces, "
          f"{KEEP_TRIES[attempt]} ({seconds} s)", flush=True)
    return made


def half_turn(vertices: np.ndarray) -> np.ndarray:
    """The mesh turned half round about the up axis (Y): its back faces where its front did. Its own inverse; rows,
    as the native code downstream reads them."""
    return np.ascontiguousarray(vertices * np.array([-1.0, 1.0, -1.0]))


def into_cube(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    """The mesh scaled about the cube's centre into Pixal3D's frame [-0.5, 0.5]^3 when a pass carried it past a
    face (the refiner may push the surface a voxel past the coarse one: a crate's face by 3 %, and a given shape
    that fills the cube lies a little past it already): one uniform scale, so that the texture's grids and the shape
    encoder, which work in that frame, clamp nothing flat. The fit is the engine's alone: the prop's DecodedMesh
    carries the scale (`cube_scale`), and the caller's GLB step divides the positions by it once the texture is
    baked, so the model keeps the size and place it was made or given at. (The vertices, the scale: 1.0 when none was
    needed.)"""
    span = float(np.abs(vertices).max()) if len(vertices) else 0.0
    if span <= CUBE_FIT:
        return vertices, 1.0
    scale = float(np.float32(CUBE_FIT / span))      # as the store and a checkpoint keep it (float32)
    return vertices * scale, scale


def simplified(vertices: np.ndarray, faces: np.ndarray, target: int,
               device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The mesh reduced to about `target` faces when it has more (the extraction's 7-14 M faces at 1536 are far
    beyond what carries the detail, and the texture's dual grid, the mesh's RAM and the hub's own reduction all go
    by the count): cumesh's quadric simplification on the card (the hub's finish reduces every mesh with it; a
    7.7 M-face mesh in 1.2 s, within a tenth of a fine voxel of pyfqmr's result on average), or pyfqmr as Hi3D's
    own pipeline does (9 s on the CPU, which holds Python's lock meanwhile) where cumesh or a card is missing."""
    if faces.shape[0] <= target:
        return vertices, faces
    if device is not None and torch.device(device).type == "cuda":
        try:
            import cumesh
        except ImportError:
            cumesh = None
        if cumesh is not None:
            torch.cuda.empty_cache()        # cumesh allocates outside PyTorch: the decode's cached blocks go first
            mesh = cumesh.CuMesh()
            mesh.init(torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float32)).to(device),
                      torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int32)).to(device))
            mesh.simplify(target, verbose=False)
            fewer_vertices, fewer_faces = mesh.read()
            del mesh
            return (np.ascontiguousarray(fewer_vertices.double().cpu().numpy()),
                    np.ascontiguousarray(fewer_faces.long().cpu().numpy()))
    import pyfqmr

    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64))
    simplifier.simplify_mesh(target_count=target, aggressiveness=5, preserve_border=True, verbose=False)
    fewer_vertices, fewer_faces, _ = simplifier.getMesh()
    return (np.ascontiguousarray(fewer_vertices, dtype=np.float64),
            np.ascontiguousarray(fewer_faces, dtype=np.int64))

# =====================================================================================================================
# The texture's latent and guide tables from the mesh
# =====================================================================================================================

def _keys(coords: torch.Tensor, side: int) -> torch.Tensor:
    c = coords.long()
    return (c[:, 0] * side + c[:, 1]) * side + c[:, 2]


def guide_subs(latent_xyz: torch.Tensor, fine_xyz: torch.Tensor, resolution: int) -> list[torch.Tensor]:
    """The texture decoder's four subdivision tables [n_l, 8] (bool) for the voxels `fine_xyz` of the resolution
    grid: rows in the decoder's order at each level (the parent's row order, then the child index x + 2y + 4z, as
    SparseChannel2Spatial lays children out), starting from the latent's rows `latent_xyz` at resolution / 16."""
    offsets = torch.tensor([[k % 2, k // 2 % 2, k // 4 % 2] for k in range(8)], device=fine_xyz.device)
    coords = latent_xyz.long()
    subs = []
    for level in range(LATENT_LEVELS):
        shift = LATENT_LEVELS - 1 - level
        side = resolution >> shift
        present = torch.unique(_keys(fine_xyz.long() >> shift, side))
        children = (coords[:, None, :] * 2 + offsets[None]).reshape(-1, 3)
        found = torch.isin(_keys(children, side), present)
        subs.append(found.view(-1, 8))
        coords = children[found]
    if coords.shape[0] != fine_xyz.shape[0]:
        raise RuntimeError(f"the guide tables reach {coords.shape[0]} of the mesh's {fine_xyz.shape[0]} voxels")
    return subs


def dual_grid(vertices: torch.Tensor, faces: torch.Tensor, resolution: int) -> tuple[torch.Tensor, ...]:
    """The mesh (Pixal3D's frame) as TRELLIS.2's encoder reads it: o_voxel's flexible dual grid in [-0.5, 0.5]^3
    with the settings of Trellis2TexturingPipeline.encode_shape_slat. CPU work."""
    import o_voxel

    inside = vertices.float().clamp(-0.5 + 1e-6, 0.5 - 1e-6).contiguous()
    return o_voxel.convert.mesh_to_flexible_dual_grid(
        inside.cpu(), faces.int().contiguous().cpu(), grid_size=resolution, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)

def encode_mesh(encoder: Any, fine: torch.Tensor, dual: torch.Tensor, intersected: torch.Tensor, resolution: int,
                device: str) -> Any:
    """The dual grid of the mesh at `resolution` -> TRELLIS.2's shape latent (a SparseTensor on the card)."""
    from ..modules.sparse import SparseTensor

    rows = torch.cat([torch.zeros_like(fine[:, :1]), fine], dim=1)
    vertices = SparseTensor(feats=(dual * resolution - fine).float(), coords=rows).to(device)
    return encoder(vertices, vertices.replace(intersected.to(device)))

ENCODER_MIB = 720       # the shape encoder's weights on the card (encode's room is measured beside them)


def surface_count(vertices: np.ndarray, faces: np.ndarray, resolution: int, device: str) -> tuple[int, int]:
    """The cells of the `resolution` grid over Pixal3D's cube that the mesh's surface crosses, and the texture's
    tokens over them (the occupied cells of the resolution / 16 grid), by sparc3d's GPU voxelizer: within a few per
    cent of the dual grid's fine voxels and tokens (o_voxel, CPU seconds) in a fraction of a second. Two vertices at
    the cube's corners (no face) hold the voxelizer's frame to the cube."""
    from sparc3d.ops.voxelize import MeshVoxelizer

    corners = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], dtype=np.float32)
    v = torch.as_tensor(np.concatenate([np.asarray(vertices, dtype=np.float32), corners]), device=device)
    f = torch.as_tensor(np.asarray(faces), dtype=torch.int32, device=device)
    coords = MeshVoxelizer(v, f, resolution=resolution, pad=0).voxelize()["voxel_coords"].int()
    tokens = int(torch.unique(_keys(coords >> 4, resolution >> 4)).shape[0])
    return int(coords.shape[0]), tokens


def _resolution_ahead(ctx: Any, prop: Any, vertices: np.ndarray, faces: np.ndarray, holding_mib: float) -> int:
    """The texture resolution `encode` will most likely settle on, so that the dual grid made ahead (_grid_ahead)
    is the one it takes: the request's, lowered as encode lowers it (_refused: the token cap, the card's room for
    the encoder) from the surface's count at that resolution (surface_count; the lower resolutions' counts scaled as
    the resolution squared, as _foreseen scales them). encode decides for real, and makes another grid when this
    guess was wrong - the CPU seconds it spent anyway before. The request's own resolution when no count can be
    made. `holding_mib`: the refiner's network on the card now, which leaves before the encoder comes."""
    request = prop.req
    resolution = int(request.resolution)
    try:
        voxels, tokens = surface_count(vertices, faces, resolution, ctx.device)
    except Exception:  # noqa: BLE001 - a guess only: the card's memory, the voxelizer's limits
        return resolution
    # encode's room (encoder_room_mib: the cap less what the card holds then) as it will be, the encoder's weights
    # standing where the refiner's network is now, the rest of the card's content the same
    room = encoder_room_mib(ctx)
    if room is not None:
        room -= ENCODER_MIB - holding_mib
    while resolution > 1024:
        refused = _refused(ctx, request, tokens, voxels, resolution, room)
        if refused is None:
            break
        lower = resolution - 128 if refused == "tokens" else _foreseen(ctx, request, tokens, voxels, resolution, room)
        scale = (lower / resolution) ** 2
        voxels, tokens, resolution = int(voxels * scale), int(tokens * scale), lower
    return resolution


_grids: concurrent.futures.ThreadPoolExecutor | None = None


def _grid_ahead(store: Any, prop: Any, resolution: int) -> None:
    """The texture's dual grid of the prop's mesh at the request's resolution, started on a worker thread (o_voxel's
    CPU work, 8-35 s at 1536, which lets go of Python's lock) so that the next prop's decode has the card meanwhile;
    `encode` takes it (`_grid`). Kept on the store, which lives as long as the batch."""
    global _grids
    pending = getattr(store, "mesh_grids", None)
    if pending is None:
        try:
            store.mesh_grids = pending = {}
        except AttributeError:          # a store that takes no attribute: encode makes the grid itself
            return
    if _grids is None:
        _grids = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-grid")
    mesh = store.get_large(prop.id, MESH)
    pending[prop.id] = (resolution, _grids.submit(dual_grid, mesh["vertices"], mesh["faces"], resolution))


def _grid(store: Any, prop: Any, mesh: dict, resolution: int) -> tuple[torch.Tensor, ...]:
    """The mesh's dual grid at `resolution`: the one made ahead when it is that resolution's (an error it met is
    raised here, the prop's), else made now."""
    pending = getattr(store, "mesh_grids", None) or {}
    ahead = pending.pop(prop.id, None)
    if ahead is not None and ahead[0] == resolution:
        return ahead[1].result()
    return dual_grid(mesh["vertices"], mesh["faces"], resolution)


# The shape encoder's peak on the card beside its weights, as each backend encodes (models/sc_vaes/lean_encode.py):
ENCODE_BYTES_PER_VOXEL = 256                # a fine voxel, the fine level in boxes (216 measured)
WHOLE_ENCODE_BYTES_PER_VOXEL = 1024         # a fine voxel, the whole-table forward where nothing encodes in boxes
#                                             (958 measured)
PRODUCTS_ENCODE_BYTES_PER_VOXEL = 200       # a fine voxel, the boxes on spconv's products on torch.mm, plus
PRODUCTS_ENCODE_BYTES_PER_WINDOW_ROW = 900  # a row of the widest window (lean_encode.products_window): its gathered
#                                             rows and their product


def encode_mib(voxels: int) -> float:
    """The shape encoder's foreseen peak on the card beside its weights, as this process's backend encodes."""
    from ..models.sc_vaes import chunked

    if not chunked.backend():
        return voxels * WHOLE_ENCODE_BYTES_PER_VOXEL / 2**20
    if chunked.on_products():
        from ..models.sc_vaes import lean_encode

        return (voxels * PRODUCTS_ENCODE_BYTES_PER_VOXEL
                + lean_encode.products_window() * PRODUCTS_ENCODE_BYTES_PER_WINDOW_ROW) / 2**20
    return voxels * ENCODE_BYTES_PER_VOXEL / 2**20


def encoder_room_mib(ctx: Any) -> float | None:
    """MiB the shape encoder may take beside what the card holds (its weights among it) under the cap in force;
    None without one (a CPU run, or the cap was lifted: the card and shared memory)."""
    cap = ctx.loader.stats().get("cap_mib")
    device = torch.device(ctx.device)
    if not cap or device.type != "cuda":
        return None
    return cap - torch.cuda.memory_allocated(device) / 2**20


def _refused(ctx: Any, request: Any, tokens: int, voxels: int, resolution: int, room: float | None) -> str | None:
    """Why a texture of `tokens` tokens over `voxels` voxels at `resolution` would not do: "tokens" (the request's
    cap), "card" or "ram" (parts.resolution_fits: the texture sampler and the finish as Pixal3D foresees them; the
    encoder's own peak against `room`), or None."""
    if tokens >= request.max_num_tokens:
        return "tokens"
    reason = _parts().resolution_fits(ctx, 0, tokens, resolution, voxels=voxels)
    if reason is None and room is not None and encode_mib(voxels) > room / 1.1:
        reason = "card"
    return reason


def _foreseen(ctx: Any, request: Any, tokens: int, voxels: int, resolution: int, room: float | None) -> int:
    """The highest resolution under `resolution` (128 at a time, 1024 at least) at which the mesh is foreseen to
    do: its voxels and tokens go about as the resolution squared. Spares a dual grid (CPU seconds) per step."""
    lower = resolution - 128
    while lower > 1024:
        scale = (lower / resolution) ** 2
        if _refused(ctx, request, int(tokens * scale), int(voxels * scale), lower, room) is None:
            break
        lower -= 128
    return lower


def _tokens(fine: torch.Tensor, resolution: int) -> int:
    """The texture's tokens over the fine voxels: the occupied cells of the resolution / 16 grid."""
    return int(torch.unique(_keys(fine >> 4, resolution >> 4)).shape[0])


def _counted(store: Any, prop: Any, mesh: dict, resolution: int, device: str) -> tuple[int, int]:
    """(fine voxels, tokens) of the mesh at `resolution` for encode's decision: the dual grid's own when the one
    made ahead is this resolution's, else the surface's count on the card (within 0.1 % of it, a second instead
    of the grid's 5-15 s on the CPU: the grid is made for the resolution encode settles on, not for every one it
    weighs); the dual grid itself where the card cannot count (a CPU run)."""
    pending = getattr(store, "mesh_grids", None)
    ahead = (pending or {}).get(prop.id)
    if ahead is not None and ahead[0] == resolution:
        fine = ahead[1].result()[0].int()           # looked at, not taken: _grid takes it when encode settles here
        return fine.shape[0], _tokens(fine, resolution)
    try:
        return surface_count(mesh["vertices"].cpu().numpy(), mesh["faces"].cpu().numpy(), resolution, device)
    except Exception:  # noqa: BLE001 - no card, or the voxelizer's limits: the grid counts
        pass
    grid = dual_grid(mesh["vertices"], mesh["faces"], resolution)
    if pending is not None:                         # kept for _grid, should encode settle on this resolution
        done: concurrent.futures.Future = concurrent.futures.Future()
        done.set_result(grid)
        pending[prop.id] = (resolution, done)
    fine = grid[0].int()
    return fine.shape[0], _tokens(fine, resolution)


def encode(ctx: Any, prop: Any, mode: str) -> None:
    """The mesh into the texture's shape latent at the request's resolution, lowered by 128 at a time (down to
    1024) while its tokens reach the request's cap or the memory this PC leaves would not take it (_refused), as
    Pixal3D's upsample does, and noted as "memory_cap" the same way (the artist is told). An encoder that runs out
    of memory all the same lowers it once more."""
    parts, store, device, request = _parts(), ctx.store, ctx.device, prop.req
    encoder = parts._network(ctx, "shape_enc")
    mesh = store.get_large(prop.id, MESH)
    room = encoder_room_mib(ctx)
    resolution, unbounded, why = int(request.resolution), None, None
    while True:
        voxels, tokens = _counted(store, prop, mesh, resolution, device)
        ctx.check()
        refused = _refused(ctx, request, tokens, voxels, resolution, room)
        if refused == "tokens" and resolution > 1024:
            resolution -= 128
            continue
        unbounded = resolution if unbounded is None else unbounded      # the token cap alone gives this
        if refused and refused != "tokens" and resolution > 1024:
            why = why or refused
            resolution = _foreseen(ctx, request, tokens, voxels, resolution, room)
            continue
        fine, dual, intersected = _grid(store, prop, mesh, resolution)
        fine = fine.int()
        voxels, tokens = fine.shape[0], _tokens(fine, resolution)
        ctx.check()
        try:
            slat = encode_mesh(encoder, fine, dual, intersected, resolution, device)
            subs = guide_subs(slat.coords[:, 1:], fine.to(device), resolution)
            break
        except Exception as exc:
            from .runner import classify

            if resolution <= 1024 or classify(exc) != "oom":
                raise
            why = why or "card"
        ctx.loader.trim()               # the attempt's tensors went with its exception
        resolution -= 128
    store.put_small(prop.id, "coords_hr", {"coords": slat.coords.int().cpu(),
                                          "res": torch.tensor([resolution], dtype=torch.int32),
                                          "voxels": torch.tensor([voxels], dtype=torch.int64)})
    store.put_small(prop.id, "shape_slat", {"feats": slat.feats.float().cpu()})
    store.put_small(prop.id, SUBS, {f"s{level}": sub.cpu() for level, sub in enumerate(subs)})
    store.put_small(prop.id, "rng_hr", store.get_small(prop.id, "rng_ss"))
    if resolution != unbounded:
        notes = store.get_small(prop.id, "notes")
        store.put_small(prop.id, "notes", {**notes, "memory_cap": {
            "by": why, "resolution": resolution, "without": unbounded, "tokens": tokens}})
