"""What the engine's two refiners share - Hi3D (staged/hi3d.py) and Direct3D-V3 (staged/direct3d.py), the geometries
whose shape is a mesh one of them makes: the given shape in, the refined mesh handed on, and its texture's way.

    given_mesh     the shape a refining request starts from (parts.cutout puts it: Prepared.mesh, the engine's frame)
    refined_mesh   the refiner's last mesh: back in the given shape's frame (and turned back where the picture showed
                   its back: half_turn), the given shape's surface kept where the picture does not show it where the
                   request asks (`kept_unseen`, staged/unseen.py), reduced to the model's detail surface
                   (`detail_faces`) - around the given shape's own triangles kept there (`reduced`), or on the card
                   where there are none (`coarsened`) -, fitted into the cube with the fit's scale beside it
                   (`hand_over`, `into_cube`)
    mesh_encode    the part: the mesh into TRELLIS.2's shape latent (the encoder paired with the shape decoder Pixal3D
                   ships, downloaded with Hi3D): the texture flow's input and tokens, and the texture decoder's guide
                   tables from the mesh's own voxels (mesh_subs); then cond_hr, tex and finish as for a Pixal3D prop

A refiner's mesh is one closed surface (Hi3D's extraction and Direct3D-V3's marching cubes close their holes):
DecodedMesh.closed says so to the caller, whose GLB step then simplifies it instead of remeshing it (CLOSED). The
mesh is handed over fitted into the cube for the texture's sake, and DecodedMesh.cube_scale tells the caller's GLB step
how to take it back out (into_cube).

The mesh handed over is the model's DETAIL SURFACE: the caller keeps it beside the model's working mesh (its own
reduction to the prop's budget) and gives it back as the given shape of the model's next refinement. Where the picture
does not show the model, the Keep step makes the surface of the given's own triangles, and the reduction here leaves
them as they are - so a kept side stays what it was, pass after pass, at the detail surface's density (four million
faces at 1536 carry the refiner's creases; two million lose a tenth of them, and a uniform reduction of a kept side
wears it away a little more every pass). The caller's reduction leaves them as they are too, where they are its
working mesh's own: a kept side of the working mesh is the working mesh it was.
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import quadric_worker, unseen
from .types import Cancelled, FinishSteps, PropFailed

GEOMETRIES = ("hi3d", "direct3d")           # the geometries whose shape is a refiner's mesh (types.GEOMETRIES)
CLOSED = frozenset(GEOMETRIES)              # ... and whose mesh is one closed surface (DecodedMesh.closed)
GIVEN, MESH, SUBS = "given_mesh", "refined_mesh", "mesh_subs"       # the store's items (above)
CUBE_FIT = 0.499                            # the mesh's furthest vertex from the centre once fitted into the cube
LATENT_LEVELS = 4                           # the shape latent's grid is the texture resolution / 16
DETAIL_FACES = 4_000_000                    # the detail surface's faces at 1536 (detail_faces)
OFF = ("0", "off", "false", "no")           # a switch's words for off (PIXAL3D_REFINE_OVERLAP)


def makes_mesh(req: Any) -> bool:
    """Whether the request's shape is a refiner's mesh (Hi3D, Direct3D-V3) rather than Pixal3D's own latent."""
    return getattr(req, "geometry", "pixal3d") in GEOMETRIES


def detail_faces(resolution: int) -> int:
    """The faces a model's detail surface is reduced to at the grid `resolution`: DETAIL_FACES at 1536, as the
    surface's area in cells (the square of the grid) at another (1024: 1.78 M)."""
    return int(round(DETAIL_FACES * (int(resolution) / 1536) ** 2))


def hand_over(ctx: Any, prop: Any, vertices: np.ndarray, faces: np.ndarray, turned: bool,
              holding_mib: float, network: str | None = None) -> FinishSteps | None:
    """The refiner's last mesh, in the given shape's frame (turned half round where `turned`: the picture showed its
    back), as the prop's `refined_mesh`, the model's detail surface: with the given shape's surface where the picture
    does not show it where the request keeps that (`kept_unseen`), turned back, reduced to `detail_faces` - around the
    given's own triangles there where it kept them (`reduced`), else on the card (`coarsened`) -, fitted into the
    cube; and for a textured prop its dual grid started ahead at the resolution `mesh_encode` is foreseen to settle on
    (`holding_mib`: the refiner's network on the card now, `network`, where the shape encoder will stand).
    The reduction around the kept triangles is CPU work: it is handed back as steps (types.FinishSteps), which the
    runner runs while the part's next prop takes the card, and which store the mesh when they end - or, on a cancel,
    stops where they stand (_Stop) and store nothing; with PIXAL3D_REFINE_OVERLAP=off it runs here, inside the part.
    Another prop's reduction under way ends first (PartContext.finish_steps): the keep step's RAM never adds to it,
    nor do two run at once."""
    ctx.finish_steps(stored=False)
    target = detail_faces(prop.req.resolution)
    held = 0
    if unseen.keeps_unseen(prop.req):
        vertices, faces, held = kept_unseen(ctx, prop, vertices, faces, target, turned, network)
    if not held or os.environ.get("PIXAL3D_REFINE_OVERLAP", "").strip().lower() in OFF:
        _stored(ctx, prop, _made(vertices, faces, turned, target, held, ctx.device), holding_mib)
        return None

    stop = _Stop()

    def reduce(state: dict) -> None:
        # (the kept mesh goes with the step)
        state["made"] = _made(*state.pop("mesh"), turned, target, held, None, stop)

    def put(state: dict) -> dict:
        _stored(ctx, prop, state["made"], holding_mib)
        return {}

    process, helper = reduction_ram(len(faces))
    return FinishSteps(steps=[("cpu", reduce)], state={"mesh": (vertices, faces)}, result=put, ram_bytes=process,
                       helper_ram_bytes=helper, cancel=stop)


# What a reduction of a kept mesh takes in RAM at most: in this process its pieces and joins, as the mesh's faces
# (1.43 GB for 7.4 M faces measured), in its helper process pyfqmr's tables of one piece (754 MB measured with
# CHUNK_FACES).
REDUCE_BYTES_PER_FACE = 200
REDUCE_HELPER_MIB = 800


def reduction_ram(faces: int) -> tuple[int, int]:
    """The most `reduced` takes in RAM for a mesh of `faces` faces: (in this process, in its helper process)."""
    return REDUCE_BYTES_PER_FACE * int(faces), REDUCE_HELPER_MIB * 2**20


def _made(vertices: np.ndarray, faces: np.ndarray, turned: bool, target: int, held: int,
          device: str | None, stop: _Stop | None = None) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """The hand-over's mesh: turned back, reduced, facing out, fitted into the cube - (vertices, faces, the cube's
    scale, whether held faces were given up because the seam did not hold). With `held` it is CPU work alone (it
    touches neither the card nor the engine), which `stop` ends with Cancelled; without, the reduction runs on
    `device`."""
    began = time.perf_counter()
    if turned:
        vertices = half_turn(vertices)
    count = len(vertices)
    if held:
        vertices, faces, kept = reduced(vertices, faces, target, held, stop)
    else:
        (vertices, faces), kept = coarsened(vertices, faces, target, device), 0
    faces = facing_out(vertices, faces)
    vertices, scale = into_cube(vertices)
    print(f"[REFINE] the mesh: {len(faces):,} faces of {count:,} points"
          + (f", {kept:,} of them the given shape's own" if kept else "")
          + (f", scaled by {scale:.3f} into the cube" if scale < 1.0 else "")
          + f" ({time.perf_counter() - began:.1f} s)", flush=True)
    return vertices, faces, scale, bool(held and not kept)


def _stored(ctx: Any, prop: Any, made: tuple[np.ndarray, np.ndarray, float, bool], holding_mib: float) -> None:
    """The hand-over's mesh as the prop's `refined_mesh`, and its dual grid started ahead for a textured prop."""
    vertices, faces, scale, lost = made
    if lost:                            # the seam did not hold: the kept side reduced with the rest, as before
        notes = ctx.store.get_small(prop.id, "notes")
        ctx.store.put_small(prop.id, "notes", {**notes, "keep_unseen": {**notes["keep_unseen"], "own": False}})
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
                network: str | None) -> tuple[np.ndarray, np.ndarray, int]:
    """The refiner's mesh with the given shape's surface where the picture does not show it (unseen.kept), in the
    picture's frame, and how many of its first faces are the given shape's own triangles. Made from the refiner's
    mesh as it came - reduced first it would be reduced twice, and its finest relief goes -: beside the refiner's
    network where the card has room for it (keep_mib), else with the network let go; where even that is short, or the
    card runs out all the same, from the mesh reduced first, to what fits and at least to `target` faces, in smaller
    parts. The refinement is never lost to it: where it cannot be made (the card's memory, or any error) the refiner's
    mesh goes on as it came, none of it held, and the prop's notes and the log say why (notes "keep_unseen")."""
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
            refined = coarsened(vertices, faces, target, ctx.device)
        elif attempt == "alone":
            room = card_room_mib(ctx)
            fits = len(faces) if room is None else \
                int((room / 1.1 - KEEP_FIXED_MIB) * 2**20 / KEEP_BYTES_PER_FACE) - len(shape[1])
            if fits < len(faces):
                attempt = "reduced"
                refined = coarsened(vertices, faces, max(target, fits), ctx.device)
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
        return vertices, faces, 0
    ctx.store.put_small(prop.id, "notes", {**notes, "keep_unseen": {"kept": True, "made": attempt,
                                                                     "seconds": seconds}})
    print(f"[REFINE] {prop.id}: the given surface kept where the picture does not show it: {len(made[1]):,} faces, "
          f"{made[2]:,} of them its own, {KEEP_TRIES[attempt]} ({seconds} s)", flush=True)
    return made


def facing_out(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A refiner's closed surface (marching cubes' and Hi3D's extraction are wound one way) facing out: turned over
    where its signed volume is below zero, so the detail surface handed on never faces in, whichever way an
    extraction winds (the caller's file promises it: what reads it turns nothing)."""
    if not len(faces):
        return faces
    v = np.asarray(vertices, dtype=np.float64)
    a, b, c = (v[faces[:, k]] for k in range(3))
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) >= 0:
        return faces
    print("[REFINE] the refiner's surface faced in: turned over", flush=True)
    return np.ascontiguousarray(np.asarray(faces)[:, [0, 2, 1]])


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


def reduced(vertices: np.ndarray, faces: np.ndarray, target: int, held: int = 0,
            stop: _Stop | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """The mesh reduced to about `target` faces by pyfqmr on the CPU, around its first `held` faces - the given
    shape's own triangles, kept where the picture does not show it (unseen.kept) - which it leaves as they are:
    pyfqmr holds an open border, which cumesh cannot (an edge between two border points collapses to its middle), so
    the rest is reduced with the seam held and joined to them again at the seam's points. A rest of more than
    CHUNK_FACES faces is reduced in pieces of about
    that many, each with its border held, so that pyfqmr's tables (about 360 bytes a face) never take more than half a
    gigabyte of RAM; the pieces' borders are left at their density, for the next reduction. The held faces count
    against the target and the rest gets what is left, at least a quarter of it (a given shape that fills the target
    leaves the model over it by as much). Where a seam does not come back whole, the mesh is reduced without the held
    faces (and as one where even the pieces do not join). pyfqmr runs in a process of its own (_Quadrics): a kept
    surface of 10.7 M faces to 4 M takes about 24 s. `stop`, once asked, ends it with Cancelled (_Stop). (The
    vertices, the faces with the held ones first, how many are held.)"""
    faces = np.asarray(faces)
    if held:
        faces, held = _seam_held(faces, held)
    want = max(target - held, target // 4)
    if len(faces) - held <= want:
        return vertices, faces, held
    pinched, parts = _pieces(vertices, faces[held:])
    goals = [max(1, round((want - len(pinched)) * len(part) / max(len(faces) - held - len(pinched), 1)))
             for part in parts]
    with _Quadrics(stop) as quadric:
        joined, out, border = _joined(vertices, [faces[:held], pinched, *parts], [None, None, *goals], quadric)
        whole = not _open_edges(out, among=border)
        if not whole and not held:
            joined, out = quadric(vertices, faces, target)
    if not whole:
        print(f"[REFINE] a seam of the reduction ({held:,} kept faces, {len(parts)} pieces) did not come back "
              f"whole: the mesh is reduced {'without them' if held else 'as one'}", flush=True)
        if held:
            return reduced(vertices, faces, target, stop=stop)
    return joined, out, held


CHUNK_FACES = 1_500_000     # the faces pyfqmr reduces at a time (reduced)


def coarsened(vertices: np.ndarray, faces: np.ndarray, target: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """A refiner's mesh with nothing to hold reduced to about `target` faces on the card by cumesh (its 7-20 M faces
    in a second or two, outside the process's RAM), or by `reduced` where there is no card or no cumesh."""
    if len(faces) <= target:
        return vertices, faces
    if torch.device(device).type == "cuda":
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
    return reduced(vertices, faces, target)[:2]


def _pieces(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """The faces at an edge more than two faces share (where the surface pinches: pyfqmr would move that edge, which is
    no border of its piece, and open the join), and the others in pieces of about CHUNK_FACES, slabs along the mesh's
    longest side - one piece where they are fewer, and then nothing pinched is set apart."""
    if len(faces) <= CHUNK_FACES:
        return faces[:0], [faces]
    width = int(faces.max()) + 1
    edges = _edge_keys(faces, width)
    keys, uses = np.unique(edges, return_counts=True)
    pinched = np.isin(edges.reshape(3, -1), keys[uses > 2]).any(0)
    free = faces[~pinched]
    middles = np.asarray(vertices, dtype=np.float64)[free].mean(1)
    axis = int(np.argmax(middles.max(0) - middles.min(0)))
    free = free[np.argsort(middles[:, axis], kind="stable")]
    return faces[pinched], np.array_split(free, -(-len(free) // CHUNK_FACES))


def _joined(vertices: np.ndarray, pieces: list[np.ndarray], goals: list[int | None], quadric: _Quadrics) -> tuple:
    """The pieces each reduced to its goal by pyfqmr (`quadric`) with its border held (None: as it is), and joined
    again: a border point comes back from pyfqmr bit for bit, so the pieces meet at equal points. (The points, the
    faces in the pieces' order, the points on a border between pieces.)"""
    owners = np.zeros(len(vertices), dtype=np.int64)
    for piece in pieces:
        owners[np.unique(piece)] += 1
    rows, faces, base = [], [], 0
    for piece, goal in zip(pieces, goals):
        if not len(piece):
            continue
        used, local = np.unique(piece, return_inverse=True)
        local = local.reshape(-1, 3)
        points, triangles = (vertices[used], local) if goal is None else quadric(vertices[used], local, goal)
        rows.append(np.asarray(points, dtype=np.float64))
        faces.append(triangles + base)
        base += len(points)
    every = np.concatenate(rows)
    _, first, where = np.unique(_rows(every), return_index=True, return_inverse=True)
    order = np.argsort(first)                           # the points in the order they first come (held first)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    where = rank[where.reshape(-1)]
    joined = every[first[order]]
    border_rows = _rows(np.asarray(vertices, dtype=np.float64)[owners > 1])
    on_border = np.isin(_rows(joined), border_rows)
    return joined, where[np.concatenate(faces)], np.nonzero(on_border)[0]


def _seam_held(faces: np.ndarray, held: int) -> tuple[np.ndarray, int]:
    """The faces with the held ones that have an edge more than two faces share (where the kept surface pinches)
    given back to the rest: pyfqmr holds the edges of its border, those it has once, and would move a seam edge it
    has more than once. So every edge of the seam is one the held faces and the rest have once each. (The faces, the
    held ones first; how many.)"""
    width = int(faces.max()) + 1
    near = np.zeros(width, dtype=bool)
    near[faces[:held]] = True
    beside = faces[held:][near[faces[held:]].sum(1) >= 2]   # (the rest's faces that can share an edge with them)
    edges = _edge_keys(np.concatenate((faces[:held], beside)), width)
    keys, uses = np.unique(edges, return_counts=True)
    pinched = np.isin(edges.reshape(3, -1)[:, :held], keys[uses > 2]).any(0)
    if not pinched.any():
        return faces, held
    return np.concatenate((faces[:held][~pinched], faces[:held][pinched], faces[held:])), held - int(pinched.sum())


def _edge_keys(faces: np.ndarray, width: int) -> np.ndarray:
    """One key per edge of each face [3F], the faces' first edges first, then their second ones, then their third."""
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1).astype(np.int64)
    return edges[:, 0] * width + edges[:, 1]


class _Stop:
    """A reduction's stop, asked by another thread (the runner's, on a cancel; types.FinishSteps.cancel): the helper
    process at work is ended at once, and the reduction raises Cancelled where it next asks for a piece or was
    waiting for one - seconds, where the reduction's end was a minute away."""

    def __init__(self) -> None:
        self._asked = threading.Event()
        self._child: subprocess.Popen | None = None

    def __call__(self) -> None:
        self._asked.set()
        child = self._child
        if child is not None:
            child.kill()

    def helper(self, child: subprocess.Popen | None) -> None:
        """The helper process a stop is to end from now on (None: none any more) - ended here where the stop was
        asked before it started."""
        self._child = child
        if child is not None and self._asked.is_set():
            child.kill()

    def check(self) -> None:
        if self._asked.is_set():
            raise Cancelled()


class _Quadrics:
    """pyfqmr's reductions (_quadric), one after the other, in a process of its own (quadric_worker.py), which takes
    pyfqmr's tables with it when it ends: in this process they would outlive the reduction. Where that process cannot
    start or breaks off, the reductions run here (the log says so) - unless `stop` ended it: then Cancelled."""

    def __init__(self, stop: _Stop | None = None) -> None:
        self._stop = stop

    def __enter__(self) -> _Quadrics:
        try:
            self._child: subprocess.Popen | None = subprocess.Popen(
                [sys.executable, "-I", str(Path(quadric_worker.__file__))], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            self._child = None
            print(f"[REFINE] the reduction runs in this process ({error})", flush=True)
        if self._stop is not None:
            self._stop.helper(self._child)
        return self

    def __call__(self, vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
        child = self._child
        if self._stop is not None:
            self._stop.check()
        if child is None or len(faces) <= target:
            return _quadric(vertices, faces, target)
        try:
            for array in (np.array([target], dtype=np.int64), np.asarray(vertices, dtype=np.float64),
                          np.asarray(faces, dtype=np.int64)):
                quadric_worker.send(child.stdin, array)
            child.stdin.flush()
            fewer_vertices, fewer_faces = quadric_worker.receive(child.stdout), quadric_worker.receive(child.stdout)
            if fewer_vertices is None or fewer_faces is None:
                raise EOFError(f"it ended with code {child.wait()}")
            return fewer_vertices, fewer_faces
        except (OSError, EOFError, ValueError) as error:
            if self._stop is not None:
                self._stop.check()      # (ended by the stop, not broken off)
            print(f"[REFINE] the reduction's own process broke off ({error}): it runs in this process", flush=True)
            self.__exit__()
            return _quadric(vertices, faces, target)

    def __exit__(self, *_: Any) -> None:
        child, self._child = self._child, None
        if self._stop is not None:
            self._stop.helper(None)
        if child is not None:
            for stream in (child.stdin, child.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def _quadric(vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """pyfqmr's reduction to about `target` faces (none when it has no more), its open borders held - in this
    process, where its tables stay (_Quadrics)."""
    if len(faces) <= target:
        return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    return quadric_worker.quadric(vertices, faces, target)


def _rows(points: np.ndarray) -> np.ndarray:
    """Each point [N, 3] as one value of its bytes (float64), to sort and find points equal bit for bit."""
    return np.ascontiguousarray(points, dtype=np.float64).view(np.dtype((np.void, 24))).reshape(-1)


def _open_edges(faces: np.ndarray, among: np.ndarray | None = None) -> int:
    """The edges of the mesh that one face alone has - only those with both ends among the vertices `among`, where
    given."""
    width = int(faces.max()) + 1
    keys, uses = np.unique(_edge_keys(faces, width), return_counts=True)
    keys = keys[uses == 1]
    if among is not None:
        keys = keys[np.isin(np.stack((keys // width, keys % width)), among).all(0)]
    return len(keys)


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


_grid_turn = threading.Lock()           # one grid is made at a time
GRID = "mesh_grid"                      # the store's item of a grid made ahead that went to rest (rest_grids)
GRID_TENSORS = ("fine", "dual", "intersected")      # ... its tensors, as dual_grid returns them
GRID_WAIT = 0.05                        # seconds between two cancel checks of a wait for a grid being made
GRID_THREAD = "mesh-grid"               # the name of a thread that makes a grid ahead


def _grid_ahead(store: Any, prop: Any, resolution: int) -> None:
    """The texture's dual grid of the prop's mesh at the request's resolution, started on a thread of its own
    (o_voxel's CPU work, 8-35 s at 1536, which lets go of Python's lock) so that the next prop's decode has the card
    meanwhile; `encode` takes it (`_grid`). Kept on the store, which lives as long as the batch.

    The thread ends with its grid, where a pool's would wait for the next one: on Windows PyTorch's allocator gives
    the RAM of a tensor that another thread frees back to the system only once the thread that made it has ended,
    and the grid is a few hundred megabytes that `encode` lets go of on the engine's thread."""
    pending = getattr(store, "mesh_grids", None)
    if pending is None:
        try:
            store.mesh_grids = pending = {}
        except AttributeError:          # a store that takes no attribute: encode makes the grid itself
            return
    mesh = store.get_large(prop.id, MESH)
    grid: concurrent.futures.Future = concurrent.futures.Future()

    def make() -> None:
        try:
            with _grid_turn:
                grid.set_result(dual_grid(mesh["vertices"], mesh["faces"], resolution))
        except BaseException as error:  # noqa: BLE001 - raised where the grid is taken (_grid), the prop's
            grid.set_exception(error)

    threading.Thread(target=make, name=GRID_THREAD, daemon=True).start()
    pending[prop.id] = (resolution, grid)


class _Rested:
    """A grid made ahead that rests in the store (rest_grids), in the place of its Future: `result()` takes it back,
    `counts` are its fine voxels and tokens."""

    def __init__(self, store: Any, prop_id: str, counts: tuple[int, int]) -> None:
        self._store, self._prop_id, self.counts = store, prop_id, counts

    def result(self) -> tuple[torch.Tensor, ...]:
        grid = self._store.get_large(self._prop_id, GRID)
        self.forget()
        return tuple(grid[name] for name in GRID_TENSORS)

    def forget(self) -> None:
        self._store.discard(self._prop_id, GRID)


def rest_grids(ctx: Any) -> bool:
    """The dual grids made ahead (_grid_ahead) go to rest in the store, which keeps what its RAM budget holds and
    writes the others to the work folder, where they wait for their props' `encode` (_grid reads them back): resting
    in RAM, a few hundred megabytes a prop at 1536, they count against whatever a memory rule weighs meanwhile, and
    a batch of several props has several. One still being made is waited for (a cancel point): its work would take
    RAM under the rule's eyes - also one a cancelled batch left being made, which nobody will take and whose RAM
    goes with its thread. The store's writes are over when this returns. True where RAM was made free. Asked by a
    rule that looks short (settle.settled): a batch with RAM to spare keeps its grids at hand."""
    store = ctx.store
    pending = getattr(store, "mesh_grids", None) or {}
    began, rested, left_behind = time.perf_counter(), 0, False
    for prop_id, (resolution, grid) in list(pending.items()):
        if isinstance(grid, _Rested):
            continue
        while not grid.done():
            ctx.check()
            concurrent.futures.wait([grid], timeout=GRID_WAIT)
        if grid.exception() is not None:
            continue                    # raised where the grid is taken (_grid), the prop's
        made = grid.result()
        try:
            store.put_device(prop_id, GRID, dict(zip(GRID_TENSORS, made)))
        except (KeyError, PropFailed):  # its prop has left the batch: nobody will take the grid
            del pending[prop_id]
            continue
        counts = made[0].shape[0], _tokens(made[0].int(), resolution)
        pending[prop_id] = (resolution, _Rested(store, prop_id, counts))
        rested += sum(tensor.numel() * tensor.element_size() for tensor in made)
        del grid, made
    for thread in threading.enumerate():
        while thread.name == GRID_THREAD and thread.is_alive():
            ctx.check()
            thread.join(GRID_WAIT)
            left_behind = True
    if rested:
        store.flush()
        print(f"[REFINE] the dual grids made ahead ({rested / 2**30:.1f} GB) went to rest in the store: a memory rule "
              f"looked short ({time.perf_counter() - began:.1f} s)", flush=True)
    return bool(rested) or left_behind


def _grid(store: Any, prop: Any, mesh: dict, resolution: int) -> tuple[torch.Tensor, ...]:
    """The mesh's dual grid at `resolution`: the one made ahead when it is that resolution's (an error it met is
    raised here, the prop's; one that went to rest is read back), else made now."""
    pending = getattr(store, "mesh_grids", None) or {}
    ahead = pending.pop(prop.id, None)
    if ahead is not None and ahead[0] == resolution:
        return ahead[1].result()
    if ahead is not None and isinstance(ahead[1], _Rested):
        ahead[1].forget()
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
        if isinstance(ahead[1], _Rested):
            return ahead[1].counts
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
