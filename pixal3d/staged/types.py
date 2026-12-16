"""What the staged engine and its caller exchange: the request of one prop, what the caller's hooks hand back, the
events of a run, and the three exceptions that end a prop, a batch or the process.

Nothing here imports torch: a caller that only builds requests or reads events (a web server's record keeping, a
test with a fake engine) can import this module alone.

    request = PropRequest(id="chair", seed=11, resolution=1024, multi=False,
                          sampler_params={"ss": {...}, "shape": {...}, "tex": {...}})
    results = engine.run([request], work_dir, on_event=print, cancelled=lambda: False)
    results["chair"]      # {"state": "done", "result": {...}} | {"state": "failed", "error": {"kind", "detail"}}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Protocol

if TYPE_CHECKING:
    from PIL.Image import Image
    from torch import Tensor, nn

# The parts of a prop in the order a batch goes through them. Every prop of a wave passes one part before any prop
# starts the next, the multi-view props first.
# Pixal3D's geometry runs cond_lr, lr, upsample and hr; Hi3D's (staged/hi3d.py) the hi3d_* parts and Direct3D-V3's
# (staged/direct3d.py) the d3d_* parts in their place, both then mesh_encode (staged/refine.py). Every other part
# serves them all, and a prop skips the parts of the other geometries (parts.applies).
PARTS = ("cutout", "camera", "features", "ss", "cond_lr", "lr", "upsample",
         "hi3d_cond", "hi3d_p1", "hi3d_d1", "hi3d_p2", "hi3d_d2", "hi3d_p3", "hi3d_d3",
         "d3d_cond", "d3d_s512", "d3d_s1024", "d3d_s1536", "d3d_r1024", "mesh_encode",
         "cond_hr", "hr", "tex", "finish")
GEOMETRIES = ("pixal3d", "hi3d", "direct3d")

# Why a prop failed (PropFailed.kind, and the "kind" of a result's error).
FAILURE_KINDS = ("input", "mv_missing", "oom", "ram", "disk", "missing_file", "error")


@dataclass(frozen=True)
class PropRequest:
    """One prop to make."""
    id: str
    seed: int                       # >= 0; the caller resolves "random"
    resolution: int                 # 1024 | 1536
    multi: bool                     # True: two or more views (the multi-view networks)
    sampler_params: dict            # {"ss": {...}, "shape": {...}, "tex": {...}}: steps, guidance_strength,
    #                                 guidance_rescale, rescale_t; laid over the pipeline file's own. Optionally
    #                                 "hi3d": {"steps"} (each pass's scheduler updates: hi3d.steps_of) and "direct3d":
    #                                 {"steps"} (each stage's, over its checkpoint's sampling: direct3d.sampling_of)
    max_num_tokens: int = 49152
    request_hash: str = ""          # the caller's hash of everything that defines the result; "" = never resumed
    payload: Any = None             # the caller's own object, handed back to the hooks untouched
    geometry: str = "pixal3d"       # GEOMETRIES: whose networks make the shape; the texture is Pixal3D's either way
    textured: bool = True           # False: the shape alone - no texture is sampled or decoded, and hooks.finish
    #                                 gets a mesh without a texture volume (parts.textured)
    refine_passes: tuple = ()       # not empty (a Hi3D prop): the shape exists - hooks.prepare gives it (Prepared.mesh)
    #                                 - and Hi3D refines it in these passes, each named by the grid it ends at (1024 |
    #                                 1536; the last one is the request's resolution); no sparse structure is sampled
    #                                 (hi3d.refining)
    refine_from_back: bool = False  # a refining request whose cut-out (Prepared.cutout) shows the shape's back: the
    #                                 refiner refines it turned half round, as that picture's front, and it is turned
    #                                 back before anything else reads it (refine.hand_over)
    refine_keep_unseen: bool = False  # a refining request whose refined mesh keeps the given shape's surface where
    #                                 its picture does not show it (staged/unseen.py); False: the refiner's surface
    #                                 everywhere
    refine_stages: tuple = ()       # a Direct3D-V3 prop (which always refines the shape hooks.prepare gives): its
    #                                 stages, each named by its grid (512 | 1024 | 1536, rising: the first refines the
    #                                 given shape, each later one the mesh of the one before; a stage that does not
    #                                 fit gives way: direct3d.way_back)


@dataclass
class Prepared:
    """What hooks.prepare makes of a prop's picture(s)."""
    images: list                    # PIL: single view [RGB, cut out and framed]; multi: framed RGBA views, front first
    meta: dict                      # JSON-able; handed back to hooks.bundle (multi: {"azimuths": [...]})
    cutout: Any = None              # PIL RGBA of the front picture cut out (Hi3D frames it by its alpha); a multi-view
    #                                 prop's first view serves where this is None
    mesh: Any = None                # (vertices [V, 3] float, faces [F, 3] int) in the engine's frame ([-0.5, 0.5]^3, as
    #                                 hooks.finish got it): the shape a refining request starts from


@dataclass
class DecodedMesh:
    """The decoded prop as hooks.finish gets it. All four tensors are on the CPU: nothing of the prop is left on
    the card when the hook starts. A prop asked for without its texture (PropRequest.textured False) has no
    texture volume: `coords` and `attrs` are None."""
    vertices: Tensor                # f32 [Vn,3]
    faces: Tensor                   # i32 [F,3]
    coords: "Tensor | None"         # i32 [N4,3]: the voxels of the texture volume
    attrs: "Tensor | None"          # f32 [N4,6] in 0..1, laid out as attr_layout says
    resolution: int                 # the resolution used (below the request's when a 1536 prop had too many tokens)
    attr_layout: dict               # {"base_color": slice(0, 3), "metallic": ..., "roughness": ..., "alpha": ...}
    closed: bool                    # one closed surface (a refiner's mesh: refine.CLOSED), which the caller's GLB
    #                                 step simplifies; False: Pixal3D's decoded surface, double-walled where thin
    cube_scale: float = 1.0         # the scale that fitted a refiner's mesh into the cube (refine.into_cube): the
    #                                 caller's GLB step divides the positions by it after the bake


@dataclass
class Event:
    """One thing that happened in a run. Handed to on_event on the GPU thread."""
    kind: str                       # "part_start" | "part_end" | "prop_start" | "step" | "prop_rest" | "prop_done"
    #                                 | "prop_failed" | "prop_spilled" (the memory cap was lifted for this prop-part)
    #                                 | "prop_resumed" | "net_load" | "net_ready" | "net_drop" | "store_warning"
    part: str = ""
    prop_id: str | None = None
    step: int = 0
    total: int = 0
    detail: dict = field(default_factory=dict)      # prop_done: {"result", "seconds"}; prop_failed: {"kind", "detail"};
    #                                                 net_*: {"name", "seconds", "bytes"}; part_start: {"props": [...]}


class PropFailed(Exception):
    """Raise from a part or a hook to fail ONE prop; the batch goes on."""

    def __init__(self, detail: str, kind: str = "error"):
        super().__init__(detail)
        self.detail = detail
        if kind not in FAILURE_KINDS:
            raise ValueError(f"{kind!r} is not one of {FAILURE_KINDS}")
        self.kind = kind


class Cancelled(Exception):
    """Raised at a cancel check point. Never recorded as a failure."""


class BatchBroken(Exception):
    """The CUDA context is unusable: the process must be restarted."""

    def __init__(self, detail: str, kind: str = "restart"):
        super().__init__(detail)
        self.detail = detail
        self.kind = kind


class Hooks(Protocol):
    """The caller's side of a prop: everything that touches its files. All called on the GPU thread; each may raise
    PropFailed."""

    def prepare(self, req: PropRequest, matte: Callable[[Image], Image]) -> Prepared:
        """Open, cut out and frame the prop's picture(s). `matte(rgb picture) -> the picture with its alpha set`
        is background removal on the card; its network is loaded the first time it is called."""

    def camera(self, req: PropRequest, image: Image, moge: nn.Module) -> dict:
        """Single view only: {"camera_angle_x", "distance", "mesh_scale"} as Python floats."""

    def bundle(self, req: PropRequest, images: list, meta: dict) -> dict:
        """Multi view only: the views dict of Pixal3DMVImageTo3DPipeline.run_mv - {"images": {512: [1,V,3,512,512],
        1024: [1,V,3,1024,1024]} f32 on the CPU, "camera_angle_x": [1,V], "camera_distance": [1,V],
        "transform_matrix": [1,V,4,4], "mesh_scale": float}."""

    def prop_scope(self, req: PropRequest, part: str) -> ContextManager[dict]:
        """Around the work of one prop in `part` (today only "ss"): yields a dict the hook has filled when the
        block is left; the engine keeps it with the prop's notes."""

    # Optional: `gpu_torch_mib(req) -> int`, the MiB the finish's GPU steps reserve through PyTorch for this prop
    # (by its texture size); the engine keeps networks on a big card only where that fits beside them
    # (parts.pair_keep, HOOK_TORCH_MIB where the hook says nothing).
    def finish(self, req: PropRequest, mesh: DecodedMesh, notes: dict) -> "dict | FinishSteps":
        """Write the prop's file from the decoded mesh. Returns what the result carries beside the engine's own
        keys - or a FinishSteps, the rest of the work as steps, so that its CPU-only steps run on the engine's
        worker thread while the next prop is decoded."""


@dataclass
class FinishSteps:
    """What hooks.finish may return instead of a result: the prop's remaining work as steps that alternate between
    the GPU thread and the engine's worker thread. A prop's UV unwrap, texture clean-up and file writing are CPU
    work that would otherwise leave the card idle; this way they run while the next prop is decoded.

    `steps` is a list of ("gpu" | "cpu", fn); `fn(state)` reads and writes the dict `state` and returns nothing.
    A "gpu" step runs on the GPU thread under the memory cap, with `native_mib` left free outside PyTorch's
    allocator and `safety_mib` for everybody else; it may run twice after an out-of-memory (it must compute from
    its inputs and may overwrite its outputs), and it leaves nothing on the card when it returns, so that the next
    prop's decode gets the whole card - except what the engine lets it hold: before every step the runner writes
    `state["room_mib"]`, the MiB a step may keep on the card for a later step of the same prop (a BVH built once
    for two uses), from what the props still to be decoded need; a step that keeps something writes the MiB it
    holds into `state["card_mib"]` - a CPU step as soon as it starts taking it, since the runner counts the hold
    against the other props from that key (and, until a step of the prop has held, from `holds_mib`, the most a
    step would take, while a CPU step is under way) - and the step that frees it removes that key. The runner's
    `step` events carry the room offered and the hold (`detail` room_mib, card_mib). `release(state)` lets go of the hold at once; the
    runner calls it when a decode runs out of memory. A "cpu" step runs on the worker thread: it must not touch
    the engine (no events, no store), and the card only for such a hold within the room it was given. `result(state)`
    runs on the GPU thread once every step is done and returns what the prop's result carries. Exceptions fail the
    prop as the hook's own would; a cancel does not stop the steps of a prop that has reached this point. At most
    runner.IN_FLIGHT props are in their steps at once.

    A part before "finish" may return steps too (a refiner's reduction of its mesh, refine.hand_over): they run while
    the part's next props do, and are over before the part ends - the prop's next part sees what it would have seen
    had they run inside the part; `result` then only stores what they made, and at most one prop of a part is in its
    steps at once. `ram_bytes` and `helper_ram_bytes` are the most their CPU step may take in RAM, in this process
    and in a helper process: the memory rules count them as taken while it runs (direct3d_memory.ram_room). A cancel
    ends them and stores nothing of them - their prop has not reached its finish: `cancel()`, called from the GPU
    thread, makes the CPU step under way end soon (with Cancelled, or any way it likes); without it the step runs to
    its end first."""
    steps: list                     # [("gpu" | "cpu", Callable[[dict], None])]
    state: dict
    result: Callable[[dict], dict]
    native_mib: int = 0             # 0: the engine's own figure for a mesh of this size (parts.glb_reserve)
    safety_mib: int | None = None   # None: the engine's figure for the last part (parts.FINISH_SAFETY_MIB)
    release: Callable[[dict], None] | None = None     # lets go of what the steps hold on the card (state["card_mib"])
    holds_mib: int = 0              # the most one step keeps on the card, given the room (the hook's estimate)
    ram_bytes: int = 0              # the most a part's CPU step takes in this process's RAM
    helper_ram_bytes: int = 0       # ... and in a helper process's
    cancel: Callable[[], None] | None = None    # ends a part's CPU step under way soon (a cancel of the batch)


@dataclass
class EngineOptions:
    pipeline_dir: Path              # the snapshot folder: pipeline.json, pipeline_mv.json, ckpts/
    builders: dict[str, Callable[[str], Any]]       # "rembg", "moge", "dino", "naf": (device) -> the module on it;
    #                                                 staged.builders.default_builders(...) outside tests
    device: str = "cuda"
    max_vram_mib: int | None = None                 # tests: behave as on a card of this size
    store_ram_mib: int | None = None                # None: min(768, 5% of RAM), 256 on PCs with 16 GiB or less
    prefetch: str = "cache"                         # "off" | "cache"
    wave_size: int | None = None                    # None / 0: every prop passes each part before the next part
    #                                                 starts; K: K props at a time. run() may override it per batch
    check_rng: bool = False                         # tests: a part that must not draw random numbers and does, fails
    spill: bool = False                             # True: a prop-part that does not fit under the cap after the
    #                                                 tight retry runs once more with the cap lifted and may spill
    #                                                 into shared memory (slow). False: it fails with kind "oom"
    hi3d: Any = None                                # staged.hi3d.Hi3DPaths: where Hi3D's code and networks lie; None:
    #                                                 a Hi3D prop fails with kind "missing_file"
    direct3d: Any = None                            # staged.direct3d.Direct3DPaths: Direct3D-V3's; None: a Direct3D-V3
    #                                                 prop fails with kind "missing_file"
    paired_finish: bool = True                      # True: each prop is decoded and handed to its finish steps
    #                                                 right after its texture is sampled (the texture network
    #                                                 leaves the card for the decode and is read again for the
    #                                                 next prop), so the steps' CPU work runs while the next prop's
    #                                                 texture is sampled. False: every prop's texture, then every
    #                                                 prop's finish, as the other parts go
