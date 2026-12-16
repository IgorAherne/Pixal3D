"""What a Direct3D-V3 stage takes, foreseen from its tokens: on the card (its sampling's peak, by the card class's
kernels: direct3d_cards.Kernels) and in RAM (its forward's page-locked skips, which the store lends where the PC can
spare them: PropStore.pinned_room). staged/direct3d.py asks `shortfall` whether a stage fits; its surface is made
whatever room is left (direct3d._surface), so it never gates a stage: `beside` only says whether it is made beside
the network.

The figures are what PyTorch reserves at each phase's peak, a stage part on the card beside nothing else, fitted on an
RTX 3060 under the 8 GB class's cap and checked on an RTX 2060 SUPER and a GTX 10xx (the measurements are in the
Direct3D-V3 notes; the checks hold the measured peaks under the rule).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from .direct3d_cards import Kernels, kernels
from .settle import settled

MIB = 1 << 20

# Every card class: the sampling beside its weights, per token (contexts, the lean forward's row blocks and tables).
SAMPLE_BASE_MIB = 769
SAMPLE_KIB_PER_TOKEN = 25.5
STAGE_WEIGHTS_MIB = 2_381                   # a stage's network in fp16
INT8_WEIGHTS_SAVED_MIB = 700                # ... less with its linears as int8 GEMMs
# The surface (marching cubes, the hole filling): the sdf and the tables that go by the faces, 115-175 a token.
MESH_BASE_MIB = 400
MESH_KIB_PER_TOKEN = 38.0
# RAM: what loading a stage's network adds to the process's own memory between the stage's plan and its run, beside
# the store's slots (load_ram), which the store then no longer lends. A load in a process whose heap holds freed
# memory takes it from there, where it is counted already: at most 74 MiB more under Linux, nothing under Windows.
STAGE_LOAD_RAM_MIB = 128
# ... and where the heap holds none - a process's first load, or one after the freed heap went back to the system -
# the load takes its own: 114-215 MiB under Linux, 249 under Windows (a first load).
BARE_HEAP_LOAD_RAM_MIB = 256


@dataclass(frozen=True)
class ClassFigures:
    """A card class's own terms, where its int8 attention runs: the attention's copies per token, and per token of the
    largest window for a kernel that copies a window whole; and the fp32 GEMMs' slabs where its linears are not int8."""
    attention_kib_per_token: float = 2.0        # sparc3d's int8 Q.K^T (RTX 30xx on): q and k as int8
    window_kib_per_token: float = 0.0
    fp32_slabs_mib: float = 0


FIGURES = {
    # SageAttention padded 96 -> 128 copies each window whole (q, k, v padded, v scaled, the output, its int8 copies)
    "turing": ClassFigures(window_kib_per_token=9.0),
    # the same kernel on a GTX 10xx: more per token, less per window token; its other GEMMs in fp32 (fp32_linear)
    "pascal": ClassFigures(attention_kib_per_token=3.7, window_kib_per_token=3.3, fp32_slabs_mib=250),
}


def weights_mib(use: Kernels) -> float:
    """A stage's network on the card, as `use` builds it."""
    return STAGE_WEIGHTS_MIB - (INT8_WEIGHTS_SAVED_MIB if use.linears else 0)


def sample_mib(tokens: int, use: Kernels, largest: int = 0) -> float:
    """What a stage's sampling of `tokens` tokens on the kernels `use` reserves on the card at its peak, its weights
    included; `largest`: the tokens of its largest attention window (`largest_window`), which a class whose int8
    attention copies a window whole counts too."""
    figures = FIGURES.get(use.card, ClassFigures())
    per_token = SAMPLE_KIB_PER_TOKEN + (figures.attention_kib_per_token if use.attention else 0)
    window = largest * figures.window_kib_per_token / 1024 if use.attention else 0
    slabs = 0 if use.linears else figures.fp32_slabs_mib
    return weights_mib(use) + SAMPLE_BASE_MIB + slabs + tokens * per_token / 1024 + window


def mesh_mib(tokens: int) -> float:
    """What the surface of `tokens` tokens' sdf reserves at its peak, weights not included."""
    return MESH_BASE_MIB + tokens * MESH_KIB_PER_TOKEN / 1024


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
    """What a stage is foreseen to lack: "card" (video memory) or "ram" (the forward's page-locked RAM), in MiB;
    `own`: the RAM was held back by the share of the PC's RAM this process may take (PropStore.pinned_limit), not
    taken by other programs."""
    by: str
    needed_mib: float
    free_mib: float
    own: bool = False

    @property
    def what(self) -> str:
        return "video memory" if self.by == "card" else "RAM"

    def words(self) -> str:
        """"6.0 GB of RAM and 5.9 GB was free": the need rounded up, the room down, so that they never read alike."""
        need, free = math.ceil(self.needed_mib / 102.4) / 10, math.floor(self.free_mib / 102.4) / 10
        return f"{need:.1f} GB of {self.what} and {free:.1f} GB was free"


def shortfall(ctx: Any, coords: torch.Tensor, config: dict, loading: bool) -> Lack | None:
    """What a stage of the tokens `coords` is foreseen to lack, or None where it fits: room on the card (card_mib); in
    RAM, its forward's page-locked bytes within what the store can lend - less what loading the stage's network will
    leave in the process where it is still to load (`loading`), so that a plan made before the load and the stage's
    own judgement after it see the same room (settled_room)."""
    tokens = coords.shape[0]
    cap, needed = card_mib(ctx), sample_mib(tokens, kernels(ctx.device), largest_window(coords, config))
    if cap is not None and needed > cap:
        return Lack("card", needed, cap)
    needed = host_bytes(config, tokens)
    room, own = settled_room(ctx, needed, loading)
    if needed > room:
        return Lack("ram", needed / MIB, max(room, 0) / MIB, own)
    return None


def settled_room(ctx: Any, needed: int, loading: bool = False) -> tuple[int, bool]:
    """The room in RAM for a stage's `needed` page-locked bytes (ram_room), looked at again where it looked short
    once this process has made what room it can (settle.settled: the heap it has freed given back to the system,
    then the dual grids made ahead gone to rest): only then, so a stage that fits pays nothing for it. The one look
    of a stage's plan, of its own check and of its loan."""
    return settled(ctx, lambda heap_given_back: ram_room(ctx, needed, loading, heap_given_back),
                   lambda seen: needed > seen[0])


def ram_room(ctx: Any, needed: int, loading: bool = False, heap_given_back: bool = False) -> tuple[int, bool]:
    """The page-locked RAM the store can lend a stage now: what the PC has available and the process's share of its
    RAM allow beside the process's own memory (PropStore.pinned_limit), less what loading the stage's network will
    take where it is still to load (load_ram). While another prop's reduction runs beside the stage, what it may take
    (PartContext.steps_ram: in this process and in its helper) counts as taken; where the stage's `needed` bytes do
    not fit beside that, the reduction ends first - its mesh stored - and the stage sees the room it would have seen
    had the reduction run inside its own part: the overlap never costs a stage its RAM."""
    load, beside = load_ram(ctx, heap_given_back) if loading else 0, ctx.steps_ram()
    if any(beside):
        room, own = ctx.store.pinned_limit(*beside)
        if needed <= room - load:
            return room - load, own
        print(f"[D3D] the stage waits for the reduction under way: its {needed / 2**30:.1f} GB of page-locked RAM do "
              f"not fit beside it", flush=True)
        ctx.finish_steps()
    room, own = ctx.store.pinned_limit()
    return room - load, own


def load_ram(ctx: Any, heap_given_back: bool) -> int:
    """Bytes of the process's own RAM that loading a stage's network will take and keep until the stage runs: the
    store's slots where they are still to make (its first want() makes them, once in a process), and what the load
    takes from the heap - anew where the heap holds nothing freed to take it from: in a process that has not loaded
    yet (its slots are still due), and where the freed heap has just gone back to the system (`heap_given_back`).
    The network is read by its own reader: the loader's read buffer and pool are not made by this load."""
    slots = ctx.store.slots_due()
    return slots + (BARE_HEAP_LOAD_RAM_MIB if slots or heap_given_back else STAGE_LOAD_RAM_MIB) * MIB


def lend(ctx: Any, nbytes: int) -> torch.Tensor:
    """The stage's page-locked buffer of `nbytes` (PropStore.lend_pinned), asked for after the look its plan took
    (settled_room): once it fits beside another prop's reduction under way, or after it, and with the freed heap
    given back where it looked short. The stage's network may have been loaded again since its own check (the keep
    step of the prop before lets it go), and the loan must not run out of memory over what that load, or a reduction
    that has ended, left in the heap."""
    settled_room(ctx, nbytes)
    return ctx.store.lend_pinned(nbytes)


# ---- the model's counts (each one function: the engine's checks stand fakes in for them) -----------------------

def largest_window(coords: torch.Tensor, config: dict) -> int:
    """The tokens of the stage's most crowded attention window, regular or shifted (the forward's own partitions)."""
    from direct3d.models.sparse_atten import calc_window_partition

    denoiser = config["denoiser"]
    return max(max(calc_window_partition(coords.int(), denoiser["window_size"], shift)[2])
               for shift in (0, denoiser["shift_window"]))


def host_bytes(config: dict, tokens: int) -> int:
    """Bytes of page-locked RAM the stage's forward needs for `tokens` tokens (the lean forward's skips)."""
    from direct3d.models import lean

    return lean.host_bytes(config["denoiser"], tokens)
