"""The second look of a memory rule: before a rule that weighs the PC's RAM gives way - a Direct3D-V3 stage to a lower
grid, a texture to a lower quality - this process makes what room it can without losing anything, and the rule looks
again. One function for every such rule, so that they all see the same PC."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from . import refine
from .store import release_freed_ram

Seen = TypeVar("Seen")


def settled(ctx: Any, look: Callable[[bool], Seen], short: Callable[[Seen], bool]) -> Seen:
    """What `look` sees of the RAM, looked at again while it is `short` each time room was made: first the heap this
    process has freed goes back to the system (store.release_freed_ram; `look` is told, True, once it has), then the
    dual grids made ahead for the batch's props go to rest in the work folder (refine.rest_grids: each rests in RAM
    until its prop's texture is encoded, half a gigabyte a prop, and one still being made is waited for). A look that
    is not short pays for none of it; where no room could be made the first look stands."""
    seen = look(False)
    if short(seen) and release_freed_ram():
        seen = look(True)
    if short(seen) and refine.rest_grids(ctx):
        release_freed_ram()
        seen = look(True)
    return seen
