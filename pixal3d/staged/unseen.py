"""A refinement that keeps what its picture does not show (PropRequest.refine_keep_unseen).

A refiner reads one picture and makes the whole surface anew, so what the picture does not show is its guess - and
smoother than the shape it was given. With the switch on, the refined mesh takes the refiner's surface where the
picture shows it and the given shape's surface everywhere else, as one closed surface (`kept`):

    the frame     the picture's: its viewer at +Z (the refiner's own frame; the shapes turned half round where the
                  picture showed the back), on the grid of the request's resolution (`Grid`)
    distances     both surfaces as signed distances at the grid's points (`Surface`): the distance to the nearest
                  triangle, by the card's BVH (cumesh) or over every triangle where there is no card (small shapes: the
                  engine's checks); the sign from the parity of the surface's crossings beyond the point in its grid
                  column, exact for a closed surface whatever way its triangles face, voted by the three axes (given
                  shapes have holes: a column through one, or through two, has a wrong count), and from the normals at
                  the nearest point where the vote is tied
    shown         how much the picture shows a place (`shown`): the front half of the first slab of the shapes the
                  viewer's ray passes through, blurred over SOFT_VOXELS - 1 on the side the picture shows, 0 on the far
                  side and behind whatever stands in front of it, a soft change at the sides and along outlines
    the blend     shown x the refined distance + (1 - shown) x the given one, with the weight read where the point's
                  nearest refined surface point lies: the same across the gap between the two surfaces, so the blend
                  crosses zero once there however far apart they lie (`blend`)
    the surface   marching cubes (marching.py) over the cells the blend may cross zero in (`band`: near either surface
                  or between them, found from coarse cells down) and over no other (`surface`): a cell is left out
                  only where both surfaces lie beyond its reach on one side of it, so the blend takes the refined
                  surface's sign at the band's edge - the two can differ there only where the given's sign is wrong
                  (a column through holes of it) - and the surface is closed by construction
    own vertices  where the surface is wholly one shape's, its vertices merged onto that shape's own (`own_vertices`):
                  that side comes out as the given shape's own triangles, which lead the faces and are counted, so
                  that the reductions after this leave them as they are (refine.reduced)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from . import marching

# The weight's blur (a Gaussian's sigma, in cells of the request's grid). The change from the refined surface to the
# given one spans about four sigmas at the sides; across it the blend slopes from one surface to the other, so a
# wider blur hides a larger difference between them, and a narrower one keeps more of the refined surface near the
# outline and on both faces of thin parts.
SOFT_VOXELS = 8.0
WEIGHT_CELL = 8             # grid cells a cell of the weight's grid spans each way (its blur makes it smooth)
FLAT = 0.02                 # a blurred weight within FLAT of 0 or 1 is 0 or 1: the change ends where the blur does
BASE_CELL = 32              # grid cells the band's search starts from each way (the grid's size is a multiple)
MARGIN = 4                  # grid cells around both shapes' box
QUERY_POINTS = 1 << 21      # points a distance query takes at a time (~150 bytes each on the card)
BRUTE_PAIRS = 1 << 22       # point-triangle pairs a time where the distances are found without a card
CANDIDATES = 1 << 21        # triangle-column pairs a time of the columns' rasterization (~200 bytes each)
PARENTS = 1 << 18           # cells of the band (two grid cells wide) the surface is made of at a time

OFFSETS = torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
LATTICE = torch.tensor([[x, y, z] for x in (0, 1, 2) for y in (0, 1, 2) for z in (0, 1, 2)])


def keeps_unseen(req: Any) -> bool:
    """Whether the refinement keeps what its picture does not show (PropRequest.refine_keep_unseen)."""
    return bool(getattr(req, "refine_keep_unseen", False))


def kept(given: tuple[np.ndarray, np.ndarray], refined: tuple[np.ndarray, np.ndarray], resolution: int,
         device: str, parents: int = PARENTS) -> tuple[np.ndarray, np.ndarray, int]:
    """One closed surface: the refined one where the picture shows it, the given one elsewhere. Both meshes (vertices,
    faces) in the picture's frame, its viewer at +Z; the result too (float64 vertices, int64 faces), its first `own`
    faces the given shape's own triangles (own_vertices), which the reductions after it leave as they are.
    `parents`: the band's cells the surface is made of at a time (the step's card memory goes with it)."""
    grid = Grid.around((given[0], refined[0]), resolution)
    surfaces = Surface(*refined, grid, device), Surface(*given, grid, device)
    weight = shown(surfaces, grid)
    vertices, faces = surface(surfaces, weight, grid, band(surfaces, grid), parents)
    vertices, faces, own = own_vertices(surfaces, weight, grid, vertices, faces)
    if not np.isfinite(vertices).all():
        raise RuntimeError(f"{int((~np.isfinite(vertices).all(1)).sum())} of the kept surface's points are not finite")
    return vertices, faces, own


# =====================================================================================================================
# The grid and the surfaces' distances
# =====================================================================================================================

@dataclass(frozen=True)
class Grid:
    """Grid point (i, j, k), 0 <= i <= size[0] and so on, lies at (origin + (i, j, k)) * step in the shapes' frame."""
    origin: tuple[int, int, int]
    size: tuple[int, int, int]
    step: float

    @staticmethod
    def around(vertices: tuple[np.ndarray, ...], resolution: int) -> "Grid":
        step = 1.0 / resolution
        low = np.min([np.asarray(v).min(0) for v in vertices], 0) / step - MARGIN
        high = np.max([np.asarray(v).max(0) for v in vertices], 0) / step + MARGIN
        origin = np.floor(low / BASE_CELL).astype(np.int64) * BASE_CELL
        size = np.ceil((high - origin) / BASE_CELL).astype(np.int64) * BASE_CELL
        return Grid(tuple(int(o) for o in origin), tuple(int(s) for s in size), step)

    def key(self, points: torch.Tensor) -> torch.Tensor:
        """One integer per grid point [N, 3], rising with x, then y, then z."""
        return (points[:, 0] * (self.size[1] + 1) + points[:, 1]) * (self.size[2] + 1) + points[:, 2]

    def point(self, keys: torch.Tensor) -> torch.Tensor:
        """The grid points [N, 3] of keys (`key`'s inverse)."""
        ny, nz = self.size[1] + 1, self.size[2] + 1
        return torch.stack((keys // (ny * nz), keys // nz % ny, keys % nz), 1)

    def place(self, points: torch.Tensor) -> torch.Tensor:
        """Grid coordinates [N, 3] (integer or not) in the shapes' frame, float64."""
        return (points.double() + torch.tensor(self.origin, dtype=torch.float64, device=points.device)) * self.step


class Surface:
    """A mesh's signed distances at grid points (outside above zero, in the shapes' units), and its crossings of the
    grid's columns along each axis."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, grid: Grid, device: str):
        self.grid = grid
        self.vertices = torch.as_tensor(np.asarray(vertices), dtype=torch.float64, device=device)
        self.faces = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=device)
        self.nearest = signed_distances(self.vertices, self.faces)
        self.columns = [Columns(self.vertices, self.faces, grid, axis) for axis in range(3)]

    def signed(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The signed distances of grid points [N, 3] (float64) and the nearest surface points [N, 3]. Inside or not
        by the parity of the surface's crossings beyond the point along each axis, the majority of the axes whose
        column crosses the surface an even number of times in all (one crossed an odd number of times passes
        through a hole, and two holes in one column make an even count wrong); without a majority, by the normals at
        the nearest point."""
        distances, nearest = [], []
        for part in points.split(QUERY_POINTS):
            distance, point, _ = self.nearest(self.grid.place(part))
            votes = torch.zeros(len(part), dtype=torch.long, device=part.device)
            for columns in self.columns:
                votes += columns.vote(part)
            inside = torch.where(votes == 0, distance < 0, votes > 0)
            distances.append(torch.where(inside, -distance.abs(), distance.abs()))
            nearest.append(point)
        return torch.cat(distances), torch.cat(nearest)

    def slab(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per grid column along Z: the height where a ray from the viewer (+Z) first crosses the surface, the next
        crossing, and whether there are both."""
        return self.columns[2].first_two()

    def welded(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The mesh's own vertices welded by place (a GLB repeats them along its seams) [W, 3], and its triangles as
        rows of them [F, 3]."""
        welded, where = torch.unique(self.vertices, dim=0, return_inverse=True)
        return welded, where[self.faces]

    def corners(self, places: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The mesh's welded vertices (`welded`) [W, 3], and for each of `places` [N, 3] the nearest corner of its
        nearest triangle, as a row of them [N]."""
        welded, triangles = self.welded()
        found = []
        for part in places.split(QUERY_POINTS):
            ends = triangles[self.nearest(part)[2]]                             # [n, 3] welded corners
            gap = (welded[ends] - part[:, None, :]).norm(dim=-1)
            found.append(ends.gather(1, gap.argmin(1, keepdim=True))[:, 0])
        return welded, torch.cat(found) if found else torch.zeros(0, dtype=torch.long, device=places.device)


class Columns:
    """A mesh's crossings of the grid's columns along one axis, sorted, as column x span + (height - bottom)
    (float64); a column of grid points is numbered by its two other coordinates, in rising order of axes."""

    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor, grid: Grid, axis: int):
        self.grid, self.axis = grid, axis
        self.across = [a for a in range(3) if a != axis]
        self.bottom = (grid.origin[axis] - 1) * grid.step               # below every crossing ...
        self.span = (grid.size[axis] + 2) * grid.step                   # ... and a column's height above it
        self.keys = column_crossings(vertices, faces, grid, self.across, axis, self.bottom, self.span)
        count = (grid.size[self.across[0]] + 1) * (grid.size[self.across[1]] + 1)
        self.first = torch.searchsorted(self.keys, torch.arange(count + 1, device=vertices.device).double() * self.span)

    def vote(self, points: torch.Tensor) -> torch.Tensor:
        """+1 where grid points [N, 3] lie inside by this axis's parity, -1 outside, 0 where their column crosses
        the surface an odd number of times."""
        u, v = self.across
        column = points[:, u] * (self.grid.size[v] + 1) + points[:, v]
        height = self.grid.place(points)[:, self.axis] - self.bottom
        count = self.first[column + 1] - self.first[column]
        below = torch.searchsorted(self.keys, column.double() * self.span + height) - self.first[column]
        vote = torch.where((count - below) % 2 == 1, 1, -1)
        return torch.where(count % 2 == 0, vote, 0)

    def crossing(self, lower: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For the grid edges along this axis from grid points `lower` [K, 3]: where the surface first crosses each,
        as a fraction of a cell (float64), and whether it crosses it exactly once."""
        u, v = self.across
        column = (lower[:, u] * (self.grid.size[v] + 1) + lower[:, v]).double() * self.span
        start = column + self.grid.place(lower)[:, self.axis] - self.bottom
        found = torch.searchsorted(self.keys, start)
        count = torch.searchsorted(self.keys, start + self.grid.step) - found
        at = self.keys[found.clamp_max(max(len(self.keys) - 1, 0))] if len(self.keys) else start
        return ((at - start) / self.grid.step).clamp(0, 1), count == 1

    def first_two(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per column: the highest crossing, the next one down, and whether there are both."""
        count = self.first[1:] - self.first[:-1]
        there = count >= 2
        if not len(self.keys):
            nothing = torch.zeros_like(count, dtype=torch.float64)
            return nothing, nothing, there
        heights = self.keys - torch.repeat_interleave(
            torch.arange(len(count), device=count.device).double() * self.span, count) + self.bottom
        last = (self.first[1:] - 1).clamp(0, len(heights) - 1)
        return (torch.where(there, heights[last], 0.0), torch.where(there, heights[(last - 1).clamp_min(0)], 0.0),
                there)


def column_crossings(vertices: torch.Tensor, faces: torch.Tensor, grid: Grid, across: list[int], axis: int,
                     bottom: float, span: float) -> torch.Tensor:
    """The mesh's crossings of the grid's columns along `axis` (columns numbered by their coordinates on `across`),
    sorted, as column x span + (height - bottom) (float64). A column through an edge or a corner that several
    triangles share crosses one of them: the edge test breaks ties as if the column stood a hair to one side, on
    edge values every triangle sharing the edge computes alike (the rasterizers' top-left rule)."""
    device = vertices.device
    origin = torch.tensor([grid.origin[a] for a in across], dtype=torch.float64, device=device)
    flat = vertices[:, across] / grid.step - origin
    a, b, c = (flat[faces[:, k]] for k in range(3))
    za, zb, zc = (vertices[faces[:, k], axis] for k in range(3))
    area = _edge(a, b, c)
    low = torch.ceil(torch.minimum(torch.minimum(a, b), c)).clamp_min(0).long()
    high = torch.minimum(torch.floor(torch.maximum(torch.maximum(a, b), c)).long(),
                         torch.tensor([grid.size[a] for a in across], device=device))
    size = (high - low + 1).clamp_min(0)
    size[area == 0] = 0                 # seen edge-on: no column crosses it
    count = size.prod(1)
    ends = count.cumsum(0)
    keys = []
    start = 0
    while start < len(faces):
        base = int(ends[start - 1]) if start else 0
        stop = max(int(torch.searchsorted(ends, base + CANDIDATES, right=True)), start + 1)
        n = count[start:stop]
        owner = torch.repeat_interleave(torch.arange(start, stop, device=device), n)
        if len(owner):
            local = torch.arange(len(owner), device=device) + base - torch.repeat_interleave(ends[start:stop] - n, n)
            column = torch.stack((local // size[owner, 1], local % size[owner, 1]), 1) + low[owner]
            p = column.double()
            pa, pb, pc = a[owner], b[owner], c[owner]
            turn = torch.sign(area[owner])
            e_ab, e_bc, e_ca = _edge(pa, pb, p), _edge(pb, pc, p), _edge(pc, pa, p)
            hit = (_covers(turn * e_ab, turn[:, None] * (pb - pa)) & _covers(turn * e_bc, turn[:, None] * (pc - pb))
                   & _covers(turn * e_ca, turn[:, None] * (pa - pc)))
            o = owner[hit]
            height = (e_bc[hit] * za[o] + e_ca[hit] * zb[o] + e_ab[hit] * zc[o]) / area[o]
            index = column[hit, 0] * (grid.size[across[1]] + 1) + column[hit, 1]
            keys.append(index.double() * span + (height - bottom))
        start = stop
    return torch.sort(torch.cat(keys) if keys else torch.zeros(0, dtype=torch.float64, device=device)).values


def _edge(p: torch.Tensor, q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """The edge function of p -> q at r (> 0: r to its left), computed from the edge's ends in one order whichever
    way it runs, so that two triangles sharing the edge get values of exactly opposite signs."""
    swap = (p[:, 0] > q[:, 0]) | ((p[:, 0] == q[:, 0]) & (p[:, 1] > q[:, 1]))
    low, high = torch.where(swap[:, None], q, p), torch.where(swap[:, None], p, q)
    value = (high[:, 0] - low[:, 0]) * (r[:, 1] - low[:, 1]) - (high[:, 1] - low[:, 1]) * (r[:, 0] - low[:, 0])
    return torch.where(swap, -value, value)


def _covers(value: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Inside the edge of a counter-clockwise triangle running along `direction`, a point exactly on it counted as
    if it stood a hair further along the first coordinate and a far smaller hair along the second."""
    return (value > 0) | ((value == 0) & ((direction[:, 1] < 0) | ((direction[:, 1] == 0) & (direction[:, 0] > 0))))


def signed_distances(vertices: torch.Tensor, faces: torch.Tensor
                     ) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """points [N, 3] -> (signed distance to the mesh [N], the nearest surface point [N, 3], float64; its triangle
    [N]): outside where
    the point lies in front of the mean normal of the triangles at the nearest point (Surface.signed takes that sign
    only where the axes' parities are tied). By cumesh's BVH on the card (its "watertight" sign is that one),
    else over every triangle (small meshes)."""
    if vertices.device.type == "cuda":
        from cumesh import cuBVH

        bvh = cuBVH(vertices.float(), faces.int())

        def on_card(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            distance, face, weights = bvh.signed_distance(points.float(), return_uvw=True, mode="watertight")
            return distance.double(), on_faces(points, vertices, faces, face, weights), face

        return on_card
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    normals = torch.cross(b - a, c - a, dim=1)
    normals = normals / normals.norm(dim=1, keepdim=True).clamp_min(1e-300)

    def every_triangle(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distances, nearest, found = [], [], []
        for part in points.split(max(1, BRUTE_PAIRS // max(len(faces), 1))):
            q = closest_on_triangles(part[:, None, :], a[None], b[None], c[None])
            d = (q - part[:, None, :]).norm(dim=-1)
            least, best = d.min(1)
            point = q[torch.arange(len(part), device=part.device), best]
            around = (d <= least[:, None] * (1 + 1e-9) + 1e-12).double()       # the triangles at the nearest point
            outside = ((around @ normals) * (part - point)).sum(1) >= 0
            distances.append(torch.where(outside, least, -least))
            nearest.append(point)
            found.append(best)
        return torch.cat(distances), torch.cat(nearest), torch.cat(found)

    return every_triangle


def on_faces(points: torch.Tensor, vertices: torch.Tensor, faces: torch.Tensor, face: torch.Tensor,
             weights: torch.Tensor) -> torch.Tensor:
    """The nearest points [N, 3] (float64) on the triangles `face` that the BVH found for `points`, from its weights
    of their corners; a triangle of no area (a reduced mesh has some) gets no weights from it (0 / 0), and the point
    nearest to it is worked out here instead."""
    corners = vertices[faces[face]]
    nearest = (corners * weights.double()[:, :, None]).sum(1)
    lost = (~torch.isfinite(weights).all(1)).nonzero().squeeze(1)
    if len(lost):
        found = corners[lost]
        nearest[lost] = closest_on_triangles(points[lost].double(), found[:, 0], found[:, 1], found[:, 2])
    return nearest


def closest_on_triangles(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """The point of triangle (a, b, c) nearest to p, broadcast (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    total = (va + vb + vc).clamp_min(1e-300)
    q = a + ab * (vb / total)[..., None] + ac * (vc / total)[..., None]                    # inside the face
    edge_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    t = ((d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(1e-300))[..., None]
    q = torch.where(edge_bc[..., None], b + (c - b) * t, q)
    edge_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = (d2 / (d2 - d6).clamp_min(1e-300))[..., None]
    q = torch.where(edge_ac[..., None], a + ac * t, q)
    edge_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = (d1 / (d1 - d3).clamp_min(1e-300))[..., None]
    q = torch.where(edge_ab[..., None], a + ab * t, q)
    q = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c.expand_as(q), q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b.expand_as(q), q)
    return torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a.expand_as(q), q)


# =====================================================================================================================
# What the picture shows
# =====================================================================================================================

def shown(surfaces: tuple[Surface, Surface], grid: Grid) -> torch.Tensor:
    """How much the picture shows each cell of the weight's grid (WEIGHT_CELL grid cells each way), 0..1: the share
    of the cell in front of the middle of the first slab its columns pass through - the slab of both shapes
    together, from where a ray from the viewer enters either to where it leaves them -, averaged over the columns
    that meet a shape, blurred over SOFT_VOXELS, and FLAT at either end made flat."""
    enter, leave, there = _first_slab(surfaces)
    cell, (nx, ny, nz) = WEIGHT_CELL, (s // WEIGHT_CELL for s in grid.size)
    middle = ((enter + leave) / 2).view(grid.size[0] + 1, grid.size[1] + 1)[:-1, :-1]
    middle = middle.reshape(nx, cell, ny, cell).permute(0, 2, 1, 3).reshape(nx, ny, cell * cell)
    there = there.view(grid.size[0] + 1, grid.size[1] + 1)[:-1, :-1]
    there = there.reshape(nx, cell, ny, cell).permute(0, 2, 1, 3).reshape(nx, ny, cell * cell).double()
    share = torch.empty(nx, ny, nz, dtype=torch.float64, device=middle.device)
    for z in range(nz):
        top = (grid.origin[2] + (z + 1) * cell) * grid.step
        share[:, :, z] = (((top - middle) / (cell * grid.step)).clamp(0, 1) * there).sum(-1)
    sigma = SOFT_VOXELS / cell
    weight = _blurred(share, sigma, (0, 1, 2)) / _blurred(there.sum(-1)[:, :, None], sigma, (0, 1)).clamp_min(1e-9)
    return ((weight - FLAT) / (1 - 2 * FLAT)).clamp(0, 1).float()


def _first_slab(surfaces: tuple[Surface, Surface]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per column, the first slab of the two shapes together: from the front one's entry to the farther exit where
    their first slabs overlap, else the front one's own."""
    (enter_a, leave_a, a), (enter_b, leave_b, b) = (s.slab() for s in surfaces)
    overlap = a & b & (leave_a <= enter_b) & (leave_b <= enter_a)
    a_front = a & (~b | (enter_a >= enter_b))
    enter = torch.where(a_front, enter_a, enter_b)
    leave = torch.where(overlap, torch.minimum(leave_a, leave_b), torch.where(a_front, leave_a, leave_b))
    return enter, leave, a | b


def _blurred(values: torch.Tensor, sigma: float, axes: tuple[int, ...]) -> torch.Tensor:
    """A Gaussian blur along the axes, zeros beyond the ends."""
    reach = max(1, math.ceil(3 * sigma))
    kernel = torch.exp(-0.5 * (torch.arange(-reach, reach + 1, dtype=values.dtype, device=values.device) / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    for axis in axes:
        moved = values.movedim(axis, -1)
        flat = moved.reshape(-1, 1, moved.shape[-1])
        values = torch.nn.functional.conv1d(flat, kernel, padding=reach).view(moved.shape).movedim(-1, axis)
    return values


def weight_at(weight: torch.Tensor, grid: Grid, places: torch.Tensor) -> torch.Tensor:
    """The weight's grid read at places [N, 3] in the shapes' frame, trilinear between its cells' centres."""
    size = torch.tensor(weight.shape, device=places.device)
    u = (places / grid.step - torch.tensor(grid.origin, dtype=torch.float64, device=places.device)) / WEIGHT_CELL - 0.5
    low = torch.minimum(u.floor().long().clamp_min(0), size - 2)
    t = (u - low).clamp(0, 1).float()
    value = torch.zeros(len(places), device=places.device)
    for corner in OFFSETS.to(places.device):
        i = low + corner
        value += torch.where(corner.bool(), t, 1 - t).prod(1) * weight[i[:, 0], i[:, 1], i[:, 2]]
    return value


# =====================================================================================================================
# The band and its surface
# =====================================================================================================================

def band(surfaces: tuple[Surface, Surface], grid: Grid) -> torch.Tensor:
    """The cells two grid cells wide (their lowest corners [P, 3]) that may hold a point where the blend is zero: one
    on either surface or between them (the blend of two distances of one sign has that sign). From cells BASE_CELL
    wide down, each halved where a point within its reach of its corner may be one: a distance changes no faster
    than the point moves. So a cell left out lies wholly on one side of each surface: the side its corner is on."""
    refined, given = surfaces
    device = refined.vertices.device
    width = BASE_CELL
    axes = [torch.arange(0, s, width, device=device) for s in grid.size]
    cells = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    while True:
        reach = math.sqrt(3) * width * grid.step
        a, b = refined.signed(cells)[0], given.signed(cells)[0]
        cells = cells[((a <= reach) & (b >= -reach)) | ((b <= reach) & (a >= -reach))]
        if width == 2:
            return cells
        width //= 2
        cells = (cells[:, None, :] + OFFSETS.to(device) * width).reshape(-1, 3)


def blend(surfaces: tuple[Surface, Surface], weight: torch.Tensor, grid: Grid, points: torch.Tensor,
          edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The blended distance at grid points [N, 3] - shown x the refined one + (1 - shown) x the given one - and the
    weight `shown`, read at the nearest refined surface point. At the points on the band's edge (`edge` [N]) the
    blend has the refined distance's sign: there both surfaces lie on one side (`band`), and the refined surface's
    sign is the exact one of a closed mesh, where a column through holes of the given can turn the given's over."""
    refined, given = surfaces
    a, nearest = refined.signed(points)
    b = given.signed(points)[0]
    shown_there = weight_at(weight, grid, nearest)
    mixed = (shown_there.double() * a + (1 - shown_there.double()) * b).float()
    turned = edge & ((mixed < 0) != (a < 0))
    return torch.where(turned, a.float(), mixed), shown_there


def surface(surfaces: tuple[Surface, Surface], weight: torch.Tensor, grid: Grid, cells: torch.Tensor,
            parents: int = PARENTS) -> tuple[np.ndarray, np.ndarray]:
    """Marching cubes over the grid cells of `cells` (two grid cells wide: `band`), `parents` of those at a time: the
    blend at their corners, the triangles of each, a vertex for each edge crossed. The blend has the refined
    surface's sign at the band's edge (`blend`): one sign over each face there, as each lies in a cell `band` left
    out or on the grid's border, MARGIN outside both shapes. So no edge on it is crossed: a surface open nowhere."""
    band_keys = torch.unique(grid.key(cells))
    keys, places, triangles = [], [], []
    for part in band_keys.split(parents):
        _cubes(surfaces, weight, grid, grid.point(part), band_keys, keys, places, triangles)
    keys, places = torch.cat(keys), torch.cat(places)
    unique, where = torch.unique(keys, return_inverse=True)
    vertices = torch.zeros(len(unique), 3, dtype=torch.float64).index_copy_(0, where, places)
    faces = torch.searchsorted(unique, torch.cat(triangles))
    return vertices.numpy(), faces.numpy()


def _cubes(surfaces: tuple[Surface, Surface], weight: torch.Tensor, grid: Grid, part: torch.Tensor,
           band_keys: torch.Tensor, keys: list, places: list, triangles: list) -> None:
    """Marching cubes over the grid cells of the cells two wide `part` [P, 3], of the band whose cells' keys are
    `band_keys` (sorted): the crossed edges' places (on the CPU) and triangles (three edge keys each: grid key of the
    edge's lower end x 3 + its axis) appended to the lists."""
    device = part.device
    part_keys = grid.key(part)
    point_keys = torch.unique((part_keys[:, None] + grid.key(LATTICE.to(device))).reshape(-1))
    points = grid.point(point_keys)
    values, shown_there = blend(surfaces, weight, grid, points, _on_edge(grid, points, band_keys))
    del points
    unit = (part[:, None, :] + OFFSETS.to(device)).reshape(-1, 3)
    corners = grid.key(torch.tensor(marching.CORNERS, device=device))
    unit_values = values[torch.searchsorted(point_keys, grid.key(unit)[:, None] + corners)]
    del values, part_keys
    cell, edge = marching.triangles(unit_values)
    lower, axis, t = marching.crossings(unit, unit_values, cell.reshape(-1), edge.reshape(-1))
    del unit, unit_values, cell, edge
    edge_keys, which = torch.unique(grid.key(lower) * 3 + axis, return_inverse=True)
    first = torch.empty(len(edge_keys), dtype=torch.long, device=device).scatter_(
        0, which, torch.arange(len(which), device=device))
    lower, axis, t = lower[first], axis[first], _exactly(surfaces, grid, point_keys, shown_there, lower[first],
                                                          axis[first], t[first])
    at = lower.double()
    at[torch.arange(len(axis), device=device), axis] += t
    keys.append(edge_keys.cpu())
    places.append(grid.place(at).cpu())
    triangles.append(edge_keys[which].view(-1, 3).cpu())


def _on_edge(grid: Grid, points: torch.Tensor, band_keys: torch.Tensor) -> torch.Tensor:
    """Whether each grid point [N, 3] is a corner of a grid cell outside the band (cells two wide `band_keys`,
    sorted) or beyond the grid."""
    size = torch.tensor(grid.size, device=points.device)
    edge = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    for offset in OFFSETS.to(points.device):
        lower = points - offset                                 # the lowest corner of a grid cell at the point
        beyond = ((lower < 0) | (lower >= size)).any(1)
        edge |= beyond | ~_member(grid.key(lower - lower % 2), band_keys)
    return edge


def _exactly(surfaces: tuple[Surface, Surface], grid: Grid, point_keys: torch.Tensor, shown_there: torch.Tensor,
             lower: torch.Tensor, axis: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Where along its edge (lower end [K, 3], axis [K]) each vertex lies, as a fraction of a cell, from where the
    surfaces themselves cross the edge (their columns' crossings say where, exactly): the refined surface's crossing
    where the edge is wholly shown, the given one's where it is wholly unseen, the two weighed by how much it is shown
    where both cross it once; elsewhere `t`, marching cubes' guess between the blend's values."""
    step = torch.eye(3, dtype=torch.long, device=lower.device)[axis]
    shown = sum(shown_there[torch.searchsorted(point_keys, grid.key(lower + offset))].double()
                for offset in (0, step)) / 2
    crossings = []
    for surface in surfaces:
        at, once = torch.zeros_like(t), torch.zeros_like(t, dtype=torch.bool)
        for along, columns in enumerate(surface.columns):
            chosen = (axis == along).nonzero().squeeze(1)
            at[chosen], once[chosen] = columns.crossing(lower[chosen])
        crossings.append((at, once))
    (refined, refined_once), (given, given_once) = crossings
    t = torch.where(refined_once & given_once, shown * refined + (1 - shown) * given, t)
    t = torch.where(refined_once & (shown == 1), refined, t)
    return torch.where(given_once & (shown == 0), given, t)


def _member(keys: torch.Tensor, among: torch.Tensor) -> torch.Tensor:
    """Whether each key is in the sorted keys `among`."""
    if not len(among):
        return torch.zeros(len(keys), dtype=torch.bool, device=keys.device)
    at = torch.searchsorted(among, keys).clamp_max(len(among) - 1)
    return among[at] == keys


# =====================================================================================================================
# Each surface's own vertices where the kept one is wholly that surface
# =====================================================================================================================

def own_vertices(surfaces: tuple[Surface, Surface], weight: torch.Tensor, grid: Grid, vertices: np.ndarray,
                 faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """The kept surface with, where it is wholly one surface's (shown 1 or 0 in its cell of the weight's grid and in
    every cell beside it), that surface's own vertices: each vertex there merged onto the nearest corner of its
    nearest triangle of that surface, the triangles that collapse dropped, those left over one corner triple kept as
    many times as their orientations do not cancel. So that side comes out as the surface's own vertices and its own
    triangles at its own density - the marching cubes' fine triangles there would have the reductions after this
    choose other vertices than its own - and it stays closed: merging vertices and dropping what collapses or cancels
    takes no edge out of a pair. A vertex whose triangle would turn over is not merged. Where the merge left other
    triangles over the given surface's vertices than its own (a quad's other diagonal, mostly: along its creases
    they notch them), its own go in their place (`_own_patches`). The triangles that are the given surface's own (its
    three welded corners, wound as the kept surface runs) come first, and their count is the third answer."""
    device = weight.device
    points = torch.as_tensor(vertices, dtype=torch.float64, device=device)
    rows = torch.as_tensor(faces, dtype=torch.long, device=device)
    widest = torch.nn.functional.max_pool3d
    wholly = (widest(1 - weight[None, None], 3, 1, 1)[0, 0] == 0,            # (surfaces' order: refined, given)
              widest(weight[None, None], 3, 1, 1)[0, 0] == 0)
    places, target, base = [points], torch.arange(len(points), device=device), len(points)
    for own, region in zip(surfaces, wholly):
        chosen = (weight_at(region.float(), grid, points) >= 1 - 1e-6).nonzero().squeeze(1)
        welded, corner = own.corners(points[chosen])
        target[chosen] = corner + base
        places.append(welded)
        given_base = base                   # (the given surface's welded vertices, the last block, start here)
        base += len(welded)
    places = torch.cat(places)
    touched = (target[rows] != rows).any(1)
    near, rows = rows[touched], rows[~touched]          # the triangles a merge reaches, and the rest as they are
    before = _normals(points, near)
    lying = before.abs().sum(1) > 0                     # (a triangle of no area has no side to turn)
    for _ in range(FLIP_ROUNDS):
        mapped = target[near]
        live = (mapped[:, 0] != mapped[:, 1]) & (mapped[:, 1] != mapped[:, 2]) & (mapped[:, 2] != mapped[:, 0])
        turned = live & lying & ((_normals(places, mapped) * before).sum(1) <= 0)
        if not turned.any():
            break
        stay = near[turned].reshape(-1)
        target[stay] = stay
    else:
        raise RuntimeError(f"triangles of the kept surface still turn over after {FLIP_ROUNDS} rounds")
    triangles = surfaces[1].welded()[1]
    rows = _own_patches(torch.cat((rows, _netted(mapped[live]))), triangles, given_base)
    own = _among(rows, triangles, given_base)
    rows = rows[torch.argsort((~own).to(torch.int8), stable=True)]
    used, rows = torch.unique(rows, return_inverse=True)
    return places[used].cpu().numpy(), rows.cpu().numpy(), int(own.sum())


def _among(rows: torch.Tensor, triangles: torch.Tensor, base: int) -> torch.Tensor:
    """Whether each row of corners [N, 3] is one of `triangles` [T, 3] once `base` is taken from its corners (corners
    in any order; a row with a corner below `base` is none)."""
    found = torch.zeros(len(rows), dtype=torch.bool, device=rows.device)
    candidates = (rows >= base).all(1).nonzero().squeeze(1)
    if not len(candidates) or not len(triangles):
        return found
    together = torch.cat((triangles.sort(1).values, (rows[candidates] - base).sort(1).values))
    _, group = torch.unique(together, dim=0, return_inverse=True)
    known = torch.zeros(int(group.max()) + 1, dtype=torch.bool, device=rows.device)
    known[group[:len(triangles)]] = True
    found[candidates] = known[group[len(triangles):]]
    return found


def _own_patches(rows: torch.Tensor, triangles: torch.Tensor, base: int) -> torch.Tensor:
    """The triangles `rows` [N, 3] with the given surface's own (`triangles` [T, 3], rows of its welded vertices,
    which the corners from `base` on are) in the place of others over its vertices, patch by patch: the others, and
    the surface's own that are missing over the same vertices, fall into patches by the edges they share; where a
    patch's two halves have the same border - every edge run the same way as often, or every one the other way (then
    the surface's own are turned over to run as the kept surface does) - they cover the same piece of it, and the
    surface's own take the others' place. So no edge loses its pair: the surface stays closed. A patch whose halves'
    borders differ (one that reaches vertices the merge held back, a pinch) stays as it is."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    over = (rows >= base).all(1)
    others = (over & ~_among(rows, triangles, base)).nonzero().squeeze(1)
    used = torch.zeros(int(triangles.max()) + 1 if len(triangles) else 0, dtype=torch.bool, device=rows.device)
    used[rows[over] - base] = True
    missing = triangles[used[triangles].all(1)] if len(others) else triangles[:0]
    missing = missing[~_among(missing, rows[over] - base, 0)]
    missing = missing[(missing[:, 0] != missing[:, 1]) & (missing[:, 1] != missing[:, 2])
                      & (missing[:, 2] != missing[:, 0])]
    if not len(others) or not len(missing):
        return rows
    nodes = torch.cat((rows[others] - base, missing))
    theirs = torch.arange(len(nodes), device=rows.device) >= len(others)
    # every triangle's three edges as they run: the edge (lower end, higher end), and +1 where it runs upwards
    start, end = nodes.T.reshape(-1), nodes[:, [1, 2, 0]].T.reshape(-1)
    edge = torch.minimum(start, end) * len(used) + torch.maximum(start, end)
    run = torch.where(start < end, 1, -1)
    of = torch.arange(len(nodes), device=rows.device).repeat(3)
    order = torch.argsort(edge)
    beside = (edge[order][1:] == edge[order][:-1]).nonzero().squeeze(1)
    pairs = torch.stack((of[order][beside], of[order][beside + 1])).cpu().numpy()
    count, patch = connected_components(
        coo_matrix((np.ones(pairs.shape[1], dtype=np.int8), pairs), shape=(len(nodes),) * 2), directed=False)
    patch = torch.from_numpy(patch).to(rows.device).long()
    # each patch's border, of either half: per edge, how often it is run upwards less how often downwards
    edges, which = torch.unique(torch.stack((patch[of], edge), 1), dim=0, return_inverse=True)
    border = torch.zeros(2, len(edges), dtype=torch.long, device=rows.device)
    border[0].index_add_(0, which[~theirs[of]], run[~theirs[of]])
    border[1].index_add_(0, which[theirs[of]], run[theirs[of]])
    alike = torch.ones(count, dtype=torch.bool, device=rows.device)
    opposite, bordered = alike.clone(), ~alike
    alike[edges[border[0] != border[1], 0]] = False
    opposite[edges[border[0] != -border[1], 0]] = False
    bordered[edges[border[0] != 0, 0]] = True
    both = torch.zeros(2, count, dtype=torch.bool, device=rows.device)
    both[0, patch[~theirs]] = True
    both[1, patch[theirs]] = True
    same = both.all(0) & bordered & (alike | opposite)
    back = same[patch[theirs]]
    own = missing[back]
    turned = ~alike[patch[theirs]][back]
    own[turned] = own[turned][:, [0, 2, 1]]
    stay = torch.ones(len(rows), dtype=torch.bool, device=rows.device)
    stay[others[same[patch[~theirs]]]] = False
    return torch.cat((rows[stay], own + base))


# Rounds of vertices kept back from merging where a triangle would turn over: holding one back can turn its
# neighbours', so it spreads a ring a round; an Ork's given side settles in 110 rounds (1.7 s on an 8 GB card).
FLIP_ROUNDS = 1024


def _normals(places: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    a, b, c = (places[rows[:, k]] for k in range(3))
    return torch.cross(b - a, c - a, dim=1)


def _netted(rows: torch.Tensor) -> torch.Tensor:
    """Triangles [T, 3] over one corner triple kept once per orientation left once opposite ones cancel."""
    ordered, order = rows.sort(1)
    flips = (order[:, 0] > order[:, 1]).long() + (order[:, 1] > order[:, 2]).long() + (order[:, 0] > order[:, 2]).long()
    sign = 1 - 2 * (flips % 2)                          # +1: the triangle runs as its sorted triple does
    triples, group = torch.unique(ordered, dim=0, return_inverse=True)
    net = torch.zeros(len(triples), dtype=torch.long, device=rows.device).index_add_(0, group, sign)
    times = net.abs()
    kept = torch.repeat_interleave(triples, times, dim=0)
    backwards = torch.repeat_interleave(net < 0, times)
    kept[backwards] = kept[backwards][:, [0, 2, 1]]
    return kept
