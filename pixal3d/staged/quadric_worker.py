"""pyfqmr's reductions for refine.reduced, in a process of their own: pyfqmr keeps its tables (about 360 bytes a face)
in globals that outlive every reduction, so in the engine's process they would stay - half a gigabyte after a
refinement - and here they go with the process. It reads requests from stdin until it closes: a target, the points
(float64 [N, 3]) and the faces (int64 [F, 3]); each is answered with the reduced points and faces. Run as a script
(python -I quadric_worker.py), it imports nothing of the engine; refine.py imports it for `send` and `receive`, and
for `quadric` where the reductions run in the engine's process after all."""

from __future__ import annotations

import json
import sys
from typing import BinaryIO

import numpy as np


def send(stream: BinaryIO, array: np.ndarray) -> None:
    """One array: a line of its dtype and shape, then its bytes."""
    array = np.ascontiguousarray(array)
    stream.write((json.dumps([array.dtype.str, list(array.shape)]) + "\n").encode("ascii"))
    stream.write(memoryview(array).cast("B"))


def receive(stream: BinaryIO) -> np.ndarray | None:
    """The next array `send` wrote, or None where the stream has ended."""
    line = stream.readline()
    if not line:
        return None
    dtype, shape = json.loads(line)
    array = np.empty(shape, dtype=np.dtype(dtype))
    view, done = memoryview(array).cast("B"), 0
    while done < len(view):
        count = stream.readinto(view[done:])
        if not count:
            raise EOFError("the stream ended inside an array")
        done += count
    return array


def quadric(vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """pyfqmr's reduction to about `target` faces, its open borders held - in the process that calls it, where its
    tables stay."""
    import pyfqmr

    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64))
    simplifier.simplify_mesh(target_count=target, aggressiveness=5, preserve_border=True, verbose=False)
    fewer_vertices, fewer_faces, _ = simplifier.getMesh()
    return (np.ascontiguousarray(fewer_vertices, dtype=np.float64),
            np.ascontiguousarray(fewer_faces, dtype=np.int64))


def main() -> None:
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    while (target := receive(source)) is not None:
        for array in quadric(receive(source), receive(source), int(target[0])):
            send(sink, array)
        sink.flush()


if __name__ == "__main__":
    main()
