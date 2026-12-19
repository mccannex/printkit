"""Printability checks on plain numpy meshes (no Blender needed).

``health(v, t)`` reports what matters before slicing: watertightness (every edge
shared by exactly two triangles), separate shells, degenerate triangles, unused
vertices, signed volume, and size. Self-intersection testing needs a BVH, so it
lives in the Blender version (printkit.bl.core.health).
"""
from __future__ import annotations

import numpy as np


def edge_counts(t: np.ndarray, n_verts: int):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    key = e[:, 0].astype(np.int64) * n_verts + e[:, 1]
    _, counts = np.unique(key, return_counts=True)
    return counts


def shells(t: np.ndarray, n_verts: int) -> int:
    """Number of connected pieces (vertex-connected), via vectorised union-find."""
    parent = np.arange(n_verts)

    def root(x):
        while True:
            p = parent[x]
            if np.all(p == x):
                return x
            parent[x] = parent[p]
            x = parent[x]

    for _ in range(10000):
        changed = False
        for a, b in ((0, 1), (1, 2)):
            ra, rb = root(t[:, a]), root(t[:, b])
            diff = ra != rb
            if diff.any():
                changed = True
                lo, hi = np.minimum(ra[diff], rb[diff]), np.maximum(ra[diff], rb[diff])
                parent[hi] = lo
        if not changed:
            break
    r = root(np.arange(n_verts))
    used = np.unique(t)
    return len(np.unique(r[used]))


def volume(v: np.ndarray, t: np.ndarray) -> float:
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def health(v: np.ndarray, t: np.ndarray) -> dict:
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    c = edge_counts(t, len(v))
    a, b, cc = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, cc - a), axis=1)
    vol = volume(v, t)
    return {
        "triangles": int(len(t)),
        "vertices": int(len(v)),
        "size_mm": [round(float(x), 3) for x in (v.max(0) - v.min(0))] if len(v) else [0, 0, 0],
        "min_mm": [round(float(x), 3) for x in v.min(0)] if len(v) else [0, 0, 0],
        "open_edges": int((c == 1).sum()),
        "nonmanifold_edges": int((c > 2).sum()),
        "watertight": bool((c == 2).all()),
        "shells": shells(t, len(v)),
        "degenerate_triangles": int((area2 < 1e-12).sum()),
        "unused_vertices": int(len(v) - len(np.unique(t))),
        "volume_cm3": round(abs(vol) / 1000.0, 3),
        "inside_out": bool(vol < 0),
    }


def format_report(h: dict) -> str:
    # a handful of zero-area slivers (float32 STL rounding) is harmless; slicers drop them
    ok = h["watertight"] and h["shells"] == 1 and not h["inside_out"] and h["degenerate_triangles"] <= 10
    lines = [
        f"  size      {h['size_mm'][0]:.2f} x {h['size_mm'][1]:.2f} x {h['size_mm'][2]:.2f} mm   (min z {h['min_mm'][2]:.3f})",
        f"  triangles {h['triangles']:,}   volume {h['volume_cm3']} cm3",
        f"  watertight {'yes' if h['watertight'] else 'NO'} (open {h['open_edges']}, non-manifold {h['nonmanifold_edges']})"
        f"   shells {h['shells']}   degenerate {h['degenerate_triangles']}"
        f"   {'INSIDE-OUT' if h['inside_out'] else ''}",
        f"  verdict   {'OK to slice' if ok else 'needs attention'}",
    ]
    return "\n".join(lines)
