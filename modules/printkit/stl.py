"""Binary/ASCII STL reading and writing, plus binary PLY export (numpy only)."""
from __future__ import annotations

import struct

import numpy as np


def read_stl(path: str, weld: bool = True, decimals: int = 5):
    """Read an STL. Returns (vertices (N,3), triangles (M,3)).

    With ``weld`` (default) coincident corners are merged so the mesh has shared
    vertices and can be checked for watertightness.
    """
    with open(path, "rb") as f:
        data = f.read()
    tri = None
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if 84 + n * 50 == len(data):
            rec = np.frombuffer(data[84:84 + n * 50],
                                dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            tri = rec["v"].astype(np.float64)
    if tri is None:  # ASCII
        txt = data.decode("utf-8", "replace")
        vals = np.array([l.split()[1:4] for l in txt.splitlines() if l.strip().startswith("vertex")], dtype=float)
        tri = vals.reshape(-1, 3, 3)
    flat = tri.reshape(-1, 3)
    if not weld:
        return flat, np.arange(len(flat)).reshape(-1, 3)
    uniq, inv = np.unique(np.round(flat, decimals), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3).astype(np.int64)


def write_stl(path: str, vertices: np.ndarray, triangles: np.ndarray, header: bytes = b"printkit") -> None:
    """Write a binary STL (units are whatever the vertices are in; slicers assume mm)."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    nrm = np.cross(b - a, c - a)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = nrm
    rec["v"] = np.stack([a, b, c], 1)
    with open(path, "wb") as f:
        f.write(header[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(t)))
        f.write(rec.tobytes())


def write_ply(path: str, vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Write an indexed binary PLY (fast to import into Blender, keeps shared vertices)."""
    v = np.asarray(vertices, dtype="<f4")
    t = np.asarray(triangles, dtype="<i4")
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           f"element face {len(t)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    fa = np.zeros(len(t), dtype=[("n", "u1"), ("i", "<i4", 3)])
    fa["n"] = 3
    fa["i"] = t
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(v.tobytes())
        f.write(fa.tobytes())
