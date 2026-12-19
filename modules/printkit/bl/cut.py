"""Split a model into printable parts with alignment pins.

    from printkit.bl import cut
    res = cut.split("Statue", plane_co=(0, 0, 60), plane_no=(0, 0, 1), pins=2)
    # -> res["parts"] = [lower, upper], res["pins"] = [pin objects to print separately]
    res = cut.split_to_fit("Statue", bed=(256, 256, 256))     # P1S build volume

Pins: holes go into BOTH halves and separate dowel pins are printed lying down
(strongest, no fragile printed-on pegs). Use style="peg" to print the pegs onto
the lower part instead (no loose parts, weaker).
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import core, fillet


def _plane_frame(no):
    n = Vector(no).normalized()
    t = Vector((1, 0, 0)) if abs(n.x) < 0.9 else Vector((0, 1, 0))
    u = n.cross(t).normalized()
    v = n.cross(u).normalized()
    return n, u, v


def _halfspace_box(name, co, no, size):
    """Big box covering the +normal side of the plane."""
    n, u, v = _plane_frame(no)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    M = Matrix((u.to_tuple() + (0,), v.to_tuple() + (0,), n.to_tuple() + (0,), (0, 0, 0, 1))).transposed()
    for vert in bm.verts:
        x, y, z = vert.co
        vert.co = (M @ Vector((x * size, y * size, (z + 0.5) * size, 1))).to_3d() + Vector(co)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _cylinder(name, base, axis, r, length, seg=48, chamfer=0.0):
    """Closed cylinder from base along axis (optional chamfer on both ends)."""
    n, u, v = _plane_frame(axis)
    base = Vector(base)
    bm = bmesh.new()
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    profile = [(0.0, r - chamfer), (chamfer, r), (length - chamfer, r), (length, r - chamfer)] if chamfer else \
        [(0.0, r), (length, r)]
    rings = [[bm.verts.new(base + n * z + (u * math.cos(t) + v * math.sin(t)) * rr) for t in th]
             for z, rr in profile]
    for i in range(len(rings) - 1):
        for a in range(seg):
            b = (a + 1) % seg
            bm.faces.new((rings[i][a], rings[i][b], rings[i + 1][b], rings[i + 1][a]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def pin_sites(o, plane_co, plane_no, count=2, pin_d=3.0, wall=1.6, step=0.5):
    """Points on the cut plane deep inside the solid, spread apart (farthest-point pick).
    Each site keeps >= pin_d/2 + wall of material around the pin."""
    o = core.obj(o)
    b = core.bvh(o)
    n, u, v = _plane_frame(plane_no)
    co = Vector(plane_co)
    mn, mx = core.bbox(o)
    R = float(np.linalg.norm(mx - mn))
    need = pin_d / 2 + wall
    cands = []
    for x in np.arange(-R / 2, R / 2, step):
        for y in np.arange(-R / 2, R / 2, step):
            p = co + u * x + v * y
            if fillet.is_inside(b, p):
                d = b.find_nearest(p)[3]
                if d >= need:
                    cands.append((np.array(p), d))
    if not cands:
        return []
    pts = np.array([c[0] for c in cands])
    depth = np.array([c[1] for c in cands])
    chosen = [int(np.argmax(depth))]
    while len(chosen) < count:
        dist = np.min(np.linalg.norm(pts[:, None] - pts[chosen][None], axis=2), axis=1)
        if dist.max() < 2 * need:
            break
        chosen.append(int(np.argmax(dist)))
    return [tuple(pts[i]) for i in chosen]


def split(o, plane_co, plane_no=(0, 0, 1), pins=2, pin_d=3.0, pin_len=8.0, clearance=0.15,
          style="dowel", keep_original=True):
    """Cut a closed mesh by a plane into two closed parts, with alignment pins.

    plane_no points from the first part ("A", kept below) to the second ("B").
    style "dowel": holes of pin_len/2 + 0.5 in both parts, separate pins of pin_d with
    `clearance` per side on the holes; "peg": pegs fused onto A, holes in B; "none".
    Returns {"parts": [A, B], "pins": [...], "sites": [...]}.
    """
    o = core.obj(o)
    if keep_original:
        core.backup(o, "precut")
    mn, mx = core.bbox(o)
    size = float(np.linalg.norm(mx - mn)) * 3 + 10
    sites = pin_sites(o, plane_co, plane_no, pins, pin_d) if pins and style != "none" else []
    B = core.duplicate(o, o.name + "_B")
    A = o
    A.name = o.name + "_A" if not o.name.endswith("_A") else o.name
    box = _halfspace_box("_pk_half", plane_co, plane_no, size)
    try:
        fillet.boolean(A, box, "DIFFERENCE")
        fillet.boolean(B, box, "INTERSECT")
    finally:
        core._remove(box)
    n = Vector(plane_no).normalized()
    pin_objs = []
    hole_r = pin_d / 2 + clearance
    hole_depth = pin_len / 2 + 0.5
    for i, s in enumerate(sites):
        s = Vector(s)
        if style == "dowel":
            for part, sign in ((A, -1), (B, 1)):
                c = _cylinder("_pk_hole", s - n * 0.01 * sign, n * sign, hole_r, hole_depth, chamfer=0.0)
                fillet.boolean(part, c, "DIFFERENCE")
                core._remove(c)
            pin = _cylinder(f"{o.name}_Pin{i + 1}", (0, 0, 0), (1, 0, 0), pin_d / 2, pin_len, chamfer=0.4)
            # lay the pin flat on the bed beside the parts for printing
            core.transform(pin, Matrix.Translation((mx[0] + 5, mn[1] + i * (pin_d + 3), pin_d / 2)))
            pin_objs.append(pin)
        elif style == "peg":
            peg = _cylinder("_pk_peg", s - n * 1.0, n, pin_d / 2, pin_len / 2 + 1.0, chamfer=0.4)
            fillet.boolean(A, peg, "UNION")
            core._remove(peg)
            c = _cylinder("_pk_hole", s - n * 0.01, n, hole_r, pin_len / 2 + 0.5)
            fillet.boolean(B, c, "DIFFERENCE")
            core._remove(c)
    return {"parts": [A, B], "pins": pin_objs, "sites": [tuple(round(x, 2) for x in s) for s in sites],
            "health": [core.health(A, False), core.health(B, False)]}


def split_to_fit(o, bed=(256.0, 256.0, 256.0), axis=2, margin=5.0, **kw):
    """Cut along one axis into equal slabs until every slab fits the build volume.
    Returns the list of parts (bottom to top) and their pins."""
    o = core.obj(o)
    mn, mx = core.bbox(o)
    length = float(mx[axis] - mn[axis])
    limit = bed[axis] - margin
    k = max(1, math.ceil(length / limit))
    parts, pins = [o], []
    cur = o
    no = [0, 0, 0]
    no[axis] = 1
    for i in range(1, k):
        co = [0.0, 0.0, 0.0]
        co[axis] = float(mn[axis] + length * i / k)
        res = split(cur, co, no, keep_original=(i == 1), **kw)
        parts[-1:] = res["parts"]
        pins += res["pins"]
        cur = res["parts"][1]
    return {"parts": parts, "pins": pins, "slabs": k}
