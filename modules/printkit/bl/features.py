"""Geometry features: keyring loops and rigid bends of protruding parts.

Keyring loop (donut, elliptical cross-section, fused + filleted):

    from printkit.bl import features
    rep = features.add_loop("Cat", center=(0, -11.1, 46.4), hole_d=3.42, outer_d=12.8,
                            depth=5.0, tilt_deg=15, fillet_radius=0.85)

Rigid bend (tail / limb / horn tip anchored back into the body, thickness unchanged):

    part = features.select_part("Cat", seed=(0, 19.8, 8), plane_point=(0, 0, 5), plane_normal=(0, 0, 1))
    features.rigid_bend("Cat", part, pivot=(0, 16.59, 5), angle_deg=13, axis=(1, 0, 0), ramp=2.0)
    fillet.self_union_fillet("Cat", part, near=features.contact_point("Cat", part), radius=0.6)

Lesson: shifting a tip with a falloff stretches the middle of the part (it bulged);
rotating the whole part about its base keeps every cross-section the same shape.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import core, fillet


# ----------------------------------------------------------------------------- donut / loop
def make_donut(name, center, hole_d, outer_d, depth, axis=(0, 1, 0), tilt_deg=0.0,
               tilt_axis=(1, 0, 0), seg=160, pseg=48, collection=None):
    """Closed torus with an elliptical cross-section.

    center   ring centre (middle of its depth), mm
    hole_d   inner (hole) diameter; outer_d outer diameter; depth = thickness along the axis
    axis     direction the hole faces (default Y = front/back)
    tilt     rotation about tilt_axis after orienting (positive X-tilt leans the top toward -Y)
    """
    R_in, R_out = hole_d / 2, outer_d / 2
    rc, a, b = (R_in + R_out) / 2, (R_out - R_in) / 2, depth / 2
    prof = [(rc + a * math.cos(2 * math.pi * i / pseg), b * math.sin(2 * math.pi * i / pseg)) for i in range(pseg)]
    bm = bmesh.new()
    rings = []
    for j in range(seg):
        t = 2 * math.pi * j / seg
        rings.append([bm.verts.new((r * math.cos(t), y, r * math.sin(t))) for r, y in prof])
    for j in range(seg):
        A, B = rings[j], rings[(j + 1) % seg]
        for i in range(pseg):
            bm.faces.new((A[i], A[(i + 1) % pseg], B[(i + 1) % pseg], B[i]))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    align = Vector((0, 1, 0)).rotation_difference(Vector(axis).normalized()).to_matrix().to_4x4()
    tilt = Matrix.Rotation(math.radians(tilt_deg), 4, Vector(tilt_axis))
    me.transform(Matrix.Translation(Vector(center)) @ tilt @ align)
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def add_loop(target, center, hole_d=3.3, outer_d=12.3, depth=4.8, axis=(0, 1, 0), tilt_deg=0.0,
             fillet_radius=0.8, keep_tool_in_backup=True):
    """Fuse a donut keyring loop into `target` and fillet the joint.

    Place the loop so it intersects whatever it should brace (e.g. antenna balls) and
    sinks ~1 mm into the body. Check the result with view.closeup().
    """
    target = core.obj(target)
    loop = make_donut(target.name + "_Loop", center, hole_d, outer_d, depth, axis, tilt_deg)
    rep = fillet.union_fillet(target, loop, radius=fillet_radius)
    if keep_tool_in_backup:
        core.backup(loop)
    else:
        core._remove(loop)
    rep["loop"] = {"hole_d": hole_d, "outer_d": outer_d, "band": (outer_d - hole_d) / 2,
                   "depth": depth, "tilt_deg": tilt_deg, "center": tuple(center)}
    return rep


# ----------------------------------------------------------------------------- rigid bend
def select_part(o, seed, plane_point, plane_normal, max_fraction=0.3):
    """Vertex indices of the part that contains `seed`, cut off by a plane.

    Faces entirely on the +normal side of the plane are grouped into connected pieces;
    the piece containing the vertex nearest to `seed` is returned. Choose the plane so
    it separates the part from the body (just above where a tail leaves the body),
    and a seed point clearly on the part (e.g. its outermost point).
    """
    o = core.obj(o)
    v = core.coords(o)
    f = core.faces(o)
    pp, pn = np.array(plane_point, float), np.array(plane_normal, float)
    pn /= np.linalg.norm(pn)
    side = (v - pp) @ pn > 0
    fs = f[side[f].all(1)]
    parent = np.arange(len(v))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in fs:
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    cand = np.unique(fs)
    s = cand[np.argmin(np.linalg.norm(v[cand] - np.array(seed), axis=1))]
    r = find(s)
    part = np.array([i for i in cand if find(i) == r])
    if len(part) > max_fraction * len(v):
        raise RuntimeError(f"selected part is {len(part)}/{len(v)} verts - the plane does not separate it from the body")
    return part


def rigid_bend(o, part, pivot, angle_deg, axis=(1, 0, 0), plane_point=None, plane_normal=(0, 0, 1), ramp=2.0):
    """Rotate `part` (vertex indices) about an axis through `pivot` by angle_deg.

    The first `ramp` mm above the cut plane (default: through the pivot) ease from 0 to
    the full angle, so the part bends smoothly where it leaves the body.
    Positive angle about +X moves points above the pivot toward -Y.
    Returns {"moved_max": mm, "part_verts": n}. Follow with fillet.self_union_fillet().
    """
    o = core.obj(o)
    v = core.coords(o)
    part = np.asarray(part)
    P = v[part]
    pv = np.array(pivot, float)
    pp = np.array(plane_point if plane_point is not None else pivot, float)
    pn = np.array(plane_normal, float)
    pn /= np.linalg.norm(pn)
    g = np.clip(((P - pp) @ pn) / ramp, 0, 1)
    g = g * g * (3 - 2 * g)
    ax = Vector(axis).normalized()
    out = P.copy()
    for i in range(len(P)):
        R = Matrix.Rotation(math.radians(angle_deg) * g[i], 3, ax)
        out[i] = pv + np.array(R @ Vector(P[i] - pv))
    v2 = v.copy()
    v2[part] = out
    core.set_coords(o, v2)
    return {"part_verts": int(len(part)), "moved_max": round(float(np.linalg.norm(out - P, axis=1).max()), 3)}


def contact_point(o, part):
    """Centre of where the (bent) part penetrates the rest of the mesh, or None."""
    o = core.obj(o)
    v = core.coords(o)
    f = core.faces(o)
    mask = np.zeros(len(v), bool)
    mask[np.asarray(part)] = True
    rest = f[~mask[f].all(1)]
    b = BVHTree.FromPolygons([Vector(x) for x in v], [tuple(x) for x in rest])
    pen = []
    for i in np.asarray(part):
        loc, nrm, _, d = b.find_nearest(Vector(v[i]))
        if loc is not None and (Vector(v[i]) - loc).dot(nrm) < 0 and d < 3.0:
            pen.append(v[i])
    return tuple(np.mean(pen, axis=0)) if pen else None


def gaps_along(o, x=0.0, zs=None, direction=(0, -1, 0), start_y=100.0):
    """Ray probe used to find small gaps between a part and the body: for each z,
    list where a ray along `direction` crosses the surface (in/out alternating)."""
    b = core.bvh(o)
    zs = zs if zs is not None else np.arange(0, 20, 1.0)
    d = Vector(direction).normalized()
    out = {}
    for z in zs:
        p = Vector((x, start_y, z))
        hits = []
        while len(hits) < 12:
            h = b.ray_cast(p, d)
            if h[0] is None:
                break
            hits.append(round(h[0].y, 2))
            p = h[0] + d * 1e-3
        out[float(z)] = hits
    return out
