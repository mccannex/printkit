"""Orientation and bed contact: auto-orient, lay a face flat, flatten the bottom, add a base.

    from printkit.bl import orient
    best = orient.suggest("Part")              # ranked candidate orientations
    orient.apply("Part", best[0]["rotation"])  # rotate + put on bed
    orient.lay_flat("Part", direction=(0, 0, -1))
    orient.flatten_bottom("Figure", depth=0.4) # slice a flat foot for adhesion
    orient.add_base("Figure", shape="round", thickness=2, margin=2)
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import analyze, core, fillet


def _hull_normals(o, min_area_frac=0.002, max_candidates=40):
    """Candidate 'down' directions: normals of large convex-hull faces + the 6 axes."""
    o = core.obj(o)
    bm = bmesh.new()
    for p in core.coords(o):
        bm.verts.new(p)
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:])
    faces = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]
    tot = sum(f.calc_area() for f in faces) or 1
    # merge coplanar hull faces by normal
    groups = []
    for f in faces:
        f.normal_update()
        n, a = f.normal.copy(), f.calc_area()
        for g in groups:
            if g[0].dot(n) > 0.9995:
                g[1] += a
                break
        else:
            groups.append([n, a])
    bm.free()
    groups = [g for g in groups if g[1] / tot >= min_area_frac]
    groups.sort(key=lambda g: -g[1])
    cands = [tuple(g[0]) for g in groups[:max_candidates]]
    for ax in ((0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        if all(Vector(ax).dot(Vector(c)) < 0.9995 for c in cands):
            cands.append(ax)
    return cands, {tuple(g[0]): g[1] for g in groups}


def _rotation_to_down(direction):
    return Vector(direction).normalized().rotation_difference(Vector((0, 0, -1)))


def score(o, rotation, overhang_angle=45.0):
    """Evaluate one orientation (quaternion) without changing the object."""
    o = core.obj(o)
    v, f, cen, n, ar = analyze._face_data(o)
    R = np.array(rotation.to_matrix())
    vr = v @ R.T
    nr = n @ R.T
    cr = cen @ R.T
    zmin = vr[:, 2].min()
    lim = -math.cos(math.radians(90 - overhang_angle))
    oh = (nr[:, 2] < lim) & (cr[:, 2] > zmin + 0.2)
    bed = (cr[:, 2] < zmin + 0.05) & (nr[:, 2] < -0.996)
    oh_area = float(ar[oh].sum())
    support_vol = float((ar[oh] * -nr[oh, 2] * (cr[oh, 2] - zmin)).sum())  # projected area x height
    height = float(vr[:, 2].max() - zmin)
    return {"overhang_mm2": round(oh_area, 1), "support_mm3": round(support_vol, 1),
            "bed_mm2": round(float(ar[bed].sum()), 1), "height_mm": round(height, 2)}


def suggest(o, overhang_angle=45.0, weights=(1.0, 0.05, -2.0, 0.5), top=5):
    """Rank orientations by support volume, overhang area, bed contact and height.

    weights = (support_mm3 per 10, overhang_mm2, bed_mm2, height_mm) -- lower score is better.
    Strength along layer lines is NOT considered: for functional parts check that loads
    don't pull layers apart, and keep thin features (pins, loops) standing upright.
    """
    cands, _ = _hull_normals(o)
    out = []
    for d in cands:
        q = _rotation_to_down(d)
        s = score(o, q, overhang_angle)
        s["score"] = round(weights[0] * s["support_mm3"] / 10 + weights[1] * s["overhang_mm2"]
                           + weights[2] * s["bed_mm2"] + weights[3] * s["height_mm"], 2)
        s["down"] = [round(x, 3) for x in d]
        s["rotation"] = q
        out.append(s)
    out.sort(key=lambda s: s["score"])
    return out[:top]


def apply(objects, rotation, reference=None):
    """Rotate objects (about the reference's centre) and put the reference on the bed."""
    ol = core.objs(objects)
    ref = core.obj(reference) if reference else ol[0]
    mn, mx = core.bbox(ref)
    c = Vector((mn + mx) / 2)
    core.transform(ol, Matrix.Translation(c) @ rotation.to_matrix().to_4x4() @ Matrix.Translation(-c))
    core.to_bed(ol, ref)


def lay_flat(objects, direction=None, face_index=None, reference=None):
    """Make a direction (or a face's normal) point straight down, then put on the bed."""
    ol = core.objs(objects)
    ref = core.obj(reference) if reference else ol[0]
    if face_index is not None:
        direction = tuple(ref.data.polygons[face_index].normal)
    apply(ol, _rotation_to_down(direction), ref)


def rotate(objects, axis, angle_deg, reference=None, to_bed=True):
    ol = core.objs(objects)
    ref = core.obj(reference) if reference else ol[0]
    mn, mx = core.bbox(ref)
    c = Vector((mn + mx) / 2)
    R = Matrix.Rotation(math.radians(angle_deg), 4, Vector(axis))
    core.transform(ol, Matrix.Translation(c) @ R @ Matrix.Translation(-c))
    if to_bed:
        core.to_bed(ol, ref, center_xy=False)


def flatten_bottom(o, depth=0.4):
    """Slice `depth` mm off the bottom so it sits on a flat, closed foot.
    Works on closed meshes via an exact boolean (no ragged edges)."""
    o = core.obj(o)
    mn, mx = core.bbox(o)
    pad = 5 + float(max(mx - mn))
    cutter = _box("_pk_flatten", (mn[0] - pad, mn[1] - pad, mn[2] - pad), (mx[0] + pad, mx[1] + pad, mn[2] + depth))
    try:
        fillet.boolean(o, cutter, "DIFFERENCE")
    finally:
        core._remove(cutter)
    core.to_bed(o, center_xy=False)
    return {"bed_contact_mm2": analyze.report(o, thin_samples=1)["bed_contact_mm2"]}


def _box(name, lo, hi):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    lo, hi = np.array(lo, float), np.array(hi, float)
    for v in bm.verts:
        v.co = Vector(lo + (np.array(v.co) + 0.5) * (hi - lo))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def add_base(o, shape="round", thickness=2.0, margin=2.0, sink=0.6, chamfer=0.6, segments=128,
             fillet_radius=0.0):
    """Add a display base / stand under the model (union).

    shape: "round" (circle around the footprint), "oval" (ellipse fitting the footprint
    bounding box), "rect" (rounded rectangle). The model is lifted by thickness and sunk
    `sink` mm into the base so they fuse. The base's top edge gets a chamfer.
    """
    o = core.obj(o)
    core.to_bed(o, center_xy=False)
    v = core.coords(o)
    foot = v[v[:, 2] < 1.0][:, :2]
    if not len(foot):
        foot = v[:, :2]
    c2 = (foot.min(0) + foot.max(0)) / 2
    half = (foot.max(0) - foot.min(0)) / 2 + margin
    if shape == "round":
        half = np.array([np.linalg.norm(foot - c2, axis=1).max() + margin] * 2)
    bm = bmesh.new()
    th = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    if shape == "rect":
        rr = min(3.0, *half)
        pts = []
        for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            cx, cy = sx * (half[0] - rr), sy * (half[1] - rr)
            for t in np.linspace(k * np.pi / 2, (k + 1) * np.pi / 2, segments // 4, endpoint=False):
                pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t)))
        pts = np.array(pts)
    else:
        pts = np.stack([half[0] * np.cos(th), half[1] * np.sin(th)], 1)
    ch = min(chamfer, thickness * 0.5)
    rings = [(pts, 0.0), (pts, thickness - ch), (pts * (1 - ch / max(half.min(), 1e-6)), thickness)]
    vrings = [[bm.verts.new((c2[0] + x, c2[1] + y, z)) for x, y in P] for P, z in rings]
    for a in range(len(pts)):
        b2 = (a + 1) % len(pts)
        for i in range(2):
            bm.faces.new((vrings[i][a], vrings[i][b2], vrings[i + 1][b2], vrings[i + 1][a]))
    bm.faces.new(list(reversed(vrings[0])))
    bm.faces.new(vrings[2])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("_pk_base")
    bm.to_mesh(me)
    bm.free()
    base = bpy.data.objects.new(o.name + "_Base", me)
    bpy.context.scene.collection.objects.link(base)
    core.transform(o, Matrix.Translation((0, 0, thickness - sink)))
    rep = fillet.union_fillet(o, base, radius=fillet_radius, keep_tool=False)
    core.to_bed(o, center_xy=False)
    rep["base"] = {"shape": shape, "size_mm": [round(float(x) * 2, 2) for x in half], "thickness": thickness}
    return rep
