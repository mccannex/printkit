"""Printability analysis: overhangs, thin walls, small features, bed contact.

All functions take an object (or name) whose mesh coordinates are in mm with the
print bed at Z=0 (core.to_bed). They return plain dicts, and can paint the problem
faces into a colour attribute for viewing (view.show_attribute()).

    from printkit.bl import analyze, view
    rep = analyze.report("Cat", nozzle=0.4, layer=0.2)
    analyze.mark("Cat", analyze.overhang_faces("Cat"), "pk_overhang"); view.show_attribute("pk_overhang")

Defaults suit a 0.4 mm nozzle FDM printer (Bambu P1S/X1/A1): overhangs steeper than
45 deg from vertical need support; walls under ~0.8 mm (2 perimeters) print weak or not
at all; features under the nozzle width vanish.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

from . import core


def _face_data(o):
    o = core.obj(o)
    v = core.coords(o)
    f = core.faces(o)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = np.linalg.norm(cr, axis=1)
    n = np.divide(cr, ar[:, None], out=np.zeros_like(cr), where=ar[:, None] > 0)
    return v, f, (a + b + c) / 3, n, ar / 2


def overhang_faces(o, angle=45.0, bed_tol=0.2):
    """Indices of downward faces steeper than `angle` deg from vertical (needing support),
    ignoring faces lying on the bed."""
    _, _, cen, n, _ = _face_data(o)
    lim = -math.cos(math.radians(90 - angle))      # n.z below this = overhang
    zmin = core.coords(o)[:, 2].min()
    return np.where((n[:, 2] < lim) & (cen[:, 2] > zmin + bed_tol))[0]


def bed_faces(o, tol=0.05, max_tilt=5.0):
    _, _, cen, n, _ = _face_data(o)
    zmin = core.coords(o)[:, 2].min()
    return np.where((cen[:, 2] < zmin + tol) & (n[:, 2] < -math.cos(math.radians(max_tilt))))[0]


def thin_faces(o, min_wall=0.8, samples=None, seed=0):
    """Faces where the material behind the surface is thinner than min_wall (ray cast
    inward along -normal to the opposite surface). Returns (indices, thickness per index)."""
    o = core.obj(o)
    _, f, cen, n, ar = _face_data(o)
    b = core.bvh(o)
    idx = np.arange(len(f))
    if samples and samples < len(f):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(f), samples, replace=False, p=ar / ar.sum())
    out, th = [], []
    for i in idx:
        if ar[i] <= 0:
            continue
        p = Vector(cen[i] - n[i] * 1e-4)
        hit = b.ray_cast(p, Vector(-n[i]), min_wall * 3)
        if hit[0] is not None:
            d = (hit[0] - p).length
            if d < min_wall:
                out.append(i)
                th.append(d)
    return np.array(out, int), np.array(th)


def clusters(o, face_idx, min_area=0.0):
    """Group face indices into connected patches. Returns list of
    {faces, area_mm2, center, z} sorted by area (largest first)."""
    o = core.obj(o)
    v, f, cen, _, ar = _face_data(o)
    face_idx = np.asarray(face_idx, int)
    if not len(face_idx):
        return []
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for fi in face_idx:
        a, b, c = f[fi]
        ra = find(a)
        for x in (b, c):
            rx = find(x)
            if rx != ra:
                parent[rx] = ra
    groups = {}
    for fi in face_idx:
        groups.setdefault(find(f[fi][0]), []).append(fi)
    out = []
    for g in groups.values():
        g = np.array(g)
        A = float(ar[g].sum())
        if A < min_area:
            continue
        c = (cen[g] * ar[g, None]).sum(0) / max(A, 1e-12)
        out.append({"faces": g, "area_mm2": round(A, 2), "center": [round(float(x), 2) for x in c],
                    "z": round(float(c[2]), 2)})
    out.sort(key=lambda d: -d["area_mm2"])
    return out


def report(o, nozzle=0.4, layer=0.2, overhang_angle=45.0, min_wall=None, thin_samples=20000):
    """One-stop printability report (health + overhangs + thin walls + bed contact)."""
    o = core.obj(o)
    min_wall = min_wall or 2 * nozzle
    _, _, _, _, ar = _face_data(o)
    h = core.health(o)
    oh = overhang_faces(o, overhang_angle)
    bf = bed_faces(o)
    tf, tt = thin_faces(o, min_wall, samples=thin_samples)
    mn, mx = core.bbox(o)
    oh_cl = clusters(o, oh, min_area=0.5)
    th_cl = clusters(o, tf, min_area=0.05)
    rep = {
        "health": h,
        "size_mm": [round(float(x), 2) for x in (mx - mn)],
        "on_bed": abs(float(mn[2])) < 1e-3,
        "bed_contact_mm2": round(float(ar[bf].sum()), 1),
        "overhang_area_mm2": round(float(ar[oh].sum()), 1),
        "overhang_patches": [{k: d[k] for k in ("area_mm2", "center")} for d in oh_cl[:8]],
        "thin_wall_patches": [{k: d[k] for k in ("area_mm2", "center")} for d in th_cl[:8]],
        "thinnest_mm": round(float(tt.min()), 3) if len(tt) else None,
        "layers": int(math.ceil((mx[2] - mn[2]) / layer)),
        "settings": {"nozzle": nozzle, "layer": layer, "overhang_angle": overhang_angle, "min_wall": min_wall},
    }
    warn = []
    if not h["ok"]:
        warn.append("mesh is not a clean single solid (see health)")
    if not rep["on_bed"]:
        warn.append("model is not sitting on Z=0")
    if rep["bed_contact_mm2"] < 20:
        warn.append("small bed contact: consider a flat base, brim or reorienting")
    if rep["overhang_area_mm2"] > 0.5:
        warn.append(f"{rep['overhang_area_mm2']} mm2 of overhang beyond {overhang_angle} deg: supports or reorient")
    if th_cl:
        warn.append(f"walls thinner than {min_wall} mm in {len(th_cl)} place(s), thinnest {rep['thinnest_mm']} mm")
    rep["warnings"] = warn
    return rep


def mark(o, face_idx, name="pk_mark", color=(1.0, 0.15, 0.1, 1.0), base=(0.75, 0.75, 0.75, 1.0)):
    """Paint the given faces into a face colour attribute (for view.show_attribute)."""
    o = core.obj(o)
    me = o.data
    if name in me.color_attributes:
        me.color_attributes.remove(me.color_attributes[name])
    attr = me.color_attributes.new(name, "FLOAT_COLOR", "CORNER")
    cols = np.tile(np.array(base, np.float32), (len(me.polygons), 1))
    cols[np.asarray(face_idx, int)] = color
    loop_face = np.empty(len(me.loops), np.int64)
    for p in me.polygons:
        loop_face[p.loop_start:p.loop_start + p.loop_total] = p.index
    attr.data.foreach_set("color", cols[loop_face].ravel())
    me.color_attributes.active_color = attr
    return attr


def section_area(o, z):
    """Cross-section area (mm2) at height z: ray-parity sampling, 0.1 mm grid. Useful to
    spot weak necks (e.g. thin stalks) and to choose cut heights."""
    o = core.obj(o)
    b = core.bvh(o)
    mn, mx = core.bbox(o)
    step = 0.1 if (mx[0] - mn[0]) * (mx[1] - mn[1]) < 4000 else 0.25
    xs = np.arange(mn[0], mx[0], step)
    area = 0.0
    for x in xs:
        # walk a line along Y at height z counting inside segments
        p = Vector((x, mn[1] - 1, z))
        d = Vector((0, 1, 0))
        hits = []
        while True:
            h = b.ray_cast(p, d)
            if h[0] is None:
                break
            hits.append(h[0].y)
            p = h[0] + d * 1e-4
        for i in range(0, len(hits) - 1, 2):
            area += (hits[i + 1] - hits[i]) * step
    return area
