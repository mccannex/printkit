"""Turn painted colour regions into separate print-in-place inserts + glue sockets.

Built for eyes/badges/buttons: roughly star-shaped regions (every edge point visible
from the region centre). Each insert is built directly as one clean heightfield mesh
(no boolean on the insert, so no ragged edges or rim flashing):

  * middle: the real surface (relief such as highlight bumps kept), moved back `recess`
  * outer `band` mm: the region's own fitted dome carried to the edge, so the steep rim
    wall around the region is never picked up (that was the "flashing" problem)
  * front edge rounded by `round_r`; flat back; `chamfer` on the back edge
  * socket = outline grown by `clearance`, floor `glue` mm behind the insert back,
    with optional 45-degree roof relief so it prints upright without sagging

    from printkit.bl import inserts
    res = inserts.make_inserts("Cat", source="Cat_Original", state=4, relief_states=(3,))
    inserts.print_layout(res["inserts"])           # flat copies, back on Z=0

`source` is a mesh carrying the 'paint' face attribute (core.import_3mf adds it) and must
be in the same space as `target` (keep them aligned with core.fit_height([a, b], ...)),
or pass source_matrix mapping source coords -> target coords.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import core, fillet


# ----------------------------------------------------------------------------- regions
def paint_regions(source, state, min_faces=30, source_matrix=None):
    """Connected groups of faces painted with `state`. Returns list of dicts
    {verts (N,3) in target space, area, centroid, normal} sorted by x (left to right)."""
    src = core.obj(source)
    me = src.data
    attr = me.attributes.get("paint")
    if attr is None:
        raise ValueError(f"{src.name} has no 'paint' attribute (import it with core.import_3mf)")
    p = np.empty(len(me.polygons), np.int32)
    attr.data.foreach_get("value", p)
    v = core.coords(src)
    f = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", f)
    f = f.reshape(-1, 3)
    if source_matrix is not None:
        M = np.array(source_matrix, float)
        v = v @ M[:3, :3].T + M[:3, 3]
    sel = np.where(p == state)[0]
    if not len(sel):
        return []
    in_other = np.zeros(len(v), bool)
    in_other[f[p != state].ravel()] = True
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in f[sel]:
        ra = find(a)
        for x in (b, c):
            rx = find(x)
            if rx != ra:
                parent[rx] = ra
    groups = {}
    for fi in sel:
        groups.setdefault(find(f[fi][0]), []).append(fi)
    out = []
    for fis in groups.values():
        if len(fis) < min_faces:
            continue
        ff = f[fis]
        a, b, c = v[ff[:, 0]], v[ff[:, 1]], v[ff[:, 2]]
        cr = np.cross(b - a, c - a)
        ar = np.linalg.norm(cr, axis=1) / 2
        n = cr.sum(0)
        n /= np.linalg.norm(n)
        cen = ((a + b + c) / 3 * ar[:, None]).sum(0) / ar.sum()
        rv = np.unique(ff)
        bnd = rv[in_other[rv]]
        out.append({"verts": v[rv], "boundary": v[bnd] if len(bnd) >= 8 else v[rv], "area": float(ar.sum()), "centroid": cen, "normal": n,
                    "faces": len(fis)})
    out.sort(key=lambda r: r["centroid"][0])
    return out


def _frame(n, up=(0, 0, 1)):
    n = np.asarray(n, float)
    upv = np.asarray(up, float) - np.dot(up, n) * n
    if np.linalg.norm(upv) < 1e-6:
        upv = np.array([0, 1.0, 0]) - n[1] * n
    vv = upv / np.linalg.norm(upv)
    uu = np.cross(vv, n)
    return uu, vv


def _outline(pts2, nb=240, smooth=3):
    """Polar outline radius per angle bin (max radius), gaps interpolated, lightly smoothed."""
    ang = np.mod(np.arctan2(pts2[:, 1], pts2[:, 0]), 2 * np.pi)
    rad = np.linalg.norm(pts2, axis=1)
    bins = (ang / (2 * np.pi) * nb).astype(int) % nb
    r = np.full(nb, np.nan)
    for b in range(nb):
        m = bins == b
        if m.any():
            r[b] = rad[m].max()
    ok = ~np.isnan(r)
    idx = np.arange(nb)
    r = np.interp(idx, idx[ok], r[ok], period=nb)
    if smooth:
        k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        r = np.convolve(np.r_[r[-smooth:], r, r[:smooth]], k, "valid")
    return r


def _offset2d(P, d):
    """Offset a closed CCW 2D polyline by d along its outward normals."""
    t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return P + d * nrm, nrm


def _dome_fit(x, y, h, iters=4):
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        coef = np.linalg.lstsq(A[keep], h[keep], rcond=None)[0]
        res = h - A @ coef
        rms = np.sqrt((res[keep] ** 2).mean())
        keep = np.abs(res) < max(0.03, 2.5 * rms)
    return coef, float(np.sqrt((res[keep] ** 2).mean()))


def _dome(coef, x, y):
    return coef[0] + coef[1] * x + coef[2] * y + coef[3] * x * x + coef[4] * x * y + coef[5] * y * y


# ----------------------------------------------------------------------------- build one
def build_insert(name, target_bvh, region, relief_pts=None, recess=0.3, min_t=1.2, chamfer=0.3,
                 band=0.5, round_r=0.2, nb=480, nin=140, up=(0, 0, 1), collection=None):
    c = np.asarray(region["centroid"], float)
    n = np.asarray(region["normal"], float)
    uu, vv = _frame(n, up)
    rel = region.get("boundary", region["verts"]) - c
    # bins: about 2 boundary points per bin, so sparse meshes don't give a jagged outline
    nb_est = int(np.clip(len(rel) // 2, 24, 240))
    r = _outline(np.stack([rel @ uu, rel @ vv], 1), nb=nb_est, smooth=max(1, nb_est // 60))
    r = np.interp(np.arange(240) * nb_est / 240, np.arange(nb_est), r, period=nb_est)
    r = np.interp(np.arange(nb) * 240 / nb, np.arange(240), r, period=240)
    th = np.arange(nb) * 2 * np.pi / nb
    cs, sn = np.cos(th), np.sin(th)
    kd = None
    if relief_pts is not None and len(relief_pts):
        kd = KDTree(len(relief_pts))
        for i, p in enumerate(relief_pts):
            kd.insert(p, i)
        kd.balance()

    def height(x, y):
        o = Vector(c + uu * x + vv * y + n * 30)
        hit = target_bvh.ray_cast(o, Vector(-n), 60)
        return np.nan if hit[0] is None else float(np.dot(np.array(hit[0]) - c, n))

    # dome fit on the inner part of the region
    sx, sy, sh, sa, sd = [], [], [], [], []
    for a in range(0, nb, 4):
        for fr in np.linspace(0.0, 1.0, 14)[:-1]:
            rho = fr * r[a]
            x, y = rho * cs[a], rho * sn[a]
            h = height(x, y)
            if not np.isnan(h):
                sx.append(x); sy.append(y); sh.append(h); sa.append(a); sd.append(r[a] - rho)
    sx, sy, sh, sa, sd = map(np.array, (sx, sy, sh, sa, sd))
    inner = sd > band
    coef, fit_rms = _dome_fit(sx[inner], sy[inner], sh[inner])
    res = sh - _dome(coef, sx, sy)
    # per-angle offset d0 between the real surface and the dome near the edge (relief excluded)
    d0 = np.full(nb, np.nan)
    on_relief = np.zeros(len(sx), bool)
    if kd is not None:
        on_relief = np.array([kd.find(c + uu * x + vv * y + n * h)[2] < 0.3 for x, y, h in zip(sx, sy, sh)])
    for a in range(0, nb, 4):
        m = (sa == a) & (sd >= band) & (sd <= band + 1.0) & ~on_relief
        if m.any():
            d0[a] = np.median(res[m])
    ok = ~np.isnan(d0)
    d0 = np.interp(np.arange(nb), np.arange(nb)[ok], d0[ok], period=nb) if ok.any() else np.zeros(nb)
    w = 10
    d0 = np.array([np.median(np.take(d0, range(i - w, i + w + 1), mode="wrap")) for i in range(nb)])

    # stations (radius per angle): inner fractions + dense outer band
    outer_d = np.r_[np.arange(0.55, 0.02, -0.05), 0.02, 0.0]   # (0.6 is the last inner station)
    H = np.zeros((nb, 0))
    rings_xy, rings_h = [], []
    for a in range(nb):
        ra = r[a]
        rhos = np.r_[np.linspace(0, ra - 0.6, nin)[1:], ra - outer_d]
        xs, ys, hs = [], [], []
        for rho in rhos:
            x, y = rho * cs[a], rho * sn[a]
            de = ra - rho
            hm = height(x, y)
            hd = _dome(coef, x, y) + d0[a]
            if de >= band and not np.isnan(hm):
                hv = hm
            elif kd is not None and de > 0.15 and not np.isnan(hm) and \
                    kd.find(c + uu * x + vv * y + n * hm)[2] < 0.3:
                hv = max(hm, hd)
            else:
                hv = hd
            if de < round_r:
                hv -= round_r - math.sqrt(round_r ** 2 - (round_r - de) ** 2)
            xs.append(x); ys.append(y); hs.append(hv - recess)
        rings_xy.append((xs, ys)); rings_h.append(hs)
    X = np.array([rx[0] for rx in rings_xy]); Y = np.array([rx[1] for rx in rings_xy]); Hh = np.array(rings_h)
    hc = height(0, 0)
    hc = (hc if not np.isnan(hc) else _dome(coef, 0, 0)) - recess
    B = float(Hh[:, -1].min() - min_t)

    # outline polygon + chamfer-offset back polygon (2D)
    P = np.stack([r * cs, r * sn], 1)
    Pb, _ = _offset2d(P, -chamfer)

    def W(x, y, h):
        return tuple(c + uu * x + vv * y + n * h)

    bm = bmesh.new()
    vc = bm.verts.new(W(0, 0, hc))
    S = X.shape[1]
    ring = [[bm.verts.new(W(X[a, s], Y[a, s], Hh[a, s])) for a in range(nb)] for s in range(S)]
    wall = [bm.verts.new(W(P[a, 0], P[a, 1], B + chamfer)) for a in range(nb)]
    back = [bm.verts.new(W(Pb[a, 0], Pb[a, 1], B)) for a in range(nb)]
    vb = bm.verts.new(W(0, 0, B))
    for a in range(nb):
        a2 = (a + 1) % nb
        bm.faces.new((vc, ring[0][a], ring[0][a2]))
        for s in range(S - 1):
            bm.faces.new((ring[s][a], ring[s + 1][a], ring[s + 1][a2], ring[s][a2]))
        bm.faces.new((ring[S - 1][a], wall[a], wall[a2], ring[S - 1][a2]))
        bm.faces.new((wall[a], back[a], back[a2], wall[a2]))
        bm.faces.new((back[a2], back[a], vb))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    ob["printkit_insert_normal"] = list(map(float, n))
    info = {"c": c, "n": n, "u": uu, "v": vv, "r": r, "B": B, "hmax": float(np.nanmax(Hh)) + recess,
            "rim_h": Hh[:, -1] + recess, "fit_rms_um": round(fit_rms * 1000, 1)}
    return ob, info


def build_socket_cutter(name, info, body_bvh, clearance=0.2, glue=0.1, roof_relief=True,
                        min_wall=1.35, up=(0, 0, 1), slices=14):
    """Prism (outline + clearance) from above the surface down to the insert back - glue.
    With roof_relief the hidden upper wall leans back at 45 deg so it prints upright."""
    c, n, uu, vv, r = info["c"], info["n"], info["u"], info["v"], info["r"]
    nb = len(r)
    th = np.arange(nb) * 2 * np.pi / nb
    P = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    Po, nrm = _offset2d(P, clearance)
    upv = np.array([np.dot(up, uu), np.dot(up, vv)])
    upv = upv / (np.linalg.norm(upv) or 1)
    wt = np.clip(nrm @ upv, 0, 1) ** 1.5 if roof_relief else np.zeros(nb)
    top = info["hmax"] + 1.0
    bot = info["B"] - glue
    rim = info["rim_h"]
    levels = np.linspace(top, bot, slices)

    def W(x, y, h):
        return Vector(c + uu * x + vv * y + n * h)

    bm = bmesh.new()
    rings = []
    for h in levels:
        ring = []
        for a in range(nb):
            e = max(0.0, (rim[a] - 0.6) - h) * wt[a]   # 45 deg: 1 mm sideways per mm deeper
            p2 = Po[a] + nrm[a] * e
            # keep min_wall of body material outside the relief
            while e > 0 and body_bvh.find_nearest(W(p2[0], p2[1], h))[3] < min_wall:
                e = max(0.0, e - 0.05)
                p2 = Po[a] + nrm[a] * e
            ring.append(bm.verts.new(W(p2[0], p2[1], h)))
        rings.append(ring)
    ct = bm.verts.new(W(0, 0, top))
    cb = bm.verts.new(W(0, 0, bot))
    for a in range(nb):
        a2 = (a + 1) % nb
        bm.faces.new((ct, rings[0][a2], rings[0][a]))
        for s in range(len(levels) - 1):
            bm.faces.new((rings[s][a], rings[s][a2], rings[s + 1][a2], rings[s + 1][a]))
        bm.faces.new((cb, rings[-1][a], rings[-1][a2]))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ----------------------------------------------------------------------------- all in one
def make_inserts(target, source, state, relief_states=(), names=None, recess=0.3, clearance=0.2,
                 glue=0.1, min_t=1.2, chamfer=0.3, band=0.5, round_r=0.2, roof_relief=True,
                 min_wall=1.35, up=(0, 0, 1), cut=True, source_matrix=None, min_faces=30,
                 decimate_ratio=0.15):
    """Build one insert per painted region of `state` and cut matching sockets into target.

    relief_states: paint states (e.g. white highlights) whose shape is kept as relief on
    the insert even inside the edge band. Returns {"inserts": [...], "reports": [...]}.
    Keeps a backup of the target (tag "pre_inserts") and the cutters in Backup.
    """
    target = core.obj(target)
    regions = paint_regions(source, state, min_faces, source_matrix)
    if not regions:
        raise ValueError(f"no regions painted with state {state}")
    relief = None
    if relief_states:
        relief = np.vstack([r["verts"] for s in relief_states
                            for r in paint_regions(source, s, 1, source_matrix)] or [np.zeros((0, 3))])
    tb = core.bvh(target)
    core.backup(target, "pre_inserts")
    out, reps = [], []
    for i, reg in enumerate(regions):
        nm = names[i] if names and i < len(names) else f"Insert_{i + 1}"
        ins, info = build_insert(nm, tb, reg, relief, recess, min_t, chamfer, band, round_r, up=up)
        if decimate_ratio:
            core.decimate(ins, decimate_ratio)
        rep = {"name": nm, "faces_painted": reg["faces"], "area_mm2": round(reg["area"], 1),
               "dome_fit_rms_um": info["fit_rms_um"], "back_offset": round(info["B"], 3)}
        if cut:
            cutter = build_socket_cutter("_SocketCutter_" + nm, info, tb, clearance, glue,
                                         roof_relief, min_wall, up)
            fillet.boolean(target, cutter, "DIFFERENCE")
            core.backup(cutter)
        out.append(ins)
        reps.append(rep)
    bb = core.bvh(target)
    for ins, rep in zip(out, reps):
        rep["min_gap_mm"] = round(min(bb.find_nearest(v.co)[3] for v in ins.data.vertices), 3)
        rep["health"] = core.health(ins, self_intersections=False)
    return {"inserts": out, "reports": reps, "target_health": core.health(target)}


def print_layout(inserts, spacing=4.0, collection="Print Layout"):
    """Flat print copies: each insert's face normal -> +Z, back on Z=0, laid out along X."""
    scn = bpy.context.scene
    col = bpy.data.collections.get(collection) or bpy.data.collections.new(collection)
    if col.name not in scn.collection.children:
        scn.collection.children.link(col)
    x = 0.0
    out = []
    for ins in core.objs(inserts):
        n = Vector(ins.get("printkit_insert_normal", (0, -1, 0)))
        name = ins.name + "_print"
        old = bpy.data.objects.get(name)
        if old:
            core._remove(old)
        pr = core.duplicate(ins, name, col)
        pr.data.transform(n.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4())
        mn, mx = core.bbox(pr)
        pr.data.transform(Matrix.Translation((x - mn[0], -(mn[1] + mx[1]) / 2, -mn[2])))
        x += (mx[0] - mn[0]) + spacing
        out.append(pr)
    return out
