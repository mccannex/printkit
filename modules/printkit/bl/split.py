"""Split a model into separately printed parts at joints you pick, with glue keys and
matching labels.

You mark each joint by selecting a ring of vertices or edges around it in Edit Mode
(e.g. one ring where a hose meets each coupling). Each ring is a *site*: the toolkit
fits a plane through it and cuts the model along that plane, but only through the
cross-section the ring sits on, so the rest of the model is never touched.

    from printkit.bl import split
    sites = split.sites_from_selection("Tank")     # one site per selected ring
    split.preview("Tank", sites)                   # cut outlines + report, nothing changed
    res = split.split("Tank", sites)               # cut, cap, glue key, labels
    split.layout(res["parts"])                     # flat print copies in "Print Layout"
    split.export(res["parts"], folder, "tank")     # one STL per part

Joints are for glue: a D-shaped key on one face fits a pocket in the other (the flat
stops it rotating), with 0.2 mm clearance per side. Both mating faces get the same
debossed label (A, B, ...) so look-alike parts go back in the right place.
"""
from __future__ import annotations

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from . import core, fillet, orient, shape

GHOST = "_pk_split_ghost"
CLEARANCE = 0.2       # glue fit, per side
WALL = 0.8            # minimum material around a pocket and below its floor
LABEL_DEPTH = 0.4
LABEL_MIN_H = 2.5     # smallest label that prints legibly with a 0.4 mm nozzle
LABEL_MAX_H = 6.0
NUDGE = 1.37e-3       # cut planes sit this far off the picked ring, so they never pass
                      # exactly through mesh vertices (which bisecting would skip)


# ============================================================================ helpers
def _components(n, pairs):
    """Connected-component labels for n items joined by index pairs."""
    lab = np.arange(n)
    if len(pairs) == 0:
        return lab
    a, b = np.asarray(pairs).T
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]                     # pointer jumping
        if np.array_equal(new, lab):
            return lab
        lab = new


def _frame(no):
    n = Vector(no).normalized()
    t = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    u = t.cross(n).normalized()
    v = n.cross(u).normalized()
    return n, u, v


def _text_up(no):
    """Readable 'up' for a label on a face: world +Z projected onto it, or +Y on a
    horizontal face (so it reads from the front)."""
    n = Vector(no).normalized()
    for w in (Vector((0, 0, 1)), Vector((0, 1, 0))):
        up = w - w.dot(n) * n
        if up.length > 0.3:
            return up.normalized()
    return Vector((1, 0, 0))


def _labels(n):
    return [chr(65 + i) if i < 26 else f"A{i - 25}" for i in range(n)]


# ============================================================================ sites
def site(co, no, near=None, label=None):
    """A joint given by hand: plane point/normal, and a point near the cross-section to
    cut (defaults to co)."""
    near = np.atleast_2d(near if near is not None else co).astype(float)
    n = np.asarray(Vector(no).normalized())
    return {"co": np.asarray(co, float) + n * NUDGE, "no": n, "seed": near,
            "label": label}


def sites_from_selection(o, link=None):
    """One site per separate group of selected vertices/edges (in Edit or Object Mode).

    Select a ring around each joint: an edge loop, or just 5+ vertices spread around it
    (works on messy triangle meshes too). Vertices are grouped by selected edges and by
    being within `link` mm of each other (default: 3 x the mesh's median edge length).
    """
    o = core.obj(o)
    if o.mode == "EDIT":
        bm = bmesh.from_edit_mesh(o.data)
        edit = True
    else:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        edit = False
    bm.verts.ensure_lookup_table()
    sel = [v.index for v in bm.verts if v.select]
    if len(sel) < 3:
        if not edit:
            bm.free()
        raise ValueError("select a ring of vertices or edges around each joint (Edit Mode) first")
    P = np.array([bm.verts[i].co[:] for i in sel])
    pos = {vi: k for k, vi in enumerate(sel)}
    pairs = [(pos[e.verts[0].index], pos[e.verts[1].index]) for e in bm.edges
             if e.select and e.verts[0].index in pos and e.verts[1].index in pos]
    if link is None:
        el = [e.calc_length() for e in bm.edges]
        link = 3.0 * float(np.median(el))
    if not edit:
        bm.free()
    kd = KDTree(len(P))
    for k, p in enumerate(P):
        kd.insert(p, k)
    kd.balance()
    for k, p in enumerate(P):
        for _, j, _ in kd.find_range(p, link):
            if j > k:
                pairs.append((k, j))
    lab = _components(len(P), pairs)
    out = []
    for g in np.unique(lab):
        Q = P[lab == g]
        if len(Q) < 3:
            continue
        c = Q.mean(0)
        _, s, vt = np.linalg.svd(Q - c, full_matrices=False)
        if s[1] < 1e-6:
            raise ValueError("a selected group is a straight line; select a ring around the joint")
        out.append({"co": c + vt[2] * NUDGE, "no": vt[2], "seed": Q, "label": None,
                    "flatness_mm": round(float(np.abs((Q - c) @ vt[2]).max()), 3)})
    for s_, lb in zip(out, _labels(len(out))):
        s_["label"] = lb
    return out


# ============================================================================ slicing
def _slice(V, F, co, no):
    """Plane/mesh intersection as segments; returns crossed faces, segment points and
    a component label per segment (each closed outline is one component)."""
    d = (V - co) @ no
    d = np.where(np.abs(d) < 1e-7, 1e-7, d)
    s = d > 0
    np.seterr(divide="ignore", invalid="ignore")
    sf = s[F]
    fi = np.nonzero(sf.any(1) & ~sf.all(1))[0]
    T = F[fi]
    keys, pts = [], []
    for a_, b_ in ((0, 1), (1, 2), (2, 0)):
        a, b = T[:, a_], T[:, b_]
        m = s[a] != s[b]
        t = d[a] / (d[a] - d[b])
        p = V[a] + (V[b] - V[a]) * t[:, None]
        k = np.minimum(a, b).astype(np.int64) * len(V) + np.maximum(a, b)
        keys.append(np.where(m, k, -1))
        pts.append(p)
    keys = np.stack(keys, 1)            # (n, 3): two valid keys per crossed face
    pts = np.stack(pts, 1)
    valid = keys >= 0
    seg_k = keys[valid].reshape(-1, 2)
    seg_p = pts[valid].reshape(-1, 2, 3)
    uk, inv = np.unique(seg_k, return_inverse=True)
    inv = inv.reshape(-1, 2)
    lab_k = _components(len(uk), inv)
    return fi, seg_p, lab_k[inv[:, 0]]


def _mesh_arrays(me):
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    f = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", f)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def _outline_vf(V, F, s):
    fi, seg, lab = _slice(V, F, s["co"], s["no"])
    if len(fi) == 0:
        raise ValueError(f"site {s['label']}: its plane misses the model")
    mid = seg.mean(1)
    kd = KDTree(len(mid))
    for k, p in enumerate(mid):
        kd.insert(p, k)
    kd.balance()
    votes = {}
    for p in s["seed"]:
        _, k, _ = kd.find(p)
        votes[lab[k]] = votes.get(lab[k], 0) + 1
    best = max(votes, key=votes.get)
    m = lab == best
    return {"faces": fi[m], "segments": seg[m]}


def outline(o, s):
    """The cross-section a site cuts: the closed outline(s) of its plane through the
    mesh nearest the selected ring. Returns dict with faces, segments (n,2,3)."""
    return _outline_vf(core.coords(o), core.faces(o), s)


def _region2d(s, segs):
    """Outline segments in the site plane's 2-D frame (u, v)."""
    n, u, v = _frame(s["no"])
    U = np.array([u[:], v[:]]).T
    return (segs - s["co"]) @ U                       # (n, 2, 2)


def _inside(S2, P):
    """Even-odd test of points P (m,2) against closed outline segments S2 (n,2,2)."""
    a, b = S2[:, 0], S2[:, 1]
    x, y = P[:, 0][:, None], P[:, 1][:, None]
    cond = (a[:, 1] > y) != (b[:, 1] > y)
    xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    return ((cond & (x < xi)).sum(1) % 2) == 1


def _seg_dist(S2, P):
    a, b = S2[:, 0][None], S2[:, 1][None]
    p = P[:, None]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0, 1)
    return np.linalg.norm(a + ab * t[..., None] - p, axis=-1).min(1)


def _pole(S2, avoid=None, avoid_r=0.0, res=80):
    """Point inside the outline farthest from its edges (and from an avoided circle)."""
    lo, hi = S2.reshape(-1, 2).min(0), S2.reshape(-1, 2).max(0)
    best = (None, -1.0)
    span = hi - lo
    for _ in range(3):                                # coarse grid, then refine twice
        g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], res), np.linspace(lo[1], hi[1], res)), -1).reshape(-1, 2)
        ins = _inside(S2, g)
        if not ins.any():
            break
        g = g[ins]
        d = _seg_dist(S2, g)
        if avoid is not None:
            d = np.minimum(d, np.linalg.norm(g - avoid, axis=1) - avoid_r)
        k = int(np.argmax(d))
        if d[k] > best[1]:
            best = (g[k], float(d[k]))
        span = span / 6
        lo, hi = best[0] - span, best[0] + span
    return best


def plan(o, s, clearance=CLEARANCE):
    """Key and label sizes a site allows (before cutting)."""
    ol = outline(o, s)
    S2 = _region2d(s, ol["segments"])
    c, d = _pole(S2)
    if c is None:
        raise ValueError(f"site {s['label']}: could not find the inside of its outline")
    n = len(s["label"] or "A")

    def label_for(rk):
        lc, ld = _pole(S2, c, rk + clearance + 0.6) if rk > 0 else _pole(S2)
        h = min(0.9 * ld / np.sqrt((0.35 * n) ** 2 + 0.25), LABEL_MAX_H) if lc is not None else 0.0
        return lc, h

    hi = min(d - WALL - clearance, max(0.4 * d, 1.0), 3.0)      # biggest useful key
    lo = max(0.6, min(hi, 0.25 * d))                           # smallest worth having
    key = hi >= 0.6
    rk = hi if key else 0.0
    lab_c, h = label_for(rk)
    if key and h < LABEL_MIN_H:            # shrink the key to make room for the label
        for r_ in np.linspace(hi, lo, 8):
            lc, hh = label_for(r_)
            if hh >= LABEL_MIN_H:
                rk, lab_c, h = r_, lc, hh
                break
    ext = S2.reshape(-1, 2)
    return {"label": s["label"], "outline": ol, "S2": S2, "size_mm": np.round(ext.max(0) - ext.min(0), 2).tolist(),
            "key_center": c, "key_r": float(rk), "key": bool(key),
            "label_center": lab_c, "label_h": round(float(h), 2), "label_fits": bool(h >= LABEL_MIN_H)}


# ============================================================================ preview
def preview(o, sites, clearance=CLEARANCE):
    """Draw each site's cut outline (and key outline) as a ghost wire, and report what
    split() will do there. Nothing on the model changes."""
    o = core.obj(o)
    clear_preview()
    verts, edges, rep = [], [], []
    for s in sites:
        p = plan(o, s, clearance)
        for a, b in p["outline"]["segments"]:
            k = len(verts)
            verts += [tuple(a), tuple(b)]
            edges.append((k, k + 1))
        n, u, v = _frame(s["no"])
        if p["key"]:
            c3 = Vector(s["co"]) + u * p["key_center"][0] + v * p["key_center"][1]
            ring = [c3 + (u * np.cos(t) + v * np.sin(t)) * p["key_r"] for t in np.linspace(0, 2 * np.pi, 33)[:-1]]
            k = len(verts)
            verts += [tuple(q) for q in ring]
            edges += [(k + i, k + (i + 1) % 32) for i in range(32)]
        rep.append({"site": s["label"], "outline_mm": p["size_mm"],
                    "key": f"D-key Ø{2 * p['key_r']:.1f} mm" if p["key"] else "no room for a key (butt joint)",
                    "label": f"'{s['label']}' {p['label_h']} mm tall" if p["label_fits"] else "no room for a label",
                    "ring_flatness_mm": s.get("flatness_mm")})
    me = bpy.data.meshes.new(GHOST)
    me.from_pydata(verts, edges, [])
    g = bpy.data.objects.new(GHOST, me)
    bpy.context.scene.collection.objects.link(g)
    g.show_in_front = True
    g.hide_select = True
    return rep


def clear_preview():
    g = bpy.data.objects.get(GHOST)
    if g:
        core._remove(g)


# ============================================================================ cut
def _cut(o, sites):
    """Cut the mesh along each site's outline and cap every opening flat.
    Returns parts (new objects) and, per part, which sites it touches."""
    work = o.data.copy()
    bm = bmesh.new()
    bm.from_mesh(work)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(work)
    bm.free()
    cut_pts = []
    for s in sites:                       # one site at a time on a fully triangulated mesh
        V, F = _mesh_arrays(work)
        fi = _outline_vf(V, F, s)["faces"]
        bm = bmesh.new()
        bm.from_mesh(work)
        bm.faces.ensure_lookup_table()
        fs = [bm.faces[int(i)] for i in fi]
        geom = list({x for f in fs for x in (list(f.verts) + list(f.edges) + [f])})
        r = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=Vector(s["co"]), plane_no=Vector(s["no"]))
        cut_pts += [x.co.copy() for x in r["geom_cut"] if isinstance(x, bmesh.types.BMVert)]
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.to_mesh(work)
        bm.free()
    bm = bmesh.new()
    bm.from_mesh(work)
    bpy.data.meshes.remove(work)
    kd = KDTree(len(cut_pts))
    for k, p in enumerate(cut_pts):
        kd.insert(p, k)
    kd.balance()
    on_cut = {v for v in bm.verts if kd.find(v.co)[2] is not None and kd.find(v.co)[2] < 1e-6}
    cut_edges = [e for e in bm.edges if e.verts[0] in on_cut and e.verts[1] in on_cut]
    bmesh.ops.split_edges(bm, edges=cut_edges)
    # cap each opening: group boundary edges by island and site plane
    bm.faces.ensure_lookup_table()
    island = {}
    for f in bm.faces:
        if f in island:
            continue
        k = len(set(island.values()))
        stack = [f]
        island[f] = k
        while stack:
            g = stack.pop()
            for e in g.edges:
                for h in e.link_faces:
                    if h not in island:
                        island[h] = k
                        stack.append(h)
    groups = {}
    for e in bm.edges:
        if len(e.link_faces) != 1:
            continue
        mid = (e.verts[0].co + e.verts[1].co) / 2
        dist = [abs((mid - Vector(s["co"])).dot(Vector(s["no"]))) for s in sites]
        si = int(np.argmin(dist))
        if dist[si] > 1e-3:
            bm.free()
            raise RuntimeError("the cut left an opening off every site plane (non-manifold input?)")
        groups.setdefault((island[e.link_faces[0]], si), []).append(e)
    for (isl, si), es in groups.items():
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=es, normal=Vector(sites[si]["no"]))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    tmp = bpy.data.meshes.new("_pk_split_tmp")
    bm.to_mesh(tmp)
    bm.free()
    v = np.empty(len(tmp.vertices) * 3)
    tmp.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    t = np.empty(len(tmp.polygons) * 3, np.int64)
    tmp.polygons.foreach_get("vertices", t)
    t = t.reshape(-1, 3)
    bpy.data.meshes.remove(tmp)
    # parts = vertex-connected components
    lab = _components(len(v), np.concatenate([t[:, [0, 1]], t[:, [1, 2]]]))
    flab = lab[t[:, 0]]
    parts, touches = [], []
    col = o.users_collection[0] if o.users_collection else bpy.context.scene.collection
    for g in np.unique(flab):
        tt = t[flab == g]
        used = np.unique(tt)
        remap = np.full(len(v), -1)
        remap[used] = np.arange(len(used))
        po = core.mesh_from_numpy("_pk_part", v[used], remap[tt], col)
        pv = v[used]
        on = [s["label"] for s in sites if np.abs((pv - s["co"]) @ s["no"]).min() < 1e-4]
        parts.append(po)
        touches.append(on)
    return parts, touches


def _d_prism(name, center, n, u, v, r, z0, z1, flat=0.5, chamfer=0.0, seg=40):
    """D-shaped prism in a site frame: circle of radius r with a flat at flat*r along u,
    from z0 to z1 along n; optional chamfer at the z1 end."""
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    xy = np.stack([np.cos(t), np.sin(t)], 1) * r
    xy[:, 0] = np.minimum(xy[:, 0], flat * r)
    rings = [(z0, 1.0)]
    if chamfer > 0 and z1 - z0 > 2 * chamfer:
        rings += [(z1 - chamfer, 1.0), (z1, max(0.2, 1 - chamfer / r))]
    else:
        rings += [(z1, 1.0)]
    bm = bmesh.new()
    c = Vector(center)
    layers = []
    for z, sc in rings:
        layers.append([bm.verts.new(c + u * (x * sc) + v * (y * sc) + n * z) for x, y in xy])
    for a, b in zip(layers, layers[1:]):
        for i in range(seg):
            bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]))
    bm.faces.new(list(reversed(layers[0])))
    bm.faces.new(layers[-1])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _depth(part, p, d, limit=50.0):
    """Material depth of a part from point p going along d (first exit)."""
    b = core.bvh(part)
    hit = b.ray_cast(Vector(p) + Vector(d) * 1e-3, Vector(d), limit)
    return hit[3] if hit[0] is not None else 0.0


def _engrave(part, text, center, outward, up, height, depth=LABEL_DEPTH):
    n = Vector(outward).normalized()
    upv = (Vector(up) - Vector(up).dot(n) * n).normalized()
    xv = upv.cross(n)
    # Blender's default font has strokes ~0.09 x height: widen them to ~0.5 mm (> nozzle)
    t = shape.text_mesh("_pk_label", text, height, depth + 0.6, bold=max(0.0, (0.5 - 0.09 * height) / 2))
    mn, mx = core.bbox(t)
    t.data.transform(Matrix.Translation((-(mn[0] + mx[0]) / 2, -(mn[1] + mx[1]) / 2, -depth)))
    M = Matrix((xv.to_tuple() + (0,), upv.to_tuple() + (0,), n.to_tuple() + (0,), (0, 0, 0, 1))).transposed()
    t.data.transform(Matrix.Translation(Vector(center)) @ M)
    fillet.boolean(part, t, "DIFFERENCE")
    core._remove(t)


def split(o, sites, names=None, key=True, labels=True, clearance=CLEARANCE, key_depth=None, backup=True):
    """Cut the model at each site into separate parts, cap the cuts flat, then per site add
    a glue key (D-shaped stub on one part, matching pocket in the other) and the site's
    label debossed into both mating faces.

    names: optional list of part names, largest part first (default: <model>_1, _2, ...).
    Returns {"parts": [...], "sites": per-site report, "health": per-part health}.
    """
    o = core.obj(o)
    core.object_mode()
    clear_preview()
    plans = [plan(o, s, clearance) for s in sites]
    if backup:
        core.backup(o, "presplit")
    parts, touches = _cut(o, sites)
    if len(parts) < len(sites) + 1:
        for p in parts:
            core._remove(p)
        raise RuntimeError(f"the cuts made {len(parts)} part(s), expected {len(sites) + 1}: a ring doesn't "
                           "go all the way around a separate piece, or the piece is joined elsewhere too")
    base = o.name
    if backup:                     # the original lives on as <name>_presplit in Backup
        core._remove(o)
    vols = [core.health(p, False)["volume_cm3"] for p in parts]
    order = np.argsort([-x for x in vols])
    parts = [parts[i] for i in order]
    touches = [touches[i] for i in order]
    names = names or [f"{base}_{i + 1}" for i in range(len(parts))]
    for p, nm in zip(parts, names):
        p.name = nm
        p.data.name = nm
    report = []
    for s, pl in zip(sites, plans):
        n, u, v = _frame(s["no"])
        pair = [p for p, t in zip(parts, touches) if s["label"] in t]
        if len(pair) != 2:
            report.append({"site": s["label"], "error": f"touches {len(pair)} parts"})
            continue
        # which part lies on the +n side of the cut at the key point
        c3 = Vector(s["co"]) + u * pl["key_center"][0] + v * pl["key_center"][1]
        plus = pair[0] if fillet.is_inside(core.bvh(pair[0]), c3 + n * 0.3) else pair[1]
        minus = pair[1] if plus is pair[0] else pair[0]
        r = {"site": s["label"], "parts": [plus.name, minus.name], "key": None, "label": None}
        if key and pl["key"]:
            dp, dm = _depth(plus, c3, n), _depth(minus, c3, -n)
            pocket, stub, into = (plus, minus, n) if dp >= dm else (minus, plus, -n)
            avail = max(dp, dm) - WALL
            depth = min(key_depth or 2.5 * pl["key_r"], 6.0, avail)
            if depth >= 1.0:
                rk = pl["key_r"]
                st = _d_prism("_pk_key", c3, into, u, v, rk, -0.4, depth, chamfer=min(0.3, rk * 0.3))
                fillet.boolean(stub, st, "UNION")
                core._remove(st)
                pk = _d_prism("_pk_pocket", c3, into, u, v, rk + clearance, -0.2, depth + 0.2,
                              flat=(0.5 * rk + clearance) / (rk + clearance))
                fillet.boolean(pocket, pk, "DIFFERENCE")
                core._remove(pk)
                r["key"] = {"stub_on": stub.name, "pocket_in": pocket.name, "d_mm": round(2 * rk, 2),
                            "depth_mm": round(depth, 2), "clearance_mm": clearance}
            else:
                r["key"] = f"skipped: only {max(dp, dm):.1f} mm of material behind the cut"
        elif key:
            r["key"] = "skipped: cut face too small"
        if labels and pl["label_fits"]:
            lc = Vector(s["co"]) + u * pl["label_center"][0] + v * pl["label_center"][1]
            up = _text_up(n)
            _engrave(minus, s["label"], lc, n, up, pl["label_h"])    # minus part's face looks along +n
            _engrave(plus, s["label"], lc, -n, up, pl["label_h"])
            r["label"] = f"'{s['label']}' {pl['label_h']} mm, {LABEL_DEPTH} mm deep on both faces"
        elif labels:
            r["label"] = "skipped: no room on the cut face"
        report.append(r)
    return {"parts": parts, "sites": report, "touches": dict(zip([p.name for p in parts], touches)),
            "health": {p.name: core.health(p) for p in parts}}


# ============================================================================ output
def layout(parts, spacing=5.0, collection="Print Layout"):
    """Print copies of the parts, each turned to its best orientation (orient.suggest:
    least support, most bed contact) and laid out in a row on Z=0."""
    scn = bpy.context.scene
    col = bpy.data.collections.get(collection) or bpy.data.collections.new(collection)
    if col.name not in scn.collection.children:
        scn.collection.children.link(col)
    x = 0.0
    out = []
    for p in core.objs(parts):
        name = p.name + "_print"
        old = bpy.data.objects.get(name)
        if old:
            core._remove(old)
        pr = core.duplicate(p, name, col)
        best = orient.suggest(pr, top=1)[0]
        pr.data.transform(best["rotation"].to_matrix().to_4x4())
        mn, mx = core.bbox(pr)
        pr.data.transform(Matrix.Translation((x - mn[0], -(mn[1] + mx[1]) / 2, -mn[2])))
        x += (mx[0] - mn[0]) + spacing
        out.append(pr)
    return out


def export(parts, folder, base, version=True):
    """One verified STL per part: <base>_<part name>[_vN].stl."""
    out = {}
    for p in core.objs(parts):
        path, rep = core.export_stl([p], folder, f"{base}_{p.name}", version=version)
        out[path] = rep
    return out
