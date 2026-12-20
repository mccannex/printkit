"""Core Blender helpers: scene setup, import, health checks, scaling, simplify, backup, export.

Typical session
---------------
    from printkit.bl import core
    core.setup_mm_scene()
    src = core.import_3mf(r"C:/.../model.3mf", name="Cat_Original")   # full detail + paint
    cat = core.duplicate(src, "Cat")
    core.simplify(cat, max_dev=0.02)                 # pick reduction automatically
    core.fit_height([cat, src], 50.8)                # 2 in tall, both kept aligned
    core.to_bed([cat, src])
    print(core.health(cat))
    core.backup(src)                                 # park the original in hidden "Backup"
    core.export_stl(cat, r"C:/.../project", "cat")   # -> cat_v1.stl, verified
"""
from __future__ import annotations

import os
import re
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .. import io3mf, meshcheck, stl

BACKUP = "Backup"


# ----------------------------------------------------------------------------- basics
def obj(o):
    """Accept an object or a name."""
    return bpy.data.objects[o] if isinstance(o, str) else o


def objs(x):
    if x is None:
        return []
    return [obj(o) for o in (x if isinstance(x, (list, tuple)) else [x])]


def object_mode():
    if bpy.context.view_layer.objects.active and bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def select_only(o):
    object_mode()
    for x in bpy.context.view_layer.objects:
        x.select_set(False)
    o = obj(o)
    o.hide_set(False)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    return o


def setup_mm_scene(scene=None):
    """Metric, millimetre units (1 BU = 1 mm), mm grid and sane viewport clipping."""
    s = scene or bpy.context.scene
    s.unit_settings.system = "METRIC"
    s.unit_settings.scale_length = 0.001
    s.unit_settings.length_unit = "MILLIMETERS"
    for scr in bpy.data.screens:
        for a in scr.areas:
            if a.type == "VIEW_3D":
                sp = a.spaces.active
                sp.overlay.grid_scale = 1.0
                sp.clip_start = 0.1
                sp.clip_end = 10000


def coords(o) -> np.ndarray:
    me = obj(o).data
    a = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def set_coords(o, a: np.ndarray):
    me = obj(o).data
    me.vertices.foreach_set("co", np.asarray(a, dtype=np.float64).ravel())
    me.update()


def faces(o) -> np.ndarray:
    me = obj(o).data
    tri = all(len(p.vertices) == 3 for p in me.polygons)
    if not tri:
        triangulate(o)
    f = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", f)
    return f.reshape(-1, 3)


def bbox(o):
    c = coords(o)
    return c.min(0), c.max(0)


def bvh(o) -> BVHTree:
    me = obj(o).data
    return BVHTree.FromPolygons([v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])


def triangulate(o, merge_dist=1e-5):
    me = obj(o).data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if merge_dist:
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=merge_dist)
    bm.to_mesh(me)
    bm.free()
    me.update()


def mesh_from_numpy(name, v, t, collection=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, dtype=np.float32).ravel())
    me.loops.add(len(t) * 3)
    me.loops.foreach_set("vertex_index", np.asarray(t, dtype=np.int32).ravel())
    me.polygons.add(len(t))
    me.polygons.foreach_set("loop_start", np.arange(0, len(t) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(t), 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate()
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def duplicate(o, name, collection=None):
    o = obj(o)
    d = o.copy()
    d.data = o.data.copy()
    d.name = name
    d.data.name = name
    (collection or bpy.context.scene.collection).objects.link(d)
    return d


def backup(o, tag=None, collection=BACKUP):
    """Copy an object into a hidden collection (default 'Backup') and return the copy.
    Use before any destructive change: backup(cat, "v3")."""
    o = obj(o)
    scn = bpy.context.scene
    col = bpy.data.collections.get(collection) or bpy.data.collections.new(collection)
    if col.name not in scn.collection.children:
        scn.collection.children.link(col)
    name = f"{o.name}_{tag}" if tag else o.name
    if tag and bpy.data.objects.get(name):
        return bpy.data.objects[name]
    if tag:
        d = duplicate(o, name, col)
    else:  # move the object itself
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        d = o
    lc = bpy.context.view_layer.layer_collection.children.get(col.name)
    if lc:
        lc.hide_viewport = True
    return d


# ----------------------------------------------------------------------------- import
def import_3mf(path, name=None, collection=None, keep_paint=True):
    """Import a 3MF with the slicer's placement/scale applied (mm).

    Much faster than the old io_mesh_3mf add-on (numpy, ~15 s for 1.8M triangles).
    Colour painting is stored as an INT face attribute 'paint' (0 = unpainted,
    k = extruder k, -1 = mixed), which inserts.make_inserts() reads.
    Returns the object (all build-plate parts merged into one object).
    """
    m = io3mf.read(path)
    v, t, p = m.merged()
    name = name or os.path.splitext(os.path.basename(path))[0]
    ob = mesh_from_numpy(name, v, t, collection)
    if keep_paint and len(p) and (p != 0).any():
        attr = ob.data.attributes.new("paint", "INT", "FACE")
        attr.data.foreach_set("value", p.astype(np.int32))
    ob["printkit_source"] = path
    return ob


def import_stl(path, name=None, collection=None):
    v, t = stl.read_stl(path)
    ob = mesh_from_numpy(name or os.path.splitext(os.path.basename(path))[0], v, t, collection)
    ob["printkit_source"] = path
    return ob


def import_any(path, name=None):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".3mf":
        return import_3mf(path, name)
    if ext == ".stl":
        return import_stl(path, name)
    if ext in (".ply",):
        bpy.ops.wm.ply_import(filepath=path)
        return bpy.context.active_object
    if ext in (".obj",):
        bpy.ops.wm.obj_import(filepath=path)
        return bpy.context.active_object
    raise ValueError(f"unsupported file type {ext}")


# ----------------------------------------------------------------------------- health
def health(o, self_intersections=True) -> dict:
    """Printability report for a Blender mesh object (world = mesh coords; objects at origin).

    watertight / non-manifold / shells / degenerate / inside-out / volume / size,
    plus self-intersecting face pairs (BVH overlap) unless self_intersections=False.
    """
    o = obj(o)
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    bnd = sum(1 for e in bm.edges if e.is_boundary)
    wind = sum(1 for e in bm.edges if len(e.link_faces) == 2 and not e.is_contiguous)
    degen = sum(1 for f in bm.faces if f.calc_area() < 1e-8)
    loose = sum(1 for v in bm.verts if not v.link_faces)
    vol = bm.calc_volume(signed=True)
    bm.free()
    shells = meshcheck.shells(faces(o), len(me.vertices))
    c = coords(o)
    out = {
        "name": o.name,
        "triangles": len(me.polygons),
        "size_mm": [round(float(x), 3) for x in (c.max(0) - c.min(0))],
        "min_z": round(float(c[:, 2].min()), 4),
        "watertight": nm == 0 and bnd == 0,
        "open_edges": bnd,
        "nonmanifold_edges": nm,
        "bad_winding": wind,
        "shells": shells,
        "degenerate": degen,
        "loose_verts": loose,
        "volume_cm3": round(abs(vol) / 1000, 3),
        "inside_out": vol < 0,
    }
    if self_intersections:
        t = bvh(o)
        polys = me.polygons
        out["self_intersections"] = sum(
            1 for a, b in t.overlap(t)
            if a != b and not set(polys[a].vertices) & set(polys[b].vertices))
    out["ok"] = (out["watertight"] and shells == 1 and not out["inside_out"]
                 and out.get("self_intersections", 0) == 0 and wind == 0)
    return out


def require_ok(o, what="mesh"):
    h = health(o)
    if not h["ok"]:
        raise RuntimeError(f"{what} failed health check: {h}")
    return h


# ----------------------------------------------------------------------------- placement
def transform(objects, M: Matrix):
    """Bake one matrix into several objects' mesh data (keeps companions aligned)."""
    for o in objs(objects):
        o.data.transform(M)
        o.data.update()


def fit_height(objects, height_mm, reference=None):
    """Uniformly scale so the reference object (default: first) is height_mm tall.
    All objects get the same scale about the reference's bottom centre."""
    ol = objs(objects)
    ref = obj(reference) if reference else ol[0]
    mn, mx = bbox(ref)
    k = height_mm / (mx[2] - mn[2])
    pivot = Vector(((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]))
    transform(ol, Matrix.Translation(pivot) @ Matrix.Scale(k, 4) @ Matrix.Translation(-pivot))
    return k


def scale(objects, factor, pivot=(0, 0, 0)):
    p = Vector(pivot)
    transform(objects, Matrix.Translation(p) @ Matrix.Scale(factor, 4) @ Matrix.Translation(-p))


def to_bed(objects, reference=None, center_xy=True):
    """Move so the reference sits on Z=0 (and is centred on X/Y). Companions move identically."""
    ol = objs(objects)
    ref = obj(reference) if reference else ol[0]
    mn, mx = bbox(ref)
    d = Vector((-(mn[0] + mx[0]) / 2 if center_xy else 0, -(mn[1] + mx[1]) / 2 if center_xy else 0, -mn[2]))
    transform(ol, Matrix.Translation(d))
    return tuple(d)


# ----------------------------------------------------------------------------- simplify
def deviation(a, b, samples=20000, seed=0) -> dict:
    """Two-way surface distance between meshes a and b (sampled vertices), in mm."""
    ba, bb = bvh(a), bvh(b)
    rng = np.random.default_rng(seed)
    ca, cb = coords(a), coords(b)
    sa = ca[rng.choice(len(ca), min(samples, len(ca)), replace=False)]
    sb = cb[rng.choice(len(cb), min(samples, len(cb)), replace=False)]
    e = np.concatenate([[bb.find_nearest(p)[3] for p in sa], [ba.find_nearest(p)[3] for p in sb]])
    return {"mean": float(e.mean()), "p99": float(np.percentile(e, 99)), "max": float(e.max())}


def decimate(o, ratio):
    o = select_only(o)
    m = o.modifiers.new("printkit_decimate", "DECIMATE")
    m.ratio = ratio
    m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=m.name)
    return len(o.data.polygons)


def simplify(o, max_dev=0.02, ratios=(0.2, 0.1, 0.05, 0.02, 0.01, 0.005), min_tris=5000, verbose=True):
    """Reduce triangles as far as possible while the surface stays within max_dev mm.

    Tries progressively stronger reductions on copies and keeps the smallest one whose
    MAX two-way deviation <= max_dev and which is still watertight. 0.02 mm is ~1/10 of
    a 0.2 mm layer: invisible in print. Returns a report dict.
    """
    o = obj(o)
    src = duplicate(o, o.name + "_simplify_src")
    best = None
    tried = []
    t0 = time.time()
    src_shells = health(src, self_intersections=False)["shells"]
    try:
        for r in ratios:
            if len(src.data.polygons) * r < min_tris:
                break
            cand = duplicate(src, o.name + f"_try_{r}")
            n = decimate(cand, r)
            dev = deviation(src, cand)
            h = health(cand, self_intersections=False)
            ok = dev["max"] <= max_dev and h["watertight"] and h["shells"] == src_shells
            tried.append({"ratio": r, "triangles": n, "max_dev_um": round(dev["max"] * 1000, 1), "ok": ok})
            if verbose:
                print(f"  simplify ratio {r}: {n} tris, max dev {dev['max']*1000:.1f} um {'OK' if ok else 'reject'}")
            if ok:
                if best:
                    _remove(best)
                best = cand
            else:
                _remove(cand)
                break
        before = len(o.data.polygons)
        if best:
            old = o.data
            o.data = best.data
            o.data.name = o.name
            bpy.data.objects.remove(best)
            if old.users == 0:
                bpy.data.meshes.remove(old)
        return {"before": before, "after": len(o.data.polygons), "tried": tried, "seconds": round(time.time() - t0, 1)}
    finally:
        _remove(src)


def _remove(o):
    if o and o.name in bpy.data.objects:
        me = o.data
        bpy.data.objects.remove(o)
        if me and me.users == 0:
            bpy.data.meshes.remove(me)


def voxel_remesh(o, voxel=0.1, keep_backup=True):
    """Rebuild a messy mesh (holes, overlapping shells, self-intersections) as one clean
    watertight solid. Detail finer than ~2 voxels is lost: 0.1 mm suits small figures,
    0.2-0.3 mm larger ones. Follow with simplify() - voxel output is very dense."""
    o = obj(o)
    if keep_backup:
        backup(o, "pre_remesh")
    select_only(o)
    m = o.modifiers.new("pk_remesh", "REMESH")
    m.mode = "VOXEL"
    m.voxel_size = voxel
    m.use_smooth_shade = False
    bpy.ops.object.modifier_apply(modifier=m.name)
    triangulate(o)
    return health(o, self_intersections=False)


def repair(o, merge_dist=1e-4, fill_holes=True, max_hole_edges=64):
    """Light, shape-preserving repair: merge duplicate verts, drop loose/degenerate
    geometry, fill small holes, make normals consistent and outward. Use voxel_remesh()
    for anything worse (overlapping shells, self-intersections)."""
    o = obj(o)
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=merge_dist)
    bmesh.ops.dissolve_degenerate(bm, dist=merge_dist, edges=bm.edges[:])
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if fill_holes:
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=max_hole_edges)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    return health(o)


# ----------------------------------------------------------------------------- export
def next_version_path(folder, base, ext=".stl"):
    """folder/base_vN.ext with N one higher than any existing file of that pattern."""
    pat = re.compile(re.escape(base) + r"_v(\d+)" + re.escape(ext) + "$", re.I)
    nums = [int(m.group(1)) for f in os.listdir(folder) if (m := pat.match(f))]
    return os.path.join(folder, f"{base}_v{max(nums, default=0) + 1}{ext}")


def export_stl(objects, folder, base, version=True, verify=True):
    """Export selected objects to a binary STL in mm and read it back to verify.

    version=True  -> base_vN.stl (next free N); never overwrites
    version=False -> base.stl, refuses to overwrite an existing file
    Returns (path, report) where report is meshcheck.health of the written file.
    """
    ol = objs(objects)
    os.makedirs(folder, exist_ok=True)
    path = next_version_path(folder, base) if version else os.path.join(folder, base + ".stl")
    if os.path.exists(path):
        raise FileExistsError(path)
    object_mode()
    for x in bpy.context.view_layer.objects:
        x.select_set(False)
    for o in ol:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = ol[0]
    bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True, ascii_format=False,
                          apply_modifiers=True, use_scene_unit=False, global_scale=1.0,
                          forward_axis="Y", up_axis="Z")
    rep = None
    if verify:
        v, t = stl.read_stl(path)
        rep = meshcheck.health(v, t)
    return path, rep


def save_blend(path=None):
    """Save the .blend (to path if given, else in place)."""
    if path:
        bpy.ops.wm.save_as_mainfile(filepath=path)
    else:
        bpy.ops.wm.save_mainfile()
    return bpy.data.filepath


# ----------------------------------------------------------------------------- 3MF + paint
def get_paint(o):
    """Per-face paint states from the 'paint' attribute, or None."""
    me = obj(o).data
    a = me.attributes.get("paint")
    if a is None:
        return None
    p = np.empty(len(me.polygons), np.int32)
    a.data.foreach_get("value", p)
    return p


def set_paint(o, states):
    me = obj(o).data
    a = me.attributes.get("paint") or me.attributes.new("paint", "INT", "FACE")
    a.data.foreach_set("value", np.asarray(states, np.int32))


def transfer_paint(source, target, max_dist=0.5, default=0):
    """Copy colour painting from `source` (e.g. the full-detail import) onto an edited
    `target` (simplified, filleted, ...): each target face takes the paint of the nearest
    source face. Faces farther than max_dist mm from the source (new geometry such as a
    keyring loop) get `default` (0 = the object's base filament)."""
    src_p = get_paint(source)
    if src_p is None:
        raise ValueError(f"{obj(source).name} has no paint")
    b = bvh(source)
    t = obj(target)
    faces(t)  # ensure triangles
    out = np.full(len(t.data.polygons), default, np.int32)
    for p in t.data.polygons:
        loc, _, idx, d = b.find_nearest(p.center)
        if idx is not None and d <= max_dist:
            out[p.index] = src_p[idx]
    set_paint(t, out)
    u, c = np.unique(out, return_counts=True)
    return {int(k): int(n) for k, n in zip(u, c)}


def export_3mf(objects, folder, base, version=True, title=""):
    """Export objects to a 3MF (mm, one build item per object), keeping 'paint' as
    Bambu paint_color codes. Reads the file back to verify. Returns (path, report)."""
    ol = objs(objects)
    os.makedirs(folder, exist_ok=True)
    path = next_version_path(folder, base, ".3mf") if version else os.path.join(folder, base + ".3mf")
    if os.path.exists(path):
        raise FileExistsError(path)
    io3mf.write(path, [(o.name, coords(o), faces(o), get_paint(o)) for o in ol], title=title)
    m = io3mf.read(path)
    v, t, p = m.merged()
    rep = meshcheck.health(v, t)
    rep["paint"] = m.paint_summary()
    return path, rep


# ----------------------------------------------------------------------------- refinement
def refine_faces(o, face_idx, max_edge, max_passes=6):
    """Split the given triangles (and their direct neighbours, to stay watertight) until
    every edge inside the region is <= max_edge. Pure numpy, no Edit Mode. Face
    attributes such as 'paint' are inherited from the parent face.
    Returns the new indices of the region's faces."""
    o = obj(o)
    V = coords(o)
    F = faces(o)
    region = np.zeros(len(F), bool)
    region[np.asarray(face_idx, int)] = True
    attrs = {a.name: a for a in o.data.attributes if a.domain == "FACE" and a.data_type == "INT"
             and not a.name.startswith(".")}
    avals = {}
    for nm, a in attrs.items():
        arr = np.empty(len(F), np.int32)
        a.data.foreach_get("value", arr)
        avals[nm] = arr
    for _ in range(max_passes):
        RE = np.sort(np.concatenate([F[region][:, [0, 1]], F[region][:, [1, 2]], F[region][:, [2, 0]]]), 1)
        RE = np.unique(RE, axis=0)
        long_ = np.linalg.norm(V[RE[:, 0]] - V[RE[:, 1]], axis=1) > max_edge
        if not long_.any():
            break
        split = RE  # split every region edge (uniform 1-to-4 inside the region)
        mid_index = {}
        newV = [V]
        nv = len(V)
        mids = (V[split[:, 0]] + V[split[:, 1]]) / 2
        for k, (a, b) in enumerate(split):
            mid_index[(int(a), int(b))] = nv + k
        newV.append(mids)
        V = np.vstack(newV)

        def m(a, b):
            return mid_index.get((a, b) if a < b else (b, a))
        outF, outR, outP = [], [], []
        for fi, (a, b, c) in enumerate(F.tolist()):
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            cnt = (ab is not None) + (bc is not None) + (ca is not None)
            if cnt == 0:
                tris = [(a, b, c)]
            elif cnt == 3:
                tris = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            else:
                # rotate so the first split edge is (a, b)
                for _r in range(3):
                    if m(a, b) is not None and (cnt == 1 or m(b, c) is not None):
                        break
                    a, b, c = b, c, a
                ab, bc = m(a, b), m(b, c)
                if cnt == 1:
                    tris = [(a, ab, c), (ab, b, c)]
                else:
                    tris = [(a, ab, c), (ab, b, bc), (ab, bc, c)]
            outF += tris
            outR += [region[fi]] * len(tris)
            outP += [fi] * len(tris)
        F = np.array(outF, np.int64)
        region = np.array(outR, bool)
        parent = np.array(outP)
        avals = {nm: arr[parent] for nm, arr in avals.items()}
    old = o.data
    tmp = mesh_from_numpy("_pk_refine", V, F)
    o.data = tmp.data
    bpy.data.objects.remove(tmp)
    o.data.name = old.name
    for nm, arr in avals.items():
        a = o.data.attributes.new(nm, "INT", "FACE")
        a.data.foreach_set("value", arr.astype(np.int32))
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return [int(i) for i in np.where(region)[0]]
