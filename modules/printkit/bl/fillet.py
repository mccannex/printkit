"""Boolean unions with a small fillet where the parts meet.

The fillet is "outward-only": the seam is relaxed (Laplacian smoothing with a falloff
around the joint) and after every few steps any vertex that has sunk into either
original solid is pushed back onto its surface. So material is only ADDED in the
inside corner and thin nearby features (stalks, rings) are never thinned.
That matters: plain smoothing shaved up to 0.28 mm off 2.5 mm antenna stalks.

    from printkit.bl import fillet
    rep = fillet.union_fillet("Cat", "KeyLoop", radius=0.8)      # two objects
    rep = fillet.self_union_fillet("Cat", parts=(tail_verts, None), near=(0, 12, 10.5), radius=0.6)

Lessons baked in:
  * refine the seam band with bpy.ops.mesh.subdivide on a face selection.
    bmesh.ops.subdivide_edges on triangle regions produced duplicate faces.
  * triangulate + merge-by-distance after every boolean.
"""
from __future__ import annotations

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import core


def _bvh_from(v, f):
    return BVHTree.FromPolygons([Vector(x) for x in v], [tuple(x) for x in f])


def _signed(b: BVHTree, p: Vector):
    loc, nrm, _, dist = b.find_nearest(p)
    return (dist if (p - loc).dot(nrm) >= 0 else -dist), loc


def boolean(target, tool, op="UNION", self_intersect=False, solvers=("EXACT", "MANIFOLD", "FLOAT")):
    """Apply a boolean, falling back to the next solver if one returns an empty or
    broken (non-watertight) result where the inputs were fine. The solver used is stored
    on the object as target["printkit_last_solver"]."""
    target, tool = core.obj(target), core.obj(tool)
    available = [i.identifier for i in bpy.types.BooleanModifier.bl_rna.properties["solver"].enum_items]
    original = target.data.copy()
    was_closed = core.health(target, self_intersections=False)["watertight"]
    last = None
    try:
        for solver in [s for s in solvers if s in available]:
            core.select_only(target)
            m = target.modifiers.new("printkit_bool", "BOOLEAN")
            m.operation = op
            m.object = tool
            m.solver = solver
            if hasattr(m, "use_self"):
                m.use_self = self_intersect and solver == "EXACT"
            bpy.ops.object.modifier_apply(modifier=m.name)
            core.triangulate(target)
            last = solver
            h = core.health(target, self_intersections=False)
            empty = len(target.data.polygons) == 0 and op != "INTERSECT"
            if not empty and (h["watertight"] or not was_closed):
                break
            print(f"printkit: {solver} boolean gave {'an empty' if empty else 'a non-watertight'} result, retrying")
            bad = target.data
            target.data = original.copy()
            bpy.data.meshes.remove(bad)
        else:
            raise RuntimeError(f"{op} of {target.name} with {tool.name} failed with every solver; "
                               "check both inputs with core.health() (touching/coplanar faces, open meshes)")
        target["printkit_last_solver"] = last
    finally:
        bpy.data.meshes.remove(original)
    return target


def is_inside(b: BVHTree, p) -> bool:
    """Ray-parity inside test (robust for closed meshes)."""
    n = 0
    o = Vector(p)
    d = Vector((0.0123, 0.0071, 1.0)).normalized()
    while True:
        h = b.ray_cast(o, d)
        if h[0] is None:
            return n % 2 == 1
        n += 1
        o = h[0] + d * 1e-4


def interior_point(o, clearance=0.2, tries=2000, seed=1):
    """A point inside the solid at least `clearance` mm from its surface."""
    o = core.obj(o)
    b = core.bvh(o)
    mn, mx = core.bbox(o)
    rng = np.random.default_rng(seed)
    cands = [(mn + mx) / 2] + list(rng.uniform(mn, mx, size=(tries, 3)))
    for c in cands:
        if is_inside(b, c) and b.find_nearest(Vector(c))[3] > clearance * 2:
            return Vector(c)
    raise RuntimeError("could not find an interior point")


def self_union(o):
    """Resolve a mesh that overlaps itself (e.g. after bending a part into the body)."""
    o = core.obj(o)
    size = 0.2
    p = interior_point(o, clearance=size)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    me = bpy.data.meshes.new("_printkit_dummy")
    bm.to_mesh(me)
    bm.free()
    dummy = bpy.data.objects.new("_printkit_dummy", me)
    bpy.context.scene.collection.objects.link(dummy)
    # a tiny cube buried inside the solid: union with it changes nothing except
    # that use_self makes the exact solver resolve the mesh's own overlaps
    dummy.location = p
    try:
        boolean(o, dummy, "UNION", self_intersect=True)
    finally:
        bpy.data.objects.remove(dummy)
        bpy.data.meshes.remove(me)
    return o


def seam_points(o, bvh_a, bvh_b, tol=2e-3, near=None, near_radius=None):
    """Vertices lying on both surfaces A and B (the intersection curve after a union)."""
    o = core.obj(o)
    out = []
    for i, v in enumerate(o.data.vertices):
        if near is not None and (v.co - Vector(near)).length > near_radius:
            continue
        if bvh_a.find_nearest(v.co)[3] < tol and bvh_b.find_nearest(v.co)[3] < tol:
            out.append(i)
    return out


def refine_near(o, pts, radius, max_edge=0.18, passes=4):
    """Subdivide faces within `radius` of the seam points until edges are <= max_edge."""
    o = core.select_only(o)
    if not len(pts):
        return
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    for _ in range(passes):
        me = o.data
        any_sel = False
        for f in me.polygons:
            vs = [me.vertices[i].co for i in f.vertices]
            sel = any(kd.find(c)[2] < radius for c in vs) and \
                max((vs[a] - vs[(a + 1) % len(vs)]).length for a in range(len(vs))) > max_edge
            f.select = sel
            any_sel |= sel
        if not any_sel:
            break
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.subdivide(number_cuts=1, quadcorner="INNERVERT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")


def outward_fillet(o, bvh_a, bvh_b, seam_idx, region=1.6, iters=240, lam=0.6, project_every=10):
    """Grow a fillet around the seam without removing material from A or B."""
    o = core.obj(o)
    me = o.data
    P0 = core.coords(o)
    n = len(P0)
    kd = KDTree(len(seam_idx))
    for k, i in enumerate(seam_idx):
        kd.insert(P0[i], k)
    kd.balance()
    d = np.array([kd.find(P0[i])[2] for i in range(n)])
    w = np.clip(1 - d / region, 0, 1) ** 1.5
    act = np.where(w > 0)[0]
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    deg = np.bincount(E.ravel(), minlength=n).astype(float)

    def project(P):
        for i in act:
            p = Vector(P[i])
            s1, l1 = _signed(bvh_a, p)
            s2, l2 = _signed(bvh_b, p)
            if s1 < 0 or s2 < 0:
                cands = []
                if s1 < 0 and _signed(bvh_b, l1)[0] >= -1e-4:
                    cands.append(l1)
                if s2 < 0 and _signed(bvh_a, l2)[0] >= -1e-4:
                    cands.append(l2)
                if not cands:
                    cands = [l1 if -s1 < -s2 else l2]
                P[i] = min(cands, key=lambda q: (q - p).length)

    P = P0.copy()
    for it in range(1, iters + 1):
        S = np.zeros_like(P)
        np.add.at(S, E[:, 0], P[E[:, 1]])
        np.add.at(S, E[:, 1], P[E[:, 0]])
        P = P + (lam * w)[:, None] * (S / deg[:, None] - P)
        if it % project_every == 0 or it == iters:
            project(P)
    core.set_coords(o, P)
    moved = np.linalg.norm(P[seam_idx] - P0[seam_idx], axis=1)
    # for two surfaces meeting at ~90 deg the seam moves ~0.414 * fillet radius
    return {"seam_verts": len(seam_idx), "region_verts": int(len(act)),
            "fillet_radius_est": round(float(moved.mean() / 0.414), 3) if len(moved) else 0.0}


def _radius_to_settings(radius):
    """Empirical mapping from target fillet radius (mm) to (region, iters)."""
    region = max(1.0, radius * 2.0)
    iters = int(np.clip(300 * (radius / 0.8) ** 2, 60, 400))
    return region, iters


def union_fillet(target, tool, radius=0.8, keep_tool=True, check=True):
    """Union `tool` into `target`, then fillet the joint (~radius mm, outward only)."""
    target, tool = core.obj(target), core.obj(tool)
    va, fa = core.coords(target), core.faces(target)
    vb, fb = core.coords(tool), core.faces(tool)
    bvh_a, bvh_b = _bvh_from(va, fa), _bvh_from(vb, fb)
    boolean(target, tool, "UNION")
    rep = {}
    if radius and radius > 0:
        region, iters = _radius_to_settings(radius)
        seam = seam_points(target, bvh_a, bvh_b)
        refine_near(target, [target.data.vertices[i].co.copy() for i in seam], region + 0.1)
        seam = seam_points(target, bvh_a, bvh_b)
        rep = outward_fillet(target, bvh_a, bvh_b, seam, region=region, iters=iters)
    if not keep_tool:
        core._remove(tool)
    _tidy(target, rep)
    if check:
        rep["health"] = core.health(target)
    return rep


def _tidy(o, rep):
    """Smoothing can fold a few tiny triangles through each other where the seam is
    sharp; resolve that with an exact self-union and drop zero-area slivers."""
    o = core.obj(o)
    if core.health(o)["self_intersections"]:
        try:
            self_union(o)
            rep["resolved_self_intersections"] = True
        except RuntimeError as e:
            rep["warning"] = f"fillet left small self-intersections: {e}"
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def self_union_fillet(o, part_verts, near, near_radius=4.5, radius=0.6, check=True):
    """After moving part of a mesh into the rest of it (see features.rigid_bend):
    resolve the overlap and fillet only around `near` (the contact point).

    part_verts: indices of the vertices that were moved (defines surface A vs B).
    """
    o = core.obj(o)
    v = core.coords(o)
    f = core.faces(o)
    part = np.zeros(len(v), bool)
    part[np.asarray(part_verts)] = True
    in_part = part[f].all(1)
    bvh_a, bvh_b = _bvh_from(v, f[in_part]), _bvh_from(v, f[~in_part])
    self_union(o)
    rep = {}
    if radius and radius > 0:
        region, iters = _radius_to_settings(radius)
        seam = seam_points(o, bvh_a, bvh_b, near=near, near_radius=near_radius)
        refine_near(o, [o.data.vertices[i].co.copy() for i in seam], region + 0.1, max_edge=0.15, passes=3)
        seam = seam_points(o, bvh_a, bvh_b, near=near, near_radius=near_radius)
        rep = outward_fillet(o, bvh_b, bvh_a, seam, region=region, iters=iters)
    _tidy(o, rep)
    if check:
        rep["health"] = core.health(o)
    return rep
