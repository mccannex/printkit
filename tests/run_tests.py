"""printkit test suite - runs inside headless Blender on simple generated shapes.

    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --factory-startup --python-exit-code 1 --python tests/run_tests.py [-- name_filter]

Each test builds its own scene. Outputs go to tests/_out (git-ignored).
"""
import faulthandler
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "modules"))

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from printkit import io3mf, meshcheck, stl  # noqa: E402
from printkit.bl import analyze, core, cut, features, fillet, inserts, orient, rebuild, shape, split  # noqa: E402

faulthandler.enable()
OUT = os.path.join(HERE, "_out")
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    os.remove(os.path.join(OUT, f))


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    core.setup_mm_scene()


def prim(kind, name, **kw):
    bm = bmesh.new()
    if kind == "cube":
        bmesh.ops.create_cube(bm, size=kw.get("size", 20))
    elif kind == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=kw.get("seg", 64), v_segments=kw.get("seg", 64) // 2,
                                  radius=kw.get("r", 10))
    elif kind == "ico":
        bmesh.ops.create_icosphere(bm, subdivisions=kw.get("sub", 5), radius=kw.get("r", 10))
    elif kind == "cyl":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=kw.get("seg", 64), radius1=kw.get("r", 5),
                              radius2=kw.get("r", 5), depth=kw.get("h", 20))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if "at" in kw:
        core.transform(ob, __import__("mathutils").Matrix.Translation(kw["at"]))
    return ob


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ----------------------------------------------------------------------------- tests
def test_numpy_io_roundtrip():
    v = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], float)
    t = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    p = os.path.join(OUT, "tet.stl")
    stl.write_stl(p, v, t)
    v2, t2 = stl.read_stl(p)
    h = meshcheck.health(v2, t2)
    check(h["watertight"] and h["shells"] == 1 and not h["inside_out"], h)
    check(abs(h["volume_cm3"] - 1000 / 6 / 1000) < 1e-3, h)
    paint = np.array([0, 1, 4, 7])
    q = os.path.join(OUT, "tet.3mf")
    io3mf.write(q, [("tet", v, t, paint)])
    m = io3mf.read(q)
    check(list(m.parts[0].paint) == [0, 1, 4, 7], m.parts[0].paint)
    for s in range(1, 16):
        check(io3mf.decode_paint(io3mf.encode_paint(s)) == s, s)
    return h


def test_health_and_repair():
    fresh()
    c = prim("cube", "C")
    check(core.health(c)["ok"], "cube not ok")
    me = c.data
    bm = bmesh.new(); bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")
    bm.to_mesh(me); bm.free()
    check(not core.health(c)["watertight"], "hole not detected")
    h = core.repair(c)
    check(h["ok"], h)
    return h


def test_simplify_and_place():
    fresh()
    s = prim("sphere", "S", seg=256, r=10)
    before = len(s.data.polygons)
    rep = core.simplify(s, max_dev=0.02, verbose=False)
    check(rep["after"] < before / 3, rep)
    core.fit_height(s, 50.8)
    core.to_bed(s)
    mn, mx = core.bbox(s)
    check(abs(mx[2] - 50.8) < 1e-3 and abs(mn[2]) < 1e-6, (mn, mx))
    check(core.health(s)["ok"], "sphere broke")
    return rep


def test_analyze():
    fresh()
    # a T: overhanging bar on a post, plus a thin fin
    post = prim("cube", "T", size=10)
    core.scale(post, 1)
    bar = prim("cube", "bar", size=10)
    core.transform(bar, __import__("mathutils").Matrix.Diagonal((3, 1, 0.3, 1)))
    core.transform(bar, __import__("mathutils").Matrix.Translation((0, 0, 6.5)))
    fillet.boolean(post, bar, "UNION")
    core._remove(bar)
    fin = prim("cube", "fin", size=1)
    core.transform(fin, __import__("mathutils").Matrix.Diagonal((0.5, 8, 6, 1)))
    core.transform(fin, __import__("mathutils").Matrix.Translation((0, 6, 0)))
    fillet.boolean(post, fin, "UNION")
    core._remove(fin)
    core.to_bed(post)
    rep = analyze.report(post)
    check(rep["overhang_area_mm2"] > 150, rep["overhang_area_mm2"])
    check(rep["thinnest_mm"] is not None and rep["thinnest_mm"] < 0.6, rep["thinnest_mm"])
    check(rep["warnings"], "no warnings")
    analyze.mark(post, analyze.overhang_faces(post), "pk_overhang")
    a = analyze.section_area(post, 2.0)
    check(abs(a - 100 - 4) < 6, a)
    return {k: rep[k] for k in ("overhang_area_mm2", "thinnest_mm", "bed_contact_mm2", "warnings")}


def test_orient_and_base():
    fresh()
    # wedge lying on its tip -> should be laid on its big flat face
    w = prim("cube", "W", size=20)
    v = core.coords(w)
    v[v[:, 2] > 0, 0] *= 0.05
    core.set_coords(w, v)
    orient.rotate(w, (0, 1, 0), 135)
    s0 = orient.score(w, __import__("mathutils").Quaternion())
    best = orient.suggest(w)
    orient.apply(w, best[0]["rotation"])
    s1 = orient.score(w, __import__("mathutils").Quaternion())
    check(s1["bed_mm2"] > 300 and s1["support_mm3"] <= s0["support_mm3"], (s0, s1))
    fresh()
    sp = prim("sphere", "Ball", r=10)
    core.to_bed(sp)
    r = orient.flatten_bottom(sp, depth=1.0)
    check(r["bed_contact_mm2"] > 40, r)
    rep = orient.add_base(sp, shape="round", thickness=2, margin=3)
    check(rep["health"]["ok"], rep["health"])
    return {"oriented": s1, "flatten": r, "base": rep["base"]}


def test_fillet_union():
    fresh()
    # two overlapping well-tessellated spheres (like sculpted / scanned parts)
    a = prim("ico", "A", r=6, sub=5)
    b = prim("ico", "B", r=3.5, sub=5, at=(0, 0, 7))
    rep = fillet.union_fillet(a, b, radius=0.8)
    check(rep["health"]["ok"], rep["health"])
    check(rep["fillet_radius_est"] > 0.2, rep)
    return {k: rep[k] for k in ("seam_verts", "fillet_radius_est")} | {"tris": rep["health"]["triangles"]}


def test_loop_and_bend():
    fresh()
    body = prim("ico", "Body", r=10, sub=5)
    core.to_bed(body)
    rep = features.add_loop(body, center=(0, 0, 21), hole_d=3.0, outer_d=10, depth=4, fillet_radius=0.6)
    check(rep["health"]["ok"], rep["health"])
    # tail: a bent cylinder standing next to the body, joined at the base
    fresh()
    b = prim("cube", "Blk", size=10)
    tail = prim("cyl", "Tail", r=1.5, h=14, at=(0, 6.0, 2))
    fillet.boolean(b, tail, "UNION")
    core._remove(tail)
    core.to_bed(b)
    v = core.coords(b)
    part = features.select_part(b, seed=v[np.argmax(v[:, 2])], plane_point=(0, 0, 10.5), plane_normal=(0, 0, 1), max_fraction=0.6)
    check(0 < len(part) < len(v), len(part))
    r = features.rigid_bend(b, part, pivot=(0, 6.5, 10.5), angle_deg=25, axis=(1, 0, 0))
    check(r["moved_max"] > 1.0, r)
    return {"loop": rep["loop"], "bend": r}


def test_cut_pins():
    fresh()
    c = prim("cyl", "Tower", r=12, h=60)
    core.to_bed(c)
    res = cut.split(c, (0, 0, 30), (0, 0, 1), pins=2, pin_d=3, pin_len=8)
    check(len(res["parts"]) == 2 and len(res["pins"]) == 2, res)
    for h in res["health"]:
        check(h["watertight"] and h["shells"] == 1, h)
    zA = core.bbox(res["parts"][0])[1][2]
    zB = core.bbox(res["parts"][1])[0][2]
    check(abs(zA - 30) < 1e-3 and abs(zB - 30) < 1e-3, (zA, zB))
    fresh()
    big = prim("cube", "Big", size=100)
    core.scale(big, 1)
    core.transform(big, __import__("mathutils").Matrix.Diagonal((1, 1, 6, 1)))
    core.to_bed(big)
    r2 = cut.split_to_fit(big, bed=(256, 256, 256), pins=2)
    check(r2["slabs"] == 3 and all(core.bbox(p)[1][2] - core.bbox(p)[0][2] <= 251 for p in r2["parts"]), r2)
    return {"sites": res["sites"], "slabs": r2["slabs"]}


def test_shape_ops():
    fresh()
    s = prim("sphere", "Shell", r=15)
    r = shape.hollow(s, wall=2.0, drain_holes=[(0, 0, -15)], drain_d=4)
    check(r["health"]["watertight"] and r["health"]["self_intersections"] == 0, r)
    fresh()
    plate = prim("cube", "Plate", size=1)
    core.transform(plate, __import__("mathutils").Matrix.Diagonal((60, 4, 20, 1)))
    vol0 = core.health(plate)["volume_cm3"]
    r1 = shape.text(plate, "PRINT", at=(0, -2, 0), normal=(0, -1, 0), height=6, depth=0.6, mode="emboss")
    v1 = core.health(plate)["volume_cm3"]
    r2 = shape.text(plate, "KIT", at=(0, 2, 0), normal=(0, 1, 0), height=6, depth=0.6, mode="engrave")
    v2 = core.health(plate)["volume_cm3"]
    check(v1 > vol0 and v2 < v1, (vol0, v1, v2))
    check(core.health(plate)["watertight"], core.health(plate))
    h = shape.hole(plate, at=(25, 0, 10), axis=(0, 0, 1), d=3.4, depth=20, countersink=6.5)
    check(h["watertight"], h)
    m = shape.mirror(plate, "X")
    check(not core.health(m, False)["inside_out"], "mirror inside out")
    return {"hollow_shells": r["health"]["shells"], "text": (r1["width_mm"], r2["width_mm"]), "vol": (vol0, v1, v2)}


def test_inserts_and_paint():
    fresh()
    src = prim("ico", "Src", r=10, sub=6)
    core.to_bed(src)
    # paint a disc on the front (-Y) as state 4 and a small dot inside it as state 3
    states = np.zeros(len(src.data.polygons), np.int32)
    for p in src.data.polygons:
        c = p.center
        if c.y < 0:
            d = math.hypot(c.x, c.z - 10)
            if d < 3.5:
                states[p.index] = 4
            if math.hypot(c.x - 1.2, c.z - 11.2) < 0.7:
                states[p.index] = 3
    core.set_paint(src, states)
    tgt = core.duplicate(src, "Tgt")
    core.simplify(tgt, max_dev=0.02, verbose=False)
    tp = core.transfer_paint(src, tgt)
    check(tp.get(4, 0) > 10, tp)
    path, rep3 = core.export_3mf([tgt], OUT, "painted")
    check(rep3["paint"].get(4, 0) == tp[4] and rep3["watertight"], rep3)
    res = inserts.make_inserts(tgt, src, state=4, relief_states=(3,), names=["Eye"])
    r = res["reports"][0]
    check(r["min_gap_mm"] >= 0.09, r)
    check(r["health"]["watertight"], r)
    check(res["target_health"]["watertight"] and res["target_health"]["shells"] == 1, res["target_health"])
    pr = inserts.print_layout(res["inserts"])
    check(abs(core.bbox(pr[0])[0][2]) < 1e-6, "print copy not on bed")
    p, rep = core.export_stl(pr, OUT, "eye")
    check(rep["watertight"], rep)
    return {"paint": tp, "insert": {k: r[k] for k in ("min_gap_mm", "dome_fit_rms_um")}}



# ----------------------------------------------------------------------------- rebuild
def _obj_from_bm(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _wobble(o, amp=0.25, keep=None):
    """AI-style low-frequency wobble along vertex normals."""
    me = o.data
    V = core.coords(o)
    Nn = np.array([v.normal for v in me.vertices])
    w = amp * (np.sin(V[:, 0] * 0.45 + 1) * np.cos(V[:, 1] * 0.35) + 0.6 * np.sin(V[:, 2] * 0.5 + V[:, 0] * 0.2))
    if keep is not None:
        w[keep] = 0
    core.set_coords(o, V + Nn * w[:, None])


def _wall_faces(o, path, r, tol=0.6):
    """Faces on the side wall of a tube of radius r around path (not caps)."""
    path = np.asarray(path, float)
    me = o.data
    C = np.array([p.center for p in me.polygons])
    Nf = np.array([p.normal for p in me.polygons])
    Q, T = rebuild._polyline_nearest(path, C)
    d = np.linalg.norm(C - Q, axis=1)
    radial = (C - Q) / np.maximum(d, 1e-9)[:, None]
    return [i for i in range(len(C)) if abs(d[i] - r) < tol and Nf[i] @ radial[i] > 0.7]


def test_rebuild_cylinder():
    fresh()
    path = rebuild._resample(np.array([[0.3, -0.2, 0], [0.3, -0.2, 30]]), 0.5)
    o = _obj_from_bm("Pipe", rebuild.sweep(path, 11.87, seg=96))
    faces = _wall_faces(o, path, 11.87)
    _wobble(o, 0.25)
    vs, P, _ = rebuild.region_points(o, faces)
    true_r = float(np.linalg.norm((P - [0.3, -0.2, 0])[:, :2], axis=1).mean())   # wobble shifts the mean a little
    f = rebuild.fit(o, faces, "auto")
    check(f["kind"] == "cylinder", f.get("alternatives"))
    check(abs(f["r"] - true_r) < 0.03 and abs(f["axis"][2]) > 0.999, (f["r"], true_r, f["axis"]))
    f = rebuild.regularize(f, step=0.5)
    check(f["r"] == 12.0 and np.allclose(np.abs(f["axis"]), [0, 0, 1]), rebuild.describe(f))
    g = rebuild.preview(f)
    check(g.name == rebuild.GHOST, g.name)
    rep = rebuild.snap(o, faces, f, refine=0.6)
    check(rep["after_rms_mm"] < 1e-3 and rep["health"]["ok"], rep)
    return {"fit": rebuild.describe(f), "snap": {k: rep[k] for k in ("max_move_mm", "after_rms_mm", "region_verts")}}


def test_rebuild_cone_and_plane():
    fresh()
    ts = np.linspace(10, 30, 41)
    half = math.radians(20)
    path = np.outer(ts, [0, 0, 1])
    o = _obj_from_bm("Cone", rebuild.sweep(path, ts * math.tan(half), seg=96))
    faces = _wall_faces(o, path, 0, tol=1e9)
    faces = [i for i in range(len(o.data.polygons)) if abs(o.data.polygons[i].normal.z) < 0.9]
    _wobble(o, 0.15)
    f = rebuild.fit(o, faces, "cone")
    check(abs(math.degrees(f["half_angle"]) - 20) < 1.0, math.degrees(f["half_angle"]))
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=30, y_segments=20, size=10)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    plate = _obj_from_bm("Plate", bm)
    V = core.coords(plate)
    V[:, 2] += 0.15 * np.sin(V[:, 0] * 0.6) * np.cos(V[:, 1] * 0.4)
    core.set_coords(plate, V)
    fp = rebuild.fit(plate, list(range(len(plate.data.polygons))), "auto")
    check(fp["kind"] == "plane", fp.get("alternatives"))
    return {"cone_half_angle": round(math.degrees(f["half_angle"]), 2), "top": fp["kind"]}


def _hose_model():
    """A sagging hose between two couplings, fused into one wobbly mesh."""
    t = np.linspace(0, 1, 120)
    path = np.stack([-30 + 60 * t, 4 * np.sin(t * np.pi * 0.5), 40 - 18 * np.sin(np.pi * t)], 1)
    hose = _obj_from_bm("Hose", rebuild.sweep(path, 2.0, seg=40))
    _wobble(hose, 0.2)
    for i, (p, d) in enumerate(((path[0], path[0] - path[1]), (path[-1], path[-1] - path[-2]))):
        d = d / np.linalg.norm(d)
        cp = rebuild._resample(np.array([p - d * 4, p + d * 2]), 0.5)
        c = _obj_from_bm(f"Coupling{i}", rebuild.sweep(cp, 4.0, seg=64))
        fillet.boolean(hose, c, "UNION")
        core._remove(c)
    return hose, path


def test_rebuild_hose_tube():
    fresh()
    o, path = _hose_model()
    inner = rebuild._resample(path, 0.5)[8:-8]       # stay clear of the couplings
    faces = _wall_faces(o, inner, 2.0, tol=0.6)
    f = rebuild.fit(o, faces, "tube")
    check(abs(f["r"] - 2.0) < 0.1, f["r"])
    core_path = f["path"][f["ext"]:-f["ext"]]          # without the straight end extensions
    Q, _ = rebuild._polyline_nearest(path, core_path)
    path_err = float(np.linalg.norm(Q - core_path, axis=1).max())
    check(path_err < 0.35, path_err)
    f = rebuild.regularize(f, step=0.25)
    before_si = core.health(o)["self_intersections"]
    rep = rebuild.snap(o, faces, f, refine=0.5, blend=1.0)
    check(rep["health"]["self_intersections"] <= before_si, (before_si, rep["health"]["self_intersections"]))
    check(rep["health"]["watertight"] and rep["health"]["shells"] == 1, rep["health"])
    check(rep["after_rms_mm"] < 2e-3, rep)
    return {"fit": rebuild.describe(f), "path_err_mm": round(path_err, 3),
            "snap": {k: rep[k] for k in ("max_move_mm", "after_rms_mm")}, "self_int": rep["health"]["self_intersections"]}


def test_rebuild_grow():
    fresh()
    o, path = _hose_model()
    wall = set(_wall_faces(o, rebuild._resample(path, 0.5)[4:-4], 2.0, tol=0.6))
    mid = rebuild._resample(path, 0.5)
    seed = _wall_faces(o, mid[len(mid) // 2 - 2:len(mid) // 2 + 2], 2.0, tol=0.6)[:6]
    grown = set(rebuild.grow(o, seed, method="smooth", max_angle=20))
    cover = len(grown & wall) / len(wall)
    me = o.data
    coupling = {i for i in range(len(me.polygons))
                if min(np.linalg.norm(np.array(me.polygons[i].center) - path[0]),
                       np.linalg.norm(np.array(me.polygons[i].center) - path[-1])) < 6
                and i not in wall}
    leak = len(grown & coupling)
    check(cover > 0.9, cover)
    check(leak < 0.05 * len(grown), (leak, len(grown)))
    rebuild.show(o, grown)
    check(len(rebuild.selected(o)) == len(grown), "show/selected mismatch")
    return {"seed": len(seed), "grown": len(grown), "wall_cover": round(cover, 3), "leak": leak}


def test_rebuild_replace():
    fresh()
    base = prim("cube", "Base", size=20)
    path = rebuild._resample(np.array([[0, 0, 9], [0, 0, 25]]), 0.5)
    boss = _obj_from_bm("Boss", rebuild.sweep(path, 4.1, seg=64))
    _wobble(boss, 0.2)
    fillet.boolean(base, boss, "UNION")
    core._remove(boss)
    faces = _wall_faces(base, path[4:-2], 4.1, tol=0.6)
    f = rebuild.regularize(rebuild.fit(base, faces, "cylinder"), step=0.5)
    rep = rebuild.replace(base, faces, f, overlap=0.4)
    check(rep["health"]["watertight"], rep["health"])
    return {"fit": rebuild.describe(f), "health_ok": rep["health"]["ok"]}

def _select_ring(o, p, d, r, half=0.3):
    """Select the vertices of a thin ring around point p (axis d, radius < r)."""
    V = core.coords(o)
    d = np.asarray(d) / np.linalg.norm(d)
    rel = V - p
    ax = rel @ d
    rad = np.linalg.norm(rel - ax[:, None] * d, axis=1)
    m = (np.abs(ax) < half) & (rad < r)
    me = o.data
    old = np.zeros(len(me.vertices), bool)
    me.vertices.foreach_get("select", old)
    me.vertices.foreach_set("select", (old | m).tolist())
    me.edges.foreach_set("select", [False] * len(me.edges))
    return int(m.sum())


def test_split_hose():
    fresh()
    o, path = _hose_model()
    o.data.vertices.foreach_set("select", [False] * len(o.data.vertices))
    rp = rebuild._resample(path, 0.5)
    for i in (10, -11):
        d = rp[i + 1] - rp[i - 1]
        check(_select_ring(o, rp[i], d, 2.8) >= 10, "ring selection")
    sites = split.sites_from_selection(o)
    check(len(sites) == 2, [s["label"] for s in sites])
    pre = split.preview(o, sites)
    check(bpy.data.objects.get(split.GHOST) is not None, "ghost")
    res = split.split(o, sites, names=["Hose", "CouplingA", "CouplingB"])
    check(len(res["parts"]) == 3, res["touches"])
    check(sorted(res["touches"]["Hose"]) == ["A", "B"], res["touches"])
    for n, h in res["health"].items():
        check(h["watertight"] and h["shells"] == 1 and h["self_intersections"] == 0, (n, h))
    for r in res["sites"]:
        check(isinstance(r["key"], dict), r)
    lay = split.layout(res["parts"])
    check(all(abs(core.bbox(p)[0][2]) < 1e-4 for p in lay), "layout on bed")
    files = split.export(res["parts"], OUT, "hose")
    check(len(files) == 3 and all(rep["watertight"] for rep in files.values()), files)
    return {"preview": pre, "sites": res["sites"]}


def test_split_turret():
    fresh()
    body = prim("cube", "Body", size=1)
    core.transform(body, __import__("mathutils").Matrix.Diagonal((40, 30, 10, 1)))
    core.to_bed(body)
    tur = prim("cyl", "Turret", r=8, h=10, seg=96, at=(0, 0, 15))
    fillet.boolean(body, tur, "UNION")
    core._remove(tur)
    s = split.site((0, 0, 12.5), (0, 0, 1), near=(8, 0, 12.5), label="T1")
    res = split.split(body, [s])
    check(len(res["parts"]) == 2, res)
    for n, h in res["health"].items():
        check(h["ok"], (n, h))
    r = res["sites"][0]
    check(isinstance(r["key"], dict) and r["key"]["pocket_in"] == res["parts"][0].name, r)
    check(r["label"] and not r["label"].startswith("skipped"), r)
    return r


# ----------------------------------------------------------------------------- runner
def main():
    flt = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else ""
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and flt in n]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            res = fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s) {res}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {name} ({time.time() - t0:.1f}s)\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
