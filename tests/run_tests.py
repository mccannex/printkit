"""printkit test suite - runs inside headless Blender on simple generated shapes.

    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --factory-startup --python-exit-code 1 --python tests/run_tests.py [-- name_filter]

Each test builds its own scene. Outputs go to tests/_out (git-ignored).
"""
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
from printkit.bl import analyze, core, cut, features, fillet, inserts, orient, shape  # noqa: E402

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


main()
