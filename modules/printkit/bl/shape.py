"""Shape edits: hollowing with drain holes, embossed/engraved text, holes, mirroring.

    from printkit.bl import shape
    shape.hollow("Bust", wall=2.0, drain_holes=[(0, 0, 0)], drain_d=4)   # resin / material saving
    shape.text("Plate", "PRINTKIT", at=(0, -10, 5), normal=(0, -1, 0), height=5, depth=0.6, mode="emboss")
    shape.hole("Bracket", at=(10, 0, 0), axis=(0, 0, 1), d=3.4, depth=20, countersink=6.5)
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import core, cut, fillet


def hollow(o, wall=2.0, drain_holes=(), drain_d=4.0, drain_axis=(0, 0, 1), check=True):
    """Make a closed mesh hollow with an inner wall of `wall` mm (even thickness).

    Builds an inward offset copy with the Solidify modifier, keeps it as the inner
    surface (flipped), and optionally drills drain holes through the wall at the given
    points along drain_axis. For FDM printing, infill usually does this job better;
    hollowing matters for resin printing and for very large decorative prints.
    """
    o = core.obj(o)
    core.backup(o, "solid")
    core.select_only(o)
    m = o.modifiers.new("pk_solidify", "SOLIDIFY")
    m.thickness = wall
    m.offset = -1.0
    m.use_even_offset = True
    m.use_quality_normals = True
    m.use_rim = False
    m.use_rim_only = False
    bpy.ops.object.modifier_apply(modifier=m.name)
    core.triangulate(o)
    rep = {"wall": wall}
    for p in drain_holes:
        c = cut._cylinder("_pk_drain", Vector(p) - Vector(drain_axis).normalized() * (wall + 1),
                          drain_axis, drain_d / 2, 2 * wall + 2)
        fillet.boolean(o, c, "DIFFERENCE")
        core._remove(c)
    if check:
        h = core.health(o)
        rep["health"] = h
        rep["inner_shells"] = h["shells"] - 1
        if h.get("self_intersections"):
            rep["warning"] = ("inner wall self-intersects (detail thinner than 2x wall). "
                              "Use a smaller wall, or remesh (core.voxel_remesh) first.")
    return rep


def text_mesh(name, body, height=5.0, depth=1.0, font=None, align="CENTER", spacing=1.0, bold=0.0):
    """Text as a closed mesh lying in XY (baseline at y=0, centred), extruded +Z by depth.
    bold: mm to widen every stroke by on each side (thin fonts print badly when small)."""
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = height / 0.7        # Blender's size is the em size; caps are ~0.7 em
    cu.extrude = depth / 2
    cu.align_x = align
    cu.space_character = spacing
    cu.offset = bold
    if font:
        cu.font = bpy.data.fonts.load(font, check_existing=True)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    core.select_only(ob)
    bpy.ops.object.convert(target="MESH")
    ob = bpy.context.active_object
    ob.data.transform(ob.matrix_world)
    ob.matrix_world = Matrix.Identity(4)
    core.triangulate(ob, merge_dist=1e-4)
    ob.data.transform(Matrix.Translation((0, 0, depth / 2)))
    return ob


def text(o, body, at, normal, up=(0, 0, 1), height=5.0, depth=0.6, mode="emboss", font=None,
         spacing=1.0, follow_surface=True):
    """Emboss (raise) or engrave (cut) text on a surface.

    at: point on/near the surface; normal: outward direction of that surface; up: which
    way the text's top points. With follow_surface the text is sunk so every letter
    touches the surface even where it curves (letters are extruded deep enough to reach).
    Keep strokes >= 2 x nozzle (0.8 mm): ~5 mm cap height minimum for 0.4 mm nozzles.
    """
    o = core.obj(o)
    n = Vector(normal).normalized()
    upv = Vector(up) - Vector(up).dot(n) * n
    upv.normalize()
    xv = upv.cross(n)
    b = core.bvh(o)
    hit = b.ray_cast(Vector(at) + n * 50, -n, 100)
    base = hit[0] if hit[0] is not None else Vector(at)
    # measure how much the surface falls away under the text footprint
    probe = text_mesh("_pk_probe", body, height, 0.1, font, spacing=spacing)
    pv = core.coords(probe)
    core._remove(probe)
    w = pv[:, 0].max() - pv[:, 0].min()
    sag = 0.0
    if follow_surface:
        for x in np.linspace(-w / 2, w / 2, 9):
            for y in np.linspace(0, height, 4):
                p = base + xv * x + upv * (y - height / 2)
                h = b.ray_cast(p + n * 20, -n, 60)
                if h[0] is not None:
                    sag = max(sag, -(h[0] - base).dot(n))
    # local frame: x along the text, y up, z out of the surface
    M = Matrix((xv.to_tuple() + (0,), upv.to_tuple() + (0,), n.to_tuple() + (0,), (0, 0, 0, 1))).transposed()
    if mode == "engrave":
        # flat-bottomed letters at least `depth` deep everywhere (deeper where a curved
        # surface rises above its lowest point under the text), reaching well above it
        lo, hi = -(depth + sag), 2.0
    else:
        # letters stand `depth` proud and reach down past where the surface falls away
        lo, hi = -(sag + 0.3), depth
    t = text_mesh(f"_pk_text_{mode}", body, height, hi - lo, font, spacing=spacing)
    t.data.transform(Matrix.Translation((0, -height / 2, lo)))
    t.data.transform(Matrix.Translation(base) @ M)
    fillet.boolean(o, t, "UNION" if mode == "emboss" else "DIFFERENCE")
    core._remove(t)
    return {"mode": mode, "width_mm": round(float(w), 2), "height_mm": height, "depth_mm": depth,
            "surface_sag_mm": round(sag, 3), "health": core.health(o, False)}


def hole(o, at, axis=(0, 0, 1), d=3.4, depth=10.0, countersink=None, counterbore=None, cb_depth=3.0):
    """Drill a round hole starting at `at` going along -axis (axis = outward direction).
    countersink: head diameter for a 90-deg countersink; counterbore: (diameter) with cb_depth.
    Common clearances: M3 3.4 mm, M4 4.5 mm, M5 5.5 mm (FDM holes print ~0.1-0.2 mm small)."""
    o = core.obj(o)
    ax = Vector(axis).normalized()
    start = Vector(at) + ax * 1.0
    c = cut._cylinder("_pk_hole", start, -ax, d / 2, depth + 1.0)
    fillet.boolean(o, c, "DIFFERENCE")
    core._remove(c)
    if counterbore:
        c = cut._cylinder("_pk_cb", start, -ax, counterbore / 2, cb_depth + 1.0)
        fillet.boolean(o, c, "DIFFERENCE")
        core._remove(c)
    if countersink:
        bm = bmesh.new()
        r1, r0 = countersink / 2 + 1.0, d / 2
        hgt = r1 - r0
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r1, radius2=r0, depth=hgt)
        me = bpy.data.meshes.new("_pk_cs")
        bm.to_mesh(me)
        bm.free()
        cs = bpy.data.objects.new("_pk_cs", me)
        bpy.context.scene.collection.objects.link(cs)
        # cone axis +Z: wide end at +hgt/2. Wide end sits 1 mm above the surface.
        R = Vector((0, 0, 1)).rotation_difference(ax).to_matrix().to_4x4()
        cs.data.transform(Matrix.Translation(Vector(at) + ax * (1.0 - hgt / 2)) @ R)
        fillet.boolean(o, cs, "DIFFERENCE")
        core._remove(cs)
    return core.health(o, False)


def mirror(o, axis="X", name=None):
    """Mirrored copy (fixes normals). Handy for left/right parts."""
    o = core.obj(o)
    m = core.duplicate(o, name or o.name + "_mirror")
    s = {"X": (-1, 1, 1), "Y": (1, -1, 1), "Z": (1, 1, -1)}[axis.upper()]
    m.data.transform(Matrix.Diagonal(s + (1,)))
    m.data.flip_normals()
    m.data.update()
    return m
