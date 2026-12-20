"""Reliable viewport framing for checking work (then call the MCP `look` tool, mode="viewport").

Never use rendered shading for checks: EEVEE crashed Blender 5.3.1. These helpers set
solid shading and move the viewport camera directly, which avoids the "distance is from
the target's centre" framing surprises of look(mode="angles").

    from printkit.bl import view
    view.closeup((0, -12, 46), direction=(0.3, -1, 0.5), distance=25)   # then look()
    view.frame("Cat", direction="front")
    view.isolate(["Eye_L", "Eye_R"]); ...; view.show_all()
"""
from __future__ import annotations

import bpy
from mathutils import Vector

from . import core

DIRS = {"front": (0, -1, 0.15), "back": (0, 1, 0.15), "left": (-1, 0, 0.15), "right": (1, 0, 0.15),
        "top": (0, -0.01, 1), "bottom": (0, 0.01, -1), "three_quarter": (0.7, -1, 0.6)}


def _space():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return area.spaces.active
    raise RuntimeError("no 3D viewport (background mode?)")


def solid(color_type="OBJECT", overlays=False):
    """Solid shading. overlays: False (clean model only), True (Blender default), or
    "clean" (overlays on, so wire ghosts from rebuild.preview show, but no grid, axes,
    cursor, text or outlines)."""
    sp = _space()
    sp.shading.type = "SOLID"
    sp.shading.color_type = color_type
    ov = sp.overlay
    ov.show_overlays = bool(overlays)
    clean = overlays == "clean"
    for attr in ("show_floor", "show_axis_x", "show_axis_y", "show_axis_z", "show_cursor",
                 "show_text", "show_stats", "show_extras", "show_outline_selected",
                 "show_object_origins", "show_relationship_lines"):
        if hasattr(ov, attr):
            setattr(ov, attr, not clean)


def closeup(point, direction=(0, -1, 0.3), distance=25.0, overlays=False):
    """Look at `point` (mm) from `direction` (or a name in DIRS) at `distance` mm."""
    sp = _space()
    d = Vector(DIRS.get(direction, direction) if isinstance(direction, str) else direction).normalized()
    r3 = sp.region_3d
    r3.view_perspective = "PERSP"
    r3.view_location = Vector(point)
    r3.view_distance = distance
    r3.view_rotation = d.to_track_quat("Z", "Y")
    solid(overlays=overlays)


def frame(objects, direction="front", margin=1.25, overlays=False):
    """Fit objects in view from a direction."""
    mn = Vector((1e9,) * 3)
    mx = Vector((-1e9,) * 3)
    for o in core.objs(objects):
        a, b = core.bbox(o)
        mn = Vector(map(min, mn, a))
        mx = Vector(map(max, mx, b))
    c = (mn + mx) / 2
    closeup(c, direction, (mx - mn).length * margin * 1.1, overlays)


def isolate(objects):
    keep = {o.name for o in core.objs(objects)}
    for o in bpy.context.view_layer.objects:
        o.hide_set(o.name not in keep)


def show_all(exclude_collections=("Backup", "Print Layout")):
    for o in bpy.context.view_layer.objects:
        if not any(c.name in exclude_collections for c in o.users_collection):
            o.hide_set(False)
    solid(overlays=True)


def show_attribute(name=None):
    """Solid shading coloured by the active colour attribute (e.g. analyze.mark output)."""
    sp = _space()
    sp.shading.type = "SOLID"
    sp.shading.color_type = "VERTEX"


def color(o, rgba):
    """Viewport colour for an object (shown with solid shading, color_type OBJECT)."""
    core.obj(o).color = rgba
