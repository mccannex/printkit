"""Blender-side helpers. Import inside Blender:  from printkit.bl import core, fillet, features, inserts, view

Conventions used throughout:
  * scene units are millimetres (core.setup_mm_scene()); 1 Blender unit = 1 mm
  * transforms are baked into mesh data, objects stay at the origin
  * every destructive step can keep a copy in a hidden "Backup" collection
  * functions return plain dicts of measurements so results can be reported
"""
