---
name: printkit
description: Prepare and edit 3D models (STL, 3MF, OBJ) for 3D printing in the user's live Blender via the Blender MCP, using the printkit Python toolkit. Use whenever the user wants to import, check, simplify, resize, orient, repair, cut, hollow, add text/holes/bases/keyring loops, fillet joints, strengthen fragile parts, make separate-colour inserts, preserve Bambu colour painting, or export STL/3MF for printing.
---

# printkit: 3D-print prep in Blender

printkit is the user's print-prep toolkit: prefer its functions over writing fresh bpy
code, and add to it (with a test) when a new operation will be reused.

## Your setup (edit this section)

- printkit folder: `C:\Code\printkit`  (the clone containing `modules/`)
- Printer: Bambu P1S, 0.4 mm nozzle, 0.2 mm layers, build volume 256 x 256 x 256 mm
- Slicer: Bambu Studio
- Projects: `~/3D Objects/YYYY-MM-DD_kebab-name/` holding the source file, the working
  .blend and every exported version

## Setup (every session)

printkit is on Blender's script path (Preferences > File Paths > Script Directories =
the printkit folder above), so in `execute_blender_code`:

```python
import sys; sys.path.append(r"C:\Code\printkit\modules")   # the printkit folder + \modules; harmless if already there
from printkit.bl import core, analyze, orient, cut, shape, fillet, features, inserts, rebuild, split, view
```

After editing toolkit files, reload: `for k in [k for k in sys.modules if k.startswith("printkit")]: del sys.modules[k]` then re-import.
Read a module's docstring (`help(module)`) for its full API.

## Rules

- **Never use rendered shading.** EEVEE crashed Blender 5.3.1. `look` with `shading="solid"`
  only; for close-ups call `view.closeup(point, direction, distance)` then `look(mode="viewport")`.
- Scene units are mm (`core.setup_mm_scene()`); transforms are baked into mesh data; models sit on Z=0.
- Before any destructive step: `core.backup(obj, "tag")` (hidden "Backup" collection).
- Keep companion objects aligned by passing them together: `core.fit_height([work, original], 50.8)`.
- After every geometric change check `core.health(obj)` (`ok` must be True: one watertight shell,
  no self-intersections) and report numbers, not adjectives.
- Exports are versioned (`name_vN.stl`), never overwrite, and are read back to verify.
- Save work in the project folder layout from "Your setup".
- Ask the user the number of clarifying questions they request before starting work.

## Workflow

1. **Import**: `core.import_3mf(path, "X_Original")` (fast, keeps Bambu paint as face attribute
   `paint`) or `core.import_stl(path)`. Work on a copy: `x = core.duplicate(orig, "X")`.
2. **Check**: `analyze.report(x)` -> health, overhangs, thin walls, bed contact, warnings.
   Highlight problems: `analyze.mark(x, analyze.overhang_faces(x)); view.show_attribute()`.
3. **Simplify** heavy meshes: `core.simplify(x, max_dev=0.02)` (keeps the surface within 0.02 mm).
4. **Size / place**: `core.fit_height([x, orig], mm)`, `core.to_bed([x, orig])`,
   `orient.suggest(x)` + `orient.apply(x, best["rotation"])`, `orient.lay_flat(...)`.
5. **Edit** (each returns a report with health):
   - repair: `core.repair(x)` (light) or `core.voxel_remesh(x, 0.1)` then simplify (heavy)
   - fused features: `fillet.union_fillet(x, part, radius=0.8)` (outward-only, never thins parts)
   - keyring loop: `features.add_loop(x, center, hole_d, outer_d, depth, tilt_deg, fillet_radius)`
   - fragile part (tail/limb): `features.select_part` -> `features.rigid_bend` ->
     `fillet.self_union_fillet` (rotate rigidly; never stretch, it bulges the middle)
   - colour inserts from painting: `inserts.make_inserts(x, orig, state, relief_states)` then
     `inserts.print_layout(...)` (glue fit: 0.2 mm clearance, 0.1 mm glue gap, 0.3 mm recess)
   - keep colours on an edited mesh: `core.transfer_paint(orig, x)` then `core.export_3mf`
   - cut to fit / multi-part: `cut.split(x, plane_co, plane_no, pins=2)`, `cut.split_to_fit(x)`
   - base / adhesion: `orient.flatten_bottom(x, 0.4)`, `orient.add_base(x, "round")`
   - text: `shape.text(x, "ABC", at, normal, height=5, depth=0.6, mode="emboss"|"engrave")`
   - screw holes: `shape.hole(x, at, axis, d=3.4, depth, countersink=6.5)`
   - hollow (resin / huge prints): `shape.hollow(x, wall=2, drain_holes=[...])`
   - sloppy AI / scanned piece -> exact shape (ONE piece at a time, never the whole model):
     ask the user to select a few faces of it in Edit Mode, then
     `faces = rebuild.grow(x, rebuild.selected(x))` (show it with `rebuild.show`),
     `f = rebuild.regularize(rebuild.fit(x, faces, "auto"|"cylinder"|"cone"|"tube"...), step=0.25)`,
     report `rebuild.describe(f)` + `rebuild.preview(f)` (close-up with `view.closeup(..., overlays="clean")`
     so the wire ghost shows), and only after the user approves `rebuild.snap(x, faces, f)`.
     Keep fits in `rebuild.FITS[name]` and pass `like=` to align later pieces (coaxial/parallel).
   - separate parts at joints (different colours/materials, glued): ask the user to select a
     ring of vertices/edges around each joint in Edit Mode, then
     `sites = split.sites_from_selection(x)`, report `split.preview(x, sites)` (cut outlines as a
     ghost, key/label sizes; close-up with `overlays="clean"`), and after approval
     `res = split.split(x, sites, names=[...largest first])`, `split.layout(res["parts"])`,
     `split.export(res["parts"], folder, base)`. Glue only: D-key 0.2 mm clearance, same label
     debossed on both mating faces. Use the user's description to name parts.
6. **Look** at the result in close-up from 2-4 angles before reporting.
7. **Export**: `core.export_stl([x], folder, "name")` or `core.export_3mf([x], folder, "name")`
   (keeps paint). Save the .blend in the project folder: `core.save_blend(path)`.

## Printing guidance to apply

- Walls >= 0.8 mm (2 perimeters); text strokes >= 0.8 mm (>= 5 mm cap height); details < 0.4 mm vanish.
- Overhangs beyond 45 deg need support; prefer reorienting or adding chamfers.
- Small holes print 0.1-0.2 mm undersize; screw clearance M3 3.4 / M4 4.5 / M5 5.5 mm.
- Loops, pins and thin stalks are strongest printed upright (layers across the load path, not along it).
- Slip/glue fits 0.2 mm per side, press fits ~0.1 mm; test-print critical fits.

## Known limits

- Fillets want reasonably even triangles near the joint (scans/sculpts are fine). Long CAD-style
  slivers: densify or `core.voxel_remesh` first.
- Inserts expect roughly star-shaped painted regions (eyes, badges, buttons).
- `orient.suggest` ignores layer-line strength; check functional parts yourself.

## Tests

`"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python <printkit folder>\tests\run_tests.py`
Add a test to `tests/run_tests.py` for every new function.
