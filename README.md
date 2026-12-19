# printkit

Python helpers for preparing downloaded or sculpted models for FDM 3D printing in
Blender. Each function does one job, checks its own result and returns its
measurements. They're built to be driven by Claude through the Blender MCP, but you can
also use them from Blender's Python console.

It grew out of turning a 1.8M-triangle Bambu Studio figure into a keychain: simplify,
resize, fuse a filleted keyring loop, strengthen the tail, and cut separate-colour eye
inserts.

## What it does

| Module | Functions |
|---|---|
| `printkit.io3mf` | Fast 3MF reader that keeps Bambu/Prusa colour painting (`paint_color`, `mmu_segmentation`); 3MF writer that writes paint back |
| `printkit.stl`, `printkit.meshcheck` | STL/PLY read and write; watertight, shell, volume and degenerate checks (numpy only, no Blender) |
| `bl.core` | mm scene setup, import (3MF/STL/OBJ/PLY), `health`, `repair`, `voxel_remesh`, `simplify` to a surface tolerance, `fit_height`, `to_bed`, `backup`, paint transfer, versioned and verified STL/3MF export |
| `bl.analyze` | Printability report: overhangs, thin walls, bed contact, cross-section area, problem highlighting |
| `bl.orient` | Rank orientations by support and bed contact, lay a face flat, flatten the bottom, add a round/oval/rect base |
| `bl.fillet` | Booleans with solver fallback; union plus an outward-only fillet (adds material in the corner, never thins nearby parts) |
| `bl.features` | Donut keyring loops; rigid bend of a protruding part (tail, limb) with no stretching |
| `bl.inserts` | Painted regions become clean flat-backed inserts plus glue sockets (with 45° roof relief), and flat print copies |
| `bl.cut` | Split along a plane with dowel or peg alignment pins; auto-split to fit the build volume |
| `bl.shape` | Hollow with drain holes, embossed or engraved text that follows the surface, screw holes with countersink or counterbore, mirror |
| `bl.view` | Reliable close-up and fit-to-object viewport framing for checking work (solid shading only) |

## Setup

1. In Blender, add `C:\Code\personal\printkit` under **Preferences → File Paths → Script
   Directories**. Blender then puts `modules/` on its Python path at startup. (I've already
   done this for this machine's Blender 5.3.)
2. In Blender Python:

   ```python
   from printkit.bl import core, analyze, orient, cut, shape, fillet, features, inserts, view
   ```

3. Claude Code picks up the workflow from the skill in `skill/SKILL.md`, which is installed
   to `~/.claude/skills/printkit/`. After editing the skill, copy it there again.

## Example

```python
from printkit.bl import core, analyze, features, orient

core.setup_mm_scene()
orig = core.import_3mf(r"C:\Users\me\Downloads\figure.3mf", "Fig_Original")
fig = core.duplicate(orig, "Fig")
core.simplify(fig, max_dev=0.02)                 # 1.8M -> ~37k triangles, surface within 0.02 mm
core.fit_height([fig, orig], 50.8)               # 2 in tall, original kept aligned
core.to_bed([fig, orig])
print(analyze.report(fig)["warnings"])
features.add_loop(fig, center=(0, -11, 46), hole_d=3.4, outer_d=12.8, depth=5, tilt_deg=15)
core.transfer_paint(orig, fig)                   # keep the Bambu colour painting
core.export_3mf([fig], r"C:\Users\me\3D Objects\2026-12-19_figure", "figure")   # figure_v1.3mf
```

## Tests

Runs headless on generated shapes, in about 45 s:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python tests\run_tests.py
```

Add `-- name` to run only the tests whose name contains `name`. Output goes to `tests/_out/`.

## Gotchas

- Use solid shading when checking in Blender; rendered EEVEE previews crashed Blender 5.3.1.
- Fillets want fairly even triangles near the joint, as scans and sculpts have. Long
  CAD-style sliver triangles can fold; densify or voxel-remesh first.
- Booleans try EXACT, then MANIFOLD, then FLOAT, and raise an error if every solver fails
  (usually touching or coplanar faces, or an open input mesh).
- 3MF colours are written as Bambu `paint_color` codes (state k = filament k). Check in
  Bambu Studio that the filament slots match.

## Related tools

- [3D Print Toolbox](https://projects.blender.org/extensions/print3d_toolbox): Blender's
  official checks (overhang, thin wall, sharp edges, intersections) and cleanup. It's a
  good second opinion on our `analyze.report`.
- [threemf-io](https://extensions.blender.org/add-ons/threemf-io/): full 3MF import/export
  in Blender, including materials.
- [mcp-printable](https://pypi.org/project/mcp-printable/): an MCP server focused on
  designing new FDM parts in Blender, with validation tools and skills.
- trimesh, PyMeshLab, manifold3d: mesh processing outside Blender, for batch jobs.
