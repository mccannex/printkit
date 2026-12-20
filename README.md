# printkit

**Blender helpers for getting downloaded and sculpted models ready for 3D printing.**

printkit is a Python package that runs inside Blender. Each function does one print-prep
job: simplify a 2-million-triangle download, scale it to size, check it for printing
problems, fuse on a keyring loop with a smooth fillet, cut it into parts with alignment
pins, or turn painted eyes into separate inserts. Each one checks its own result and
returns plain measurements.

It's designed to be driven by an AI assistant (Claude, through a
[Blender MCP server](https://github.com/ahujasid/blender-mcp)), and it ships with a
[Claude Code skill](skill/SKILL.md) for that. It works just as well from Blender's
Python console or your own scripts.

## Why

Most print-prep tools either check a model (non-manifold edges, overhangs) or
design new parts from scratch. printkit is for the step in between: **editing a model
you already have** so it prints well. It started as a one-off project: turning a
1.8M-triangle multi-colour figure from Bambu Studio into a sturdy keychain. Every
operation from that project became a tested, reusable function.

## Features

| Module | What it does |
|---|---|
| `printkit.io3mf` | Fast 3MF reader (numpy, ~15 s for 1.8M triangles) that keeps **Bambu Studio / PrusaSlicer colour painting**; 3MF writer that writes the painting back |
| `printkit.stl`, `printkit.meshcheck` | STL/PLY read and write, watertight / shell / volume checks. Plain numpy, no Blender needed |
| `bl.core` | mm scene setup, import, `health` report, `repair`, `voxel_remesh`, **`simplify` to a surface tolerance** (e.g. 0.02 mm), `fit_height`, `to_bed`, backups, **paint transfer** onto edited meshes, versioned STL/3MF export that is read back to verify |
| `bl.analyze` | Printability report: overhangs, thin walls, bed contact, cross-section area, highlighting of problem faces |
| `bl.orient` | Rank print orientations by support volume and bed contact, lay a face flat, flatten the bottom, add a display base |
| `bl.fillet` | Booleans that fall back to another solver when one fails; **union with an outward-only fillet** (adds material in the corner, never thins nearby features) |
| `bl.features` | Donut keyring loops; **rigid bends** of protruding parts (tails, limbs) back into the body without stretching them |
| `bl.inserts` | Painted colour regions become **separate inserts with glue sockets**: clean rounded edges, recess, clearance, and a 45° socket roof so the part prints upright |
| `bl.cut` | Split along a plane with dowel or peg alignment pins; split automatically to fit your build volume |
| `bl.shape` | Hollow with drain holes, embossed or engraved text that follows curved surfaces, screw holes with countersink or counterbore, mirror |
| `bl.rebuild` | **Primitive rebuild** for sloppy (AI-generated, scanned) geometry: target one piece by selecting it in Blender (optionally grown from a few faces), fit a plane, cylinder, cone, sphere or **bent tube** (hose, cable, curved pipe), clean the fit up (round sizes, snap axes, align with earlier pieces), preview it as a ghost, then snap the surface exactly onto it |
| `bl.split` | **Split into parts at joints you pick**: select a ring of vertices around each joint (where a hose meets its couplings, a turret meets the hull), and it cuts only that cross-section, caps the cuts flat, adds a **D-shaped glue key** (the flat stops it rotating) and debosses the **same label on both mating faces** so look-alike parts go back in the right place. Then lays the parts out for printing and exports one STL each |
| `bl.view` | Close-up and fit-to-object viewport framing for visual checks |

## Requirements

- Blender 4.2 or newer. Developed and tested on **Blender 5.3**. The MANIFOLD boolean
  solver is used when Blender provides it.
- Nothing else: Blender's bundled Python has numpy.

## Install

1. Clone the repo anywhere:

   ```powershell
   git clone https://github.com/mccannex/printkit.git C:\Code\printkit
   ```

2. In Blender, open **Edit → Preferences → File Paths → Script Directories**, click **+**,
   and choose the cloned folder (the one that contains `modules/`). Then restart Blender,
   which adds `modules/` to its Python path.
3. Check it in Blender's Python console:

   ```python
   from printkit.bl import core, analyze
   ```

To use the Claude Code skill, copy `skill/SKILL.md` to `~/.claude/skills/printkit/SKILL.md`
and edit its "Your setup" section for your printer and folders.

## Quick start

```python
from printkit.bl import core, analyze, features

core.setup_mm_scene()                                   # 1 Blender unit = 1 mm
orig = core.import_3mf(r"C:\path\to\figure.3mf", "Fig_Original")
fig = core.duplicate(orig, "Fig")

core.simplify(fig, max_dev=0.02)        # e.g. 1.8M -> 37k triangles, surface within 0.02 mm
core.fit_height([fig, orig], 50.8)      # 2 in tall; the original stays aligned
core.to_bed([fig, orig])
print(analyze.report(fig)["warnings"])

features.add_loop(fig, center=(0, -11, 46), hole_d=3.4, outer_d=12.8, depth=5,
                  tilt_deg=15, fillet_radius=0.8)
print(core.health(fig))                 # one watertight shell, no self-intersections?

core.transfer_paint(orig, fig)          # carry the colour painting over to the edited mesh
core.export_3mf([fig], r"C:\path\to\project", "figure")   # -> figure_v1.3mf, verified
```

More examples are in the module docstrings (`help(printkit.bl.inserts)`) and in
[`tests/run_tests.py`](tests/run_tests.py).

### Rebuilding a sloppy piece

Select a few faces of the piece in Edit Mode, then:

```python
from printkit.bl import rebuild

faces = rebuild.grow("Model", rebuild.selected("Model"))   # spread to the whole hose, stop at creases
f = rebuild.fit("Model", faces, "tube")                    # or "auto", "cylinder", "cone", ...
f = rebuild.regularize(f, step=0.25)                       # round the diameter, snap axes
print(rebuild.describe(f)); rebuild.preview(f)             # check the ghost before changing anything
rep = rebuild.snap("Model", faces, f)                      # surface now exactly on the shape
```

Where the piece meets a different surface at a crease (a hose meeting a coupling), the
seam stays put and the correction fades in just inside the piece, so the neighbour isn't
distorted. `rebuild.FITS` keeps earlier fits, so you can pass `like=` to make the next
piece parallel or coaxial with one you've already done.

### Splitting into parts

In Edit Mode, select a ring of vertices or edges around each joint (an edge loop, or
just 5+ vertices spread around it), then:

```python
from printkit.bl import split

sites = split.sites_from_selection("Model")       # one site per ring: A, B, C...
print(split.preview("Model", sites))              # cut outlines as a ghost + key/label sizes
res = split.split("Model", sites, names=["Hose", "CouplingA", "CouplingB"])  # largest first
split.layout(res["parts"])                        # print copies, best side down
split.export(res["parts"], folder, "model")       # one verified STL per part
```

Each cut only goes through the cross-section the ring sits on, so the rest of the model is
untouched. Keys are sized to the cut face (up to Ø6 mm, 0.2 mm glue clearance per side)
and shrink to make room for the label; faces too small for a key or a label get a plain
butt joint and the report says so. `split.site(co, normal, near=...)` defines a joint by
hand instead of by selection.

### Conventions

- Units are millimetres, and models sit on Z = 0 (the print bed).
- Transforms are baked into mesh data, so objects stay at the origin.
- Functions return dicts of measurements; geometry edits include a `health` report.
- Destructive steps can keep a copy in a hidden `Backup` collection (`core.backup`).
- Exports never overwrite: `name_v1.stl`, `name_v2.stl`, and so on.

## Tests

The suite builds simple shapes and exercises every module in headless Blender, in
about 45 seconds:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python tests\run_tests.py
```

Add `-- fillet` to run only the tests whose name contains "fillet". Output files go to
`tests/_out/`.

## Known limits

- **Fillets** want fairly even triangles near the joint, as scans and sculpts have.
  CAD-style long sliver triangles can fold, so densify or `voxel_remesh` first.
- **Inserts** expect roughly star-shaped painted regions (eyes, badges, buttons).
- **Rebuild** works on one piece at a time. Bent tubes need a circular cross-section and
  should be selected without their end caps or couplings. `rebuild.replace` (swap the
  region for a fresh solid) is experimental; `snap` is the dependable path.
- **Split** joints are for glue only (no snap fits yet). Labels need about 3 x 3 mm of cut
  face beside the key, so thin hoses and rods get a key but no label.
- **Orientation suggestions** ignore layer-line strength; for functional parts, check
  which way the load runs.
- **3MF colours** are written as Bambu `paint_color` codes (state *k* = filament *k*).
  Check the filament slots in your slicer.
- If you check models visually, use **solid shading**: rendered EEVEE previews crashed
  Blender 5.3.1 while this was being built.

## Roadmap

Planned features (split + joints, an overhang fixer, hard-surface refine and more) are
in [ROADMAP.md](ROADMAP.md).

## Related projects

- [3D Print Toolbox](https://projects.blender.org/extensions/print3d_toolbox): Blender's
  official checks and cleanup tools. A good second opinion on `analyze.report`.
- [threemf-io](https://extensions.blender.org/add-ons/threemf-io/): full 3MF import and
  export for Blender.
- [mcp-printable](https://pypi.org/project/mcp-printable/): an MCP server for designing
  new FDM parts in Blender.
- [trimesh](https://github.com/mikedh/trimesh),
  [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab),
  [manifold3d](https://github.com/elalish/manifold): mesh processing outside Blender.

## License

[MIT](LICENSE)
