# Roadmap

Planned features, roughly in build order. Nothing here exists yet. Each feature
gets a test in `tests/run_tests.py` when it's built.

## Done

- **Primitive rebuild** (`bl.rebuild`): refit one selected piece of sloppy
  AI/scanned geometry as a true plane, cylinder, cone, sphere or bent tube.

## Next

### 1. Split + joints

Split hard-surface models into parts printed separately in different colors or
materials, then assembled.

- Split by shell, painted color, or a plane/region you pick.
- Joints: **glue keys/tabs** and **snap fits**, with clearances taken from a
  fit-test coupon.
- **Matching labels**: the same label embossed on one mating face and debossed
  on the other (A1↔A1, A2↔A2), so look-alike parts such as tank armor panels
  can only go back in one place. Labels sit on hidden mating faces.
- Lay each part out flat, best side down, for separate prints (not one AMS
  print).

### 2. Overhang fixer

Find small, irritating overhangs in published models and fix them so the
model prints without supports.

- Find and rank patches: mid-air islands, shallow ledges, long bridges (short
  bridges ignored).
- For each patch, recommend a fix with a close-up before/after: 45° fill
  underneath, reshape, teardrop hole, chamfer, or delete specks.
- **Review each patch**: only fixes you approve get applied.

## On hold (build when needed)

### Hard-surface refine ("plate mode" for `bl.rebuild`)

Select a piece of an AI-generated hard-surface model, such as an armor plate
on a tank, and refine it into clean geometry: flat faces, sharp edges, even
chamfers. Same workflow as primitive rebuild: select, grow, fit, preview,
approve, apply.

Nothing simple does this today. Blender's Planar Decimate keeps the wobble,
Bevel needs clean edges first, retopology tools (Quad Remesher, Instant
Meshes) keep melted edges, and CAD reverse-engineering software (Geomagic
Design X, QuickSurface) is expensive and aimed at scans.

Planned v1:

1. **Find the flat faces** in the selection (front, sides, existing chamfers).
   Non-flat bits such as rivets and bolts are left alone.
2. **Flatten**: fit a true plane to each face and snap its points onto it.
3. **Sharpen**: points in the melted band along an edge move onto the line
   where two faces meet; corner points move to the exact corner.
4. **Tidy**: make nearly parallel/square faces exactly so, or square to X/Y/Z.
5. **Chamfer (optional)**: a chamfer is one more flat face of even width
   between two others. Even out the AI's chamfers or add new ones of a set
   size, without Blender's Bevel.

Works in place on plates fused into the hull. Not in v1: curved plates,
rounded edges (chamfers only), rebuilding a loose plate as a new solid.

Open questions to settle before building:

- Mostly flat, angular plates, or curved ones (cast turrets) too?
- Even out existing chamfers, add new ones, or both?
- Keep rivets/bolts/hatches exactly, or OK to flatten small ones?
- Test on a real AI-generated hard-surface model.

## Later

- Thicken thin walls
- Symmetrize
- General AI mesh cleanup
- Elephant-foot chamfer on the bottom edge
- Threads
- Heat-set insert and magnet pockets
- Fit-test / tolerance coupons
- Print-in-place hinges
- Gridfinity / HSW helpers
- Before/after deviation heatmap
