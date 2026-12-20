"""printkit - helpers for preparing 3D models for printing.

File-level modules (plain Python + numpy, work anywhere):
    printkit.io3mf      read Bambu/Prusa/generic 3MF files, incl. color paint
    printkit.stl        read/write binary STL, PLY export
    printkit.meshcheck  watertight / shells / volume checks on numpy meshes

Blender modules (need bpy; import inside Blender):
    printkit.bl.core      import, health, repair, remesh, simplify, scale/bed, backup, paint, STL/3MF export
    printkit.bl.analyze   overhangs, thin walls, bed contact, section area, problem highlighting
    printkit.bl.orient    suggest/apply orientation, lay flat, flatten bottom, add base
    printkit.bl.fillet    booleans with solver fallback, union + outward-only fillet, self-union
    printkit.bl.features  keyring loop, rigid bend of a part (tails, limbs)
    printkit.bl.inserts   painted regions -> separate inserts + glue sockets
    printkit.bl.cut       split with alignment pins, split to fit the build volume
    printkit.bl.shape     hollow + drain holes, emboss/engrave text, screw holes, mirror
    printkit.bl.rebuild   fit exact shapes (plane/cylinder/cone/sphere/bent tube) to ONE selected
                          piece, preview, and snap the sloppy surface onto them
    printkit.bl.split     split into separately printed parts at joints you select (a ring per
                          joint), with D-shaped glue keys and matching debossed labels
    printkit.bl.view      reliable close-up / fit framing (solid shading only)

Tests: tests/run_tests.py in headless Blender (see README).
"""
__version__ = "0.1.0"
