"""Read 3MF files (Bambu Studio, PrusaSlicer, OrcaSlicer, generic) with numpy.

Handles:
  * meshes in 3D/3dmodel.model and in extra model parts (Bambu's 3D/Objects/*.model)
  * components (objects made of other objects) and build-item transforms
  * unit attribute (converted to millimetres)
  * per-triangle color painting (``paint_color`` / ``slic3rpe:mmu_segmentation``)

Uses regular expressions rather than an XML DOM: a 150 MB model parses in seconds
and with little memory. That is safe here because 3MF mesh XML is machine-written
and very regular.

Example
-------
>>> from printkit import io3mf
>>> m = io3mf.read("cat.3mf")
>>> for part in m.parts: print(part.name, part.vertices.shape, part.triangles.shape)
>>> v, t, paint = m.merged()           # everything on the build plate, in mm
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field

import numpy as np

UNIT_TO_MM = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0,
              "inch": 25.4, "foot": 304.8, "meter": 1000.0}

_RE_OBJECT = re.compile(r'<object\b([^>]*)>(.*?)</object>', re.S)
_RE_ATTR = re.compile(r'([\w:]+)="([^"]*)"')
_RE_VERTEX = re.compile(r'<vertex\s+x="([^"]+)"\s+y="([^"]+)"\s+z="([^"]+)"')
_RE_TRI = re.compile(r'<triangle\s+v1="(\d+)"\s+v2="(\d+)"\s+v3="(\d+)"([^>]*)/>')
_RE_COMPONENT = re.compile(r'<component\b([^>]*)/>')
_RE_ITEM = re.compile(r'<item\b([^>]*)/>')
_RE_UNIT = re.compile(r'<model\b[^>]*\bunit="([^"]+)"')
_RE_PAINT = re.compile(r'(?:paint_color|slic3rpe:mmu_segmentation)="([0-9A-Fa-f]+)"')
_RE_META_NAME = re.compile(r'<metadata\s+name="Title">([^<]*)</metadata>')


def decode_paint(code: str) -> int:
    """Decode one triangle's paint string to a single extruder/colour state.

    PrusaSlicer/Bambu encode a subdivision tree as hex nibbles read from the END
    of the string. A leaf nibble has its low 2 bits = 0 and the state in the high
    bits; state 3 means "3 + next nibble". Split triangles (mixed colours) return -1.
    0 means "not painted" (uses the object's default extruder).
    """
    if not code:
        return 0
    n = [int(c, 16) for c in reversed(code)]
    if n[0] & 3:
        return -1
    s = n[0] >> 2
    if s == 3:
        s = 3 + (n[1] if len(n) > 1 else 0)
    return s


def _attrs(s: str) -> dict:
    return dict(_RE_ATTR.findall(s))


def _matrix(s: str | None) -> np.ndarray:
    """3MF transform 'm00 m01 m02 m10 ... m32' (row-vector convention) -> 4x4 column-vector matrix."""
    M = np.eye(4)
    if s:
        a = np.array(s.split(), dtype=float).reshape(4, 3)
        M[:3, :3] = a[:3].T
        M[:3, 3] = a[3]
    return M


@dataclass
class Part:
    """One mesh placed on the build plate (transform already applied, millimetres)."""
    name: str
    vertices: np.ndarray            # (N,3) float64, mm
    triangles: np.ndarray           # (M,3) int64
    paint: np.ndarray               # (M,) int16, 0 = unpainted, -1 = mixed, k = extruder k
    source_object: str = ""
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))

    @property
    def size(self) -> np.ndarray:
        return self.vertices.max(0) - self.vertices.min(0)


@dataclass
class Model3MF:
    path: str
    parts: list
    unit: str
    application: str = ""
    title: str = ""

    def merged(self):
        """All parts as one mesh: (vertices, triangles, paint)."""
        vs, ts, ps, off = [], [], [], 0
        for p in self.parts:
            vs.append(p.vertices); ts.append(p.triangles + off); ps.append(p.paint); off += len(p.vertices)
        if not vs:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int16)
        return np.vstack(vs), np.vstack(ts), np.concatenate(ps)

    def paint_summary(self) -> dict:
        _, _, p = self.merged()
        u, c = np.unique(p, return_counts=True)
        return {int(k): int(v) for k, v in zip(u, c)}


def _parse_model_file(text: str, scale: float):
    """Return {object_id: dict(mesh=(v,t,paint) | None, components=[(id, path, M)], name)}"""
    objs = {}
    for attr_s, body in _RE_OBJECT.findall(text):
        a = _attrs(attr_s)
        oid = a.get("id")
        entry = {"name": a.get("name", f"object_{oid}"), "mesh": None, "components": []}
        if "<mesh" in body:
            v = np.array(_RE_VERTEX.findall(body), dtype=np.float64) * scale
            tris = _RE_TRI.findall(body)
            t = np.array([x[:3] for x in tris], dtype=np.int64).reshape(-1, 3)
            paint = np.zeros(len(tris), np.int16)
            for i, x in enumerate(tris):
                if x[3]:
                    m = _RE_PAINT.search(x[3])
                    if m:
                        paint[i] = decode_paint(m.group(1))
            entry["mesh"] = (v.reshape(-1, 3), t, paint)
        for cs in _RE_COMPONENT.findall(body):
            ca = _attrs(cs)
            path = ca.get("p:path") or ca.get("path")
            M = _matrix(ca.get("transform"))
            M[:3, 3] *= scale
            entry["components"].append((ca.get("objectid"), path, M))
        objs[oid] = entry
    return objs


def read(path: str) -> Model3MF:
    """Read a 3MF file. Returns every build item as a Part in millimetres."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        main = next((n for n in names if n.lower() == "3d/3dmodel.model"), None) \
            or next(n for n in names if n.lower().endswith(".model"))
        texts = {"/" + n: z.read(n).decode("utf-8", "replace") for n in names if n.lower().endswith(".model")}
    main_key = "/" + main
    um = _RE_UNIT.search(texts[main_key])
    unit = um.group(1) if um else "millimeter"
    scale = UNIT_TO_MM.get(unit, 1.0)
    app = re.search(r'<metadata name="Application">([^<]*)<', texts[main_key])
    title = _RE_META_NAME.search(texts[main_key])
    parsed = {k: _parse_model_file(t, scale) for k, t in texts.items()}

    def resolve(file_key, oid, M, depth=0):
        """Yield (name, v, t, paint, transform) for an object, expanding components."""
        if depth > 16:
            return
        ent = parsed.get(file_key, {}).get(oid)
        if ent is None:
            return
        if ent["mesh"] is not None:
            v, t, p = ent["mesh"]
            yield ent["name"], v, t, p, M
        for cid, cpath, CM in ent["components"]:
            yield from resolve(("/" + cpath.lstrip("/")) if cpath else file_key, cid, M @ CM, depth + 1)

    parts = []
    items = _RE_ITEM.findall(texts[main_key])
    for it in items:
        a = _attrs(it)
        if a.get("printable", "1") == "0":
            continue
        M = _matrix(a.get("transform"))
        M[:3, 3] *= scale
        for name, v, t, p, MM in resolve(main_key, a.get("objectid"), M):
            vw = v @ MM[:3, :3].T + MM[:3, 3]
            parts.append(Part(name=name, vertices=vw, triangles=t.copy(), paint=p.copy(),
                              source_object=a.get("objectid", ""), transform=MM))
    return Model3MF(path=path, parts=parts, unit=unit,
                    application=app.group(1) if app else "", title=title.group(1) if title else "")


# ----------------------------------------------------------------------------- writing
def encode_paint(state: int) -> str:
    """Inverse of decode_paint for whole-triangle colours (state >= 1). 0 -> '' (unpainted)."""
    if state <= 0:
        return ""
    if state < 3:
        return format(state << 2, "X")
    return format(state - 3, "X") + "C"


_CT = ('<?xml version="1.0" encoding="UTF-8"?>\n'
       '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
       '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
       '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
       '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
         'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def write(path: str, objects, title: str = "", application: str = "printkit") -> None:
    """Write a 3MF in millimetres.

    objects: list of (name, vertices (N,3), triangles (M,3), paint (M,) or None).
    Paint states are written as Bambu/Orca ``paint_color`` codes, so per-triangle colours
    survive into Bambu Studio (state k = filament k). Each object becomes one build item.
    """
    import html
    out = ['<?xml version="1.0" encoding="UTF-8"?>\n'
           '<model unit="millimeter" xml:lang="en-US" '
           'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
           f' <metadata name="Application">{html.escape(application)}</metadata>\n']
    if title:
        out.append(f' <metadata name="Title">{html.escape(title)}</metadata>\n')
    out.append(" <resources>\n")
    for i, (name, v, t, paint) in enumerate(objects, start=1):
        v = np.asarray(v, float)
        t = np.asarray(t, np.int64)
        out.append(f'  <object id="{i}" type="model" name="{html.escape(name)}">\n   <mesh>\n    <vertices>\n')
        out.append("".join(f'     <vertex x="{x:.6g}" y="{y:.6g}" z="{z:.6g}"/>\n' for x, y, z in v))
        out.append("    </vertices>\n    <triangles>\n")
        codes = [encode_paint(int(s)) for s in paint] if paint is not None else None
        rows = []
        for k, (a, b, c) in enumerate(t):
            extra = f' paint_color="{codes[k]}"' if codes and codes[k] else ""
            rows.append(f'     <triangle v1="{a}" v2="{b}" v3="{c}"{extra}/>\n')
        out.append("".join(rows))
        out.append("    </triangles>\n   </mesh>\n  </object>\n")
    out.append(" </resources>\n <build>\n")
    out.append("".join(f'  <item objectid="{i}"/>\n' for i in range(1, len(objects) + 1)))
    out.append(" </build>\n</model>\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CT)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("3D/3dmodel.model", "".join(out))
