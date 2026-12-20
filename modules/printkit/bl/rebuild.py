"""Primitive rebuild: replace sloppy geometry (AI-generated, scanned, sculpted) on ONE
targeted piece of a model with an exact shape - plane, cylinder, cone, sphere, or a
bent tube (hose / cable / pipe swept along a curved path).

Always a focused operation, one piece at a time:

    from printkit.bl import rebuild
    faces = rebuild.selected("Model")                  # faces selected in Edit Mode
    faces = rebuild.grow("Model", faces)               # optional: grow a few seed faces
    rebuild.show("Model", faces)                       # select them so the user can see
    f = rebuild.fit("Model", faces, "auto")            # or "cylinder", "tube", ...
    f = rebuild.regularize(f, step=0.5, like=rebuild.FITS.get("lip"))
    print(rebuild.describe(f)); rebuild.preview(f)     # ghost + report -> user approves
    rep = rebuild.snap("Model", faces, f)              # move that surface onto the shape
    rebuild.FITS["hose"] = f                           # so later pieces can align to it

`snap` keeps the mesh and moves only the targeted surface exactly onto the shape (after
refining it so the result is smooth), blending the step into the neighbours. `replace`
(experimental) swaps the region for a fresh primitive solid.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from . import core, fillet

FITS: dict = {}           # named fits from earlier pieces (for coaxial / parallel alignment)
GHOST = "_pk_ghost"


# ============================================================================ targeting
def _bm(o):
    o = core.obj(o)
    if o.mode == "EDIT":
        return bmesh.from_edit_mesh(o.data), True
    bm = bmesh.new()
    bm.from_mesh(o.data)
    return bm, False


def selected(o):
    """Indices of the faces currently selected (works in Edit Mode and Object Mode)."""
    bm, edit = _bm(o)
    out = [f.index for f in bm.faces if f.select]
    if not edit:
        bm.free()
    if not out:
        raise ValueError("no faces selected - select the piece in Edit Mode (face select) first")
    return out


def show(o, faces):
    """Select exactly these faces (so the targeted region is visible in Edit Mode)."""
    o = core.obj(o)
    bm, edit = _bm(o)
    bm.faces.ensure_lookup_table()
    fs = set(int(i) for i in faces)
    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        e.select = False
    for f in bm.faces:
        f.select = f.index in fs
        if f.select:
            for v in f.verts:
                v.select = True
            for e in f.edges:
                e.select = True
    if edit:
        bmesh.update_edit_mesh(o.data)
    else:
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()


def grow(o, seed, method="smooth", max_angle=20.0, kind=None, tol=None, max_faces=200000):
    """Grow a few seed faces into the whole piece.

    method "smooth": spread across edges where neighbouring faces bend less than
    max_angle (stops at creases, e.g. where a hose meets a coupling).
    method "fit": spread to faces lying within `tol` mm of a primitive fitted to the
    region (refitted as it grows) - stops where the shape changes even without a crease.
    """
    o = core.obj(o)
    bm, edit = _bm(o)
    bm.faces.ensure_lookup_table()
    region = set(int(i) for i in seed)
    cos_lim = math.cos(math.radians(max_angle))
    f_fit = None
    if method == "fit":
        f_fit = fit(o, list(region), kind or "auto")
        tol = tol or max(0.15, 4 * f_fit["rms"])
    frontier = list(region)
    last_fit_size = len(region)
    while frontier and len(region) < max_faces:
        nxt = []
        for fi in frontier:
            f = bm.faces[fi]
            for e in f.edges:
                for g in e.link_faces:
                    if g.index in region:
                        continue
                    if method == "smooth":
                        if f.normal.dot(g.normal) < cos_lim:
                            continue
                    else:
                        pts = np.array([v.co for v in g.verts])
                        if np.abs(distance(f_fit, pts)).max() > tol:
                            continue
                        n_fit = normal_at(f_fit, np.array(g.calc_center_median())[None])[0]
                        if np.dot(n_fit, g.normal) < cos_lim:
                            continue
                    region.add(g.index)
                    nxt.append(g.index)
        frontier = nxt
        if method == "fit" and len(region) > 1.3 * last_fit_size:
            f_fit = fit(o, list(region), f_fit["kind"])
            last_fit_size = len(region)
    if not edit:
        bm.free()
    return sorted(region)


def region_points(o, faces):
    """(vertex indices, positions, vertex normals) of the region."""
    o = core.obj(o)
    if o.mode == "EDIT":
        o.update_from_editmode()
    me = o.data
    vs = sorted({v for i in faces for v in me.polygons[int(i)].vertices})
    P = np.array([me.vertices[i].co for i in vs], float)
    N = np.array([me.vertices[i].normal for i in vs], float)
    return np.array(vs), P, N


# ============================================================================ geometry helpers
def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) or 1.0)


def _perp_frame(a):
    a = _unit(a)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(a, t))
    return u, np.cross(a, u)


def _circle2d(X):
    """Algebraic (Kasa) circle fit; returns centre (2,), radius."""
    A = np.c_[2 * X, np.ones(len(X))]
    b = (X ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c = sol[:2]
    return c, math.sqrt(max(sol[2] + c @ c, 1e-12))


def _polyline_nearest(path, P, chunk=20000):
    """Nearest points on a polyline for many points: (Q (N,3), t (N,) arc-length param)."""
    A, B = path[:-1], path[1:]
    AB = B - A
    L2 = (AB ** 2).sum(1)
    L2[L2 == 0] = 1e-12
    seglen = np.sqrt(L2)
    cum = np.r_[0, np.cumsum(seglen)]
    Q = np.empty_like(P)
    T = np.empty(len(P))
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk]
        t = np.clip(((p[:, None] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
        q = A[None] + t[..., None] * AB[None]
        d = ((p[:, None] - q) ** 2).sum(2)
        k = d.argmin(1)
        Q[s:s + chunk] = q[np.arange(len(p)), k]
        T[s:s + chunk] = cum[k] + t[np.arange(len(p)), k] * seglen[k]
    return Q, T


# ============================================================================ distances
def distance(f, P):
    """Signed distance of points to the fitted surface (+ outside)."""
    P = np.asarray(P, float)
    k = f["kind"]
    if k == "plane":
        return (P - f["point"]) @ f["normal"]
    if k == "sphere":
        return np.linalg.norm(P - f["center"], axis=1) - f["r"]
    if k == "cylinder":
        v = P - f["point"]
        rad = v - np.outer(v @ f["axis"], f["axis"])
        return np.linalg.norm(rad, axis=1) - f["r"]
    if k == "cone":
        v = P - f["apex"]
        t = v @ f["axis"]
        rho = np.linalg.norm(v - np.outer(t, f["axis"]), axis=1)
        a = f["half_angle"]
        return rho * math.cos(a) - t * math.sin(a)
    if k == "tube":
        Q, T = _polyline_nearest(f["path"], P)
        return np.linalg.norm(P - Q, axis=1) - _tube_r(f, T)
    raise ValueError(k)


def _tube_r(f, T):
    r = f["r"]
    if np.ndim(r) == 0:
        return np.full(len(T), float(r))
    return np.interp(T, f["s"], r)


def project(f, P):
    """Closest points on the fitted surface."""
    P = np.asarray(P, float)
    k = f["kind"]
    if k == "plane":
        return P - np.outer((P - f["point"]) @ f["normal"], f["normal"])
    if k == "sphere":
        d = P - f["center"]
        return f["center"] + d / np.linalg.norm(d, axis=1, keepdims=True) * f["r"]
    if k == "cylinder":
        v = P - f["point"]
        t = v @ f["axis"]
        rad = v - np.outer(t, f["axis"])
        return f["point"] + np.outer(t, f["axis"]) + rad / np.linalg.norm(rad, axis=1, keepdims=True) * f["r"]
    if k == "cone":
        return P - np.outer(distance(f, P), 1) * normal_at(f, P)
    if k == "tube":
        Q, T = _polyline_nearest(f["path"], P)
        d = P - Q
        return Q + d / np.linalg.norm(d, axis=1, keepdims=True) * _tube_r(f, T)[:, None]
    raise ValueError(k)


def normal_at(f, P):
    P = np.asarray(P, float)
    k = f["kind"]
    if k == "plane":
        return np.tile(f["normal"], (len(P), 1))
    if k == "sphere":
        d = P - f["center"]
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    if k == "cylinder":
        v = P - f["point"]
        rad = v - np.outer(v @ f["axis"], f["axis"])
        return rad / np.linalg.norm(rad, axis=1, keepdims=True)
    if k == "cone":
        v = P - f["apex"]
        t = v @ f["axis"]
        rad = v - np.outer(t, f["axis"])
        rad /= np.linalg.norm(rad, axis=1, keepdims=True)
        a = f["half_angle"]
        return rad * math.cos(a) - np.outer(np.ones(len(P)), f["axis"]) * math.sin(a)
    if k == "tube":
        Q, _ = _polyline_nearest(f["path"], P)
        d = P - Q
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    raise ValueError(k)


# ============================================================================ fitting
def fit_plane(P, N=None):
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
    if N is not None and (N @ n).mean() < 0:
        n = -n
    return {"kind": "plane", "point": c, "normal": n}


def fit_sphere(P, N=None):
    A = np.c_[2 * P, np.ones(len(P))]
    sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    c = sol[:3]
    return {"kind": "sphere", "center": c, "r": math.sqrt(max(sol[3] + c @ c, 1e-12))}


def _cyl_with_axis(P, a):
    u, v = _perp_frame(a)
    X = np.c_[P @ u, P @ v]
    c2, r = _circle2d(X)
    return c2[0] * u + c2[1] * v, r


def fit_cylinder(P, N=None, axis=None, iters=15):
    """Axis from the normals (perpendicular to all of them), circle fit across it,
    then Gauss-Newton refinement of axis direction, position and radius."""
    if axis is None:
        if N is not None:
            a = np.linalg.eigh(N.T @ N)[1][:, 0]
        else:
            a = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    else:
        a = _unit(axis)
    p0, r = _cyl_with_axis(P, a)
    f = {"kind": "cylinder", "axis": _unit(a), "point": p0, "r": r}
    if axis is None:
        f = _refine(f, P, iters)
    return _finish_axial(f, P)


def _refine(f, P, iters):
    """Gauss-Newton on (2 axis tilts, 2 axis offsets, radius) for a cylinder."""
    for _ in range(iters):
        a = f["axis"]
        u, v = _perp_frame(a)

        def model(x):
            aa = _unit(a + x[0] * u + x[1] * v)
            g = {"kind": "cylinder", "axis": aa, "point": f["point"] + x[2] * u + x[3] * v, "r": f["r"] + x[4]}
            return distance(g, P), g
        r0, _ = model(np.zeros(5))
        J = np.empty((len(P), 5))
        h = 1e-5 * max(1.0, f["r"])
        for j in range(5):
            dx = np.zeros(5)
            dx[j] = h
            J[:, j] = (model(dx)[0] - r0) / h
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        _, f = model(step)
        if np.abs(step).max() < 1e-7:
            break
    return f


def _finish_axial(f, P):
    """Move the axis reference point to the region's start and record its extent."""
    t = (P - f["point"]) @ f["axis"]
    f["point"] = f["point"] + f["axis"] * t.min()
    f["length"] = float(t.max() - t.min())
    return f


def fit_cone(P, N):
    """Cone from normals: n . axis = const for every normal; apex = point common to all
    tangent planes. Nearly-cylindrical cones are ill-conditioned: auto mode prefers the
    cylinder unless the cone is clearly better."""
    M = np.c_[N, -np.ones(len(N))]
    w = np.linalg.svd(M, full_matrices=False)[2][-1]
    a, c = w[:3], w[3]
    na = np.linalg.norm(a)
    a, c = a / na, c / na
    apex = np.linalg.lstsq(N, (N * P).sum(1), rcond=None)[0]
    if ((P - apex) @ a).mean() < 0:
        a, c = -a, -c
    half = math.asin(min(1.0, abs(c)))
    f = {"kind": "cone", "apex": apex, "axis": a, "half_angle": half}
    t = (P - apex) @ a
    f["t_range"] = (float(t.min()), float(t.max()))
    return f


def fit_tube(P, N, r=None, step=None, smooth=20):
    """Bent tube (hose, cable, curved pipe): circular cross-section of radius r swept along
    a smooth centre path. Select only the tube wall (not end caps or couplings)."""
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    if r is None:
        r = _tube_radius(P, N, diag)
    C = P - N * r                      # each wall point pushed inward to the centre line
    step = step or max(r * 0.5, diag / 200)
    path = _walk(C, step)
    for _ in range(smooth):            # Laplacian smoothing, ends fixed
        path[1:-1] = 0.5 * path[1:-1] + 0.25 * (path[:-2] + path[2:])
    path = _resample(path, max(r * 0.35, step * 0.5))
    sp = np.linalg.norm(path[1] - path[0])
    # the march is least reliable at its ends: replace the last ~2r at each end with a
    # straight line along the direction of the preceding 3r (a jittery end kinks the
    # path and folds the projected surface)
    w = max(2, int(2 * r / sp))
    if len(path) > 4 * w:
        path = _straight_end(_straight_end(path, w)[::-1], w)[::-1]
    # extend the ends straight by 2r so wall points near the ends never project onto
    # the end point itself (which would fold them into a dome)
    d0, d1 = _unit(path[0] - path[1]), _unit(path[-1] - path[-2])
    k = max(1, int(2 * r / sp))
    path = np.vstack([path[0] + np.outer(np.arange(k, 0, -1), d0) * sp, path,
                      path[-1] + np.outer(np.arange(1, k + 1), d1) * sp])
    Q, _ = _polyline_nearest(path, P)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return {"kind": "tube", "path": path, "s": s, "ext": k,
            "r": float(np.median(np.linalg.norm(P - Q, axis=1)))}


def _tube_radius(P, N, diag):
    """The radius at which inward-pushed wall points collapse onto a thin curve."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(P), min(400, len(P)), replace=False)

    def thickness(r):
        C = P - N * r
        kd = KDTree(len(C))
        for i, c in enumerate(C):
            kd.insert(c, i)
        kd.balance()
        th = []
        for i in idx:
            nb = kd.find_n(C[i], 24)
            Q = np.array([x[0] for x in nb])
            ev = np.linalg.eigvalsh(np.cov((Q - Q.mean(0)).T))
            th.append(math.sqrt(max(ev[0] + ev[1], 0)))
        return float(np.mean(th))
    cands = np.geomspace(diag * 0.005, diag * 0.5, 24)
    vals = [thickness(r) for r in cands]
    i = int(np.argmin(vals))
    lo, hi = cands[max(i - 1, 0)], cands[min(i + 1, len(cands) - 1)]
    for _ in range(18):                # golden-section refine
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if thickness(m1) < thickness(m2):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2


def _straight_end(path, w):
    """Replace the last w nodes with a straight continuation fitted to the 1.5w before."""
    ref = path[-(w + int(1.5 * w)):-w]
    d = np.linalg.svd(ref - ref.mean(0), full_matrices=False)[2][0]
    if d @ (ref[-1] - ref[0]) < 0:
        d = -d
    sp = np.linalg.norm(path[1] - path[0])
    tail = ref[-1] + np.outer(np.arange(1, w + 1), d) * sp
    return np.vstack([path[:-w], tail])


def _walk(C, step):
    """Order a thin point cloud into a polyline: start at an end, march along it."""
    c0 = C.mean(0)
    start = C[np.argmax(np.linalg.norm(C - c0, axis=1))]
    start = C[np.argmax(np.linalg.norm(C - start, axis=1))]   # the far end of the far end
    kd = KDTree(len(C))
    for i, c in enumerate(C):
        kd.insert(c, i)
    kd.balance()
    nb = np.array([x[0] for x in kd.find_range(start, step * 2)])
    x = nb.mean(0) if len(nb) else start
    d = _unit(c0 - x)
    path = [x]
    for _ in range(100000):
        probe = x + d * step
        nb = [np.array(q) for q, _, _ in kd.find_range(probe, step)]
        nb = [q for q in nb if (q - x) @ d > 0.2 * step]
        if len(nb) < 3:
            break
        nx = np.mean(nb, axis=0)
        nd = _unit(nx - x)
        if nd @ d < 0.3:
            break
        d = _unit(0.5 * d + 0.5 * nd)
        x = nx
        path.append(x)
    return np.array(path)


def _resample(path, spacing):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(s[-1] / spacing) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(3)], 1)


KINDS = ("plane", "cylinder", "cone", "sphere", "tube")
_PARAMS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "tube": 12}


def fit(o, faces, kind="auto"):
    """Fit a shape to the region. kind: auto | plane | cylinder | cone | sphere | tube.
    auto tries plane/sphere/cylinder/cone (and tube when the axial fits are poor) and keeps
    the simplest one whose error is within 25% of the best."""
    vs, P, N = region_points(o, faces)
    if len(P) < 6:
        raise ValueError("region too small")
    kinds = [kind] if kind != "auto" else ["plane", "sphere", "cylinder", "cone"]
    fits = []
    for k in kinds:
        try:
            g = {"plane": fit_plane, "sphere": fit_sphere, "cylinder": fit_cylinder,
                 "cone": fit_cone, "tube": fit_tube}[k](P, N)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            continue
        _stats(g, P)
        if k == "sphere" and kind == "auto" and g["r"] > 5 * float(np.linalg.norm(P.max(0) - P.min(0))):
            continue                    # a near-flat patch: a huge sphere is really a plane
        fits.append(g)
    if kind == "auto":
        best = min(f["rms"] for f in fits)
        diag = float(np.linalg.norm(P.max(0) - P.min(0)))
        if best > 0.02 * diag:          # nothing simple fits well: maybe a bent tube
            try:
                g = fit_tube(P, N)
                _stats(g, P)
                fits.append(g)
                best = min(best, g["rms"])
            except Exception:
                pass
        ok = [f for f in fits if f["rms"] <= 1.25 * best + 1e-4]
        f = min(ok, key=lambda f: _PARAMS[f["kind"]])
        f["alternatives"] = {g["kind"]: round(g["rms"], 4) for g in fits}
    else:
        if not fits:
            raise ValueError(f"could not fit a {kind}")
        f = fits[0]
    f["faces"] = list(map(int, faces))
    f["object"] = core.obj(o).name
    return f


def _stats(f, P):
    d = distance(f, P)
    f["rms"] = float(np.sqrt((d ** 2).mean()))
    f["max_dev"] = float(np.abs(d).max())


# ============================================================================ regularize
WORLD = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}


def regularize(f, step=0.1, snap_axes=True, axis_tol=3.0, like=None, coaxial_tol=1.0, r=None):
    """Clean the fit up: round radius to `step` mm (or set r exactly), snap a nearly
    world-aligned axis to X/Y/Z, and make it parallel / coaxial with an earlier fit `like`
    when it is already close. Records every change in f["changes"]."""
    f = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
    ch = []
    o = bpy.data.objects.get(f.get("object", ""))
    P = region_points(o, f["faces"])[1] if o is not None and f.get("faces") else None
    if f["kind"] in ("cylinder", "cone"):
        a = f["axis"]
        target = None
        if like is not None and "axis" in like:
            la = like["axis"]
            if math.degrees(math.acos(min(1, abs(a @ la)))) < axis_tol:
                target = la if a @ la > 0 else -la
                ch.append(f"axis made parallel to earlier fit ({math.degrees(math.acos(min(1, abs(a @ la)))):.2f} deg off)")
        if target is None and snap_axes:
            for nm, w in WORLD.items():
                ang = math.degrees(math.acos(min(1, abs(a @ w))))
                if ang < axis_tol:
                    target = w if a @ w > 0 else -w
                    ch.append(f"axis snapped to {nm} ({ang:.2f} deg off)")
                    break
        if target is not None:
            f["axis"] = target.astype(float)
            if f["kind"] == "cylinder" and P is not None:
                f["point"], f["r"] = _cyl_with_axis(P, f["axis"])
                f = _finish_axial(f, P)
        if like is not None and "point" in like and "axis" in like and f["kind"] == "cylinder":
            v = f["point"] - like["point"]
            off = np.linalg.norm(v - (v @ like["axis"]) * like["axis"])
            if off < coaxial_tol and abs(f["axis"] @ like["axis"]) > 0.9999:
                f["point"] = like["point"] + (v @ like["axis"]) * like["axis"]
                ch.append(f"made coaxial with earlier fit (was {off:.3f} mm off)")
    if "r" in f and np.ndim(f["r"]) == 0:
        old = f["r"]
        f["r"] = float(r) if r is not None else (round(old / step) * step if step else old)
        if abs(f["r"] - old) > 1e-9:
            ch.append(f"radius {old:.3f} -> {f['r']:.3f} mm (diameter {2 * f['r']:.2f})")
    if f["kind"] == "cone" and step:
        deg = math.degrees(f["half_angle"])
        f["half_angle"] = math.radians(round(deg * 2) / 2)
        ch.append(f"half-angle {deg:.2f} -> {math.degrees(f['half_angle']):.1f} deg")
    if P is not None:
        _stats(f, P)
    f["changes"] = f.get("changes", []) + ch
    return f


def describe(f):
    """One-paragraph human summary of a fit."""
    k = f["kind"]
    if k == "plane":
        s = f"plane, normal {np.round(f['normal'], 3).tolist()}"
    elif k == "sphere":
        s = f"sphere diameter {2 * f['r']:.2f} mm at {np.round(f['center'], 2).tolist()}"
    elif k == "cylinder":
        s = (f"cylinder diameter {2 * f['r']:.2f} mm, length {f['length']:.2f} mm, "
             f"axis {np.round(f['axis'], 3).tolist()}")
    elif k == "cone":
        s = f"cone half-angle {math.degrees(f['half_angle']):.1f} deg, axis {np.round(f['axis'], 3).tolist()}"
    else:
        s = f"bent tube diameter {2 * float(np.median(f['r'])):.2f} mm, path length {f['s'][-1]:.1f} mm"
    s += f"; current surface is off by {f['rms']:.3f} mm rms, {f['max_dev']:.3f} mm max"
    if f.get("alternatives"):
        s += "; other fits (rms mm): " + ", ".join(f"{k} {v}" for k, v in f["alternatives"].items())
    if f.get("changes"):
        s += "; " + "; ".join(f["changes"])
    return s


# ============================================================================ shape meshes
def sweep(path, r, seg=48, caps=True):
    """bmesh of a circle of radius r swept along path (parallel-transport frames)."""
    path = np.asarray(path, float)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    u, _ = _perp_frame(T[0])
    U = [u]
    for i in range(1, len(path)):
        q = Vector(T[i - 1]).rotation_difference(Vector(T[i]))
        u = np.array(q @ Vector(U[-1]))
        u = _unit(u - (u @ T[i]) * T[i])
        U.append(u)
    rr = np.full(len(path), float(r)) if np.ndim(r) == 0 else np.asarray(r, float)
    bm = bmesh.new()
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    rings = []
    for i, p in enumerate(path):
        v = np.cross(T[i], U[i])
        rings.append([bm.verts.new(p + rr[i] * (math.cos(t) * U[i] + math.sin(t) * v)) for t in th])
    for i in range(len(rings) - 1):
        for a in range(seg):
            b = (a + 1) % seg
            bm.faces.new((rings[i][a], rings[i][b], rings[i + 1][b], rings[i + 1][a]))
    if caps:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def shape_bmesh(f, P=None, margin=0.0, seg=64):
    """Closed mesh of the fitted shape over the region's extent (+ margin at the ends)."""
    k = f["kind"]
    if k == "cylinder":
        a = f["axis"]
        path = np.array([f["point"] - a * margin, f["point"] + a * (f["length"] + margin)])
        path = _resample(path, max(f["length"] / 40, 0.2))
        return sweep(path, f["r"], seg)
    if k == "cone":
        t0, t1 = f["t_range"]
        t0, t1 = max(t0 - margin, 1e-3), t1 + margin
        ts = np.linspace(t0, t1, 30)
        path = f["apex"] + np.outer(ts, f["axis"])
        return sweep(path, ts * math.tan(f["half_angle"]), seg)
    if k == "tube":
        path = f["path"]
        if margin:
            d0 = _unit(path[0] - path[1])
            d1 = _unit(path[-1] - path[-2])
            path = np.vstack([path[0] + d0 * margin, path, path[-1] + d1 * margin])
            r = f["r"] if np.ndim(f["r"]) == 0 else np.r_[f["r"][0], f["r"], f["r"][-1]]
        else:
            r = f["r"]
        return sweep(path, r, seg)
    if k == "sphere":
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=f["r"])
        bmesh.ops.translate(bm, verts=bm.verts[:], vec=Vector(f["center"]))
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        return bm
    if k == "plane":
        n = f["normal"]
        u, v = _perp_frame(n)
        Q = P if P is not None else np.array([f["point"]])
        X = np.c_[(Q - f["point"]) @ u, (Q - f["point"]) @ v]
        lo, hi = X.min(0) - margin, X.max(0) + margin
        bm = bmesh.new()
        corners = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
        vv = [bm.verts.new(f["point"] + x * u + y * v) for x, y in corners]
        bm.faces.new(vv)
        return bm
    raise ValueError(k)


def preview(f, name=GHOST, color=(0.1, 0.8, 1.0, 0.35)):
    """Show the fitted shape as a see-through ghost over the model (replaces any old one)."""
    clear_preview(name)
    o = bpy.data.objects.get(f.get("object", ""))
    P = region_points(o, f["faces"])[1] if o is not None else None
    g = dict(f)
    if f["kind"] == "tube":            # a light wireframe: no end extensions, sparse rings
        e = f.get("ext", 0)
        core_path = f["path"][e:len(f["path"]) - e] if e else f["path"]
        r = f["r"]
        g["path"] = _resample(core_path, max(float(np.median(r)) * 0.8, 0.5))
        g["r"] = r if np.ndim(r) == 0 else float(np.median(r))
    bm = shape_bmesh(g, P, seg=24)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    g = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(g)
    g.display_type = "WIRE"
    g.show_in_front = True
    g.color = color
    g.hide_select = True
    return g


def clear_preview(name=GHOST):
    g = bpy.data.objects.get(name)
    if g:
        core._remove(g)


# ============================================================================ apply
def _refine_region(o, faces, max_edge):
    """Subdivide the region until its edges are <= max_edge; returns the new face list."""
    return core.refine_faces(o, faces, max_edge)


def _boundary_info(o, faces, crease_deg=30.0):
    """Region boundary vertices, split into crease (region meets a differently-angled
    surface, e.g. a hose meeting a coupling face) and smooth ones."""
    me = core.obj(o).data
    F = core.faces(o)
    inreg = np.zeros(len(F), bool)
    inreg[np.asarray(faces, int)] = True
    Nf = np.empty(len(F) * 3)
    me.polygons.foreach_get("normal", Nf)
    Nf = Nf.reshape(-1, 3)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, fid, E = key[order], fid[order], E[order]
    same = (key[1:] == key[:-1]).all(1)
    i = np.where(same)[0]
    fa, fb = fid[i], fid[i + 1]
    border = inreg[fa] != inreg[fb]
    crease_e = border & ((Nf[fa] * Nf[fb]).sum(1) < math.cos(math.radians(crease_deg)))
    crease = np.unique(key[i][crease_e])
    smooth = np.setdiff1d(np.unique(key[i][border]), crease)
    return crease, smooth


def snap(o, faces, f, refine=0.3, blend=1.5, crease_deg=30.0, backup=True):
    """Move the region's surface exactly onto the fitted shape.

    refine: subdivide the region first so edges are <= refine mm (smooth curved result;
    None to skip). blend: transition width in mm. Where the region ends at a crease (the
    neighbouring surface turns by more than crease_deg, e.g. a hose meeting a coupling)
    the seam stays put and the snap fades in over `blend` inside the region, so the
    neighbour is not distorted. Where it ends on a smooth continuation, the seam snaps
    and the neighbours outside fade over `blend`. Returns a report with health.
    """
    o = core.obj(o)
    if o.mode == "EDIT":
        bpy.ops.object.mode_set(mode="OBJECT")
    if backup:
        core.backup(o, "pre_rebuild")
    if refine:
        faces = _refine_region(o, faces, refine)
    vs, P, _ = region_points(o, faces)
    target = project(f, P)
    disp = target - P
    crease, smooth = _boundary_info(o, faces, crease_deg)
    w = np.ones(len(vs))
    if blend and len(crease):
        V0 = core.coords(o)
        kd = KDTree(len(crease))
        for i, vi in enumerate(crease):
            kd.insert(V0[vi], i)
        kd.balance()
        d = np.array([kd.find(p)[2] for p in P])
        x = np.clip(d / blend, 0, 1)
        w = x * x * (3 - 2 * x)
    disp = disp * w[:, None]
    V = core.coords(o)
    V[vs] = P + disp
    moved_blend = 0
    if blend and len(smooth):
        pos = {int(v): k for k, v in enumerate(vs)}
        src = [pos[int(v)] for v in smooth if int(v) in pos]
        kd = KDTree(len(src))
        for i, k in enumerate(src):
            kd.insert(P[k], i)
        kd.balance()
        inreg = np.zeros(len(V), bool)
        inreg[vs] = True
        for i in np.where(~inreg)[0]:
            co, j, dd = kd.find(V[i])
            if dd < blend:
                ww = (1 - dd / blend) ** 2
                V[i] = V[i] + ww * disp[src[j]]
                moved_blend += 1
    core.set_coords(o, V)
    full = w > 0.999
    after = distance(f, V[vs][full]) if full.any() else np.zeros(1)
    return {"region_verts": int(len(vs)), "crease_seam_verts": int(len(crease)),
            "smooth_seam_verts": int(len(smooth)), "blended_outside": moved_blend,
            "max_move_mm": round(float(np.linalg.norm(disp, axis=1).max()), 3),
            "mean_move_mm": round(float(np.linalg.norm(disp, axis=1).mean()), 3),
            "after_rms_mm": round(float(np.sqrt((after ** 2).mean())), 5),
            "exact_fraction": round(float(full.mean()), 3),
            "faces": faces, "health": core.health(o)}


def replace(o, faces, f, overlap=0.4, backup=True):
    """EXPERIMENTAL. Remove the region, close the hole(s), and union a fresh primitive
    solid (extended `overlap` mm at its ends so it fuses with the neighbours)."""
    o = core.obj(o)
    if o.mode == "EDIT":
        bpy.ops.object.mode_set(mode="OBJECT")
    if backup:
        core.backup(o, "pre_rebuild")
    P = region_points(o, faces)[1]
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in faces], context="FACES")
    loops = _fill_boundary_loops(bm)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()
    sb = shape_bmesh(f, P, margin=overlap)
    me = bpy.data.meshes.new("_pk_prim")
    sb.to_mesh(me)
    sb.free()
    prim = bpy.data.objects.new("_pk_prim", me)
    bpy.context.scene.collection.objects.link(prim)
    try:
        fillet.boolean(o, prim, "UNION")
    finally:
        core._remove(prim)
    h = core.health(o)
    if not h["watertight"]:
        h = core.repair(o)
    return {"holes_filled": loops, "health": h}


def _fill_boundary_loops(bm):
    """Close every open boundary loop with a triangle fan around its centroid."""
    left = {e for e in bm.edges if e.is_boundary}
    n = 0
    while left:
        e0 = left.pop()
        loop = [e0.verts[0], e0.verts[1]]
        while True:
            v = loop[-1]
            nxt = [e for e in v.link_edges if e in left]
            if not nxt:
                break
            e = nxt[0]
            left.discard(e)
            w = e.other_vert(v)
            if w is loop[0]:
                break
            loop.append(w)
        if len(loop) >= 3:
            # fan from the centroid: robust for the wobbly, non-planar, roughly round
            # loops left by removing a primitive-like region (ngon triangulation is not)
            c = bm.verts.new(sum((v.co for v in loop), Vector()) / len(loop))
            for i in range(len(loop)):
                try:
                    bm.faces.new((c, loop[i], loop[(i + 1) % len(loop)]))
                except ValueError:
                    pass
            n += 1
    return n
