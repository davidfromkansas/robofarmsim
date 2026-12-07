"""Builds the `fleet` mesh pack: hard-surface models for the motorised machines of fleet.py.

    python blender/build_fleet_pack.py            # -> assets/packs/fleet/{manifest.json, meshes/*.obj}

Every group is modelled in the local frame of the MuJoCo body it is attached to (see fleet.add_fleet),
so the meshes ride the existing joints. One OBJ per (group, material). Geometry carries the big shapes
(bevelled housings, T-slot extrusions, motor cans, wheels, fasteners, cable chains, lettering); the
PBR texture sets (shared + fleet_*) carry paint, brushing, weave and wear.
"""
from __future__ import annotations

import math
import os
import sys
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import bpy  # noqa: F401  (must precede bmesh)
import bmesh
import numpy as np

import bl_core as C
import campus_layout as L
from bl_core import mat

PACK_DIR = os.path.join(ROOT, "assets", "packs", "fleet")

# ----------------------------------------------------------------------------
# RoboFarm One fleet livery
# ----------------------------------------------------------------------------
WHITE = mat("fleet_white", (0.97, 0.975, 0.98, 1), specular=0.45, shininess=0.6, roughness=0.42, metallic=0.0, tex="fleet_paint", tile=0.9)
GREEN = mat("fleet_green", (0.13, 0.66, 0.40, 1), specular=0.45, shininess=0.6, roughness=0.42, metallic=0.0, tex="fleet_paint", tile=0.9)
YELLOW = mat("fleet_yellow", (0.98, 0.76, 0.10, 1), specular=0.4, shininess=0.5, roughness=0.45, metallic=0.0, tex="fleet_paint", tile=0.9)
GRAPH = mat("fleet_graphite", (0.19, 0.21, 0.24, 1), specular=0.4, shininess=0.5, roughness=0.5, metallic=0.0, tex="fleet_paint", tile=0.9)
DARK = mat("fleet_dark", (0.13, 0.14, 0.16, 1), specular=0.25, shininess=0.3, roughness=0.6, metallic=0.0, tex="plastic_grain", tile=0.25)
RUBBER = mat("fleet_rubber", (0.10, 0.10, 0.11, 1), specular=0.08, shininess=0.1, roughness=0.9, metallic=0.0, tex="rubber_tread", tile=0.12)
ALU = mat("fleet_alu", (0.80, 0.82, 0.85, 1), specular=0.7, shininess=0.8, roughness=0.32, metallic=1.0, tex="steel_brushed", tile=0.5)
STEEL = mat("fleet_steel", (0.58, 0.61, 0.65, 1), specular=0.75, shininess=0.85, roughness=0.3, metallic=1.0, tex="steel_brushed", tile=0.4)
GALV = mat("fleet_galv", (0.74, 0.77, 0.80, 1), specular=0.5, shininess=0.6, roughness=0.45, metallic=1.0, tex="galvanized", tile=0.4)
CARBON = mat("fleet_carbon", (1, 1, 1, 1), specular=0.7, shininess=0.9, roughness=0.3, metallic=0.0, tex="fleet_carbon", tile=0.08)
HAZARD = mat("fleet_hazard", (1, 1, 1, 1), specular=0.3, shininess=0.4, roughness=0.5, metallic=0.0, tex="fleet_hazard", tile=0.16)
ROLLER = mat("fleet_roller", (0.86, 0.88, 0.91, 1), specular=0.75, shininess=0.85, roughness=0.3, metallic=1.0, tex="fleet_roller", tile=0.3)
MAPLE = mat("fleet_maple", (1, 1, 1, 1), specular=0.25, shininess=0.4, roughness=0.5, metallic=0.0, tex="fleet_maple", tile=0.55)
PERF = mat("fleet_perf", (0.62, 0.65, 0.68, 1), specular=0.5, shininess=0.6, roughness=0.4, metallic=1.0, tex="fleet_perf", tile=0.09)
TREAD = mat("fleet_tread", (0.82, 0.84, 0.87, 1), specular=0.6, shininess=0.7, roughness=0.38, metallic=1.0, tex="fleet_tread", tile=0.2)
SEAM = mat("fleet_seam", (0.035, 0.04, 0.045, 1), specular=0.05, shininess=0.1)
LENS = mat("fleet_lens", (0.02, 0.03, 0.05, 1), specular=1.0, shininess=1.0, roughness=0.08, metallic=0.0)
BRASS = mat("fleet_brass", (0.83, 0.64, 0.28, 1), specular=0.8, shininess=0.85, roughness=0.3, metallic=1.0)
PIPE = mat("fleet_pipe_blue", (0.12, 0.42, 0.78, 1), specular=0.5, shininess=0.7, roughness=0.35)
RED = mat("fleet_red", (0.84, 0.10, 0.08, 1), specular=0.5, shininess=0.7, roughness=0.35)
PU = mat("fleet_pu_orange", (0.95, 0.45, 0.08, 1), specular=0.5, shininess=0.7, roughness=0.35)
CLEAR = mat("fleet_clear", (0.80, 0.90, 0.96, 0.30), specular=0.9, shininess=0.95, roughness=0.1)
TRAY = mat("fleet_tray", (0.70, 0.76, 0.85, 1), specular=0.35, shininess=0.5, roughness=0.5, metallic=0.0, tex="plastic_grain", tile=0.25)   # light blue-grey nursery plastic
SOIL = mat("fleet_soil", (1.0, 1.0, 1.0, 1), specular=0.03, shininess=0.05, roughness=0.95, tex="zones_potting_mix", tile=0.07)
SOIL_D = mat("fleet_soil_dark", (0.72, 0.70, 0.68, 1), specular=0.03, shininess=0.05, roughness=0.95, tex="zones_potting_mix", tile=0.07)
PERLITE = mat("fleet_perlite", (0.93, 0.92, 0.88, 1), specular=0.1, shininess=0.1, roughness=0.9)
BARK = mat("fleet_bark", (0.20, 0.13, 0.08, 1), specular=0.03, shininess=0.05, roughness=0.95)
CRUMB = mat("fleet_crumb", (0.66, 0.55, 0.42, 1), specular=0.03, shininess=0.05, roughness=0.95)
VERM = mat("fleet_vermiculite", (1.0, 1.0, 1.0, 1), specular=0.15, shininess=0.2, roughness=0.85, tex="zones_vermiculite", tile=0.07)
SEED = mat("fleet_seed", (0.70, 0.55, 0.32, 1), specular=0.05, shininess=0.1)
BRISTLE = mat("fleet_bristle", (0.99, 0.84, 0.22, 1), specular=0.05, shininess=0.05, roughness=0.95)
SPROUT_S = mat("fleet_sprout_stem", (0.82, 0.92, 0.66, 1), specular=0.2, shininess=0.3, roughness=0.6)
SPROUT_L = mat("fleet_sprout_leaf", (0.34, 0.76, 0.24, 1), specular=0.3, shininess=0.4, roughness=0.5)
DROPLET = mat("fleet_droplet", (0.93, 0.98, 1.0, 0.9), emission=0.6, specular=0.6, shininess=0.8)
MIST = mat("fleet_mist", (0.78, 0.92, 1.0, 0.16), specular=0.0, shininess=0.0)
GLOW = mat("fleet_glow", (0.35, 0.95, 0.85, 1), emission=0.95, specular=0.0)
LED_G = mat("fleet_led_green", (0.25, 1.0, 0.45, 1), emission=1.0, specular=0.0)
LED_R = mat("fleet_led_red", (1.0, 0.16, 0.12, 1), emission=1.0, specular=0.0)
LED_A = mat("fleet_led_amber", (1.0, 0.66, 0.10, 1), emission=1.0, specular=0.0)
LED_M = mat("fleet_led_magenta", (0.98, 0.42, 0.96, 1), emission=0.95, specular=0.0)
LED_UV = mat("fleet_led_uv", (0.55, 0.45, 1.0, 1), emission=1.0, specular=0.0)
INK_W = mat("fleet_ink_white", (0.97, 0.98, 0.98, 1), specular=0.05, shininess=0.1)
INK_K = mat("fleet_ink_black", (0.05, 0.06, 0.07, 1), specular=0.05, shininess=0.1)
INK_G = mat("fleet_ink_green", (0.08, 0.50, 0.30, 1), specular=0.05, shininess=0.1)
CRATE = mat("fleet_crate", (0.16, 0.62, 0.34, 1), specular=0.3, shininess=0.4, roughness=0.55, tex="wear_crate", tile=0.6)
for _n, _c in (("green", (0.16, 0.62, 0.34)), ("red", (0.86, 0.24, 0.2)), ("yellow", (0.95, 0.72, 0.14)), ("blue", (0.2, 0.5, 0.85))):
  mat(f"fleet_crate_{_n}", (*_c, 1), specular=0.3, shininess=0.4, roughness=0.55, tex="wear_crate", tile=0.6)


def RX(d):
  a = math.radians(d); c, s = math.cos(a), math.sin(a)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def RY(d):
  a = math.radians(d); c, s = math.cos(a), math.sin(a)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def RZ(d):
  a = math.radians(d); c, s = math.cos(a), math.sin(a)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


# local +z -> world axis
AX = {"z": np.eye(3), "-z": RX(180), "x": RY(90), "-x": RY(-90), "y": RX(-90), "-y": RX(90)}
# decal frames: columns = (reading direction, up, outward normal)
FACE = {
    "-y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "+y": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float),
    "+x": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float),
    "-x": np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float),
    "+z": np.eye(3),
    "+zy": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float),
}


def zto(d):
  """Rotation taking local +z onto direction d."""
  d = np.asarray(d, float); d = d / np.linalg.norm(d)
  ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
  x = np.cross(ref, d); x /= np.linalg.norm(x)
  y = np.cross(d, x)
  return np.stack([x, y, d], axis=1)


class Kit(C.Builder):
  """Builder with a transform stack and hard-surface kit parts."""

  def __init__(self) -> None:
    super().__init__()
    self.M = np.eye(4)
    self._st: list = []
    self._bc: dict = {}

  def add(self, material, verts, faces, frame=None, group=None, double=False) -> None:
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    if frame is not None:
      m = frame.matrix()
      v = v @ m[:3, :3].T + m[:3, 3]
    v = v @ self.M[:3, :3].T + self.M[:3, 3]
    if np.linalg.det(self.M[:3, :3]) < 0:
      faces = [tuple(reversed(f)) for f in faces]
    super().add(material, v, faces, None, group, double)

  @contextmanager
  def at(self, pos=(0, 0, 0), rot=None, scale=None):
    m = np.eye(4)
    if rot is not None:
      m[:3, :3] = rot
    if scale is not None:
      m[:3, :3] = m[:3, :3] @ np.diag(scale)
    m[:3, 3] = pos
    self._st.append(self.M)
    self.M = self.M @ m
    try:
      yield
    finally:
      self.M = self._st.pop()

  # -- bevelled box (real Blender bevel) ---------------------------------------
  def rbox(self, m, c, size, r=0.004, seg=2, edges="all") -> None:
    sx, sy, sz = (float(s) for s in size)
    r = min(r, 0.49 * min(sx, sy, sz) if edges == "all" else 0.49 * min(sx, sy) if edges == "z" else 0.49 * min(sx, sy, 2 * sz))
    key = (round(sx, 5), round(sy, 5), round(sz, 5), round(r, 5), seg, edges)
    if key not in self._bc:
      bm = bmesh.new()
      bmesh.ops.create_cube(bm, size=1.0)
      for v in bm.verts:
        v.co.x *= sx; v.co.y *= sy; v.co.z *= sz
      if r > 1e-5:
        if edges == "all":
          es = bm.edges[:]
        elif edges == "z":
          es = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1e-7]
        elif edges == "top":
          es = [e for e in bm.edges if e.verts[0].co.z > 0 and e.verts[1].co.z > 0]
        else:  # "topz": vertical + top
          es = [e for e in bm.edges if not (e.verts[0].co.z < 0 and e.verts[1].co.z < 0)]
        bmesh.ops.bevel(bm, geom=es, offset=r, offset_type="OFFSET", segments=seg, profile=0.5, affect="EDGES", clamp_overlap=True)
      bm.verts.ensure_lookup_table()
      vs = np.array([v.co[:] for v in bm.verts])
      fs = [tuple(v.index for v in f.verts) for f in bm.faces]
      bm.free()
      self._bc[key] = (vs, fs)
    vs, fs = self._bc[key]
    self.add(m, vs + np.asarray(c, float), fs)

  # -- lathes -------------------------------------------------------------------
  def lathe2(self, m, profile, n=16, closed=False, cap0=True, cap1=True) -> None:
    """Revolve [(r, z)...] about local z. Outside is to the right of the profile when it runs upward."""
    k = len(profile)
    vs = []
    for i in range(n):
      a = 2 * math.pi * i / n
      ca, sa = math.cos(a), math.sin(a)
      vs += [(r * ca, r * sa, z) for r, z in profile]
    fs = []
    for i in range(n):
      i2 = (i + 1) % n
      for j in range(k if closed else k - 1):
        j2 = (j + 1) % k
        fs.append((i * k + j, i2 * k + j, i2 * k + j2, i * k + j2))
    if not closed:
      if cap0:
        fs.append(tuple(i * k for i in reversed(range(n))))
      if cap1:
        fs.append(tuple(i * k + k - 1 for i in range(n)))
    self.add(m, vs, fs)

  def can(self, m, c, axis, r, h, n=16, bv=0.0, r1=None) -> None:
    """Cylinder from base centre c, extending h along axis; optional chamfer bv and top radius r1."""
    r1 = r if r1 is None else r1
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    if bv > 1e-6:
      prof = [(r - bv, 0), (r, bv), (r1, h - bv), (r1 - bv, h)]
    else:
      prof = [(r, 0), (r1, h)]
    with self.at(c, rot):
      self.lathe2(m, prof, n)

  def ring(self, m, c, axis, R, rt, n=24, k=6) -> None:
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    prof = [(R + rt * math.cos(2 * math.pi * j / k), rt * math.sin(2 * math.pi * j / k)) for j in range(k)]
    with self.at(c, rot):
      self.lathe2(m, prof, n, closed=True)

  def ball(self, m, c, r, n=12, k=6, squash=1.0) -> None:
    prof = []
    for j in range(k + 1):
      t = math.radians(-78 + 156 * j / k)
      prof.append((r * math.cos(t), r * squash * math.sin(t)))
    with self.at(c):
      self.lathe2(m, prof, n)

  def dome(self, m, c, axis, r, n=12, k=4, squash=1.0) -> None:
    prof = [(r * math.cos(math.radians(80 * j / k)), r * squash * math.sin(math.radians(80 * j / k))) for j in range(k + 1)]
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    with self.at(c, rot):
      self.lathe2(m, prof, n, cap0=False)

  # -- aluminium T-slot extrusion ----------------------------------------------------
  def extr(self, m, p0, p1, w=0.06, h=None, caps=DARK) -> None:
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0
    ln = float(np.linalg.norm(d))
    h = w if h is None else h
    loop = []
    for q, (a, b) in enumerate(((w, h), (h, w), (w, h), (h, w))):   # side length a, perpendicular extent b
      hw, hh = a / 2, b / 2
      cm = 0.07 * min(w, h); sw = 0.13 * min(w, h); sd = 0.14 * min(w, h)
      pts = [(-hw + cm, -hh), (-sw, -hh), (-sw, -hh + sd), (sw, -hh + sd), (sw, -hh), (hw - cm, -hh)]
      ca, sa = math.cos(q * math.pi / 2), math.sin(q * math.pi / 2)
      loop += [(ca * x - sa * y, sa * x + ca * y) for x, y in pts]
    n = len(loop)
    vs = [(x, y, 0.0) for x, y in loop] + [(x, y, ln) for x, y in loop]
    fs = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    ax = int(np.argmax(np.abs(d)))
    name = ("-" if d[ax] < 0 else "") + "xyz"[ax]
    rot = AX[name]
    if ax == 0:      # keep the profile's local y on world y for x-running members
      rot = rot @ RZ(0)
    with self.at(p0, rot):
      self.add(m, vs, fs)
      if caps:
        self.rbox(caps, (0, 0, -0.002), (w * 1.02 if ax != 0 else h * 1.02, h * 1.02 if ax != 0 else w * 1.02, 0.004), r=0.004, edges="z")
        self.rbox(caps, (0, 0, ln + 0.002), (w * 1.02 if ax != 0 else h * 1.02, h * 1.02 if ax != 0 else w * 1.02, 0.004), r=0.004, edges="z")

  # -- small parts ------------------------------------------------------------------------
  def bolt(self, p, axis="z", r=0.006, h=0.004, m=STEEL, washer=False, flat=False) -> None:
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    with self.at(p, rot):
      if flat:      # bare hexagon face standing h proud: for the hundreds of repeated fasteners
        self.add(m, [(r * math.cos(math.pi * i / 3), r * math.sin(math.pi * i / 3), h) for i in range(6)], [tuple(range(6))])
        return
      if washer:
        self.lathe2(m, [(r * 1.55, 0), (r * 1.55, h * 0.3)], 8, cap0=False)
      self.lathe2(m, [(r, 0), (r, h)], 6, cap0=False)

  def bolt_circle(self, c, axis, R, count, r=0.006, h=0.004, m=STEEL, phase=0.0) -> None:
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    with self.at(c, rot):
      for i in range(count):
        a = phase + 2 * math.pi * i / count
        self.bolt((R * math.cos(a), R * math.sin(a), 0), "z", r, h, m, washer=False)

  def wheel(self, c, axis, r, w, tyre=RUBBER, hub=ALU, flange=0.0, n=20) -> None:
    """Wheel centred at c, axle along axis. flange>0 adds a rail flange on the -axis side."""
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    hw = w / 2
    with self.at(c, rot):
      b = min(0.22 * w, 0.3 * r)
      self.lathe2(tyre, [(0.62 * r, -hw), (r - b, -hw), (r, -hw + b), (r, hw - b), (r - b, hw), (0.62 * r, hw)], n, cap0=False, cap1=False)
      self.lathe2(hub, [(0.2 * r, -hw * 0.5), (0.62 * r, -hw * 0.82), (0.62 * r, hw * 0.82), (0.2 * r, hw * 0.5)], n)
      self.lathe2(DARK, [(0.2 * r, -hw * 1.05), (0.2 * r, hw * 1.05)], 8)
      for s in (1,):
        for i in range(5):
          a = 2 * math.pi * i / 5
          with self.at((0.42 * r * math.cos(a), 0.42 * r * math.sin(a), s * hw * 0.66), AX["z" if s > 0 else "-z"]):
            self.lathe2(STEEL, [(0.07 * r, 0), (0.07 * r, hw * 0.12)], 6, cap0=False)
      if flange > 0:
        self.lathe2(hub, [(r * 0.7, -hw - 0.006), (r + flange, -hw - 0.006), (r + flange, -hw - 0.001), (r * 0.7, -hw)], n)

  def chain(self, start, axis: int, length: float, cross, pitch=0.05, m=DARK) -> None:
    """Energy (cable) chain: links along world axis index `axis`; cross = sizes on the two other axes (in axis order)."""
    n = max(1, int(length / pitch))
    oth = [i for i in range(3) if i != axis]
    for i in range(n):
      c = list(start); c[axis] += (i + 0.5) * pitch
      size = [0, 0, 0]; size[axis] = pitch * 0.72; size[oth[0]], size[oth[1]] = cross
      self.box(m, c, size)
    core = [0, 0, 0]; core[axis] = n * pitch; core[oth[0]], core[oth[1]] = cross[0] * 0.7, cross[1] * 0.7
    cc = list(start); cc[axis] += 0.5 * n * pitch
    self.box(m, cc, core)

  def txt(self, m, s, c, face="-y", h=0.03, align="CENTER", rot=None) -> float:
    with self.at(c, FACE[face] if rot is None else rot):
      with self.at((0, -0.36 * h, 0)):
        return self.text(m, s, C.WORLD, h, upright=False, depth=0.0005, align=align)

  def plate_label(self, lines, c, face, w, h, bg=WHITE, fg=INK_K, th=0.002, size=None) -> None:
    with self.at(c, FACE[face]):
      self.rbox(bg, (0, 0, th / 2), (w, h, th), r=min(w, h) * 0.12, edges="z")
      n = len(lines)
      size = size or 0.62 * h / n
      for i, s in enumerate(lines):
        y = (n - 1) / 2 * (h / n) - i * (h / n)
        self.txt(fg, s, (0, y, th), "+z", size)

  def warn(self, c, face, s=0.05) -> None:
    """ISO style warning triangle sticker."""
    with self.at(c, FACE[face]):
      r3 = math.sqrt(3) / 2
      tri = lambda k, z: [(-k * s / 2, -k * s * r3 / 3, z), (k * s / 2, -k * s * r3 / 3, z), (0, k * s * r3 * 2 / 3, z)]
      self.add(INK_K, tri(1.0, 0.0006), [(0, 1, 2)])
      self.add(YELLOW, tri(0.78, 0.0010), [(0, 1, 2)])
      self.box(INK_K, (0, 0.02 * s, 0.0013), (0.07 * s, 0.26 * s, 0.0004))
      self.box(INK_K, (0, -0.17 * s, 0.0013), (0.07 * s, 0.07 * s, 0.0004))

  def seam(self, c, size) -> None:
    self.box(SEAM, c, size)

  def led_bar(self, c, size, m=GLOW, bezel=DARK, axis_out=None) -> None:
    """Emissive strip in a dark bezel. size is the lit strip; the bezel is slightly larger and recessed along the thinnest axis."""
    s = list(size)
    t = int(np.argmin(s))
    b = [v + 0.008 for v in s]; b[t] = s[t] * 0.6
    cb = list(c)
    if axis_out is not None:
      cb[t] -= axis_out * s[t] * 0.3
    self.box(bezel, cb, b)
    self.box(m, c, s)

  def motor(self, c, axis, r, ln, body=GRAPH, fins=6, cap=DARK) -> None:
    """Finned servo / gearmotor can with end bell and encoder cap, base centre c, along axis."""
    rot = AX[axis] if isinstance(axis, str) else zto(axis)
    with self.at(c, rot):
      prof = [(r * 0.9, 0), (r, 0.004)]
      z0, z1 = 0.012, ln * 0.72
      prof += [(r, z0)]
      for i in range(fins):
        za = z0 + (z1 - z0) * i / fins; zb = z0 + (z1 - z0) * (i + 0.5) / fins
        prof += [(r * 0.88, za + 0.001), (r * 0.88, zb - 0.001), (r, zb), (r, z0 + (z1 - z0) * (i + 1) / fins - 0.0005)]
      prof += [(r, ln * 0.76), (r * 0.9, ln * 0.78)]
      self.lathe2(body, prof, 16)
      self.lathe2(cap, [(r * 0.82, ln * 0.78), (r * 0.82, ln - 0.004), (r * 0.74, ln)], 16, cap0=False)
      self.lathe2(STEEL, [(r * 0.28, -0.012), (r * 0.28, 0.0)], 8, cap1=False)

  def stack_light(self, c, r=0.022, seg=0.04, cols=(LED_R, LED_A, LED_G), pole=0.12) -> None:
    """Signal tower standing on c (z up)."""
    x, y, z = c
    self.can(STEEL, (x, y, z), "z", r * 0.35, pole, 8)
    self.can(DARK, (x, y, z + pole), "z", r * 1.05, 0.012, 12)
    zz = z + pole + 0.012
    for col in reversed(cols):
      self.can(col, (x, y, zz), "z", r, seg - 0.004, 12)
      self.can(DARK, (x, y, zz + seg - 0.004), "z", r * 1.04, 0.004, 12)
      zz += seg
    self.can(DARK, (x, y, zz), "z", r * 1.04, 0.012, 12, bv=0.004)

  def estop(self, c, face) -> None:
    with self.at(c, FACE[face]):
      self.rbox(YELLOW, (0, 0, 0.012), (0.07, 0.07, 0.024), r=0.006)
      self.can(STEEL, (0, 0, 0.024), "z", 0.014, 0.008, 10)
      self.can(RED, (0, 0, 0.032), "z", 0.022, 0.014, 14, bv=0.005)

  def tri_plate(self, m, p0, p1, p2, t) -> None:
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    nrm = np.cross(p1 - p0, p2 - p0); nrm /= np.linalg.norm(nrm)
    o = nrm * t / 2
    vs = [p0 + o, p1 + o, p2 + o, p0 - o, p1 - o, p2 - o]
    self.add(m, vs, [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)])

  def hose(self, m, pts, r, n=6, sub=6) -> None:
    """Smooth tube through control points (Catmull-Rom)."""
    P = [np.asarray(p, float) for p in pts]
    P = [P[0]] + P + [P[-1]]
    out = []
    for i in range(1, len(P) - 2):
      for s in range(sub):
        t = s / sub
        out.append(0.5 * ((2 * P[i]) + (-P[i - 1] + P[i + 1]) * t + (2 * P[i - 1] - 5 * P[i] + 4 * P[i + 1] - P[i + 2]) * t * t
                          + (-P[i - 1] + 3 * P[i] - 3 * P[i + 1] + P[i + 2]) * t ** 3))
    out.append(P[-2])
    # one continuous swept tube (shared rings -> smooth bends)
    rings = []
    prev_e1 = None
    for i, p in enumerate(out):
      d = out[min(i + 1, len(out) - 1)] - out[max(i - 1, 0)]
      d /= max(np.linalg.norm(d), 1e-9)
      if prev_e1 is None:
        ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(d, ref)
      else:
        e1 = prev_e1 - d * np.dot(prev_e1, d)
      e1 /= max(np.linalg.norm(e1), 1e-9)
      prev_e1 = e1
      e2 = np.cross(d, e1)
      rings.append([p + r * (math.cos(2 * math.pi * k / n) * e1 + math.sin(2 * math.pi * k / n) * e2) for k in range(n)])
    vs = [v for ring in rings for v in ring]
    fs = []
    for i in range(len(rings) - 1):
      for k in range(n):
        k2 = (k + 1) % n
        fs.append((i * n + k, i * n + k2, (i + 1) * n + k2, (i + 1) * n + k))
    fs.append(tuple(reversed(range(n))))
    fs.append(tuple((len(rings) - 1) * n + k for k in range(n)))
    self.add(m, vs, fs)


# ============================================================================
# Machines
# ============================================================================
def drone(K: Kit) -> None:
  """Pollinator quadcopter. Body frame: +y forward, props at (+-0.12, +-0.12, 0.028)."""
  K.group = "drone"
  # fuselage pod: two-tone shell with a seam, carbon belly
  K.rbox(WHITE, (0, 0, 0.006), (0.120, 0.170, 0.036), r=0.016, seg=3)
  K.rbox(SEAM, (0, 0, 0.000), (0.1212, 0.1712, 0.002), r=0.0165, seg=3, edges="z")
  K.rbox(CARBON, (0, 0, -0.016), (0.100, 0.150, 0.016), r=0.007)
  K.rbox(GREEN, (0, -0.052, 0.0245), (0.123, 0.020, 0.004), r=0.002)             # livery band over the tail
  for sx in (-1, 1):
    K.box(GREEN, (sx * 0.0603, 0.012, 0.008), (0.001, 0.070, 0.007))
  # battery pack with latch + lettering
  K.rbox(DARK, (0, -0.004, 0.030), (0.074, 0.088, 0.014), r=0.005)
  K.rbox(YELLOW, (0, -0.050, 0.031), (0.022, 0.006, 0.008), r=0.002)
  K.txt(INK_W, "RF-P", (0, -0.004, 0.0372), "+zy", 0.016)
  for i in range(4):
    K.box(LED_G if i < 3 else DARK, (0.026, 0.020 - i * 0.012, 0.0372), (0.006, 0.007, 0.0006))
  # GNSS puck + antennas
  K.can(WHITE, (0, 0.058, 0.024), "z", 0.016, 0.008, 12, bv=0.003)
  for sx in (-1, 1):
    K.tube(DARK, (sx * 0.035, -0.070, 0.02), (sx * 0.048, -0.094, 0.085), 0.0016, 5)
    K.ball(DARK, (sx * 0.048, -0.094, 0.086), 0.004, 6, 3)
  # status strip (tail) and nav lights
  K.led_bar((0, -0.0856, 0.008), (0.060, 0.0016, 0.006), GLOW, axis_out=-1)
  # stabilised camera gimbal on the nose
  K.rbox(DARK, (0, 0.078, -0.012), (0.036, 0.020, 0.020), r=0.005)
  K.ball(DARK, (0, 0.096, -0.016), 0.019, 12, 6)
  K.can(LENS, (0, 0.108, -0.018), "y", 0.012, 0.008, 12, bv=0.002)
  K.ring(GLOW, (0, 0.1155, -0.018), "y", 0.0095, 0.0018, 12, 4)
  for sx in (-1, 1):
    K.can(DARK, (sx * 0.019, 0.096, -0.016), "x" if sx > 0 else "-x", 0.007, 0.006, 8)
  # arms, motor pods, guards
  for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
    root = np.array([sx * 0.046, sy * 0.062, 0.002]); tip = np.array([sx * 0.12, sy * 0.12, 0.002])
    K.tube(CARBON, root, tip, 0.0075, 10)
    K.rbox(DARK, (sx * 0.05, sy * 0.066, 0.002), (0.026, 0.026, 0.022), r=0.005)
    K.can(DARK, (tip[0], tip[1], -0.012), "z", 0.021, 0.014, 14, bv=0.003)
    K.motor((tip[0], tip[1], 0.002), "z", 0.0165, 0.024, body=ALU, fins=3, cap=GREEN)
    K.ball(LED_G if sy > 0 else LED_R, (tip[0], tip[1], -0.015), 0.006, 8, 4)
    # carbon prop guard hoop on three struts
    K.ring(CARBON, (tip[0], tip[1], 0.030), "z", 0.090, 0.0038, 28, 6)
    for a in (0, 120, 240):
      aa = math.radians(a + (45 if sx * sy > 0 else -45))
      K.tube(CARBON, (tip[0] + 0.019 * math.cos(aa), tip[1] + 0.019 * math.sin(aa), -0.006),
             (tip[0] + 0.090 * math.cos(aa), tip[1] + 0.090 * math.sin(aa), 0.030), 0.0026, 5)
  # landing skids
  for sx in (-1, 1):
    K.tube(CARBON, (sx * 0.062, -0.075, -0.078), (sx * 0.062, 0.075, -0.078), 0.0045, 8)
    for sy in (-1, 1):
      K.tube(CARBON, (sx * 0.040, sy * 0.045, -0.022), (sx * 0.062, sy * 0.055, -0.078), 0.0035, 6)
      K.ball(RUBBER, (sx * 0.062, sy * 0.075, -0.078), 0.007, 8, 4)
  # pollination wand: servo stub, stem, soft bristle brush
  K.rbox(DARK, (0, 0, -0.028), (0.026, 0.026, 0.010), r=0.003)
  K.can(ALU, (0, 0, -0.064), "z", 0.004, 0.032, 8)
  with K.at((0, 0, -0.122)):
    prof = [(0.004, 0.0)]
    for i in range(7):
      z = 0.004 + i * 0.008
      prof += [(0.016 - 0.0008 * abs(i - 3), z), (0.009, z + 0.004)]
    prof += [(0.005, 0.060)]
    K.lathe2(BRISTLE, prof, 12)

  # propeller (own spinning body): twisted two-blade prop + spinner
  K.group = "drone_prop"
  K.can(DARK, (0, 0, -0.002), "z", 0.009, 0.008, 10)
  K.dome(GREEN, (0, 0, 0.006), "z", 0.009, 10, 3, squash=0.9)
  for s in (1, -1):
    vs, fs = [], []
    nst = 6
    for i in range(nst + 1):
      t = i / nst
      rr = 0.008 + 0.068 * t
      chord = 0.007 + 0.011 * math.sin(math.pi * min(1.0, 0.25 + 0.8 * t)) * (1.0 - 0.45 * t)
      pit = math.radians(28 - 18 * t)
      for e in (-0.5, 0.5):
        vs.append((s * rr, s * e * chord * math.cos(pit), 0.003 + e * chord * math.sin(pit)))
    for i in range(nst):
      a = 2 * i
      fs.append((a, a + 1, a + 3, a + 2))
    K.add(DARK, vs, fs, double=True)
    K.add(YELLOW, [vs[-4], vs[-3], vs[-1], vs[-2]], [(0, 1, 2, 3)], double=True)   # painted tips


def scout_and_bases(K: Kit) -> None:
  # ---- Lite3 scout: pan-tilt inspection head on a carbon mast ----------------------
  K.group = "scout_mast"
  K.rbox(DARK, (0.16, 0, 0.054), (0.062, 0.062, 0.010), r=0.004)
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.bolt((0.16 + sx * 0.023, sy * 0.023, 0.059), "z", 0.0035, 0.003)
  K.can(CARBON, (0.16, 0, 0.058), "z", 0.012, 0.095, 12)
  K.can(ALU, (0.16, 0, 0.058), "z", 0.016, 0.012, 12, bv=0.002)
  K.can(ALU, (0.16, 0, 0.146), "z", 0.019, 0.012, 12, bv=0.002)
  K.rbox(DARK, (0.16, 0, 0.19), (0.030, 0.118, 0.030), r=0.006)                     # tilt yoke
  K.rbox(WHITE, (0.172, 0, 0.192), (0.074, 0.098, 0.052), r=0.013, seg=3)
  K.rbox(LENS, (0.2075, 0, 0.194), (0.006, 0.082, 0.034), r=0.002)
  K.box(GREEN, (0.172, 0, 0.2186), (0.050, 0.099, 0.0008))
  for sy, rr in ((-0.021, 0.012), (0.021, 0.012)):
    K.can(DARK, (0.2095, sy, 0.196), "x", rr, 0.006, 12, bv=0.002)
    K.ring(GLOW, (0.2155, sy, 0.196), "x", rr * 0.72, 0.0016, 12, 4)
    K.can(LENS, (0.2150, sy, 0.196), "x", rr * 0.55, 0.002, 10)
  K.box(GLOW, (0.2108, 0, 0.1785), (0.0008, 0.060, 0.003))
  K.tube(DARK, (0.145, 0.03, 0.214), (0.132, 0.036, 0.275), 0.0016, 5)
  K.ball(DARK, (0.132, 0.036, 0.276), 0.004, 6, 3)
  K.ball(LED_G, (0.15, -0.03, 0.2195), 0.0035, 6, 3)

  # ---- M20 rack scanner: telescopic mast with three multispectral imaging bars -----
  K.group = "m20_mast"
  K.can(GRAPH, (0, 0, 0.10), "z", 0.055, 0.022, 16, bv=0.004)
  K.bolt_circle((0, 0, 0.122), "z", 0.043, 6, 0.005, 0.004)
  for z0, z1, r in ((0.12, 0.52, 0.027), (0.52, 0.80, 0.022), (0.80, 1.04, 0.017)):
    K.can(ALU, (0, 0, z0), "z", r, z1 - z0, 14)
    K.can(GRAPH, (0, 0, z1 - 0.03), "z", r + 0.007, 0.034, 14, bv=0.003)
    K.can(YELLOW, (r + 0.006, 0, z1 - 0.013), "x", 0.006, 0.014, 8)                    # clamp lever
  K.hose(DARK, [(0.0, -0.03, 0.13), (0.0, -0.045, 0.3), (0.0, -0.036, 0.45), (0.0, -0.04, 0.62), (0, -0.032, 0.73),
                (0, -0.035, 0.9), (0, -0.026, 1.0)], 0.0045, 5, 4)
  for k in range(3):
    z = 0.45 + 0.28 * k
    K.rbox(GRAPH, (-0.005, 0, z), (0.05, 0.07, 0.05), r=0.006)                         # mast clamp
    K.rbox(WHITE, (0.012, 0, z), (0.076, 0.246, 0.062), r=0.014, seg=3)
    K.rbox(LENS, (0.0495, 0, z), (0.004, 0.214, 0.040), r=0.002)
    K.box(GREEN, (0.012, 0, z + 0.0314), (0.05, 0.247, 0.0008))
    for i, y in enumerate((-0.078, -0.026, 0.026, 0.078)):
      K.can(DARK, (0.0505, y, z), "x", 0.014, 0.005, 12, bv=0.0015)
      K.ring(GLOW if i % 2 == 0 else LED_M, (0.0555, y, z), "x", 0.0095, 0.0018, 12, 4)
    K.box(GLOW, (0.0518, 0, z - 0.0245), (0.0008, 0.19, 0.004))
    for i in range(7):                                                                 # heat-sink fins
      K.box(GRAPH, (-0.030, -0.09 + 0.03 * i, z), (0.012, 0.004, 0.046))
  K.can(GRAPH, (0, 0, 1.04), "z", 0.024, 0.014, 12, bv=0.003)
  K.dome(LED_A, (0, 0, 1.054), "z", 0.018, 12, 4)
  K.tube(DARK, (0.0, 0.016, 1.05), (0.0, 0.02, 1.22), 0.002, 5)
  K.ball(DARK, (0.0, 0.02, 1.222), 0.005, 6, 3)

  # ---- tug beacon ---------------------------------------------------------------------
  K.group = "tug_beacon"
  K.can(DARK, (0, 0, 0.300), "z", 0.030, 0.014, 14, bv=0.004)
  K.can(GLOW, (0, 0, 0.314), "z", 0.024, 0.030, 14)
  K.dome(GLOW, (0, 0, 0.344), "z", 0.024, 14, 3, squash=0.6)
  for a in range(4):
    aa = math.radians(45 + 90 * a)
    K.tube(STEEL, (0.027 * math.cos(aa), 0.027 * math.sin(aa), 0.312), (0.027 * math.cos(aa), 0.027 * math.sin(aa), 0.348), 0.0018, 5)
  K.ring(STEEL, (0, 0, 0.348), "z", 0.027, 0.0018, 14, 4)
  K.tube(DARK, (-0.02, 0, 0.31), (-0.03, 0, 0.44), 0.0018, 5)

  # ---- UV-C robot floor halo: two thin projected rings ---------------------------------
  K.group = "uvc_halo"
  K.sector(LED_UV, 0.395, 0.42, 0, 360, 0.010, 0.014, seg_deg=10)
  K.sector(LED_UV, 0.30, 0.308, 0, 360, 0.010, 0.014, seg_deg=10)


def care(K: Kit) -> None:
  # ---- floor rail (static): steel rails on sleepers, buffers, cable chain ----------------
  K.group = "care_rail"
  y0, y1 = -2.8, 3.8
  ym, ln = 0.5 * (y0 + y1), y1 - y0
  for sx in (-1, 1):
    x = sx * 0.28
    K.box(STEEL, (x, ym, 0.0165), (0.060, ln, 0.005))
    K.box(STEEL, (x, ym, 0.036), (0.012, ln, 0.036))
    K.rbox(ALU, (x, ym, 0.053), (0.028, ln, 0.014), r=0.004, edges="top")
  ys = np.arange(y0 + 0.2, y1 - 0.1, 0.6)
  for y in ys:
    K.rbox(GRAPH, (0, float(y), 0.007), (0.74, 0.09, 0.014), r=0.004, edges="topz")
    for sx in (-1, 1):
      for dx in (-0.045, 0.045):
        K.box(STEEL, (sx * 0.28 + dx * 0.72, float(y), 0.0185), (0.022, 0.05, 0.009))
        K.bolt((sx * 0.28 + dx, float(y), 0.014), "z", 0.007, 0.006, flat=True)
  for y, f in ((y0 - 0.03, 1), (y1 + 0.03, -1)):                                        # end buffers
    K.rbox(HAZARD, (0, y, 0.11), (0.66, 0.05, 0.16), r=0.006)
    for sx in (-1, 1):
      K.rbox(GRAPH, (sx * 0.28, y - f * 0.04, 0.06), (0.05, 0.08, 0.10), r=0.004)
      K.can(RUBBER, (sx * 0.2, y + f * 0.025, 0.12), "y" if f > 0 else "-y", 0.035, 0.03, 14, bv=0.008)
    K.can(LED_R, (0, y, 0.19), "z", 0.018, 0.012, 10)
  # cable chain trough along the centre line
  K.box(GALV, (0, ym, 0.016), (0.11, ln - 0.3, 0.003))
  for sx in (-1, 1):
    K.box(GALV, (sx * 0.054, ym, 0.027), (0.003, ln - 0.3, 0.022))
  K.chain([0, y0 + 0.2, 0.031], 1, ln - 0.5, (0.07, 0.024), pitch=0.075)
  # encoder strip on the inner face of one rail
  K.box(INK_K, (-0.2735, ym, 0.040), (0.001, ln - 0.1, 0.012))
  K.box(YELLOW, (-0.273, ym, 0.040), (0.0006, ln - 0.1, 0.003))

  # ---- cart ----------------------------------------------------------------------------------
  K.group = "care_cart"
  K.rbox(GRAPH, (0, 0, 0.165), (0.50, 0.90, 0.11), r=0.012)                              # under-chassis
  K.rbox(WHITE, (0, 0, 0.335), (0.72, 0.96, 0.25), r=0.035, seg=3)                       # housing z .21 -> .46
  K.rbox(GREEN, (0, 0, 0.232), (0.724, 0.964, 0.030), r=0.036, seg=3, edges="z")         # livery band
  K.rbox(SEAM, (0, 0, 0.250), (0.7216, 0.9616, 0.003), r=0.0355, seg=3, edges="z")
  K.rbox(SEAM, (0, 0, 0.420), (0.7216, 0.9616, 0.003), r=0.0355, seg=3, edges="z")
  K.rbox(TREAD, (0, 0, 0.465), (0.64, 0.88, 0.014), r=0.02, edges="z")                   # top deck
  K.rbox(STEEL, (0, 0, 0.485), (0.30, 0.30, 0.030), r=0.008)                             # robot riser, top at .50
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.bolt((sx * 0.125, sy * 0.125, 0.50), "z", 0.008, 0.006)
      K.bolt((sx * 0.29, sy * 0.41, 0.472), "z", 0.006, 0.004)
  # side panels: service door, vents, HMI, lettering
  for sx in (-1, 1):
    xf = sx * 0.3604
    face = "+x" if sx > 0 else "-x"
    for y in ((-0.30, 0.02, 0.30) if sx > 0 else (-0.42, 0.42)):
      K.seam((xf, y, 0.335), (0.0012, 0.003, 0.166))
    K.led_bar((sx * 0.3606, 0, 0.438), (0.0016, 0.62, 0.010), GLOW, axis_out=sx)
  # +x side: door with handle + vent + HMI
  K.rbox(PERF, (0.3606, 0.16, 0.30), (0.002, 0.20, 0.07), r=0.0008)
  K.tube(ALU, (0.372, -0.02, 0.30), (0.372, -0.02, 0.38), 0.005, 8)
  for z in (0.30, 0.38):
    K.tube(ALU, (0.36, -0.02, z), (0.372, -0.02, z), 0.004, 6)
  K.rbox(DARK, (0.3606, -0.17, 0.345), (0.004, 0.20, 0.12), r=0.0015)
  K.rbox(LENS, (0.3630, -0.17, 0.350), (0.002, 0.17, 0.085), r=0.0008)
  for i, hgt in enumerate((0.02, 0.035, 0.05, 0.03, 0.045)):
    K.box(GLOW if i != 3 else LED_A, (0.3642, -0.235 + i * 0.018, 0.318 + hgt / 2), (0.0006, 0.010, hgt))
  K.txt(INK_W, "VC-01", (0.3642, -0.125, 0.372), "+x", 0.016)
  K.box(LED_G, (0.3642, -0.125, 0.335), (0.0006, 0.06, 0.006))
  K.estop((0.36, 0.38, 0.36), "+x")
  K.warn((0.3606, 0.385, 0.285), "+x", 0.05)
  # -x side: brand lettering, vent, charge port
  K.txt(INK_G, "ROBOFARM ONE", (-0.3606, 0.0, 0.365), "-x", 0.050)
  K.txt(INK_K, "VINE CARE UNIT VC-01", (-0.3606, 0.0, 0.305), "-x", 0.018)
  K.rbox(PERF, (-0.3606, -0.36, 0.30), (0.002, 0.14, 0.07), r=0.0008)
  K.rbox(DARK, (-0.3606, 0.385, 0.33), (0.004, 0.09, 0.09), r=0.0015)
  K.can(BRASS, (-0.362, 0.385, 0.33), "-x", 0.018, 0.004, 12)
  K.can(LENS, (-0.3625, 0.385, 0.33), "-x", 0.012, 0.004, 10)
  K.warn((-0.3606, 0.31, 0.30), "-x", 0.04)
  K.estop((-0.36, -0.40, 0.385), "-x")
  # ends: hazard bumper beam, rubber strip, safety laser scanner, tail/head lights
  for sy in (-1, 1):
    face = "+y" if sy > 0 else "-y"
    K.rbox(HAZARD, (0, sy * 0.462, 0.165), (0.56, 0.030, 0.085), r=0.006)
    K.rbox(RUBBER, (0, sy * 0.485, 0.165), (0.58, 0.022, 0.05), r=0.009)
    K.rbox(DARK, (0, sy * 0.4806, 0.325), (0.24, 0.004, 0.11), r=0.0015)
    K.can(YELLOW, (0, sy * 0.492, 0.275), "z", 0.040, 0.032, 16, bv=0.004)
    K.can(LENS, (0, sy * 0.492, 0.307), "z", 0.037, 0.030, 16)
    K.can(YELLOW, (0, sy * 0.492, 0.337), "z", 0.040, 0.016, 16, bv=0.005)
    for sx in (-1, 1):
      K.rbox(DARK, (sx * 0.27, sy * 0.4806, 0.40), (0.10, 0.004, 0.026), r=0.0015)
      K.box(LED_A if sy > 0 else LED_R, (sx * 0.27, sy * 0.4832, 0.40), (0.086, 0.0012, 0.014))
    K.txt(INK_K, "VC-01", (0.0, sy * 0.4806, 0.415), face, 0.022)
  # flanged rail wheels in bearing housings
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.wheel((sx * 0.28, sy * 0.34, 0.105), "x" if sx < 0 else "-x", 0.045, 0.034, tyre=STEEL, hub=GRAPH, flange=0.012)
      K.rbox(GRAPH, (sx * 0.262, sy * 0.34, 0.172), (0.07, 0.13, 0.05), r=0.006)
      K.rbox(YELLOW, (sx * 0.305, sy * 0.34, 0.115), (0.008, 0.05, 0.05), r=0.002)       # axle box cover
      K.bolt((sx * 0.309, sy * 0.34, 0.115), "x" if sx > 0 else "-x", 0.008, 0.005)
  # chain arm, supplies tray, signal tower
  K.rbox(GRAPH, (0, -0.2, 0.085), (0.06, 0.05, 0.07), r=0.004)
  K.rbox(DARK, (0, -0.335, 0.4875), (0.44, 0.17, 0.045), r=0.006, edges="z")
  K.rbox(SEAM, (0, -0.335, 0.5095), (0.42, 0.15, 0.002), r=0.004, edges="z")
  K.can(GREEN, (-0.16, -0.335, 0.545), "x", 0.034, 0.07, 14, bv=0.004)                    # twine spool
  K.can(ALU, (-0.165, -0.335, 0.545), "x", 0.040, 0.004, 14)
  K.can(ALU, (-0.089, -0.335, 0.545), "x", 0.040, 0.004, 14)
  K.rbox(YELLOW, (0.02, -0.335, 0.53), (0.10, 0.11, 0.04), r=0.004)                       # clip box
  K.rbox(WHITE, (0.14, -0.335, 0.535), (0.08, 0.10, 0.05), r=0.006)
  K.stack_light((-0.29, 0.40, 0.472), r=0.02, seg=0.035, pole=0.08)

  # ---- end effector on the FANUC flange (J6 frame, +x forward) ---------------------------------
  K.group = "care_tool"
  K.can(ALU, (0.0, 0, 0), "x", 0.040, 0.014, 18, bv=0.002)
  with K.at((0.014, 0, 0), AX["x"]):
    for i in range(6):
      a = math.radians(60 * i + 30)
      K.bolt((0.031 * math.cos(a), 0.031 * math.sin(a), 0), "z", 0.004, 0.003, washer=False)
  K.rbox(GRAPH, (0.062, 0, 0), (0.096, 0.072, 0.066), r=0.012, seg=3)
  K.box(GREEN, (0.062, 0, 0.0334), (0.07, 0.073, 0.0008))
  K.rbox(SEAM, (0.062, 0, 0.0), (0.0966, 0.0726, 0.002), r=0.012, edges="z")
  K.rbox(WHITE, (0.068, 0, 0.050), (0.056, 0.046, 0.034), r=0.008, seg=3)                 # RGB-D camera pod
  K.rbox(LENS, (0.0965, 0, 0.050), (0.003, 0.038, 0.022), r=0.001)
  for sy in (-0.011, 0.011):
    K.can(DARK, (0.097, sy, 0.050), "x", 0.007, 0.004, 10)
  K.ring(GLOW, (0.112, 0, 0.0), "x", 0.030, 0.0045, 20, 5)                                 # ring light
  K.can(GRAPH, (0.104, 0, 0.0), "x", 0.036, 0.008, 18)
  for sg in (-1, 1):                                                                       # pruning shear fingers
    K.rbox(GRAPH, (0.125, sg * 0.030, 0), (0.030, 0.016, 0.030), r=0.004)
    pts = [(0.135, sg * 0.036), (0.205, sg * 0.014), (0.208, sg * 0.006), (0.135, sg * 0.022)]
    if sg > 0:
      pts = pts[::-1]
    K.poly(STEEL, pts, -0.007, 0.007)
    K.box(GREEN, (0.150, sg * 0.0305, 0.0074), (0.02, 0.008, 0.0008))
    K.bolt((0.125, sg * 0.030, 0.015), "z", 0.004, 0.003)
  K.hose(PIPE, [(0.03, 0.036, 0.0), (0.02, 0.06, 0.01), (-0.03, 0.07, 0.03), (-0.08, 0.05, 0.04)], 0.004, 6, 5)
  K.hose(DARK, [(0.03, -0.036, 0.0), (0.02, -0.06, 0.01), (-0.03, -0.07, 0.03), (-0.08, -0.05, 0.04)], 0.005, 6, 5)


def shuttle(K: Kit) -> None:
  # ---- static floor track (placed in the world at each shuttle's home) --------------------------
  K.group = "shuttle_rail"
  ln, yc = 6.35, -0.325            # runs further towards the Loop: the tray pick-up station is in front of the rack (growline.py)
  for sx in (-1, 1):
    K.rbox(STEEL, (sx * 0.17, yc, 0.011), (0.034, ln, 0.022), r=0.004, edges="top")
    for y in np.arange(-ln / 2 + 0.15, ln / 2, 0.9):
      K.box(GRAPH, (sx * 0.17, yc + float(y), 0.004), (0.10, 0.06, 0.008))
      for dx in (-0.036, 0.036):
        K.bolt((sx * 0.17 + dx, yc + float(y), 0.008), "z", 0.006, 0.003, flat=True)
  for sy in (-1, 1):
    K.rbox(HAZARD, (0, yc + sy * (ln / 2 + 0.02), 0.07), (0.46, 0.04, 0.14), r=0.005)
    for sx in (-1, 1):
      K.can(RUBBER, (sx * 0.17, yc + sy * (ln / 2), 0.09), "-y" if sy > 0 else "y", 0.03, 0.03, 12, bv=0.008)
  K.box(GALV, (0, yc, 0.004), (0.07, ln - 0.2, 0.003))
  K.chain([0, yc - ln / 2 + 0.2, 0.014], 1, ln - 0.4, (0.05, 0.018), pitch=0.075)

  # ---- travelling mast ------------------------------------------------------------------------------
  K.group = "shuttle_mast"
  K.rbox(GRAPH, (0, 0, 0.105), (0.48, 0.68, 0.11), r=0.02, seg=3)                          # bogie z .05 -> .16
  K.rbox(TREAD, (0, 0, 0.163), (0.43, 0.63, 0.008), r=0.012, edges="z")
  K.rbox(GREEN, (0, 0, 0.142), (0.483, 0.683, 0.014), r=0.021, seg=3, edges="z")
  for sy in (-1, 1):
    K.rbox(HAZARD, (0, sy * 0.3405, 0.092), (0.40, 0.004, 0.06), r=0.001)
    K.rbox(RUBBER, (0, sy * 0.35, 0.062), (0.44, 0.02, 0.03), r=0.008)
    K.led_bar((0, sy * 0.3412, 0.127), (0.30, 0.0016, 0.008), GLOW, axis_out=sy)
  for sx in (-1, 1):
    K.led_bar((sx * 0.2412, 0, 0.118), (0.0016, 0.46, 0.008), GLOW, axis_out=sx)
    for sy in (-1, 1):
      K.wheel((sx * 0.17, sy * 0.25, 0.062), "x" if sx < 0 else "-x", 0.040, 0.03, tyre=STEEL, hub=GRAPH, flange=0.008, n=16)
  # column sockets + aluminium T-slot masts with belt, guide rail and cable chain
  for sy in (-1, 1):
    y = sy * 0.30
    K.rbox(YELLOW, (0, y, 0.215), (0.11, 0.085, 0.11), r=0.008)
    for sx in (-1, 1):
      K.bolt((sx * 0.04, y - sy * 0.0425, 0.24), "-y" if sy > 0 else "y", 0.006, 0.004)
      K.tri_plate(YELLOW, (sx * 0.055, y, 0.17), (sx * 0.15, y, 0.17), (sx * 0.055, y, 0.36), 0.008)
    K.extr(ALU, (0, y, 0.16), (0, y, 4.29), 0.07)
    K.box(STEEL, (0, y - sy * 0.0375, 2.23), (0.018, 0.006, 4.0))                           # linear guide (inner face)
    K.box(RUBBER, (0.0365, y, 2.23), (0.003, 0.022, 4.02))                                  # timing belt (+x face)
    for z in (0.34, 4.20):
      K.can(STEEL, (0.026, y, z), "x", 0.022, 0.022, 12, bv=0.003)
    for z in np.arange(0.5, 4.2, 0.5):
      K.box(INK_K, (-0.0354, y, float(z)), (0.0006, 0.03, 0.004))                            # tier index marks
  K.box(GALV, (-0.039, -0.30, 1.35), (0.004, 0.06, 2.3))
  K.chain([-0.055, -0.30, 0.22], 2, 2.2, (0.026, 0.05), pitch=0.055)
  # control cabinet, lift gearmotor, lidar
  K.rbox(WHITE, (-0.135, 0, 0.29), (0.15, 0.36, 0.24), r=0.016, seg=3)
  K.seam((-0.2106, 0.0, 0.29), (0.0012, 0.003, 0.20))
  K.rbox(PERF, (-0.2108, -0.10, 0.23), (0.002, 0.12, 0.06), r=0.0008)
  K.led_bar((-0.2108, 0, 0.39), (0.0016, 0.26, 0.008), GLOW, axis_out=-1)
  K.txt(INK_G, "ROBOFARM", (-0.2108, 0.0, 0.335), "-x", 0.036)
  K.txt(INK_K, "RACK SHUTTLE", (-0.2108, 0.08, 0.285), "-x", 0.016)
  K.warn((-0.2108, 0.12, 0.225), "-x", 0.045)
  K.estop((-0.135, 0.0, 0.41), "+z")
  K.rbox(GREEN, (0.14, 0.0, 0.225), (0.10, 0.12, 0.12), r=0.01)                              # gearbox
  K.motor((0.14, 0.06, 0.225), "y", 0.046, 0.15, body=GRAPH, fins=5)
  K.can(STEEL, (0.14, -0.06, 0.225), "-y", 0.016, 0.20, 10)                                   # cross shaft to the far column
  K.can(YELLOW, (0.16, 0.20, 0.17), "z", 0.036, 0.03, 14, bv=0.004)                            # safety lidar
  K.can(LENS, (0.16, 0.20, 0.20), "z", 0.033, 0.026, 14)
  K.can(YELLOW, (0.16, 0.20, 0.226), "z", 0.036, 0.012, 14, bv=0.004)
  # crosshead with idlers and beacon
  K.rbox(YELLOW, (0, 0, 4.325), (0.13, 0.74, 0.075), r=0.012, seg=3)
  K.rbox(HAZARD, (0.066, 0, 4.325), (0.002, 0.44, 0.05), r=0.0008)
  K.txt(INK_K, "RS", (-0.0656, 0, 4.325), "-x", 0.04)
  for sy in (-1, 1):
    K.rbox(GRAPH, (0, sy * 0.30, 4.275), (0.10, 0.10, 0.03), r=0.004)
    for sx in (-1, 1):
      K.bolt((sx * 0.045, sy * 0.33, 4.3625), "z", 0.006, 0.004)
  K.stack_light((0, 0.0, 4.3625), r=0.024, seg=0.04, pole=0.03)
  K.can(GRAPH, (0, -0.2, 4.3625), "z", 0.03, 0.02, 12, bv=0.004)                               # top guide roller
  K.can(RUBBER, (0, -0.2, 4.3825), "z", 0.04, 0.02, 14, bv=0.004)

  # ---- lift carriage (origin = plate centre) -------------------------------------------------------------
  K.group = "shuttle_car"
  K.rbox(GRAPH, (0, 0, -0.004), (0.40, 0.50, 0.03), r=0.008)
  K.rbox(ALU, (0, 0, 0.0125), (0.36, 0.40, 0.004), r=0.004, edges="z")
  for sy in (-1, 1):
    K.rbox(STEEL, (0, sy * 0.15, 0.019), (0.40, 0.034, 0.012), r=0.002)                        # telescopic fork guides
    K.box(RUBBER, (0, sy * 0.10, 0.0155), (0.34, 0.012, 0.003))                                 # fork drive belt
    for sx in (-1, 1):                                                                           # column roller blocks
      K.rbox(YELLOW, (sx * 0.062, sy * 0.292, 0.03), (0.036, 0.11, 0.20), r=0.006)
      for z in (-0.04, 0.10):
        K.can(RUBBER, (sx * 0.048, sy * 0.30 - 0.02, z), "y", 0.016, 0.04, 10, bv=0.003)
        K.bolt((sx * 0.080, sy * 0.30, z), "x" if sx > 0 else "-x", 0.006, 0.004)
    K.rbox(YELLOW, (0, sy * 0.346, 0.10), (0.16, 0.012, 0.05), r=0.003)
  for sx in (-1, 1):
    K.led_bar((sx * 0.2006, 0, -0.004), (0.0016, 0.30, 0.008), GLOW, axis_out=sx)
    K.rbox(DARK, (sx * 0.185, 0.2, 0.022), (0.026, 0.04, 0.02), r=0.003)                         # rack-depth sensor
    K.can(LENS, (sx * 0.198, 0.2, 0.022), "x" if sx > 0 else "-x", 0.006, 0.003, 8)
    K.ball(LED_R, (sx * 0.185, 0.2, 0.034), 0.0035, 6, 3)
  K.motor((0.0, -0.06, -0.045), "y", 0.026, 0.11, body=GRAPH, fins=4, cap=GREEN)
  K.rbox(GRAPH, (0.0, -0.09, -0.045), (0.06, 0.06, 0.06), r=0.006)

  # ---- telescopic tray fork (origin = car + 0.03) -------------------------------------------------------------
  K.group = "shuttle_fork"
  K.rbox(WHITE, (0, 0, 0.012), (0.60, 0.44, 0.018), r=0.006)
  K.box(PERF, (0, 0, 0.0216), (0.55, 0.39, 0.001))
  for sy in (-1, 1):
    K.rbox(WHITE, (0, sy * 0.214, 0.030), (0.60, 0.012, 0.028), r=0.004)
    K.rbox(STEEL, (0, sy * 0.15, 0.000), (0.58, 0.026, 0.010), r=0.002)
  for sx in (-1, 1):
    K.rbox(GREEN, (sx * 0.297, 0, 0.028), (0.010, 0.44, 0.034), r=0.004)
    K.rbox(DARK, (sx * 0.3025, 0, 0.030), (0.003, 0.12, 0.014), r=0.001)                         # hand grip recess
  K.txt(INK_K, "TRAY 06", (0.0, -0.2206, 0.030), "-y", 0.014)
  K.txt(INK_K, "TRAY 06", (0.0, 0.2206, 0.030), "+y", 0.014)


def carousel(K: Kit) -> None:
  """Vertical tower carousel. Hub frame (z=0 is 0.12 above the floor)."""
  K.group = "carousel"
  K.lathe2(GRAPH, [(0.80, -0.115), (0.80, -0.01), (0.84, 0.0)], 40, cap1=False)             # plinth skirt
  K.lathe2(ALU, [(0.806, -0.115), (0.806, -0.085), (0.80, -0.08)], 40, cap0=False, cap1=False)
  K.lathe2(WHITE, [(0.84, 0.0), (0.862, 0.008), (0.862, 0.062), (0.846, 0.08), (0.10, 0.08)], 48, cap0=False, cap1=False)
  K.lathe2(GREEN, [(0.864, 0.018), (0.864, 0.046)], 48, cap0=False, cap1=False)
  K.lathe2(GLOW, [(0.842, -0.012), (0.842, -0.002)], 40, cap0=False, cap1=False)             # under-rim glow
  K.sector(PERF, 0.30, 0.44, 0, 360, 0.0805, 0.0815, seg_deg=10)                              # drain grate ring
  K.sector(SEAM, 0.445, 0.449, 0, 360, 0.0805, 0.0812, seg_deg=10)
  K.sector(SEAM, 0.295, 0.299, 0, 360, 0.0805, 0.0812, seg_deg=10)
  for i in range(6):
    a = math.radians(60 * i + 30)
    with K.at((0, 0, 0), RZ(60 * i + 30)):
      K.box(SEAM, (0.645, 0, 0.0806), (0.39, 0.003, 0.0006))                                   # radial panel seams
    for rr in (0.50, 0.80):
      K.bolt((rr * math.cos(a) - 0.02 * math.sin(a), rr * math.sin(a) + 0.02 * math.cos(a), 0.08), "z", 0.007, 0.004)
      K.bolt((rr * math.cos(a) + 0.02 * math.sin(a), rr * math.sin(a) - 0.02 * math.cos(a), 0.08), "z", 0.007, 0.004)
  # central mast: grow-light column with six LED bars facing the towers
  K.can(GRAPH, (0, 0, 0.08), "z", 0.11, 0.05, 20, bv=0.008)
  K.bolt_circle((0, 0, 0.13), "z", 0.088, 8, 0.007, 0.005)
  K.can(ALU, (0, 0, 0.08), "z", 0.045, 2.77, 12)
  for z in (0.40, 2.47):
    K.can(GRAPH, (0, 0, z), "z", 0.066, 0.05, 12, bv=0.006)
  for i in range(6):
    with K.at((0, 0, 0), RZ(60 * i)):
      K.box(GRAPH, (0.050, 0, 1.46), (0.014, 0.036, 2.02))
      K.box(LED_M, (0.0578, 0, 1.46), (0.002, 0.026, 1.98))
  # crown: spoked ring with irrigation manifold and drip lines
  K.lathe2(WHITE, [(0.66, 2.835), (0.72, 2.835), (0.72, 2.885), (0.66, 2.885)], 40, closed=True)
  K.lathe2(GREEN, [(0.722, 2.848), (0.722, 2.872)], 40, cap0=False, cap1=False)
  K.can(GRAPH, (0, 0, 2.82), "z", 0.09, 0.08, 16, bv=0.008)
  K.dome(LED_A, (0, 0, 2.90), "z", 0.03, 10, 3)
  K.ring(PIPE, (0, 0, 2.925), "z", 0.50, 0.013, 36, 6)
  for i in range(6):
    a = 2 * math.pi * i / 6
    ca, sa = math.cos(a), math.sin(a)
    with K.at((0, 0, 0), RZ(60 * i)):
      K.rbox(ALU, (0.37, 0, 2.86), (0.62, 0.04, 0.03), r=0.004)
      K.bolt((0.66, 0, 2.875), "z", 0.006, 0.004)
    K.hose(PIPE, [(0.50 * ca, 0.50 * sa, 2.925), (0.56 * ca, 0.56 * sa, 2.93), (0.62 * ca, 0.62 * sa, 2.89), (0.62 * ca, 0.62 * sa, 2.83)], 0.007, 6, 4)
    a2 = a + math.pi / 6
    K.tube(PIPE, (0.035 * math.cos(a2), 0.035 * math.sin(a2), 2.90), (0.5 * math.cos(a2), 0.5 * math.sin(a2), 2.925), 0.007, 6) if i % 3 == 0 else None
  # six grow towers with planting cups (lettuce heads are placed by fleet.py at the same spots)
  for t in range(6):
    a = 2 * math.pi * t / 6
    tx, ty = 0.62 * math.cos(a), 0.62 * math.sin(a)
    K.can(GRAPH, (tx, ty, 0.08), "z", 0.098, 0.05, 16, bv=0.006)
    K.can(ALU, (tx, ty, 0.13), "z", 0.086, 0.012, 16)
    K.can(WHITE, (tx, ty, 0.09), "z", 0.075, 2.72, 16)
    K.can(GRAPH, (tx, ty, 2.80), "z", 0.083, 0.036, 16, bv=0.005)
    for ring in range(8):
      z = 0.35 + ring * 0.34 - 0.17
      K.lathe2(SEAM, [(0.0756, z - 0.002), (0.0756, z + 0.002)], 12, cap0=False, cap1=False)
    for ring in range(7):
      for p in range(3):
        ang = a + p * 2.1 + ring * 0.7
        ax = np.array([math.cos(ang), math.sin(ang), 0.75]); ax /= np.linalg.norm(ax)
        p0 = np.array([tx + 0.075 * math.cos(ang), ty + 0.075 * math.sin(ang), 0.35 + ring * 0.34])
        with K.at(p0 - 0.045 * ax, zto(ax)):
          K.lathe2(WHITE, [(0.034, 0.0), (0.042, 0.054)], 7, cap0=False, cap1=False)
          K.lathe2(INK_K, [(0.0405, 0.049)], 7, cap0=False, cap1=True)


def seeder(K: Kit) -> None:
  """Visual meshes for the seeding line (seedline.py). Frames match the bodies there; origin of the static
  groups is the table-top centre with x along the line."""
  import seedline as S
  TL, TW, TH, FL = S.TL, S.TW, S.TH, S.FLANGE
  hy, rz, hx = 0.58, 0.86, 2.08
  floor = -L.SEED_LINE[4]
  # ---- static gantry frame: floor-standing portal over the table -------------------------------------
  K.group = "sl_gantry_frame"
  hx2, xp = 2.80, 2.76                     # the +x end reaches past the table, over the germination cart
  xm = (hx2 - hx) / 2
  for sg in (-1, 1):
    y = sg * hy
    K.extr(ALU, (-hx, y, rz), (hx2, y, rz), 0.06)
    K.rbox(STEEL, (xm, y, rz + 0.036), (hx + hx2 - 0.16, 0.020, 0.012), r=0.002)
    for ex in (-1, 1):                      # clear span: no middle posts in front of the work
      x = xp if ex > 0 else -2.05
      K.extr(ALU, (x, y, floor + 0.012), (x, y, rz - 0.03), 0.06, caps=None)
      K.rbox(STEEL, (x, y, floor + 0.006), (0.16, 0.16, 0.012), r=0.003)
      for dx in (-0.055, 0.055):
        for dy in (-0.055, 0.055):
          K.bolt((x + dx, y + dy, floor + 0.012), "z", 0.006, 0.004)
      if True:
        K.tri_plate(GRAPH, (x - ex * 0.03, y, rz - 0.15), (x - ex * 0.03, y, rz - 0.03), (x - ex * 0.16, y, rz - 0.03), 0.008)
        K.rbox(RUBBER, ((hx2 - 0.08) if ex > 0 else -(hx - 0.08), y, rz + 0.05), (0.03, 0.03, 0.03), r=0.006)
    K.box(RUBBER, (xm, y + sg * 0.0312, rz + 0.015), (hx + hx2 - 0.3, 0.002, 0.016))
    K.box(RUBBER, (xm, y + sg * 0.0312, rz - 0.015), (hx + hx2 - 0.3, 0.002, 0.016))
  for x in (-2.05, xp):
    K.extr(ALU, (x, -hy + 0.03, rz - 0.06), (x, hy - 0.03, rz - 0.06), 0.04, caps=None)
  K.rbox(GRAPH, (-hx + 0.15, hy + 0.075, rz), (0.09, 0.07, 0.09), r=0.008)
  K.motor((-hx + 0.15, hy + 0.11, rz), "y", 0.036, 0.13, body=GRAPH, fins=5, cap=GREEN)
  K.box(GALV, (0.1, hy + 0.075, rz - 0.034), (2 * hx - 0.5, 0.07, 0.003))
  K.chain([-hx + 0.4, hy + 0.075, rz - 0.018], 0, 2 * hx - 0.9, (0.05, 0.026), pitch=0.065)
  K.estop((xp, -hy - 0.031, 0.25), "-y")
  K.warn((-2.05, -hy - 0.0312, 0.25), "-y", 0.045)
  K.stack_light((xp, hy, rz + 0.032), r=0.022, seg=0.04, pole=0.16)
  K.plate_label(["SEEDING LINE SL-1"], (-1.0, -hy - 0.0305, rz), "-y", 0.52, 0.044, bg=GRAPH, fg=INK_W, size=0.026)
  K.plate_label(["ROBOFARM ONE"], (1.0, -hy - 0.0305, rz), "-y", 0.34, 0.044, bg=GREEN, fg=INK_W, size=0.026)

  # ---- travelling bridge (origin: rail + 0.05) ---------------------------------------------------
  K.group = "sl_bridge"
  K.extr(ALU, (0, -hy - 0.06, 0.03), (0, hy + 0.06, 0.03), 0.08, 0.09, caps=YELLOW)
  for sg in (-1, 1):
    y = sg * hy
    K.rbox(GRAPH, (0, y, -0.012), (0.19, 0.09, 0.024), r=0.004)
    for dx in (-0.06, 0.06):
      K.rbox(STEEL, (dx, y, -0.022), (0.05, 0.046, 0.018), r=0.003)
      K.box(GREEN, (dx, y, -0.022), (0.052, 0.040, 0.004))
    K.rbox(YELLOW, (0, y + sg * 0.05, -0.02), (0.12, 0.008, 0.06), r=0.002)
  K.rbox(STEEL, (0.042, 0, 0.03), (0.008, 2 * hy - 0.14, 0.018), r=0.002)
  K.box(RUBBER, (0.044, 0, 0.062), (0.002, 2 * hy - 0.12, 0.012))
  K.rbox(GRAPH, (0, hy + 0.10, 0.04), (0.06, 0.06, 0.06), r=0.006)
  K.motor((0, hy + 0.10, 0.07), "z", 0.026, 0.07, body=GRAPH, fins=3, cap=GREEN)
  K.led_bar((-0.0408, 0, 0.03), (0.0016, 0.7, 0.008), GLOW, axis_out=-1)
  K.txt(INK_K, "SL-1", (-0.0408, 0.42, 0.03), "-x", 0.03)

  # ---- y carriage ----------------------------------------------------------------------------------
  K.group = "sl_carriage"
  K.rbox(GRAPH, (0, 0, -0.02), (0.18, 0.18, 0.14), r=0.012, seg=3)
  K.rbox(YELLOW, (0, 0, 0.056), (0.186, 0.186, 0.012), r=0.004)
  K.motor((0.0, 0.0, 0.062), "z", 0.03, 0.09, body=GRAPH, fins=4, cap=GREEN)
  for sy in (-1, 1):
    K.led_bar((0, sy * 0.0908, -0.02), (0.10, 0.0016, 0.008), GLOW, axis_out=None)

  # ---- z head: ram, tool plate (origin: head body; tool plate underside at -0.162) ----
  K.group = "sl_head"
  K.extr(ALU, (0, 0, -0.14), (0, 0, 0.30), 0.07, caps=DARK)
  K.rbox(STEEL, (0.037, 0, 0.08), (0.006, 0.016, 0.42), r=0.002)
  K.rbox(WHITE, (0, 0, -0.15), (0.48, 0.40, 0.024), r=0.008, seg=3)
  K.rbox(GREEN, (0, 0, -0.136), (0.30, 0.26, 0.006), r=0.003)
  K.rbox(GRAPH, (0, 0, -0.12), (0.12, 0.12, 0.04), r=0.006)
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.bolt((sx * 0.21, sy * 0.17, -0.138), "z", 0.006, 0.004)
  K.txt(INK_K, "SOW  /  DIBBLE  /  LIFT", (0, -0.2008, -0.15), "-y", 0.012)
  # vacuum generator with hoses to the needle bar side
  K.rbox(ALU, (0.14, 0.10, -0.122), (0.09, 0.06, 0.032), r=0.004)
  K.box(GREEN, (0.14, 0.131, -0.122), (0.07, 0.0008, 0.012))
  for k in range(3):
    yy = 0.08 + 0.02 * k
    K.can(BRASS, (0.17, yy, -0.106), "z", 0.006, 0.01, 6)

  # ---- conveyor frame: side channels, legs, drive box (rollers are separate bodies) ----------------
  K.group = "sl_conveyor"
  ln = S.N_ROLL * S.PITCH
  xc = S.CONV_X0 + ln / 2
  for sg in (-1, 1):
    y = sg * (TW / 2 + 0.03)
    K.rbox(GRAPH, (xc, y, S.ROLL_TOP / 2 - 0.004), (ln + 0.04, 0.024, S.ROLL_TOP - 0.008), r=0.003)
    K.rbox(STEEL, (xc + 0.03, sg * (TW / 2 + 0.012), S.ROLL_TOP + 0.014), (ln + 0.06, 0.012, 0.032), r=0.003)   # tray guide rail
    K.box(GREEN, (xc, y + sg * 0.0125, S.ROLL_TOP - 0.012), (ln, 0.0008, 0.010))
    for i in range(0, S.N_ROLL, 2):
      K.bolt((S.CONV_X0 + (i + 0.5) * S.PITCH, y + sg * 0.012, S.ROLL_TOP - 0.03), "y" if sg > 0 else "-y", 0.006, 0.004)
  K.rbox(GRAPH, (S.CONV_X0 + 0.10, -(TW / 2 + 0.085), 0.045), (0.16, 0.08, 0.085), r=0.008)
  K.motor((S.CONV_X0 + 0.10, -(TW / 2 + 0.125), 0.045), "-y", 0.03, 0.10, body=GRAPH, fins=4, cap=GREEN)

  K.group = "sl_roller"                    # origin: roller axis
  K.can(ROLLER, (0, -(TW / 2 + 0.004), 0), "y", S.ROLL_R, TW + 0.008, 14, bv=0.002)
  K.can(STEEL, (0, -(TW / 2 + 0.018), 0), "y", 0.006, TW + 0.036, 8)

  # ---- filler and coverer: hoods the trays roll through (origin: table top centre) ----------------------
  HL, hw = S.HOOD_LEN, TW / 2 + 0.05
  for grp, hx, band, text, fillm in (("sl_fill_hood", S.FILL_X, GREEN, "GROWING MIX", SOIL), ("sl_cover_hood", S.COVER_X, YELLOW, "VERMICULITE", VERM)):
    K.group = grp
    # tunnel: two side cheeks and a roof, open at both ends, rubber strip curtains at entry and exit
    for sg in (-1, 1):
      K.rbox(WHITE, (hx, sg * (hw - 0.01), 0.135), (HL, 0.02, 0.25), r=0.006)
      K.rbox(STEEL, (hx, sg * (hw + 0.012), 0.012), (HL + 0.04, 0.05, 0.024), r=0.004)       # feet on the table
    K.rbox(WHITE, (hx, 0, 0.25), (HL, 2 * hw, 0.02), r=0.006)
    for ex in (-1, 1):
      for q in range(9):
        y = (q - 4) * (2 * hw - 0.05) / 9
        K.box(RUBBER, (hx + ex * (HL / 2 - 0.002), y, 0.185), (0.003, (2 * hw - 0.05) / 9 - 0.004, 0.11))
    # hopper on the roof: clear bin with material, coloured lid, feed motor
    K.rbox(band, (hx, 0, 0.267), (HL + 0.006, 2 * hw + 0.006, 0.014), r=0.005)
    K.rbox(CLEAR, (hx, 0, 0.34), (HL - 0.03, 2 * hw - 0.11, 0.13), r=0.01, seg=3)
    K.rbox(fillm, (hx, 0, 0.315), (HL - 0.04, 2 * hw - 0.12, 0.08), r=0.006)
    K.rbox(band, (hx, 0, 0.41), (HL - 0.02, 2 * hw - 0.10, 0.012), r=0.005)
    K.motor((hx, -hw - 0.005, 0.20), "-y", 0.03, 0.09, body=GRAPH, fins=4, cap=GREEN)
    K.plate_label([text], (hx, -hw - 0.0005, 0.10), "-y", HL - 0.04, 0.045, bg=GRAPH, fg=INK_W, size=0.026)
    K.led_bar((hx, hw + 0.0008, 0.20), (HL - 0.06, 0.0016, 0.008), GLOW, axis_out=None)
    # brush bearing blocks at the exit
    for sg in (-1, 1):
      K.rbox(GRAPH, (hx + HL / 2 + 0.035, sg * (TW / 2 + 0.012), S.ROLL_TOP + TH + 0.03), (0.04, 0.02, 0.05), r=0.004)
      K.rbox(STEEL, (hx + HL / 2 + 0.035, sg * (TW / 2 + 0.03), 0.07), (0.03, 0.016, 0.14), r=0.003)

  # ---- levelling brush (origin: brush axis, along y) ---------------------------------------------------
  K.group = "sl_brush"
  bl = TW - 0.012
  K.can(STEEL, (0, -bl / 2 - 0.012, 0), "y", 0.006, bl + 0.024, 8)
  K.can(GRAPH, (0, -bl / 2, 0), "y", 0.011, bl, 12)
  for q in range(10):                        # bristle rows
    a = q * math.pi / 5
    with K.at((0, 0, 0), RY(math.degrees(a))):
      K.box(BRISTLE, (0, 0, 0.017), (0.004, bl - 0.004, 0.013))

  # ---- granule doser frame (origin: table top centre): side rails, posts; pockets and floor are physics geoms ----
  K.group = "sl_doser"
  depth = S.SLOTS_PER_TRAY * S.N_TRAYS * S.SLOT_PITCH + 0.02
  dx = S.DROP_X + depth / 2
  for sg in (-1, 1):
    K.rbox(STEEL, (dx, sg * (TW / 2 + 0.002), S.SHELF_Z + 0.006), (depth + 0.03, 0.008, 0.028), r=0.002)
    K.extr(ALU, (dx, sg * (TW / 2 + 0.06), 0.0), (dx, sg * (TW / 2 + 0.06), S.SHELF_Z + 0.02), 0.03, caps=None)
    K.rbox(STEEL, (dx, sg * (TW / 2 + 0.035), S.SHELF_Z + 0.006), (0.03, 0.06, 0.012), r=0.003)
    K.rbox(STEEL, (dx, sg * (TW / 2 + 0.06), 0.004), (0.07, 0.07, 0.008), r=0.002)
  K.rbox(GRAPH, (dx + depth / 2 + 0.05, TW / 2 + 0.06, S.SHELF_Z), (0.05, 0.04, 0.04), r=0.005)     # floor actuator
  K.plate_label(["TOP DRESS"], (dx, -(TW / 2 + 0.0065), S.SHELF_Z + 0.006), "-y", depth - 0.01, 0.02, bg=YELLOW, fg=INK_K, size=0.012)

  # ---- 15-cell seed tray (origin: tray body = underside centre) ---------------------------------------
  K.group = "sl_tray"
  th = 0.004
  K.rbox(TRAY, (0, 0, th / 2), (TL, TW, th), r=0.003)
  for sg in (-1, 1):
    K.rbox(TRAY, (0, sg * (TW / 2 - th / 2), TH / 2), (TL, th, TH), r=0.003)
    K.rbox(TRAY, (sg * (TL / 2 - th / 2), 0, TH / 2), (th, TW, TH), r=0.003)
    K.rbox(TRAY, (0, sg * (TW / 2 + 0.0075), TH - 0.002), (TL, 0.015, 0.004), r=0.003)       # rim lips
  K.rbox(TRAY, (-TL / 2 - FL / 2, 0, TH - 0.002), (FL, TW, 0.004), r=0.003)
  for sg in (-1, 1):                         # end ledges between the last cell row and the end walls
    e0, e1 = S.NX * S.PX / 2, TL / 2 - th
    K.box(TRAY, (sg * (e0 + e1) / 2, 0, (S.CAP_TOP + 0.002) / 2), (e1 - e0, TW - 2 * th, S.CAP_TOP + 0.002))                  # handling flange
  for i in range(1, S.NX):
    K.box(TRAY, ((i - S.NX / 2) * S.PX, 0, TH / 2), (0.003, TW - 2 * th, TH - 0.002))
  for j in range(1, S.NY):
    K.box(TRAY, (0, (j - S.NY / 2) * S.PY, TH / 2), (TL - 2 * th, 0.003, TH - 0.002))


  # ---- one cell row of growing mix (origin: row centre on the tray floor; surface at CAP_TOP - SOIL_RISE) ----
  K.group = "sl_soil_row"
  hole, zt = 0.034, S.CAP_TOP - S.SOIL_RISE
  iy = TW / 2 - th - 0.001
  w = (S.PX - hole) / 2
  for sg in (-1, 1):
    K.box(SOIL, (sg * (S.PX / 2 - w / 2), 0, zt - 0.006), (w - 0.0004, 2 * iy, 0.012))
  for j in range(S.NY + 1):
    y = (j - S.NY / 2) * S.PY
    lo, hi = max(y - (S.PY - hole) / 2, -iy), min(y + (S.PY - hole) / 2, iy)
    K.box(SOIL, (0, (lo + hi) / 2, zt - 0.006), (hole, hi - lo, 0.012))
  K.box(SOIL_D, (0, 0, zt - S.DIMPLE - 0.012), (S.PX - 0.0004, 2 * iy, 0.012))
  # loose crumbs, perlite and bark flecks on the surface so it reads as granular mix, not a slab
  g = np.random.default_rng(7)
  for _ in range(110):
    x, y = g.uniform(-S.PX / 2 + 0.004, S.PX / 2 - 0.004), g.uniform(-iy + 0.004, iy - 0.004)
    j = int(np.clip(round(y / S.PY + (S.NY - 1) / 2), 0, S.NY - 1))
    cy = S.cell_xy(0, j)[1]
    if abs(x) < hole / 2 + 0.003 and abs(y - cy) < hole / 2 + 0.003:
      continue                                      # keep the dimple openings clear
    if min(abs(y - (k - S.NY / 2) * S.PY) for k in range(1, S.NY)) < 0.004:
      continue                                      # and the cell dividers
    r = g.uniform(0.0012, 0.0026)
    K.ball((CRUMB, CRUMB, CRUMB, PERLITE, BARK)[int(g.integers(5))], (x, y, zt + 0.2 * r), r, 5, 3, squash=g.uniform(0.5, 0.9))
  K.group = "sl_caps_row"                  # origin: cap top
  for j in range(S.NY):
    K.box(SOIL, (0, S.cell_xy(0, j)[1], -0.003), (0.0336, 0.0336, 0.006))
  K.group = "sl_cover_row"                 # origin: cover top
  K.box(VERM, (0, 0, -0.001), (S.PX - 0.0004, 2 * iy - 0.001, 0.002))


def handoff_meshes(K: Kit) -> None:
  """Visual meshes for the Seed -> Propagate hand-off (handoff.py): germination cart, the AMR under it and the
  nursery unloader. Frames match the bodies there."""
  import handoff as H
  import seedline as S
  TL, TW, FL = S.TL, S.TW, S.FLANGE
  cx, dz = H.CX, H.DECK_Z
  dhx, dhy = (TL + FL) / 2 + 0.02, 0.21
  lx, ly = dhx - 0.03, dhy - 0.015
  # ---- germination cart (origin: floor under the tray centre, x along the tray) ----------------------
  K.group = "gc_cart"
  K.rbox(GREEN, (cx, 0, dz - 0.008), (2 * dhx, 2 * dhy, 0.016), r=0.006, seg=3)
  K.rbox(WHITE, (cx, 0, dz - 0.03), (2 * dhx - 0.02, 2 * dhy - 0.02, 0.03), r=0.006)
  for sx in (-1, 1):
    for sy in (-1, 1):
      x, y = cx + sx * lx, sy * ly
      K.extr(ALU, (x, y, 0.062), (x, y, dz - 0.04), 0.03, caps=None)
      K.rbox(GRAPH, (x, y, 0.052), (0.05, 0.04, 0.02), r=0.004)            # caster fork
      K.wheel((x, y, 0.024), "y", 0.024, 0.02, n=14)
  for sy in (-1, 1):                                                        # side rails
    for z in (0.60, H.SADDLE_Z + 0.02):
      K.extr(ALU, (cx - lx, sy * ly, z), (cx + lx, sy * ly, z), 0.024, caps=None)
  for sx in (-1, 1):
    for z in (0.60, H.SADDLE_Z + 0.02):
      K.extr(ALU, (cx + sx * lx, -ly, z), (cx + sx * lx, ly, z), 0.024, caps=None)
  # saddle the AMR lifts by, with a locating skirt
  K.rbox(GRAPH, (cx, 0, H.SADDLE_Z + 0.006), (2 * lx, 2 * ly, 0.012), r=0.004)
  gap, sk = 0.004, 0.006
  for sg in (-1, 1):
    K.rbox(STEEL, (cx + sg * (H.PLATE_HX + gap + sk), 0, H.SADDLE_Z - 0.019), (2 * sk, 2 * (H.PLATE_HY + gap + 2 * sk), 0.038), r=0.002)
    K.rbox(STEEL, (cx, sg * (H.PLATE_HY + gap + sk), H.SADDLE_Z - 0.019), (2 * (H.PLATE_HX + gap), 2 * sk, 0.038), r=0.002)
  K.led_bar((cx, -ly - 0.0128, H.SADDLE_Z + 0.02), (0.30, 0.0016, 0.008), GLOW, axis_out=None)
  # end posts that keep the tray stack square
  for sg in (-1, 1):
    for ex in (-1, 1):
      K.rbox(STEEL, ((TL / 2 + 0.010) if ex > 0 else -(TL / 2 + FL + 0.010), sg * (TW / 2 - 0.03), dz + 0.085), (0.008, 0.04, 0.17), r=0.002)
  # push handle and labels
  for sy in (-1, 1):
    K.can(ALU, (cx - lx - 0.03, sy * (ly - 0.02), dz - 0.02), "z", 0.011, 0.16, 10)
  K.can(YELLOW, (cx - lx - 0.03, -(ly - 0.02), dz + 0.14), "y", 0.013, 2 * (ly - 0.02), 10)
  K.plate_label(["GERMINATION CART", "GC-1"], (cx, -dhy - 0.0005, dz - 0.03), "-y", 0.30, 0.05, bg=GRAPH, fg=INK_W, size=0.016)
  K.plate_label(["TO NURSERY"], (cx, dhy + 0.0005, dz - 0.03), "+y", 0.22, 0.04, bg=YELLOW, fg=INK_K, size=0.018)

  # ---- AMR body (origin: floor under the tray centre; drives along +x) ------------------------------
  K.group = "amr_body"
  K.rbox(GRAPH, (cx, 0, 0.065), (0.66, 0.35, 0.07), r=0.02, seg=3)                 # bumper skirt
  K.rbox(WHITE, (cx, 0, 0.145), (0.62, 0.33, 0.13), r=0.03, seg=4)                 # shell
  K.rbox(GREEN, (cx, 0, 0.214), (0.50, 0.25, 0.008), r=0.004)
  for sy in (-1, 1):
    K.wheel((cx, sy * 0.158, 0.06), "y" if sy > 0 else "-y", 0.06, 0.028, n=18)
    K.led_bar((cx, sy * 0.1658, 0.165), (0.44, 0.0016, 0.010), GLOW, axis_out=None)
  for sx in (-1, 1):
    K.led_bar((cx + sx * 0.3108, 0, 0.165), (0.0016, 0.20, 0.010), LED_G if sx > 0 else LED_R, axis_out=None)
    K.rbox(LENS, (cx + sx * 0.311, 0, 0.115), (0.004, 0.16, 0.035), r=0.002)       # safety scanner window
  K.can(GRAPH, (cx + 0.255, 0, 0.21), "z", 0.036, 0.03, 16)                       # lidar
  K.can(LENS, (cx + 0.255, 0, 0.222), "z", 0.037, 0.012, 16)
  K.estop((cx - 0.20, -0.166, 0.15), "-y")
  K.txt(INK_K, "MULE M-1", (cx + 0.10, -0.1655, 0.115), "-y", 0.022)
  K.txt(INK_K, "MULE M-1", (cx - 0.10, 0.1655, 0.115), "+y", 0.022)

  # ---- AMR lift plate (origin: plate top centre) ----------------------------------------------------
  K.group = "amr_lift"
  K.rbox(RUBBER, (0, 0, -0.006), (2 * H.PLATE_HX, 2 * H.PLATE_HY, 0.012), r=0.003)
  K.rbox(YELLOW, (0, 0, -0.016), (2 * H.PLATE_HX - 0.02, 2 * H.PLATE_HY - 0.02, 0.008), r=0.003)
  for sx in (-1, 1):
    K.can(STEEL, (sx * 0.11, 0, -0.10), "z", 0.028, 0.08, 12)

  # ---- nursery unloader frame (origin: lane centre on the floor, x = zone u, y = zone v) -------------
  K.group = "nu_frame"
  rx, rz = H.RAIL_DU, H.RAIL_Z
  v0, v1 = H.RAIL_V0, H.RAIL_V1
  K.extr(ALU, (rx, v0 - 0.06, rz), (rx, v1 + 0.06, rz), 0.07, 0.09)
  K.rbox(STEEL, (rx + 0.039, (v0 + v1) / 2, rz), (0.008, v1 - v0 - 0.1, 0.02), r=0.002)       # linear guide
  K.box(RUBBER, (rx - 0.0362, (v0 + v1) / 2, rz), (0.002, v1 - v0 - 0.2, 0.03))
  for vv in (v0, (v0 + v1) / 2 + 0.6, v1):
    K.extr(ALU, (rx, vv, 0.012), (rx, vv, rz - 0.045), 0.07, caps=None)
    K.rbox(STEEL, (rx, vv, 0.006), (0.20, 0.20, 0.012), r=0.003)
    for dx in (-0.07, 0.07):
      for dy in (-0.07, 0.07):
        K.bolt((rx + dx, vv + dy, 0.012), "z", 0.006, 0.004)
    sg = 1 if vv == v0 else -1
    K.tri_plate(GRAPH, (rx, vv + sg * 0.035, rz - 0.20), (rx, vv + sg * 0.035, rz - 0.045), (rx, vv + sg * 0.19, rz - 0.045), 0.008)
  K.chain([rx - 0.06, v0 + 0.25, rz + 0.06], 1, v1 - v0 - 0.5, (0.05, 0.026), pitch=0.065)
  K.box(GALV, (rx - 0.06, (v0 + v1) / 2, rz + 0.045), (0.07, v1 - v0 - 0.3, 0.003))
  K.estop((rx - 0.036, v0, 1.0), "-x")
  K.stack_light((rx, v0, rz + 0.045), r=0.02, seg=0.035, pole=0.10)
  K.plate_label(["NURSERY LOADER NL-1"], (rx - 0.0355, v0 + 1.3, rz), "-x", 0.50, 0.044, bg=GRAPH, fg=INK_W, size=0.024)

  # ---- unloader carriage with its cantilever arm (origin: rail centre) -------------------------------
  K.group = "nu_carriage"
  reach = -rx
  K.rbox(GRAPH, (0.03, 0, 0.0), (0.15, 0.20, 0.17), r=0.012, seg=3)
  K.rbox(YELLOW, (0.03, 0, 0.091), (0.156, 0.206, 0.012), r=0.004)
  K.motor((-0.01, 0, 0.097), "z", 0.03, 0.08, body=GRAPH, fins=4, cap=GREEN)
  for sy in (-1, 1):
    K.extr(ALU, (0.08, sy * 0.062, 0.02), (reach + 0.075, sy * 0.062, 0.02), 0.04, 0.07, caps=YELLOW)
    K.led_bar((reach / 2 + 0.08, sy * 0.0828, 0.02), (reach - 0.2, 0.0016, 0.008), GLOW, axis_out=None)
  K.rbox(GRAPH, (reach, 0.062 + 0.02, 0.02), (0.13, 0.012, 0.10), r=0.003)          # z-drive housing at the arm tip
  K.rbox(GRAPH, (reach, -0.062 - 0.02, 0.02), (0.13, 0.012, 0.10), r=0.003)
  K.motor((reach + 0.03, 0.062 + 0.026, 0.02), "y", 0.024, 0.06, body=GRAPH, fins=3, cap=GREEN)
  K.txt(INK_K, "NL-1", (reach / 2 + 0.08, -0.0832, 0.045), "-y", 0.02)

  # ---- unloader head: ram + hook tool plate (origin: head body) -------------------------------------
  K.group = "nu_head"
  K.extr(ALU, (0, 0, -0.14), (0, 0, 0.40), 0.06, caps=DARK)
  K.rbox(STEEL, (0.032, 0, 0.13), (0.006, 0.016, 0.50), r=0.002)
  K.rbox(WHITE, (0, 0, -0.15), (0.42, 0.40, 0.022), r=0.008, seg=3)
  K.rbox(GREEN, (0, 0, -0.137), (0.26, 0.26, 0.006), r=0.003)
  K.rbox(GRAPH, (0, 0, -0.12), (0.11, 0.11, 0.04), r=0.006)
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.bolt((sx * 0.18, sy * 0.17, -0.139), "z", 0.006, 0.004)
  K.txt(INK_K, "TRAY LIFT", (0, -0.2008, -0.15), "-y", 0.012)


LEAF_G = mat("fleet_seedling_leaf", (0.30, 0.68, 0.22, 1), specular=0.3, shininess=0.4, roughness=0.5)
LEAF_GL = mat("fleet_seedling_leaf_light", (0.52, 0.82, 0.30, 1), specular=0.3, shininess=0.4, roughness=0.5)


def growline_meshes(K: Kit) -> None:
  """Visual meshes for the Propagate -> Grow hand-off (growline.py): the fill of the tray of grown seedlings and the
  telescopic tray gripper on rack shuttle 0. Frames match the bodies there."""
  import growline as G
  import seedline as S
  TL, TW, TH = S.TL, S.TW, S.TH
  rng = np.random.default_rng(23)
  # ---- growing mix + 15 grown seedlings (origin: tray body = underside centre) -------------------------------
  K.group = "gt_fill"
  K.box(SOIL, (0, 0, S.CAP_TOP - 0.003), (TL - 0.010, TW - 0.010, 0.006))
  for i in range(S.NX):
    for j in range(S.NY):
      cx, cy = S.cell_xy(i, j)
      cx += float(rng.uniform(-0.006, 0.006)); cy += float(rng.uniform(-0.006, 0.006))
      z0 = S.CAP_TOP
      hgt = float(rng.uniform(0.05, 0.075))
      K.can(SPROUT_S, (cx, cy, z0), "z", 0.0028, hgt * 0.55, 5, r1=0.002)
      nl = int(rng.integers(6, 9))
      a0 = float(rng.uniform(0, 6.28))
      for k in range(nl):
        a = a0 + k * 2.4 + float(rng.uniform(-0.25, 0.25))          # golden-angle rosette
        young = k >= nl - 2
        ln = float(rng.uniform(0.055, 0.078)) * (0.6 if young else 1.0)
        wd = ln * float(rng.uniform(0.50, 0.62))
        up = math.radians(float(rng.uniform(55, 70)) if young else float(rng.uniform(18, 42)))
        ca, sa, cu, su = math.cos(a), math.sin(a), math.cos(up), math.sin(up)
        base = np.array([cx, cy, z0 + hgt * (0.45 + 0.1 * k / nl)])
        d = np.array([ca * cu, sa * cu, su]); w = np.array([-sa, ca, 0.0]); nrm = np.cross(d, w)
        prof = [(0.0, 0.0, 0.0), (0.30, 0.5, 0.05), (0.62, 0.5, 0.07), (1.0, 0.0, -0.02), (0.62, -0.5, 0.07), (0.30, -0.5, 0.05), (0.5, 0.0, 0.0)]
        vs = [tuple(base + ln * t * d + wd * q * w + ln * c * nrm) for (t, q, c) in prof]
        K.add(LEAF_GL if young else LEAF_G, vs, [(0, 1, 6), (1, 2, 6), (2, 3, 6), (3, 4, 6), (4, 5, 6), (5, 0, 6)], double=True)

  # ---- lettuce leaves that grow out of the shelved tray (growline.GrowthFX): base at the origin, blade along +x ----
  for q, (ln, wd, m) in enumerate(((G.LEAF_LEN[0], 0.074, LEAF_G), (G.LEAF_LEN[1], 0.050, LEAF_GL))):
    K.group = f"gh_leaf{q}"
    nt, nq = 6, 4
    vs, fs = [], []
    for it in range(nt + 1):
      t = it / nt
      half = 0.5 * wd * (math.sin(math.pi * min(1.0, t * 1.08) ** 0.62) * 0.96 + 0.04)
      for iq in range(nq + 1):
        c = 2.0 * iq / nq - 1.0
        ruff = 0.006 * math.sin(7.0 * t + 2.3 * c + q) * t
        z = 0.30 * half * c * c + 0.16 * ln * t * t + ruff * abs(c)
        vs.append((ln * t, half * c, z))
    for it in range(nt):
      for iq in range(nq):
        o = it * (nq + 1) + iq
        fs.append((o, o + nq + 1, o + nq + 2, o + 1))
    K.add(m, vs, fs, double=True)

  # ---- plugs for the towers: one seedling in its block of mix (origin: underside centre) ----------------------
  def plug(c):
    cx, cy, z = c
    K.rbox(SOIL_D, (cx, cy, z + G.PLUG_H / 2), (G.PLUG_W, G.PLUG_W, G.PLUG_H), r=0.003)
    a0 = float(rng.uniform(0, 6.28))
    for k in range(5):
      a = a0 + k * 2.4
      ln = float(rng.uniform(0.040, 0.055)) * (0.65 if k >= 3 else 1.0)
      up = math.radians(float(rng.uniform(25, 45)) if k < 3 else 62)
      ca, sa, cu, su = math.cos(a), math.sin(a), math.cos(up), math.sin(up)
      base = np.array([cx, cy, z + G.PLUG_H + 0.004 + 0.004 * k])
      d = np.array([ca * cu, sa * cu, su]); w = np.array([-sa, ca, 0.0]); nrm = np.cross(d, w)
      prof = [(0.0, 0.0, 0.0), (0.30, 0.5, 0.05), (0.62, 0.5, 0.07), (1.0, 0.0, -0.02), (0.62, -0.5, 0.07), (0.30, -0.5, 0.05), (0.5, 0.0, 0.0)]
      vs = [tuple(base + ln * t * d + 0.55 * ln * q * w + ln * cc * nrm) for (t, q, cc) in prof]
      K.add(LEAF_GL if k >= 3 else LEAF_G, vs, [(0, 1, 6), (1, 2, 6), (2, 3, 6), (3, 4, 6), (4, 5, 6), (5, 0, 6)], double=True)
  K.group = "gp_plug"
  plug((0.0, 0.0, 0.0))
  K.group = "gp_fill"                      # the plugs that stay in cart 2's tray (the real ones are free bodies)
  for i in range(S.NX):
    for j in range(S.NY):
      if (i, j) not in G.PL_CELLS:
        cx, cy = S.cell_xy(i, j)
        plug((cx, cy, 0.004))

  # ---- tower planter: floor plate, turning column, lift carriage, boom with vacuum pad ------------------------
  K.group = "pl_base"
  K.rbox(GRAPH, (0, 0, 0.012), (0.44, 0.44, 0.024), r=0.01)
  K.can(YELLOW, (0, 0, 0.024), "z", 0.16, 0.05, 20, bv=0.008)
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.bolt((sx * 0.18, sy * 0.18, 0.024), "z", 0.008, 0.005)
  K.group = "pl_column"
  K.can(GRAPH, (0, 0, 0.074), "z", 0.13, 0.12, 20, bv=0.01)
  K.extr(ALU, (0, 0, 0.19), (0, 0, 2.25), 0.11, caps=DARK)
  K.rbox(STEEL, (0.058, 0, 1.25), (0.006, 0.03, 1.9), r=0.002)
  K.led_bar((-0.0562, 0, 1.25), (0.0016, 0.02, 1.6), GLOW, axis_out=-1)
  K.stack_light((0, 0, 2.25), r=0.022, seg=0.035, pole=0.04)
  K.plate_label(["TOWER PLANTER TP-1"], (0, -0.0556, 0.62), "-y", 0.10, 0.30, bg=GRAPH, fg=INK_W, size=0.012)
  K.group = "pl_carriage"                  # origin: pad height on the column axis; the boom runs 0.30 above it
  K.rbox(WHITE, (0.02, 0, 0.30), (0.22, 0.20, 0.16), r=0.012, seg=3)
  K.rbox(GREEN, (0.02, 0, 0.384), (0.224, 0.204, 0.01), r=0.004)
  K.motor((-0.06, 0, 0.385), "z", 0.03, 0.08, body=GRAPH, fins=4, cap=GREEN)
  K.group = "pl_arm"                       # origin: vacuum pad face; boom tail runs back through the carriage
  K.extr(ALU, (-1.02, 0, 0.30), (0.04, 0, 0.30), 0.05, 0.06, caps=YELLOW)
  K.led_bar((-0.45, -0.0258, 0.30), (0.80, 0.0016, 0.008), GLOW, axis_out=None)
  K.rbox(GRAPH, (0.0, 0, 0.27), (0.07, 0.07, 0.06), r=0.006)
  K.can(STEEL, (0, 0, 0.03), "z", 0.009, 0.22, 10)
  K.can(RUBBER, (0, 0, 0.0), "z", 0.018, 0.03, 14, r1=0.010)
  K.hose(PIPE, [(0.0, 0.02, 0.24), (-0.05, 0.04, 0.20), (-0.12, 0.035, 0.27), (-0.20, 0.03, 0.30)], 0.004, 6, 5)

  # ---- shuttle 0: bridge on the lift car that carries the telescopic gripper (origin: car) -------------------
  fz = G.FORK_Z
  K.group = "gs_bridge"
  for sy in (-1, 1):
    K.rbox(WHITE, (0, sy * 0.236, fz / 2 + 0.035), (0.36, 0.012, fz + 0.03), r=0.004)
    K.rbox(GREEN, (0, sy * 0.2425, fz - 0.02), (0.30, 0.002, 0.05), r=0.001)
    K.led_bar((0, sy * 0.2432, fz + 0.03), (0.26, 0.0016, 0.008), GLOW, axis_out=sy)
    for sx in (-1, 1):
      K.bolt((sx * 0.15, sy * 0.2425, 0.05), "y" if sy > 0 else "-y", 0.006, 0.004)
  K.rbox(GRAPH, (0, 0, fz + 0.062), (0.50, 0.484, 0.024), r=0.006, seg=3)                       # fixed stage housing
  for sy in (-1, 1):
    K.rbox(STEEL, (0, sy * 0.10, fz + 0.046), (0.50, 0.03, 0.010), r=0.002)                    # guide rails under it
  K.motor((0.0, 0.0, fz + 0.074), "x", 0.028, 0.12, body=GRAPH, fins=4, cap=GREEN)
  K.txt(INK_W, "TRAY GRIPPER", (0.0, -0.2422, fz + 0.062), "-y", 0.014)
  # ---- middle telescopic stage (origin: car + FORK_Z, slides along x) -----------------------------------------
  K.group = "gs_mid"
  K.rbox(ALU, (0, 0, 0.032), (0.72, 0.26, 0.012), r=0.003)
  for sy in (-1, 1):
    K.rbox(STEEL, (0, sy * 0.10, 0.041), (0.72, 0.024, 0.008), r=0.002)
    K.rbox(STEEL, (0, sy * 0.115, 0.022), (0.70, 0.02, 0.008), r=0.002)
  K.box(RUBBER, (0, 0, 0.0255), (0.68, 0.016, 0.002))                                            # drive belt
  for sx in (-1, 1):
    K.rbox(YELLOW, (sx * 0.356, 0, 0.032), (0.010, 0.26, 0.020), r=0.003)
  # ---- gripper head (origin: head body; hook fingers are MuJoCo boxes) ----------------------------------------
  K.group = "gs_head"
  K.rbox(WHITE, (0, 0, 0.004), (0.44, 0.42, 0.022), r=0.008, seg=3)
  K.rbox(GREEN, (0, 0, 0.0155), (0.30, 0.20, 0.002), r=0.003)
  for sy in (-1, 1):
    K.rbox(GRAPH, (0, sy * 0.19, -0.016), (0.26, 0.05, 0.02), r=0.004)                         # finger actuators
    K.rbox(STEEL, (0, sy * 0.115, 0.018), (0.40, 0.03, 0.008), r=0.002)
    K.led_bar((0, sy * 0.2108, 0.004), (0.20, 0.0016, 0.006), GLOW, axis_out=sy)
  for sx in (-1, 1):
    K.led_bar((sx * 0.2208, 0, 0.004), (0.0016, 0.20, 0.006), LED_G, axis_out=sx)
    K.rbox(DARK, (sx * 0.20, 0.0, -0.014), (0.02, 0.04, 0.016), r=0.003)                         # tray sensor


def living_meshes(K: Kit) -> None:
  """Machines of the living farm's crate flow (flow.py): the porter's conveyor deck, the Pack lid press, crate lids,
  the Store palletiser and the empties dispenser. Frames match the bodies there."""
  import flow as F
  D, CL, CW, CH, LT = F.DECK, F.CR_L, F.CR_W, F.CR_H, F.LID_T
  # ---- porter deck (on top of the AMR base; origin on the floor, x forward) ----
  K.group = "lv_porter"
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.extr(ALU, (sx * 0.20, sy * 0.125, 0.232), (sx * 0.20, sy * 0.125, D - 0.05), 0.024, caps=None)
  K.rbox(GRAPH, (0, 0, D - 0.043), (0.57, 0.39, 0.022), r=0.006)
  for sy in (-1, 1):
    K.rbox(WHITE, (0, sy * 0.186, D - 0.012), (0.58, 0.022, 0.056), r=0.007, seg=3)
    K.led_bar((0, sy * 0.1978, D - 0.012), (0.42, 0.0016, 0.008), GLOW)
    K.rbox(GREEN, (0.262, sy * 0.186, D + 0.022), (0.05, 0.024, 0.014), r=0.004)
  for i in range(8):
    K.can(ROLLER, (-0.238 + i * 0.068, -0.172, D - 0.014), "y", 0.014, 0.344, 12)
  for sx in (-1, 1):
    K.rbox(GRAPH, (sx * 0.283, 0, D - 0.022), (0.012, 0.35, 0.03), r=0.003)
  K.motor((-0.20, 0.10, D - 0.075), "x", 0.022, 0.09)
  K.plate_label(["RF1  PORTER"], (0.0, -0.1975, D - 0.036), "-y", 0.17, 0.022, bg=GRAPH, fg=INK_W)
  K.can(ALU, (-0.262, 0.15, D + 0.01), "z", 0.008, 0.20, 8)
  K.can(DARK, (-0.262, 0.15, D + 0.21), "z", 0.019, 0.008, 12)
  K.can(GLOW, (-0.262, 0.15, D + 0.218), "z", 0.017, 0.026, 12)
  K.can(DARK, (-0.262, 0.15, D + 0.244), "z", 0.019, 0.006, 12, bv=0.003)
  # ---- crate lid (origin: underside centre) ----
  K.group = "lv_lid"
  K.rbox(WHITE, (0, 0, LT / 2), (CL + 0.014, CW + 0.014, LT), r=0.005, seg=3)
  K.rbox(WHITE, (0, 0, LT + 0.002), (CL - 0.06, CW - 0.06, 0.006), r=0.003)
  K.plate_label(["ROBOFARM ONE", "FRESH  GROWN ON MARS"], (0, 0, LT + 0.005), "+z", 0.22, 0.07, bg=GREEN, fg=INK_W, th=0.0015)
  for sx in (-1, 1):
    K.rbox(GREEN, (sx * (CL / 2 + 0.006), 0, LT / 2 - 0.008), (0.006, 0.10, 0.032), r=0.002)
  # ---- lid press on the Pack apron (origin on the floor; x across the porter's spur, posts at +-0.46) ----
  K.group = "lv_lidder"
  for sx in (-1, 1):
    K.rbox(GRAPH, (sx * 0.46, 0, 0.012), (0.20, 0.30, 0.024), r=0.008)
    K.extr(ALU, (sx * 0.46, 0, 0.024), (sx * 0.46, 0, 1.62), 0.08)
    for by in (-0.11, 0.11):
      K.bolt((sx * 0.46 + 0.07, by, 0.024), "z", 0.008, 0.006)
      K.bolt((sx * 0.46 - 0.07, by, 0.024), "z", 0.008, 0.006)
    K.rbox(GREEN, (sx * 0.46, 0, 0.42), (0.086, 0.086, 0.06), r=0.004)
    K.led_bar((sx * 0.416, 0, 0.78), (0.0016, 0.014, 0.62), LED_G)                     # light curtain
    K.tri_plate(STEEL, (sx * 0.42, 0, 1.60), (sx * 0.26, 0, 1.60), (sx * 0.42, 0, 1.44), 0.008)
  K.extr(ALU, (-0.52, 0, 1.66), (0.52, 0, 1.66), 0.10)
  K.rbox(WHITE, (0, 0, 1.36), (0.54, 0.44, 0.50), r=0.025, seg=3)                      # lid magazine
  K.rbox(GREEN, (0, 0, 1.165), (0.546, 0.446, 0.05), r=0.02)
  K.rbox(GRAPH, (0, 0, 1.105), (0.50, 0.40, 0.012), r=0.006)
  K.rbox(CLEAR, (0, -0.2215, 1.42), (0.34, 0.003, 0.24), r=0.001)
  for k in range(7):                                                                     # lids stacked behind the window
    K.rbox(WHITE, (0, -0.19, 1.315 + 0.03 * k), (0.32, 0.03, 0.012), r=0.002)
  K.plate_label(["LID PRESS", "PACK 01"], (0, -0.2215, 1.225), "-y", 0.26, 0.07)
  K.plate_label(["LID PRESS", "PACK 01"], (0, 0.2215, 1.36), "+y", 0.30, 0.09)
  K.led_bar((0, -0.0515, 1.66), (0.60, 0.0016, 0.014), GLOW)
  K.stack_light((0.36, 0.0, 1.71))
  K.estop((-0.46, -0.041, 1.05), "-y")
  K.warn((0.46, -0.041, 1.10), "-y", 0.06)
  K.motor((0, 0.0, 1.71), "z", 0.035, 0.12)
  # ---- press ram (origin: 8 mm above the lid it carries; the rod runs up into the magazine) ----
  K.group = "lv_lid_ram"
  K.can(STEEL, (0, 0, 0.024), "z", 0.022, 0.70, 14)
  K.can(GRAPH, (0, 0, 0.024), "z", 0.04, 0.03, 14, bv=0.005)
  K.rbox(GRAPH, (0, 0, 0.012), (0.30, 0.22, 0.024), r=0.008)
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.can(RUBBER, (sx * 0.11, sy * 0.07, -0.008), "z", 0.018, 0.010, 12)
      K.can(BRASS, (sx * 0.11, sy * 0.07, 0.024), "z", 0.008, 0.012, 8)
  # ---- palletiser frame at Store + Ship (origin on the floor at the rail line; y along the forklift bay) ----
  K.group = "lv_pz_frame"
  RZ_, V0, V1 = F.PZ_RAIL_Z, F.PZ_V0, F.PZ_V1
  for i, pv in enumerate((V0 - 0.05, V1 + 0.05)):
    K.rbox(GRAPH, (0, pv, 0.015), (0.40, 0.40, 0.03), r=0.01)
    for bx in (-0.15, 0.15):
      for by in (-0.15, 0.15):
        K.bolt((bx, pv + by, 0.03), "z", 0.010, 0.008)
    K.extr(ALU, (0, pv, 0.03), (0, pv, RZ_), 0.12)
    K.rbox(PIPE, (0, pv, 0.45), (0.128, 0.128, 0.10), r=0.005)
    sg = 1 if i == 0 else -1
    K.tri_plate(STEEL, (0, pv + sg * 0.06, RZ_ - 0.02), (0, pv + sg * 0.42, RZ_ - 0.02), (0, pv + sg * 0.06, RZ_ - 0.40), 0.01)
  K.extr(ALU, (0, V0 - 0.22, RZ_ + 0.07), (0, V1 + 0.22, RZ_ + 0.07), 0.14)
  K.rbox(STEEL, (-0.074, (V0 + V1) / 2, RZ_ + 0.07), (0.008, V1 - V0 + 0.2, 0.03), r=0.002)       # linear guide
  K.led_bar((-0.0715, (V0 + V1) / 2, RZ_ + 0.115), (0.0016, V1 - V0, 0.008), LED_UV)
  K.chain((0.085, V0, RZ_ + 0.16), 1, V1 - V0, (0.05, 0.03))
  K.stack_light((0.0, V0 - 0.05, RZ_ + 0.145))
  K.plate_label(["PALLETISER", "STORE 01"], (-0.0605, V0 - 0.05, 1.45), "-x", 0.11, 0.07)
  K.estop((-0.0605, V0 - 0.05, 1.15), "-x")
  K.rbox(WHITE, (0.09, V0 - 0.05, 1.20), (0.07, 0.30, 0.44), r=0.012)                             # control cabinet
  K.led_bar((0.126, V0 - 0.05, 1.33), (0.0016, 0.16, 0.05), LED_G)
  # ---- carriage + cantilever arm (origin at rail height; the arm runs along -x) ----
  K.group = "lv_pz_car"
  K.rbox(PIPE, (0, 0, 0.07), (0.23, 0.33, 0.23), r=0.025, seg=3)
  K.motor((0.0, 0.165, 0.09), "y", 0.04, 0.13)
  K.extr(ALU, (-0.115, 0, -0.03), (-1.62, 0, -0.03), 0.10, 0.09)
  K.rbox(PIPE, (-1.63, 0, -0.03), (0.02, 0.11, 0.105), r=0.006)
  K.tri_plate(STEEL, (-0.115, 0, 0.02), (-0.70, 0, 0.02), (-0.115, 0, 0.19), 0.01)
  K.rbox(STEEL, (-0.86, 0, 0.017), (1.44, 0.03, 0.006), r=0.001)
  K.chain((-1.55, 0.062, 0.0), 0, 1.40, (0.035, 0.02))
  K.plate_label(["RF1  PALLETISER"], (-0.80, -0.0455, -0.03), "-y", 0.36, 0.045, bg=WHITE)
  # ---- trolley on the arm ----
  K.group = "lv_pz_trolley"
  K.rbox(GRAPH, (0, 0, -0.03), (0.19, 0.16, 0.16), r=0.012)
  K.motor((0.0, -0.08, 0.0), "-y", 0.03, 0.09)
  K.led_bar((0, 0.0808, -0.03), (0.10, 0.0016, 0.012), LED_UV)
  # ---- hoist mast + crate gripper (origin: underside of the gripper frame = top of the crate it holds) ----
  K.group = "lv_pz_head"
  K.extr(ALU, (0, 0, 0.07), (0, 0, 2.66), 0.056)
  K.can(GRAPH, (0, 0, 0.026), "z", 0.05, 0.05, 14, bv=0.006)
  K.rbox(PIPE, (0, 0, 0.014), (CW + 0.07, CL + 0.07, 0.026), r=0.01, seg=3)
  for sy in (-1, 1):
    K.rbox(GRAPH, (0, sy * (CL / 2 + 0.020), -0.04), (CW - 0.04, 0.012, 0.11), r=0.004)
    K.rbox(RUBBER, (0, sy * (CL / 2 + 0.013), -0.06), (CW - 0.08, 0.004, 0.05), r=0.001)
    K.motor((0.06, sy * (CL / 2 - 0.02), 0.027), "z", 0.018, 0.05)
  K.led_bar((CW / 2 + 0.0358, 0, 0.014), (0.0016, 0.20, 0.010), LED_UV)
  K.led_bar((-CW / 2 - 0.0358, 0, 0.014), (0.0016, 0.20, 0.010), LED_UV)
  # ---- empties dispenser (origin on the floor; crate long side along y; crates rise out of the top) ----
  K.group = "lv_disp"
  hw, hl, Z = CW / 2 + 0.04, CL / 2 + 0.04, F.DISP_Z
  K.rbox(GRAPH, (0, 0, 0.02), (2 * hw + 0.10, 2 * hl + 0.10, 0.04), r=0.01)
  for px, py, sx, sy in ((hw, 0, 0.024, 2 * hl + 0.024), (-hw, 0, 0.024, 2 * hl + 0.024), (0, hl, 2 * hw, 0.024), (0, -hl, 2 * hw, 0.024)):
    K.rbox(WHITE, (px, py, Z / 2 + 0.01), (sx, sy, Z - 0.06), r=0.006)
  for px, py, sx, sy in ((hw, 0, 0.030, 2 * hl + 0.03), (-hw, 0, 0.030, 2 * hl + 0.03), (0, hl, 2 * hw + 0.03, 0.030), (0, -hl, 2 * hw + 0.03, 0.030)):
    K.rbox(GRAPH, (px, py, Z - 0.022), (sx, sy, 0.016), r=0.004)
    K.box(LED_UV, (px, py, Z - 0.012), (max(sx - 0.02, 0.008), max(sy - 0.02, 0.008), 0.004))
  K.rbox(PIPE, (hw + 0.0125, 0, 0.50), (0.004, 2 * hl - 0.06, 0.12), r=0.001)
  K.plate_label(["CLEAN", "CRATES"], (hw + 0.0125, 0, 0.68), "+x", 0.24, 0.10)
  K.plate_label(["CLEAN", "CRATES"], (-hw - 0.0125, 0, 0.60), "-x", 0.24, 0.10)
  K.estop((0.0, -hl - 0.0125, 0.62), "-y")


  # ---- robot forklift (body origin on the floor, +y towards the dock; the forks ride the lift body) ----
  K.group = "lv_forklift"
  K.rbox(WHITE, (0, -0.95, 0.47), (0.96, 1.30, 0.50), r=0.07, seg=3)                 # battery body
  K.rbox(GRAPH, (0, -1.66, 0.44), (0.92, 0.24, 0.62), r=0.09, seg=3)                 # counterweight
  K.rbox(GREEN, (0, -0.98, 0.745), (0.80, 1.00, 0.06), r=0.025, seg=3)               # hood
  K.rbox(GRAPH, (0, -0.95, 0.20), (1.00, 1.36, 0.06), r=0.02)                        # skirt
  for sx in (-1, 1):
    K.wheel((sx * 0.50, -0.34, 0.21), "x", 0.21, 0.15, n=22)
    K.wheel((sx * 0.44, -1.48, 0.16), "x", 0.16, 0.12, n=20)
    K.rbox(GRAPH, (sx * 0.50, -0.34, 0.40), (0.19, 0.56, 0.10), r=0.04)               # mudguard
    K.led_bar((sx * 0.4815, -0.95, 0.56), (0.0016, 0.80, 0.014), GLOW)
    K.plate_label(["RF1  FORKLIFT"], (sx * 0.481, -0.95, 0.44), "+x" if sx > 0 else "-x", 0.50, 0.07, bg=WHITE, fg=INK_G)
    K.extr(STEEL, (sx * 0.31, -0.07, 0.10), (sx * 0.31, -0.07, 2.25), 0.075, 0.11)    # mast uprights
    K.extr(STEEL, (sx * 0.24, -0.075, 0.20), (sx * 0.24, -0.075, 2.05), 0.05, 0.07, caps=None)
    K.can(STEEL, (sx * 0.12, -0.14, 0.25), "z", 0.028, 1.55, 12)                      # lift cylinders
    K.can(ALU, (sx * 0.12, -0.14, 1.80), "z", 0.018, 0.35, 10)
  for z in (0.30, 1.25, 2.20):
    K.rbox(STEEL, (0, -0.08, z), (0.70, 0.06, 0.08), r=0.01)
  K.chain((0.0, -0.11, 0.35), 2, 1.7, (0.05, 0.02))
  K.led_bar((0, -1.782, 0.52), (0.60, 0.0016, 0.03), LED_R)                           # tail light
  K.led_bar((0, -0.297, 0.62), (0.70, 0.0016, 0.02), GLOW)
  K.warn((0.0, -1.781, 0.36), "-y", 0.10)
  # sensor mast: lidar puck, beacon
  K.can(ALU, (0, -1.35, 0.775), "z", 0.03, 0.55, 12)
  K.can(GRAPH, (0, -1.35, 1.325), "z", 0.07, 0.07, 18, bv=0.008)
  K.can(LENS, (0, -1.35, 1.345), "z", 0.072, 0.03, 18)
  K.stack_light((0.0, -1.35, 1.395), r=0.03, seg=0.05, pole=0.06)
  K.estop((0.0, -1.781, 0.66), "-y")
  for sx in (-1, 1):                                                                  # camera pods
    K.rbox(GRAPH, (sx * 0.36, -0.42, 0.80), (0.10, 0.08, 0.06), r=0.015)
    K.can(LENS, (sx * 0.36, -0.38, 0.80), "y", 0.02, 0.012, 12)
  K.group = "lv_fork"                                                                 # in the lift body's frame (pallet centre)
  K.rbox(GRAPH, (0, -0.585, 0.33), (0.84, 0.035, 0.50), r=0.01)                       # carriage plate
  for x in (-0.36, -0.18, 0.0, 0.18, 0.36):                                           # load backrest
    K.rbox(STEEL, (x, -0.585, 0.85), (0.025, 0.025, 0.56), r=0.004)
  K.rbox(STEEL, (0, -0.585, 1.13), (0.76, 0.03, 0.03), r=0.004)
  for sx in (-1, 1):
    K.rbox(STEEL, (sx * 0.20, -0.01, 0.055), (0.11, 1.12, 0.04), r=0.012)             # fork blade
    K.rbox(STEEL, (sx * 0.20, -0.555, 0.26), (0.11, 0.045, 0.45), r=0.012)            # fork heel
    K.rbox(HAZARD, (sx * 0.20, 0.54, 0.0555), (0.112, 0.06, 0.041), r=0.012)


def boom(K: Kit) -> None:
  span = (L.NURSERY_BENCH_U[-1] - L.NURSERY_BENCH_U[0]) + L.NURSERY_BENCH_W + 0.5
  hs = span / 2
  bz = L.NURSERY_BOOM_Z
  v0, v1 = L.NURSERY_V0 - 0.2, L.NURSERY_V1 + 0.2
  # ---- static runway (origin at rail height) ----------------------------------------------------------------
  K.group = "boom_frame"
  for sg in (-1, 1):
    x = sg * hs
    K.extr(ALU, (x, v0, 0.0), (x, v1, 0.0), 0.07)
    K.rbox(STEEL, (x, 0.5 * (v0 + v1), 0.039), (0.016, v1 - v0 - 0.2, 0.008), r=0.002)           # wear strip the trolley rides
    for vv in (L.NURSERY_V0 - 0.15, L.NURSERY_V1 + 0.15):
      K.extr(ALU, (x, vv, -bz + 0.012), (x, vv, -0.035), 0.07, caps=None)
      K.rbox(STEEL, (x, vv, -bz + 0.006), (0.20, 0.20, 0.012), r=0.004)
      for dx in (-1, 1):
        for dy in (-1, 1):
          K.bolt((x + dx * 0.075, vv + dy * 0.075, -bz + 0.012), "z", 0.008, 0.006)
      K.rbox(YELLOW, (x, vv, -bz + 0.40), (0.085, 0.085, 0.72), r=0.01)                           # impact guard sleeve
      K.rbox(HAZARD, (x, vv, -bz + 0.82), (0.078, 0.078, 0.10), r=0.004)
      d = 1 if vv < 0 else -1
      K.tube(GRAPH, (x, vv, -0.45), (x, vv + d * 0.45, -0.03), 0.014, 8)                           # knee brace
      K.rbox(GRAPH, (x, vv, -0.45), (0.08, 0.05, 0.06), r=0.004)
      K.rbox(GRAPH, (x, vv + d * 0.45, -0.045), (0.05, 0.08, 0.03), r=0.004)
    for vv, d in ((v0 + 0.06, 1), (v1 - 0.06, -1)):
      K.can(RUBBER, (x, vv, 0.065), "y" if d > 0 else "-y", 0.025, 0.04, 10, bv=0.006)             # end stops
      K.rbox(GRAPH, (x, vv - d * 0.02, 0.06), (0.06, 0.03, 0.06), r=0.004)
  for vv in (v0 + 0.035, v1 - 0.035):
    K.extr(ALU, (-hs + 0.035, vv, 0.0), (hs - 0.035, vv, 0.0), 0.06, caps=None)                    # end ties
  # water supply riser with filter + valve, festooned hose along the -x rail
  px, py = -hs - 0.055, L.NURSERY_V0 - 0.15
  K.can(PIPE, (px, py, -bz + 0.05), "z", 0.016, bz - 0.12, 10)
  K.can(STEEL, (px, py, -bz + 0.012), "z", 0.03, 0.04, 12, bv=0.004)
  K.can(CLEAR, (px, py, -1.25), "z", 0.04, 0.20, 14)
  K.can(PIPE, (px, py, -1.265), "z", 0.044, 0.02, 14, bv=0.004)
  K.can(PIPE, (px, py, -1.05), "z", 0.044, 0.03, 14, bv=0.004)
  K.can(INK_W, (px, py, -1.235), "z", 0.026, 0.17, 10)
  K.rbox(BRASS, (px, py, -0.85), (0.05, 0.05, 0.05), r=0.006)
  K.rbox(RED, (px - 0.03, py, -0.81), (0.10, 0.018, 0.008), r=0.003)
  for z in (-1.9, -0.6, -0.2):
    K.rbox(STEEL, (px + 0.02, py, z), (0.05, 0.045, 0.012), r=0.002)
  K.hose(PIPE, [(px, py, -0.08), (px, py + 0.05, -0.02), (px + 0.0, py + 0.12, -0.07)], 0.010, 6, 4)
  n_loop = 9
  for i in range(n_loop):
    ya = py + 0.12 + i * 0.62; yb = ya + 0.62
    K.hose(PIPE, [(px, ya, -0.07), (px, ya + 0.14, -0.20), (px, 0.5 * (ya + yb), -0.26), (px, yb - 0.14, -0.20), (px, yb, -0.07)], 0.010, 6, 3)
    K.rbox(GRAPH, (px + 0.012, yb, -0.055), (0.03, 0.03, 0.04), r=0.004)                            # festoon trolley
    K.can(STEEL, (px + 0.02, yb, -0.04), "x", 0.012, 0.012, 8)
  K.box(GALV, (-hs - 0.04, 0.5 * (v0 + v1), -0.034), (0.012, v1 - v0 - 0.3, 0.003))                 # festoon track
  K.plate_label(["MIST BOOM MB-1"], (hs + 0.0362, -0.2, 0.0), "+x", 0.50, 0.05, bg=GRAPH, fg=INK_W, size=0.03)
  K.plate_label(["ROBOFARM ONE"], (-hs - 0.0362, 1.6, 0.0), "-x", 0.40, 0.05, bg=GREEN, fg=INK_W, size=0.03)

  # ---- travelling boom (origin 0.06 below the rails) -------------------------------------------------------------
  K.group = "boom"
  xa, xb = -hs + 0.08, hs - 0.08
  K.tube(WHITE, (xa, 0, 0.135), (xb, 0, 0.135), 0.017, 10)                                          # top chord
  for sy in (-1, 1):
    K.tube(WHITE, (xa, sy * 0.07, -0.01), (xb, sy * 0.07, -0.01), 0.014, 8)                         # bottom chords
  nb = 17
  for i in range(nb + 1):
    x = xa + (xb - xa) * i / nb
    K.tube(WHITE, (x, -0.07, -0.01), (x, 0.07, -0.01), 0.006, 5)
    if i < nb:
      xm = x + 0.5 * (xb - xa) / nb; xn = x + (xb - xa) / nb
      for sy in (-1, 1):
        K.tube(WHITE, (x, sy * 0.07, -0.01), (xm, 0, 0.135), 0.006, 5)
        K.tube(WHITE, (xm, 0, 0.135), (xn, sy * 0.07, -0.01), 0.006, 5)
  # end trolleys riding the rails
  for sg in (-1, 1):
    x = sg * hs
    K.rbox(YELLOW, (x, 0, 0.125), (0.15, 0.26, 0.018), r=0.005)                                     # top plate over the rail
    for sx in (-1, 1):
      K.rbox(YELLOW, (x + sx * 0.062, 0, 0.065), (0.012, 0.26, 0.12), r=0.004)                      # side cheeks
      for sy in (-1, 1):
        K.bolt((x + sx * 0.068, sy * 0.09, 0.07), "x" if sx > 0 else "-x", 0.008, 0.005)
    for sy in (-1, 1):
      K.can(RUBBER, (x - 0.02, sy * 0.09, 0.1215), "x", 0.024, 0.04, 14, bv=0.004)
      K.rbox(RUBBER, (x, sy * 0.14, 0.12), (0.05, 0.02, 0.03), r=0.006)
    K.rbox(GRAPH, (x - sg * 0.085, 0, 0.02), (0.05, 0.16, 0.10), r=0.006)                           # end plate into the truss
    K.motor((x, 0.0, 0.134), "z", 0.034, 0.10, body=GRAPH, fins=4, cap=GREEN)
    K.led_bar((x + sg * 0.0688, 0, 0.11), (0.0016, 0.18, 0.008), GLOW, axis_out=sg)
  # water manifold + 15 drop nozzles
  K.tube(PIPE, (xa + 0.1, 0, -0.012), (xb - 0.1, 0, -0.012), 0.012, 10)
  for k in range(15):
    ux = -hs + 0.3 + k * (span - 0.6) / 14
    K.can(PIPE, (ux, 0, -0.03), "z", 0.016, 0.036, 8)
    K.can(STEEL, (ux, 0, -0.058), "z", 0.006, 0.03, 8)
    K.can(BRASS, (ux, 0, -0.072), "z", 0.011, 0.014, 6)
    K.can(BRASS, (ux, 0, -0.092), "z", 0.004, 0.02, 8, r1=0.011)
  K.hose(PIPE, [(-hs + 0.2, 0, -0.012), (-hs + 0.05, 0.02, 0.0), (-hs - 0.04, 0.0, -0.01), (-hs - 0.055, -0.05, -0.02)], 0.010, 6, 4)
  # controller pod with livery, status strip
  K.rbox(WHITE, (0, -0.105, 0.06), (0.36, 0.07, 0.13), r=0.014, seg=3)
  K.rbox(GREEN, (0, -0.105, 0.012), (0.363, 0.073, 0.02), r=0.015, edges="z")
  K.txt(INK_G, "ROBOFARM ONE", (0, -0.1405, 0.075), "-y", 0.032)
  K.txt(INK_K, "MB-1", (0, -0.1405, 0.04), "-y", 0.018)
  K.led_bar((0, -0.1408, 0.112), (0.26, 0.0016, 0.008), GLOW, axis_out=-1)
  for x in (-0.12, 0.12):
    K.rbox(GRAPH, (x, -0.085, 0.07), (0.03, 0.05, 0.16), r=0.004)
  for x in (-2.2, 2.2):
    K.rbox(GRAPH, (x, 0, -0.03), (0.06, 0.04, 0.02), r=0.004)
    K.box(GLOW, (x, 0, -0.0405), (0.04, 0.02, 0.001))

  # ---- mist cones ---------------------------------------------------------------------------------------------------
  # seedling parts (sprouts.py): stem with its base at the origin; one seed leaf lying along +x from the origin
  K.group = "sprout_stem"
  K.can(SPROUT_S, (0, 0, 0), "z", 0.0019, 0.0285, 6, r1=0.0014)
  K.group = "sprout_leaf"
  with K.at((0.0110, 0, 0), None, (0.0105, 0.0060, 0.0011)):
    K.ball(SPROUT_L, (0, 0, 0), 1.0, n=10, k=4)
  # fine mist: small clusters of droplets (mist.py moves them from the nozzles down onto the plants)
  drng = np.random.default_rng(5)
  for q in range(4):
    K.group = f"mist_puff{q}"
    for _ in range(12):
      p = drng.normal(0.0, 0.024, 3)
      K.ball(DROPLET, (float(p[0]), float(p[1]), float(p[2]) * 1.6), float(drng.uniform(0.003, 0.0055)), n=6, k=3)


def turntable(K: Kit) -> None:
  """Harvest Hall display turntable (origin 0.58 above the floor; produce sits at z=0.04 and z=0.40)."""
  K.group = "hall_tt"
  K.lathe2(WHITE, [(0.80, -0.03), (0.895, -0.005), (0.90, 0.006), (0.90, 0.032), (0.892, 0.04), (0.88, 0.04)], 56, cap1=False)
  K.sector(MAPLE, 0.40, 0.882, 0, 360, 0.0395, 0.0402, seg_deg=7.5)
  K.lathe2(ALU, [(0.902, 0.010), (0.902, 0.028)], 56, cap0=False, cap1=False)
  K.lathe2(GLOW, [(0.81, -0.034), (0.81, -0.026), (0.80, -0.026)], 48, cap0=False, cap1=False)       # under-glow ring
  K.lathe2(GRAPH, [(0.70, -0.08), (0.70, -0.03), (0.80, -0.03)], 40, cap1=False)
  # middle tier drum with slat reveals + light cove
  K.lathe2(WHITE, [(0.425, 0.04), (0.425, 0.385), (0.41, 0.40), (0.40, 0.40)], 48, cap0=False, cap1=False)
  K.sector(MAPLE, 0.19, 0.412, 0, 360, 0.3995, 0.4002, seg_deg=10)
  K.lathe2(ALU, [(0.43, 0.04), (0.43, 0.052)], 48, cap0=False, cap1=False)
  K.lathe2(GREEN, [(0.427, 0.30), (0.427, 0.345)], 48, cap0=False, cap1=False)
  K.lathe2(GLOW, [(0.4275, 0.362), (0.4275, 0.370)], 48, cap0=False, cap1=False)
  for i in range(24):
    with K.at((0, 0, 0), RZ(15 * i)):
      K.box(SEAM, (0.4256, 0, 0.175), (0.001, 0.004, 0.23))
  # top tier + three-sided brand sign
  K.lathe2(WHITE, [(0.205, 0.40), (0.205, 0.625), (0.19, 0.64)], 36, cap0=False)
  K.lathe2(GREEN, [(0.207, 0.56), (0.207, 0.60)], 36, cap0=False, cap1=False)
  K.lathe2(GLOW, [(0.2075, 0.612), (0.2075, 0.618)], 36, cap0=False, cap1=False)
  K.can(ALU, (0, 0, 0.64), "z", 0.02, 0.06, 10)
  for i in range(3):
    with K.at((0, 0, 0), RZ(120 * i)):
      K.rbox(GRAPH, (0, -0.105, 0.80), (0.36, 0.012, 0.20), r=0.004)
      K.txt(INK_W, "TODAY'S", (0, -0.1112, 0.845), "-y", 0.042)
      K.txt(LED_G, "HARVEST", (0, -0.1112, 0.785), "-y", 0.048)
      K.box(GLOW, (0, -0.1112, 0.722), (0.30, 0.0006, 0.006))
      K.txt(INK_W, "ROBOFARM ONE", (0, -0.1112, 0.742), "-y", 0.016)
  K.lathe2(GRAPH, [(0.20, 0.895), (0.21, 0.90), (0.21, 0.912), (0.20, 0.918)], 3, cap0=True, cap1=True)
  K.lathe2(GRAPH, [(0.20, 0.682), (0.21, 0.688), (0.21, 0.70), (0.20, 0.705)], 3, cap0=True, cap1=True)


def express(K: Kit) -> None:
  s0, s1 = 0.55, L.EXPRESS_LEN
  length, hw, rr, top = s1 - s0, L.EXPRESS_WIDTH / 2, 0.03, L.EXPRESS_TOP_Z
  pitch = 0.11
  n = int(length / pitch)
  # ---- static frame (body `express`, +x = flow direction) ------------------------------------------------
  K.group = "express_frame"
  xm = length / 2
  fl = length + 0.06
  for sg in (-1, 1):
    yw = sg * (hw + 0.0085)
    K.box(GRAPH, (xm, yw, top - 0.05), (fl, 0.005, 0.10))                                     # channel web
    K.box(GRAPH, (xm, yw + sg * 0.014, top - 0.0025), (fl, 0.033, 0.005))                     # top flange
    K.box(GRAPH, (xm, yw + sg * 0.014, top - 0.0975), (fl, 0.033, 0.005))                     # bottom flange
    for i in range(n):
      K.bolt(((i + 0.5) * pitch, yw + sg * 0.0025, top - rr), "y" if sg > 0 else "-y", 0.009, 0.003, flat=True)
    # legs / H-stands
    for lx in np.linspace(0.1, length - 0.1, 6):
      lx = float(lx)
      K.rbox(GRAPH, (lx, sg * hw, 0.36), (0.045, 0.045, 0.64), r=0.005, edges="z")
      K.box(GRAPH, (lx, sg * (hw + 0.012), top - 0.075), (0.11, 0.008, 0.11))                 # gusset plate to the channel
      for dx in (-0.035, 0.035):
        K.bolt((lx + dx, sg * (hw + 0.016), top - 0.05), "y" if sg > 0 else "-y", 0.006, 0.004)
      K.can(STEEL, (lx, sg * hw, 0.012), "z", 0.008, 0.035, 8)
      K.can(GRAPH, (lx, sg * hw, 0.0), "z", 0.034, 0.012, 12, bv=0.003)                       # levelling foot
      K.can(STEEL, (lx, sg * hw, 0.03), "z", 0.014, 0.008, 6)
    # guide rails (visual twin of the collision guides)
    yg = sg * (hw + 0.012)
    K.rbox(ALU, (xm, yg, top + 0.035), (length, 0.014, 0.068), r=0.004, edges="top")
    K.box(GREEN, (xm, yg - sg * 0.0074, top + 0.040), (length - 0.02, 0.0012, 0.030))          # UHMW wear strip
    for bx in np.arange(0.3, length, 0.75):
      K.box(GRAPH, (float(bx), sg * (hw + 0.026), top + 0.012), (0.04, 0.014, 0.08))
      K.bolt((float(bx), sg * (hw + 0.033), top + 0.03), "y" if sg > 0 else "-y", 0.006, 0.004)
    # lettering on the channel web
    for tx in (1.6, 4.9):
      K.txt(INK_W, "HARVEST EXPRESS", (tx, yw + sg * 0.0032, top - 0.05), "+y" if sg > 0 else "-y", 0.042)
      K.txt(INK_G, ">>>" if sg < 0 else "<<<", (tx + (0.42 if sg < 0 else -0.42), yw + sg * 0.0032, top - 0.05), "+y" if sg > 0 else "-y", 0.042)
  for lx in np.linspace(0.1, length - 0.1, 6):
    lx = float(lx)
    K.box(GRAPH, (lx, 0, 0.20), (0.035, 2 * hw, 0.035))                                       # stand cross ties
    K.box(GRAPH, (lx, 0, top - 0.125), (0.035, 2 * hw, 0.03))
  # lit drip pan under the rollers, broken up by cross members
  K.box(GLOW, (xm, 0, top - 0.11), (length, 2 * hw, 0.004))
  for x in np.arange(0.28, length, 0.55):
    K.box(GRAPH, (float(x), 0, top - 0.102), (0.03, 2 * hw, 0.014))
  for sg in (-1, 1):
    K.box(GRAPH, (xm, sg * (hw - 0.03), top - 0.105), (length, 0.06, 0.008))
  # drive unit (-y side) with guard, control cabinet (+y side)
  K.rbox(GREEN, (0.62, -hw - 0.10, 0.60), (0.13, 0.12, 0.15), r=0.012)
  K.motor((0.555, -hw - 0.10, 0.60), "-x", 0.055, 0.20, body=GRAPH, fins=6)
  K.rbox(YELLOW, (0.66, -hw - 0.045, 0.665), (0.20, 0.03, 0.20), r=0.012)
  K.rbox(HAZARD, (0.66, -hw - 0.0606, 0.665), (0.14, 0.002, 0.10), r=0.001)
  K.warn((0.66, -hw - 0.0606, 0.735), "-y", 0.04)
  K.rbox(WHITE, (1.41, hw + 0.115, 0.46), (0.32, 0.13, 0.38), r=0.02, seg=3)
  K.rbox(GREEN, (1.41, hw + 0.115, 0.30), (0.323, 0.133, 0.03), r=0.021, edges="z")
  K.seam((1.41, hw + 0.1806, 0.47), (0.003, 0.0012, 0.30))
  K.rbox(DARK, (1.33, hw + 0.181, 0.54), (0.10, 0.003, 0.07), r=0.001)
  K.rbox(LENS, (1.33, hw + 0.183, 0.54), (0.085, 0.002, 0.055), r=0.001)
  for i in range(4):
    K.box(GLOW, (1.30 + i * 0.02, hw + 0.1842, 0.53 + 0.006 * (i % 3)), (0.012, 0.0006, 0.02 + 0.012 * (i % 3)))
  K.estop((1.49, hw + 0.18, 0.56), "+y")
  K.led_bar((1.41, hw + 0.1808, 0.635), (0.26, 0.0016, 0.008), GLOW, axis_out=1)
  K.txt(INK_G, "ROBOFARM ONE", (1.41, hw + 0.1808, 0.42), "+y", 0.026)
  K.txt(INK_K, "HX-1 DRIVE", (1.41, hw + 0.1808, 0.385), "+y", 0.016)
  K.stack_light((1.53, hw + 0.115, 0.65), r=0.02, seg=0.035, pole=0.06)
  K.hose(DARK, [(1.30, hw + 0.115, 0.27), (1.30, hw + 0.10, 0.15), (1.2, hw + 0.05, 0.04), (1.0, hw + 0.02, 0.02), (0.7, -0.05, 0.02)], 0.009, 6, 4)
  # photo-eyes across the belt
  for px in (0.25, 2.3, 4.4, 6.5):
    for sg in (-1, 1):
      K.rbox(YELLOW if sg > 0 else GRAPH, (px, sg * (hw + 0.03), top + 0.09), (0.034, 0.022, 0.034), r=0.005)
      K.rbox(GRAPH, (px, sg * (hw + 0.03), top + 0.045), (0.012, 0.006, 0.07), r=0.002)
      K.can(LENS, (px, sg * (hw + 0.019), top + 0.09), "-y" if sg > 0 else "y", 0.008, 0.002, 8)
    K.ball(LED_R, (px, hw + 0.03, top + 0.11), 0.004, 6, 3)
  # infeed end guard, outfeed transition plate
  K.rbox(HAZARD, (-0.035, 0, top - 0.05), (0.012, 2 * hw + 0.07, 0.10), r=0.003)
  K.rbox(STEEL, (length + 0.012, 0, top - 0.031), (0.03, 2 * hw, 0.004), r=0.001)

  # ---- one roller (body frame: axle along y) ------------------------------------------------------------------------
  K.group = "express_roller"
  hl = hw - 0.004
  with K.at((0, -hl, 0), AX["y"]):
    K.lathe2(ROLLER, [(rr - 0.004, 0.0), (rr, 0.004), (rr, 2 * hl - 0.004), (rr - 0.004, 2 * hl)], 18, cap0=False, cap1=False)
    for z0, d in ((0.0, -1), (2 * hl, 1)):
      K.lathe2(DARK, [(rr - 0.004, z0), (0.012, z0 + d * 0.0005)][::(1 if d > 0 else -1)], 18, cap0=d < 0, cap1=d > 0)
    K.lathe2(DARK, [(0.007, -0.010), (0.007, 2 * hl + 0.010)], 6)                                # hex axle
    for z in (0.040, 0.054):
      K.lathe2(PU, [(rr + 0.0004, z), (rr + 0.0022, z + 0.002), (rr + 0.0022, z + 0.005), (rr + 0.0004, z + 0.007)], 18, cap0=False, cap1=False)
  # inspection sticker: makes the spin readable
  K.add(PU, [(-0.011, hl - 0.060, rr * 0.93 + 0.0024), (0.011, hl - 0.060, rr * 0.93 + 0.0024), (0.011, hl - 0.030, rr * 0.93 + 0.0024), (-0.011, hl - 0.030, rr * 0.93 + 0.0024)], [(0, 1, 2, 3)])

  # ---- arrivals deck, rails and end stop (express frame) ------------------------------------------------------------------
  K.group = "express_deck"
  dx = length + 0.75
  K.box(MAPLE, (dx, 0, 0.721), (1.44, 1.44, 0.062))                                                  # top 2 mm proud of the campus plinth
  for sx in (-1, 1):
    K.rbox(ALU, (dx + sx * 0.73, 0, 0.7215), (0.022, 1.484, 0.064), r=0.003, edges="top")            # edge banding
    K.rbox(ALU, (dx, sx * 0.73, 0.7215), (1.44, 0.022, 0.064), r=0.003, edges="top")
    for sy in (-1, 1):
      K.bolt((dx + sx * 0.73, sy * 0.60, 0.7535), "z", 0.006, 0.002)
      K.bolt((dx + sy * 0.60, sx * 0.73, 0.7535), "z", 0.006, 0.002)
  for sg in (-1, 1):
    K.rbox(ALU, (dx, sg * 0.42, 0.79), (1.40, 0.02, 0.078), r=0.005, edges="top")
    K.box(GREEN, (dx, sg * 0.42 - sg * 0.0106, 0.795), (1.38, 0.0012, 0.03))
    for bx in (-0.6, 0.0, 0.6):
      K.rbox(GRAPH, (dx + bx, sg * 0.436, 0.775), (0.05, 0.012, 0.05), r=0.003)
      K.bolt((dx + bx, sg * 0.442, 0.78), "y" if sg > 0 else "-y", 0.006, 0.004)
  K.rbox(HAZARD, (dx + 0.70, 0, 0.80), (0.04, 1.0, 0.10), r=0.005)
  K.rbox(RUBBER, (dx + 0.677, 0, 0.80), (0.008, 0.9, 0.06), r=0.003)
  for sy in (-0.4, 0.0, 0.4):
    K.rbox(GRAPH, (dx + 0.73, sy, 0.785), (0.03, 0.06, 0.07), r=0.004)
  K.txt(INK_K, "ARRIVALS", (dx + 0.2, -0.58, 0.7522), "+z", 0.07)
  K.txt(INK_G, "HARVEST EXPRESS", (dx + 0.2, 0.58, 0.7522), "+z", 0.05)

  # ---- harvest crate (matches the 0.40 x 0.30 x 0.14 collision box set) ----------------------------------------------------
  K.group = "crate"
  cl, cw, ch, th = 0.20, 0.15, 0.07, 0.008
  K.rbox(CRATE, (0, 0, 0.007), (2 * cl - 0.012, 2 * cw - 0.012, 0.014), r=0.004)
  t = 0.007
  for sy in (-1, 1):
    K.box(CRATE, (0, sy * (cw - t / 2), ch + 0.004), (2 * cl - 0.004, t, 2 * ch - 0.008))
    K.rbox(CRATE, (0, sy * (cw - 0.002), 2 * ch - 0.008), (2 * cl, 0.012, 0.016), r=0.003)          # rolled rim
    for x in (-0.16, -0.08, 0.08, 0.16):
      K.rbox(CRATE, (x, sy * (cw - 0.001), ch - 0.004), (0.012, 0.008, 2 * ch - 0.03), r=0.002)
    K.rbox(CRATE, (0, sy * (cw - 0.001), 0.018), (2 * cl - 0.02, 0.008, 0.012), r=0.002)
    K.rbox(INK_W, (0, sy * (cw + 0.0005), ch + 0.006), (0.13, 0.002, 0.055), r=0.0006)               # label card
    f = "+y" if sy > 0 else "-y"
    K.txt(INK_G, "ROBOFARM", (0, sy * (cw + 0.0016), ch + 0.018), f, 0.016)
    K.txt(INK_K, "FRESH HARVEST", (0, sy * (cw + 0.0016), ch - 0.004), f, 0.010)
  for sx in (-1, 1):
    K.box(CRATE, (sx * (cl - t / 2), 0, ch + 0.004), (t, 2 * cw - 0.004, 2 * ch - 0.008))
    K.rbox(CRATE, (sx * (cl - 0.002), 0, 2 * ch - 0.008), (0.012, 2 * cw, 0.016), r=0.003)
    for y in (-0.10, 0.10):
      K.rbox(CRATE, (sx * (cl - 0.001), y, ch - 0.004), (0.008, 0.012, 2 * ch - 0.03), r=0.002)
    K.rbox(CRATE, (sx * (cl - 0.001), 0, 0.018), (0.008, 2 * cw - 0.02, 0.012), r=0.002)
    K.rbox(SEAM, (sx * (cl + 0.0002), 0, 2 * ch - 0.036), (0.0012, 0.10, 0.026), r=0.0004)           # hand hole
    K.rbox(CRATE, (sx * (cl + 0.001), 0, 2 * ch - 0.020), (0.008, 0.12, 0.006), r=0.002)
  for sx in (-1, 1):
    for sy in (-1, 1):
      K.rbox(CRATE, (sx * (cl - 0.006), sy * (cw - 0.006), ch), (0.016, 0.016, 2 * ch - 0.002), r=0.004, edges="z")   # corner posts


def build() -> dict:
  C.reset_scene()
  K = Kit()
  drone(K)
  scout_and_bases(K)
  care(K)
  shuttle(K)
  carousel(K)
  seeder(K)
  handoff_meshes(K)
  growline_meshes(K)
  living_meshes(K)
  boom(K)
  turntable(K)
  express(K)
  K.realize()
  man = C.export_scene(os.path.join(PACK_DIR, "meshes"), manifest_name=os.path.join("..", "manifest.json"))
  # only the materials this pack uses (the palette is process-global)
  used = {m["material"] for m in man["meshes"]}
  for extra in ("green", "red", "yellow", "blue"):
    used.add(f"cp_fleet_crate_{extra}")
  man["materials"] = {k: v for k, v in C.PALETTE.items() if k in used}
  import json
  with open(os.path.join(PACK_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(man, fh, indent=1)
  return man


if __name__ == "__main__":
  import glob
  for f in glob.glob(os.path.join(PACK_DIR, "meshes", "*.obj")):
    os.remove(f)
  man = build()
  per: dict[str, int] = {}
  for m in man["meshes"]:
    per[m["group"]] = per.get(m["group"], 0) + m["verts"]
  for g, v in sorted(per.items()):
    print(f"  {g:16s} {v:7d} verts  {sum(1 for m in man['meshes'] if m['group'] == g):2d} meshes")
  print("fleet pack:", len(man["meshes"]), "meshes,", sum(per.values()), "unique verts ->", PACK_DIR)
