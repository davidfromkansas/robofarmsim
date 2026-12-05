"""Lifecycle zone architecture of RoboFarm One (Blender side).

Everything here is static, visual-only campus geometry. Layout constants come from
campus_layout.py so the SimReady props (campus.py) and fleet robots (fleet.py) line up.

Modelling kit (top of file): chamfered boxes, swept pipes with filleted bends, icosphere
blobs, leaf cards (double-sided, cupped, curled), hazard striping, extrusion posts with
T-slots, levelling feet, LED bars with heat-sink fins. Materials use the shared PBR sets
plus the zones_* sets from tex_zones.py (box-projected, so patterns are isotropic or
laid out to read correctly on vertical faces).
"""
from __future__ import annotations

import math

import bpy  # noqa: F401  (must be imported before bmesh)
import bmesh
import numpy as np

import campus_layout as L
from bl_campus import GLASS, LED_M, LED_W, SIGN_BG, SIGN_TXT, zframe, zone_mat
from bl_core import Builder, Frame, mat

# ----------------------------------------------------------------------------
# Materials
# ----------------------------------------------------------------------------
# metals
ALU = mat("z_alu", (0.84, 0.86, 0.88, 1), specular=0.7, shininess=0.8, roughness=0.35, metallic=1.0, tex="steel_brushed", tile=0.5)
STAINLESS = mat("z_stainless", (0.86, 0.88, 0.90, 1), specular=0.85, shininess=0.9, roughness=0.3, metallic=1.0, tex="steel_brushed", tile=0.8)
GALV = mat("z_galv", (0.70, 0.73, 0.76, 1), specular=0.55, shininess=0.6, roughness=0.5, metallic=1.0, tex="steel_brushed", tile=0.7)
WHITE = mat("z_powder_white", (0.94, 0.95, 0.96, 1), specular=0.45, shininess=0.6, roughness=0.45, tex="metal_painted", tile=1.2)
GREY = mat("z_powder_grey", (0.55, 0.58, 0.62, 1), specular=0.45, shininess=0.6, roughness=0.45, tex="metal_painted", tile=1.2)
DARK = mat("z_powder_dark", (0.17, 0.19, 0.22, 1), specular=0.4, shininess=0.6, roughness=0.5, tex="metal_painted", tile=1.2)
YELLOW = mat("z_safety_yellow", (0.98, 0.78, 0.08, 1), specular=0.35, shininess=0.5, roughness=0.5, tex="metal_painted", tile=0.9)
RED = mat("z_valve_red", (0.80, 0.10, 0.08, 1), specular=0.4, shininess=0.6)
BLACK = mat("z_black", (0.05, 0.055, 0.06, 1), specular=0.25, shininess=0.4)
TREAD = mat("z_tread_plate", (0.80, 0.82, 0.84, 1), specular=0.6, shininess=0.7, roughness=0.4, metallic=1.0, tex="zones_tread_plate", tile=0.6)
# plastics / rubber
TRAY = mat("z_tray_white", (0.95, 0.96, 0.95, 1), specular=0.3, shininess=0.4, roughness=0.55, tex="plastic_grain", tile=0.6)
TRAY_K = mat("z_tray_black", (0.10, 0.11, 0.12, 1), specular=0.2, shininess=0.3, roughness=0.6, tex="plastic_grain", tile=0.6)
PVC_B = mat("z_pvc_blue", (0.14, 0.36, 0.72, 1), specular=0.4, shininess=0.6, roughness=0.4, tex="plastic_grain", tile=0.5)
PVC_G = mat("z_pvc_grey", (0.50, 0.52, 0.54, 1), specular=0.35, shininess=0.5, roughness=0.45, tex="plastic_grain", tile=0.5)
RUBBER = mat("z_rubber", (0.12, 0.12, 0.13, 1), specular=0.1, shininess=0.1, roughness=0.9, tex="rubber_tread", tile=0.4)
CRATE_G = mat("z_crate_green", (0.16, 0.52, 0.28, 1), specular=0.25, shininess=0.4, roughness=0.55, tex="plastic_grain", tile=0.5)
# mineral / organic
CONCRETE = mat("z_concrete", (0.80, 0.80, 0.78, 1), specular=0.1, shininess=0.1, roughness=0.8, tex="concrete", tile=2.0)
ROCKWOOL = mat("z_rockwool", (0.93, 0.86, 0.60, 1), specular=0.02, shininess=0.02, roughness=1.0, tex="zones_substrate", tile=0.35)
SOIL = mat("z_coir", (0.36, 0.25, 0.17, 1), specular=0.02, shininess=0.02, roughness=1.0, tex="zones_substrate", tile=0.3)
SLABWRAP = mat("z_slab_wrap", (0.97, 0.97, 0.95, 1), specular=0.5, shininess=0.7, roughness=0.35)
TIMBER = mat("z_timber", (1.0, 0.96, 0.90, 1), specular=0.12, shininess=0.2, roughness=0.6, tex="zones_wood", tile=0.9)
TIMBER_D = mat("z_timber_dark", (0.62, 0.50, 0.42, 1), specular=0.12, shininess=0.2, roughness=0.6, tex="zones_wood", tile=0.9)
CARD = mat("z_cardboard", (0.80, 0.62, 0.42, 1), specular=0.03, shininess=0.05, roughness=0.9, tex="zones_kraft", tile=0.6)
TAPE = mat("z_tape", (0.90, 0.82, 0.62, 1), specular=0.5, shininess=0.7)
CANVAS = mat("z_canvas", (0.98, 0.96, 0.90, 1), specular=0.05, shininess=0.1, roughness=0.9, tex="zones_canvas", tile=0.5)
CHALK_BD = mat("z_chalkboard", (1, 1, 1, 1), specular=0.05, shininess=0.1, roughness=0.9, tex="zones_chalkboard", tile=0.8)
CHALK = mat("z_chalk", (0.96, 0.95, 0.90, 1), emission=0.25, specular=0.0)
WATER = mat("z_water", (0.55, 0.85, 0.95, 0.86), specular=0.9, shininess=0.95, roughness=0.1, tex="zones_water", tile=1.2)
# plants (all share the zones_leaf tissue texture, tinted)
_LT = dict(specular=0.18, shininess=0.3, roughness=0.55, tex="zones_leaf", tile=0.3)
LF_G = mat("z_leaf_green", (0.40, 0.80, 0.26, 1), **_LT)
LF_L = mat("z_leaf_light", (0.66, 0.95, 0.34, 1), **_LT)
LF_D = mat("z_leaf_dark", (0.17, 0.50, 0.20, 1), **_LT)
LF_R = mat("z_leaf_red", (0.66, 0.20, 0.32, 1), **_LT)
LF_RD = mat("z_leaf_wine", (0.42, 0.11, 0.22, 1), **_LT)
LF_Y = mat("z_leaf_heart", (0.86, 0.98, 0.48, 1), **_LT)
LF_V = mat("z_leaf_vine", (0.36, 0.72, 0.24, 1), specular=0.12, shininess=0.2, roughness=0.6, tex="zones_leaf", tile=0.34)
LF_V2 = mat("z_leaf_vine_dark", (0.22, 0.54, 0.20, 1), specular=0.12, shininess=0.2, roughness=0.6, tex="zones_leaf", tile=0.34)
LF_REED = mat("z_leaf_reed", (0.48, 0.70, 0.26, 1), specular=0.12, shininess=0.2, roughness=0.6, tex="zones_leaf", tile=0.5)
STEM = mat("z_stem", (0.42, 0.60, 0.24, 1), specular=0.1, shininess=0.2)
F_TOMATO = mat("z_fruit_tomato", (0.88, 0.10, 0.06, 1), specular=0.8, shininess=0.9, roughness=0.2)
F_TOMATO_O = mat("z_fruit_tomato_turning", (0.95, 0.52, 0.12, 1), specular=0.8, shininess=0.9, roughness=0.2)
F_TOMATO_G = mat("z_fruit_tomato_green", (0.56, 0.72, 0.22, 1), specular=0.7, shininess=0.85, roughness=0.25)
F_PEPPER = mat("z_fruit_pepper_yellow", (0.99, 0.74, 0.06, 1), specular=0.8, shininess=0.9, roughness=0.2)
F_PEPPER_R = mat("z_fruit_pepper_red", (0.86, 0.08, 0.08, 1), specular=0.8, shininess=0.9, roughness=0.2)
F_PEPPER_G = mat("z_fruit_pepper_green", (0.20, 0.50, 0.14, 1), specular=0.8, shininess=0.9, roughness=0.2)
F_CUKE = mat("z_fruit_cucumber", (0.13, 0.40, 0.13, 1), specular=0.5, shininess=0.7, roughness=0.35)
F_BERRY = mat("z_fruit_strawberry", (0.90, 0.07, 0.12, 1), specular=0.7, shininess=0.85, roughness=0.3)
F_BERRY_W = mat("z_fruit_strawberry_unripe", (0.92, 0.90, 0.64, 1), specular=0.5, shininess=0.7)
FLOWER_Y = mat("z_flower_yellow", (0.99, 0.88, 0.14, 1), emission=0.3, specular=0.0)
FLOWER_W = mat("z_flower_white", (0.99, 0.99, 0.97, 1), emission=0.3, specular=0.0)
# glazing / light
COLD_GLASS = mat("cold_glass", (0.66, 0.86, 0.98, 0.26), specular=0.9, shininess=0.9)
STRIP = mat("strip_curtain", (0.72, 0.92, 0.99, 0.42), specular=0.8, shininess=0.85)
ROOF_ETFE = mat("roof_etfe", (0.92, 0.96, 0.98, 0.40), specular=0.6, shininess=0.7)
LED_WARM = mat("z_led_warm", (1.0, 0.86, 0.62, 1), emission=1.0, specular=0.0)
LED_GREEN = mat("z_led_status", (0.30, 1.0, 0.45, 1), emission=1.0, specular=0.0)
SCREEN = mat("z_screen", (0.05, 0.10, 0.14, 1), emission=0.25, specular=0.6, shininess=0.9)
UI_C = mat("z_ui_cyan", (0.25, 0.85, 0.95, 1), emission=0.95, specular=0.0)
UI_G = mat("z_ui_green", (0.35, 0.95, 0.55, 1), emission=0.95, specular=0.0)
UI_A = mat("z_ui_amber", (1.0, 0.72, 0.20, 1), emission=0.95, specular=0.0)


# ----------------------------------------------------------------------------
# Modelling kit
# ----------------------------------------------------------------------------
def _unit(v):
  v = np.asarray(v, float)
  n = np.linalg.norm(v)
  return v / n if n > 1e-12 else v


def _orient(verts, faces):
  """Winds the faces of a convex solid so their normals point away from its centroid."""
  v = np.asarray(verts, float)
  c = v.mean(0)
  out = []
  for f in faces:
    p = v[list(f)]
    n = np.cross(p[1] - p[0], p[2] - p[0])
    out.append(tuple(f) if np.dot(n, p.mean(0) - c) >= 0 else tuple(reversed(f)))
  return out


def _cbox_topology():
  corners = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
  idx = {c: 3 * k for k, c in enumerate(corners)}
  faces = []
  for a in range(3):
    o = [i for i in range(3) if i != a]
    for s in (-1, 1):
      ring = []
      for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        c = [0, 0, 0]; c[a] = s; c[o[0]] = p; c[o[1]] = q
        ring.append(idx[tuple(c)] + a)
      faces.append(tuple(ring))
  for c in corners:
    for d in range(3):
      if c[d] == -1:
        c2 = list(c); c2[d] = 1; c2 = tuple(c2)
        e, f = [i for i in range(3) if i != d]
        faces.append((idx[c] + e, idx[c2] + e, idx[c2] + f, idx[c] + f))
    faces.append((idx[c], idx[c] + 1, idx[c] + 2))
  vs = _cbox_verts((0, 0, 0), (1, 1, 1), 0.1, 0.0)
  return _orient(vs, faces)


def _cbox_verts(center, size, b, yaw):
  hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
  c, s = math.cos(yaw), math.sin(yaw)
  vs = []
  for sx in (-1, 1):
    for sy in (-1, 1):
      for sz in (-1, 1):
        for (x, y, z) in ((sx * hx, sy * (hy - b), sz * (hz - b)), (sx * (hx - b), sy * hy, sz * (hz - b)), (sx * (hx - b), sy * (hy - b), sz * hz)):
          vs.append((center[0] + c * x - s * y, center[1] + s * x + c * y, center[2] + z))
  return vs


_CBOX_F = _cbox_topology()


def cbox(B: Builder, material: str, center, size, frame=None, bev: float = 0.012, yaw: float = 0.0) -> None:
  """Box with chamfered edges (the chamfers catch highlights and kill the CG-perfect edge)."""
  b = min(bev, 0.45 * min(size))
  B.add(material, _cbox_verts(center, size, b, yaw), _CBOX_F, frame)


def fillet(pts, rad: float, seg: int = 3):
  """Rounds the corners of a polyline (quadratic blends of radius ~rad)."""
  P = [np.asarray(p, float) for p in pts]
  out = [P[0]]
  for i in range(1, len(P) - 1):
    a, p, b = P[i - 1], P[i], P[i + 1]
    r = min(rad, 0.45 * np.linalg.norm(p - a), 0.45 * np.linalg.norm(b - p))
    q0, q1 = p + _unit(a - p) * r, p + _unit(b - p) * r
    for k in range(seg + 1):
      t = k / seg
      out.append((1 - t) ** 2 * q0 + 2 * t * (1 - t) * p + t * t * q1)
  out.append(P[-1])
  return out


def sweep(B: Builder, material: str, pts, r, n: int = 8, frame=None, caps: bool = True) -> None:
  """One continuous tube along a polyline (shared rings at the joints, so bends shade smoothly)."""
  P = np.asarray(pts, float)
  k = len(P)
  if k < 2:
    return
  rr = np.full(k, float(r)) if np.isscalar(r) else np.asarray(r, float)
  T = np.zeros_like(P)
  T[0], T[-1] = _unit(P[1] - P[0]), _unit(P[-1] - P[-2])
  for i in range(1, k - 1):
    T[i] = _unit(_unit(P[i + 1] - P[i]) + _unit(P[i] - P[i - 1]))
  ref = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
  e1 = _unit(np.cross(T[0], ref))
  vs, fs = [], []
  for i in range(k):
    if i > 0:
      e1 = _unit(e1 - np.dot(e1, T[i]) * T[i])
    e2 = np.cross(T[i], e1)
    for j in range(n):
      a = 2 * math.pi * j / n
      vs.append(P[i] + rr[i] * (math.cos(a) * e1 + math.sin(a) * e2))
  for i in range(k - 1):
    for j in range(n):
      j2 = (j + 1) % n
      fs.append((i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j))
  if caps:
    fs.append(tuple(reversed(range(n))))
    fs.append(tuple(range((k - 1) * n, k * n)))
  B.add(material, vs, fs, frame)


def pipe(B: Builder, material: str, pts, r: float, n: int = 8, frame=None, bend: float = 0.08, seg: int = 3) -> None:
  sweep(B, material, fillet(pts, bend, seg), r, n, frame)


def _ico():
  bm = bmesh.new()
  bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
  v = np.array([p.co[:] for p in bm.verts])
  f = [tuple(x.index for x in fc.verts) for fc in bm.faces]
  bm.free()
  return v, f


_ICO_V, _ICO_F = _ico()


class Acc:
  """Accumulates geometry per material so a whole plant / assembly goes to the Builder in one call."""

  def __init__(self) -> None:
    self.d: dict[str, list] = {}

  def add(self, material: str, verts, faces, two: bool = False) -> None:
    b = self.d.setdefault(material, [[], [], 0])
    v = np.asarray(verts, float).reshape(-1, 3)
    off = b[2]
    b[0].append(v)
    b[1].extend(tuple(i + off for i in f) for f in faces)
    b[2] += len(v)
    if two:      # back side on its own vertices so both sides get clean normals
      off = b[2]
      b[0].append(v)
      b[1].extend(tuple(i + off for i in reversed(f)) for f in faces)
      b[2] += len(v)

  def blob(self, material: str, c, r: float, scale=(1.0, 1.0, 1.0), rot=None) -> None:
    v = _ICO_V * (r * np.asarray(scale, float))
    if rot is not None:
      v = v @ np.asarray(rot, float).T
    self.add(material, v + np.asarray(c, float), _ICO_F)

  def flush(self, B: Builder, frame=None) -> None:
    for m, (vl, fl, _) in self.d.items():
      B.add(m, np.vstack(vl), fl, frame)
    self.d.clear()


_LEAF_F = [(0, 3, 2), (0, 2, 1), (3, 6, 5, 2), (2, 5, 4, 1)]


def leaf(acc: Acc, material: str, base, ang: float, length: float, width: float, e0: float, e1: float,
         tip: float = 0.55, cup: float = 0.3, rng=None, ruffle: float = 0.0, roll: float = 0.0) -> None:
  """A cupped, curled leaf card: 7 verts per side. e0 / e1 = elevation (rad) of the inner / outer half."""
  b = np.asarray(base, float)
  d = np.array([math.cos(ang), math.sin(ang), 0.0])
  s = np.array([-d[1], d[0], 0.0])
  z = np.array([0.0, 0.0, 1.0])
  d0 = d * math.cos(e0) + z * math.sin(e0)
  d1 = d * math.cos(e1) + z * math.sin(e1)
  up0 = _unit(np.cross(d0, s)); up1 = _unit(np.cross(d1, s))
  p1 = b + 0.55 * length * d0
  p2 = p1 + 0.45 * length * d1
  w = 0.5 * width
  j = (lambda: rng.uniform(-ruffle, ruffle) * width) if (rng is not None and ruffle > 0) else (lambda: 0.0)
  tl = roll * w
  vs = [b,
        p1 + s * w + up0 * (cup * w + j() + tl), p1 - up0 * 0.04 * width, p1 - s * w + up0 * (cup * w + j() - tl),
        p2 - d1 * 0.20 * length + s * w * tip + up1 * (cup * w * tip + j() + tl), p2, p2 - d1 * 0.20 * length - s * w * tip + up1 * (cup * w * tip + j() - tl)]
  acc.add(material, vs, _LEAF_F, two=True)


def star(acc: Acc, material: str, c, r: float, n: int = 5, droop: float = 0.3, ang0: float = 0.0, two: bool = True) -> None:
  """Flat little calyx / flower: n pointed sepals around c (double-sided)."""
  c = np.asarray(c, float)
  vs, fs = [c], []
  for k in range(n):
    a = ang0 + 2 * math.pi * k / n
    a2 = a + math.pi / n
    vs.append(c + np.array([r * math.cos(a), r * math.sin(a), -droop * r]))
    vs.append(c + np.array([0.42 * r * math.cos(a2), 0.42 * r * math.sin(a2), 0.0]))
  m = 2 * n
  for k in range(m):
    fs.append((0, 1 + k, 1 + (k + 1) % m))
  acc.add(material, vs, fs, two=two)


def hazard(B: Builder, f: Frame, p0, p1, width: float, z: float = 0.012, pitch: float = 0.22) -> None:
  """Yellow/black diagonal hazard band lying on the floor between two local points."""
  a = np.array([p0[0], p0[1]], float); b = np.array([p1[0], p1[1]], float)
  ln = np.linalg.norm(b - a)
  d = (b - a) / ln
  n = np.array([-d[1], d[0]])
  h = width / 2

  def q(pt, zz):
    return (pt[0], pt[1], zz)
  B.add(YELLOW, [q(a - n * h, z), q(b - n * h, z), q(b + n * h, z), q(a + n * h, z)], [(0, 1, 2, 3)], f)
  k = 0
  while (k + 0.5) * pitch + width * 0.8 <= ln + 1e-6:
    s0 = a + d * (k * pitch)
    B.add(BLACK, [q(s0 - n * h, z + 0.0015), q(s0 + d * pitch * 0.5 - n * h, z + 0.0015),
                  q(s0 + d * (pitch * 0.5 + width * 0.8) + n * h, z + 0.0015), q(s0 + d * width * 0.8 + n * h, z + 0.0015)], [(0, 1, 2, 3)], f)
    k += 1


def foot(B: Builder, f: Frame, u: float, v: float, h: float = 0.05, r: float = 0.036) -> None:
  """Levelling foot: pad, swivel and threaded stem up to height h."""
  B.lathe(GALV, f.pt(u, v, 0.0), [(0.0, 0.0), (r, 0.0), (r, 0.008), (0.45 * r, 0.02), (0.012, 0.022), (0.012, h)], n=8)


def base_plate(B: Builder, f: Frame, u: float, v: float, size: float = 0.16, t: float = 0.012, yaw: float = 0.0, material: str = GALV) -> None:
  """Anchor plate with four bolt heads."""
  B.box(material, (u, v, t / 2), (size, size, t), frame=f, yaw=yaw)
  c, s = math.cos(yaw), math.sin(yaw)
  o = size / 2 - 0.028
  for a, b in ((-o, -o), (o, -o), (o, o), (-o, o)):
    B.cyl(DARK, (u + c * a - s * b, v + s * a + c * b, t), 0.011, 0.01, n=6, frame=f)


def post(B: Builder, f: Frame, u: float, v: float, z0: float, z1: float, t: float = 0.06, material: str = ALU, slots=(0, 1, 2, 3)) -> None:
  """Aluminium extrusion upright with dark T-slots on the chosen faces (0:+u 1:-u 2:+v 3:-v)."""
  B.box(material, (u, v, (z0 + z1) / 2), (t, t, z1 - z0), frame=f)
  h, w, e = t / 2 + 0.0012, 0.0045, 0.01
  for k in slots:
    if k < 2:
      su = 1 if k == 0 else -1
      vs = [(u + su * h, v - w * su, z0 + e), (u + su * h, v + w * su, z0 + e), (u + su * h, v + w * su, z1 - e), (u + su * h, v - w * su, z1 - e)]
    else:
      sv = 1 if k == 2 else -1
      vs = [(u + w * sv, v + sv * h, z0 + e), (u - w * sv, v + sv * h, z0 + e), (u - w * sv, v + sv * h, z1 - e), (u + w * sv, v + sv * h, z1 - e)]
    B.add(BLACK, vs, [(0, 1, 2, 3)], f)


def led_bar(B: Builder, f: Frame, c, length: float, along: str = "v", led: str = LED_W, w: float = 0.06, fins: int = 3) -> None:
  """Linear grow light: extruded housing, heat-sink fins on top, emissive diffuser below, end caps.
  c = centre of the diffuser face (the light-emitting underside)."""
  u, v, z = c

  def bx(m, du, dv, dz, su, sv, sz):
    if along == "v":
      B.box(m, (u + du, v + dv, z + dz), (su, sv, sz), frame=f)
    else:
      B.box(m, (u + dv, v + du, z + dz), (sv, su, sz), frame=f)
  bx(ALU, 0, 0, 0.013, w, length, 0.020)
  bx(led, 0, 0, 0.0, w - 0.016, length - 0.04, 0.006)
  for k in range(fins):
    bx(ALU, (k - (fins - 1) / 2) * (w - 0.012) / max(1, fins - 1), 0, 0.030, 0.004, length - 0.02, 0.014)
  for sg in (-1, 1):
    bx(DARK, 0, sg * (length / 2 + 0.006), 0.014, w + 0.004, 0.012, 0.030)


def bump_rail(B: Builder, f: Frame, p0, p1, h: float = 0.32, r: float = 0.03) -> None:
  """Floor-mounted yellow guard hoop between two local points, with anchor plates and black bands."""
  a = np.array([p0[0], p0[1], 0.0]); b = np.array([p1[0], p1[1], 0.0])
  z = np.array([0, 0, h])
  pipe(B, YELLOW, [f.pt(*a), f.pt(*(a + z)), f.pt(*(b + z)), f.pt(*b)], r, n=8, bend=0.10, seg=3)
  yaw = math.atan2(b[1] - a[1], b[0] - a[0])
  for p in (a, b):
    B.box(YELLOW, (p[0], p[1], 0.005), (0.14, 0.14, 0.01), frame=f, yaw=yaw)
    B.cyl(BLACK, (p[0], p[1], 0.07), r + 0.003, 0.06, n=8, frame=f)


def sign_plate(B: Builder, f: Frame, text: str, z: float, w: float, h: float, th: float, bg: str = SIGN_BG, fg: str = SIGN_TXT,
               accent: str | None = None, t: float = 0.02) -> None:
  """Small placard at the frame origin facing local -v, with optional accent strip."""
  cbox(B, bg, (0, t / 2, z), (w, t, h), frame=f, bev=0.004)
  if accent:
    B.box(accent, (0, -0.002, z - h / 2 + 0.012), (w - 0.02, 0.004, 0.012), frame=f)
  B.text(fg, text, f.sub(0, -0.003), th, z=z - th * 0.38)
def ball(B: Builder, material: str, c, r: float, n: int = 6, frame=None, sy: float = 1.0) -> None:
  B.lathe(material, c, [(0.0, -r * sy), (0.72 * r, -0.70 * r * sy), (r, 0.0), (0.72 * r, 0.70 * r * sy), (0.0, r * sy)], n=n, frame=frame)



# ----------------------------------------------------------------------------
# Plants
# ----------------------------------------------------------------------------
LETTUCE_KINDS = (
    # outer, mid, heart, cup height factor, ruffle
    (LF_G, LF_L, LF_Y, 1.0, 0.10),      # butterhead
    (LF_L, LF_L, LF_Y, 1.1, 0.22),      # batavia (light, frilly)
    (LF_RD, LF_R, LF_G, 1.0, 0.24),     # lollo rosso
    (LF_D, LF_G, LF_L, 1.4, 0.06),      # romaine (darker, taller)
)


_SCALLOP = {2: (0.0, 1.0), 3: (0.0, 0.85, 0.85), 4: (0.0, 0.8, 1.0, 0.8), 5: (0.0, 0.7, 0.95, 0.95, 0.7)}


def shell(acc: Acc, material: str, c, lobes: int, r1, z1, r2: float, z2: float, rng, ruffle: float = 0.1, per: int = 4,
          notch: float = 0.3) -> None:
  """One whorl of leaves as a continuous scalloped, ruffled bowl (double-sided, smooth shaded).

  lobes = number of leaves; `per` rim points per leaf (the first of each is the notch between two leaves).
  r1/z1 = optional middle ring (None for a simple cone), r2/z2 = rim.
  """
  c = np.asarray(c, float)
  n = lobes * per
  a0 = rng.uniform(0, 6.28)
  vs = [c]
  tilt = rng.uniform(-0.10, 0.10, 2)
  sc = _SCALLOP[per]
  lsz = 1 + rng.uniform(-0.15, 0.15, lobes)          # each leaf a little bigger / smaller
  rings = ([(r1, z1, 0.35)] if r1 is not None else []) + [(r2, z2, 1.0)]
  for (r, z, amt) in rings:
    for k in range(n):
      a = a0 + 2 * math.pi * k / n
      s = sc[k % per]
      lob = (1.0 - notch * amt * (1 - s)) * (1 + amt * (lsz[k // per] - 1) * s)
      rr = r * lob
      x, y = rr * math.cos(a), rr * math.sin(a)
      zz = z * (1 - 0.35 * amt * (1 - s)) + amt * z * rng.uniform(-ruffle, ruffle) * 1.5 + tilt[0] * x + tilt[1] * y
      vs.append(c + (x, y, zz))
  fs = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)]
  if r1 is not None:
    fs += [(1 + k, 1 + n + k, 1 + n + (k + 1) % n, 1 + (k + 1) % n) for k in range(n)]
  acc.add(material, vs, fs, two=True)


def bud(acc: Acc, material: str, c, r: float, h: float, rng, n: int = 10) -> None:
  """Closed heart of a lettuce head (single-sided solid)."""
  c = np.asarray(c, float)
  a0 = rng.uniform(0, 6.28)
  vs = [c] + [c + (r * math.cos(a0 + 2 * math.pi * k / n), r * math.sin(a0 + 2 * math.pi * k / n), 0.55 * h) for k in range(n)] + [c + (0, 0, h)]
  fs = [(0, 1 + (k + 1) % n, 1 + k) for k in range(n)] + [(n + 1, 1 + k, 1 + (k + 1) % n) for k in range(n)]
  acc.add(material, vs, fs)


def lettuce(acc: Acc, base, r: float, rng, kind: int = 0, stage: int = 3) -> None:
  """Lettuce head from nested leaf whorls. stage 0 (just transplanted) .. 3 (ready to harvest)."""
  m_out, m_mid, m_in, hf, ruf = LETTUCE_KINDS[kind % 4]
  b = np.asarray(base, float)
  if stage == 0:
    shell(acc, m_mid, b, 4, None, None, r, 0.5 * r * hf, rng, ruf, per=3, notch=0.55)
    return
  shell(acc, m_out, b, 5 if stage > 2 else 4, 0.60 * r, 0.16 * r * hf, r, 0.22 * r * hf, rng, ruf, per=4, notch=0.34)
  if stage >= 2:
    shell(acc, m_mid, b + (0, 0, 0.012), 4, None, None, 0.70 * r, 0.62 * r * hf, rng, ruf, per=3, notch=0.3)
  if stage >= 3:
    shell(acc, m_in, b + (0, 0, 0.02), 3, None, None, 0.42 * r, 0.80 * r * hf, rng, ruf * 0.6, per=3, notch=0.3)
    bud(acc, m_in, b + (0, 0, 0.02), 0.20 * r, 0.80 * r * hf, rng)
  else:
    bud(acc, m_in, b + (0, 0, 0.015), 0.22 * r, 0.5 * r * hf, rng)


def seedling(acc: Acc, base, s: float, rng, material: str = LF_L, n: int = 2) -> None:  # 14 verts per leaf
  """Young plug plant: n small leaves on short petioles."""
  b = np.asarray(base, float)
  a0 = rng.uniform(0, 6.28)
  for k in range(n):
    a = a0 + 2 * math.pi * k / n + rng.uniform(-0.3, 0.3)
    leaf(acc, material, b, a, s * rng.uniform(0.85, 1.2), s * 0.62, 0.9 + rng.uniform(-0.2, 0.2), 0.05 + rng.uniform(-0.3, 0.3), tip=0.5, cup=0.2)


# ----------------------------------------------------------------------------
# 3 GROW: vertical racks, shuttle aisles, carousel plinths
# ----------------------------------------------------------------------------
def grow_rack(B: Builder, f: Frame, rng, crop0: int = 0, aisle: int = 1, label: str = "A") -> None:
  """Six-tier flood-tray rack. Local u = depth, v = length. `aisle` = sign of the u side the shuttle serves."""
  Ln, D, T, P, Z0 = L.RACK_LEN, L.RACK_DEPTH, L.RACK_TIERS, L.RACK_PITCH, L.RACK_BASE_Z
  H = L.RACK_HEIGHT
  vs_posts = np.linspace(-Ln / 2, Ln / 2, 4)
  # uprights on levelling feet, top frame
  for sv in vs_posts:
    for su in (-D / 2, D / 2):
      foot(B, f, su, sv, 0.05)
      post(B, f, su, sv, 0.05, H, 0.06, slots=(0 if su > 0 else 1, 2, 3))
      B.box(GALV, (su, sv, 0.056), (0.10, 0.10, 0.012), frame=f)
    B.box(ALU, (0, sv, H - 0.03), (D - 0.06, 0.06, 0.06), frame=f)
  for su in (-D / 2, D / 2):
    B.box(ALU, (su, 0, H + 0.02), (0.06, Ln + 0.06, 0.04), frame=f)
  # diagonal bracing on the closed side (outer two bays; the first bay stays clear for tanks parked beside it)
  ub = -aisle * (D / 2 + 0.036)
  for (va, vb) in ((vs_posts[1], vs_posts[2]), (vs_posts[2], vs_posts[3])):
    for (z0, z1) in ((0.25, H - 0.2), (H - 0.2, 0.25)):
      B.tube(GALV, f.pt(ub, va, z0), f.pt(ub, vb, z1), 0.009, n=4)
  # wire cable tray along the top, feeding the LED drivers at the Loop end
  zt = H + 0.045
  for du in (-0.09, 0.09):
    B.box(GALV, (du, 0, zt + 0.03), (0.006, Ln - 0.2, 0.06), frame=f)
  B.box(GALV, (0, 0, zt), (0.186, Ln - 0.2, 0.004), frame=f)
  for k, du in enumerate((-0.04, 0.0, 0.045)):
    B.tube((BLACK, DARK, BLACK)[k], f.pt(du, -Ln / 2 - 0.02, zt + 0.014), f.pt(du, Ln / 2 - 0.2, zt + 0.014), 0.010, n=5)
  pipe(B, BLACK, [f.pt(0.0, -Ln / 2 - 0.02, zt + 0.014), f.pt(0.0, -Ln / 2 - 0.075, zt + 0.014), f.pt(-aisle * (D / 2 - 0.075), -Ln / 2 - 0.075, zt - 0.10),
                  f.pt(-aisle * (D / 2 - 0.075), -Ln / 2 - 0.075, Z0 + 0.25)], 0.011, n=5, bend=0.05, seg=2)
  # nutrient riser (blue) + drain stack (grey) on the Loop end
  ur, ud, ve = 0.34 * aisle, -0.34 * aisle, -Ln / 2 - 0.13
  B.tube(PVC_B, f.pt(ur, ve, 0.02), f.pt(ur, ve, Z0 + (T - 1) * P + 0.16), 0.028, n=8)
  B.tube(PVC_G, f.pt(ud, ve, 0.02), f.pt(ud, ve, Z0 + (T - 1) * P - 0.02), 0.036, n=8)
  for (uu, m) in ((ur, PVC_B), (ud, PVC_G)):
    B.cyl(m, f.pt(uu, ve, 0.0), 0.055, 0.03, n=8)
  for t in range(T):
    z = Z0 + t * P
    # tier beams + cross supports
    for su in (-D / 2, D / 2):
      B.box(GALV, (su, 0, z - 0.055), (0.035, Ln - 0.06, 0.04), frame=f)
    for sv in vs_posts:
      B.box(GALV, (0, sv, z - 0.055), (D - 0.06, 0.03, 0.03), frame=f)
    # flood tray: base, lips, dark channel floor with drainage ribs
    tw, tl = D - 0.05, Ln - 0.05
    B.box(TRAY, (0, 0, z - 0.027), (tw, tl, 0.016), frame=f)
    for su in (-1, 1):
      B.box(TRAY, (su * (tw / 2 - 0.007), 0, z + 0.004), (0.014, tl, 0.062), frame=f)
      B.box(TRAY, (0, su * (tl / 2 - 0.007), z + 0.004), (tw - 0.028, 0.014, 0.062), frame=f)
    B.add(TRAY_K, [(-tw / 2 + 0.014, -tl / 2 + 0.014, z + 0.012), (tw / 2 - 0.014, -tl / 2 + 0.014, z + 0.012),
                   (tw / 2 - 0.014, tl / 2 - 0.014, z + 0.012), (-tw / 2 + 0.014, tl / 2 - 0.014, z + 0.012)], [(0, 1, 2, 3)], f)
    for du in (-0.37, -0.06, 0.06, 0.37):
      B.box(TRAY, (du, 0, z + 0.016), (0.014, tl - 0.06, 0.008), frame=f)
    # feed stub + valve, drain spout
    B.tube(PVC_B, f.pt(ur, ve, z + 0.07), f.pt(ur, -Ln / 2 + 0.03, z + 0.07), 0.013, n=6)
    B.box(RED, (ur, ve + 0.055, z + 0.092), (0.012, 0.05, 0.014), frame=f)
    B.tube(PVC_G, f.pt(ud, ve, z - 0.05), f.pt(ud, -Ln / 2 + 0.05, z - 0.036), 0.018, n=6)
    # drip line along the closed side lip
    B.tube(BLACK, f.pt(-aisle * (tw / 2 - 0.03), -Ln / 2 + 0.03, z + 0.045), f.pt(-aisle * (tw / 2 - 0.03), Ln / 2 - 0.05, z + 0.045), 0.007, n=4)
    # LED bars under the tier above + driver box with status light
    led = LED_M if t % 2 == 0 else LED_W
    for su in (-0.22, 0.22):
      led_bar(B, f, (su, 0, z + P - 0.105), Ln - 0.30, "v", led)
    ud_box = -aisle * (D / 2 - 0.075)
    cbox(B, GREY, (ud_box, -Ln / 2 - 0.075, z + 0.30), (0.11, 0.05, 0.085), frame=f, bev=0.005)
    B.box(LED_GREEN, (ud_box + 0.03, -Ln / 2 - 0.101, z + 0.32), (0.012, 0.003, 0.012), frame=f)
    # crop: one variety and one growth stage per tier
    kind = (crop0 + t) % 4
    stage = (t * 3 + crop0) % 4
    rad = 0.085 + 0.03 * stage
    acc = Acc()
    for sv in np.arange(-Ln / 2 + 0.26, Ln / 2 - 0.2, 0.34):
      for su in (-0.21, 0.21):
        pu, pv = su + rng.uniform(-0.012, 0.012), sv + rng.uniform(-0.02, 0.02)
        B.disk(TRAY, (pu, pv), 0.045, z + 0.0135, n=6, frame=f)
        lettuce(acc, (pu, pv, z + 0.016), rad * rng.uniform(0.9, 1.1), rng, kind, stage)
    acc.flush(B, f)
  # rack ID placard + floor bump rail on the Loop end
  sign_plate(B, f.sub(0, -Ln / 2 - 0.035, 0), f"RACK {label}", 2.02, 0.52, 0.16, 0.085, accent=zone_mat(L.ZONE_BY_KEY["grow"], "glow"), t=0.012)
  bump_rail(B, f, (-D / 2 - 0.02, -Ln / 2 - 0.42), (D / 2 + 0.02, -Ln / 2 - 0.42), h=0.30)


def build_zone_grow(B: Builder) -> None:
  B.group = "zone_grow"
  zn = L.ZONE_BY_KEY["grow"]; fz = zframe(zn); rng = np.random.default_rng(31)
  acc_m = zone_mat(zn)
  Ln, D, H = L.RACK_LEN, L.RACK_DEPTH, L.RACK_HEIGHT
  for i, (u, v) in enumerate(L.GROW_RACKS):
    ua = min(L.GROW_SHUTTLE_AISLES, key=lambda a: abs(a - u))
    grow_rack(B, fz.sub(u, v), rng, crop0=i, aisle=1 if ua > u else -1, label="ABCD"[i])
  vm = 1.2
  for ua in L.GROW_SHUTTLE_AISLES:
    # shuttle rails: flanged steel rail on sole plates, buffer stops, hazard bands at both ends
    rl = Ln + 1.6
    for du in (-0.28, 0.28):
      B.box(DARK, (ua + du, vm, 0.006), (0.10, rl, 0.012), frame=fz)
      B.box(STAINLESS, (ua + du, vm, 0.034), (0.036, rl, 0.046), frame=fz)
      for v in np.arange(vm - rl / 2 + 0.2, vm + rl / 2, 0.8):
        B.box(GALV, (ua + du, v, 0.009), (0.16, 0.11, 0.018), frame=fz)
        for sg in (-1, 1):
          B.cyl(DARK, (ua + du + sg * 0.06, v, 0.018), 0.011, 0.008, n=6, frame=fz)
      for sg in (-1, 1):
        cbox(B, YELLOW, (ua + du, vm + sg * (rl / 2 + 0.04), 0.07), (0.09, 0.08, 0.14), frame=fz, bev=0.01)
        B.box(RUBBER, (ua + du, vm + sg * (rl / 2 - 0.008), 0.09), (0.06, 0.016, 0.06), frame=fz)
    for sg in (-1, 1):
      hazard(B, fz, (ua - 0.62, vm + sg * (rl / 2 + 0.22)), (ua + 0.62, vm + sg * (rl / 2 + 0.22)), 0.14)
    # overhead tie beams joining the rack pair (clear of the shuttle mast cap)
    for sv in (-Ln / 2, 0, Ln / 2):
      B.box(ALU, (ua, vm + sv, H + 0.085), (2.1 + D + 0.06, 0.06, 0.07), frame=fz)
      for su in (-1, 1):
        for dd in (-D / 2, D / 2):
          B.box(GALV, (ua + su * 1.05 + dd, vm + sv, H + 0.045), (0.07, 0.09, 0.012), frame=fz)
  # carousel plinths (the rotating towers themselves are MuJoCo bodies)
  for (u, v) in L.GROW_CAROUSELS:
    c = fz.pt(u, v, 0.0)
    B.lathe(CONCRETE, c, [(1.00, 0.0), (1.00, 0.055), (0.975, 0.08), (0.965, 0.10), (0.0, 0.10)], n=40)
    B.lathe(acc_m, c, [(0.97, 0.10), (0.97, 0.118), (0.955, 0.122), (0.88, 0.122), (0.88, 0.10)], n=40)
    B.lathe(STAINLESS, c, [(1.004, 0.012), (1.004, 0.05)], n=40)
    for k in range(12):
      a = 2 * math.pi * (k + 0.5) / 12
      B.cyl(DARK, (c[0] + 0.925 * math.cos(a), c[1] + 0.925 * math.sin(a), 0.122), 0.012, 0.008, n=6)
    fc = Frame(c[0], c[1], 0.0)
    for k in range(36):
      B.sector(YELLOW if k % 2 == 0 else BLACK, 1.04, 1.14, k * 10, (k + 1) * 10, 0.0, 0.011, seg_deg=5, frame=fc)


# ----------------------------------------------------------------------------
# 4 CARE: high-wire vine house
# ----------------------------------------------------------------------------
def prism(B: Builder, material: str, profile, v0: float, v1: float, frame=None) -> None:
  """Extrudes a convex (u, z) profile along local v."""
  n = len(profile)
  vs = [(u, v0, z) for u, z in profile] + [(u, v1, z) for u, z in profile]
  fs = [tuple(range(n)), tuple(range(n, 2 * n))] + [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
  B.add(material, vs, _orient(vs, fs), frame)


def _tomato_leaf(acc: Acc, node, ang: float, s: float, rng) -> None:
  d = np.array([math.cos(ang), math.sin(ang), 0.0])
  droop = rng.uniform(-0.5, -0.1)
  tipp = node + d * 0.30 * s + (0, 0, 0.02 * s)
  m = LF_V if rng.random() < 0.6 else LF_V2
  acc.add(STEM, [node + (0, 0, 0.006), node - (0, 0, 0.006), tipp], [(0, 1, 2)], two=True)
  leaf(acc, m, tipp, ang, 0.30 * s, 0.17 * s, droop + 0.25, droop - 0.35, tip=0.35, cup=0.25, rng=rng, ruffle=0.08)
  for t, sc in ((0.50, 1.0), (0.22, 0.8)):
    for sg in (-1, 1):
      leaf(acc, m, node + d * 0.30 * t * s * 2 + (0, 0, 0.012 * s), ang + sg * 1.1, 0.22 * s * sc, 0.12 * s * sc, droop + 0.2, droop - 0.4, tip=0.35, cup=0.25, rng=rng, ruffle=0.08)


def vine_plant(B: Builder, acc: Acc, f: Frame, v: float, rng, crop: str, z0: float, z1: float) -> None:
  nn = 9
  phase = rng.uniform(0, 6.28)
  pts = []
  for k in range(nn + 1):
    t = k / nn
    pts.append(np.array([0.035 * math.sin(k * 1.9 + phase) * (1 if 0 < k < nn else 0), v + 0.03 * math.sin(k * 1.1 + phase), z0 + (z1 - z0) * t]))
  sweep(B, STEM, pts, [0.012 - 0.006 * k / nn for k in range(nn + 1)], n=5, frame=f)
  B.tube(TAPE, f.pt(0.012, v + 0.01, z0), f.pt(0.0, v, z1), 0.0025, n=3, caps=False)          # support twine
  side = 1 if rng.random() < 0.5 else -1
  for k in range(1, nn):
    p = pts[k]
    side = -side
    ang = (0.0 if side > 0 else math.pi) + rng.uniform(-0.75, 0.75)
    if crop == "tomato":
      if k >= 3:
        _tomato_leaf(acc, p, ang, rng.uniform(0.9, 1.25) * (1.0 if k < nn - 1 else 0.6), rng)
      if k <= 4:                      # trusses ripen from the bottom up
        a2 = ang + math.pi + rng.uniform(-0.5, 0.5)
        d = np.array([math.cos(a2), math.sin(a2), 0.0])
        nf = 4 if k < 4 else 3
        q = [p, p + d * 0.06 + (0, 0, -0.02), p + d * 0.10 + (0, 0, -0.09), p + d * 0.10 + (0, 0, -0.09 - 0.05 * nf)]
        acc.add(STEM, [q[0], q[1], q[2], q[3], q[0] + (0.004, 0.004, 0), q[1] + (0.004, 0.004, 0), q[2] + (0.005, 0.005, 0), q[3] + (0.004, 0.004, 0)],
                [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)], two=True)
        for j in range(nf):
          rr = (0.036, 0.035, 0.033, 0.027)[k - 1] * rng.uniform(0.9, 1.08)
          sgj = 1 if j % 2 else -1
          c = q[2] + (0, 0, -0.03 - 0.05 * j) + np.array([-d[1], d[0], 0.0]) * sgj * rr * 0.95 + d * rr * (0.3 + 0.5 * (j % 3 == 1))
          ripe = (k - 1) + 0.35 * j + rng.uniform(-0.3, 0.3)
          m = F_TOMATO if ripe < 1.3 else (F_TOMATO_O if ripe < 2.1 else F_TOMATO_G)
          acc.blob(m, c, rr, (1, 1, 0.88))
          star(acc, LF_V2, c + (0, 0, rr * 0.86), rr * 0.75, 5, 0.35, rng.uniform(0, 1.2), two=False)
      if k == nn - 2:
        star(acc, FLOWER_Y, p + (0.05 * side, 0.02, 0.03), 0.028, 5, -0.3)
    elif crop == "cucumber":
      d = np.array([math.cos(ang), math.sin(ang), 0.0])
      tipp = p + d * 0.14 + (0, 0, 0.03)
      acc.add(STEM, [p + (0, 0, 0.006), p - (0, 0, 0.006), tipp], [(0, 1, 2)], two=True)
      s = rng.uniform(0.85, 1.2)
      m = LF_V if k % 3 else LF_V2
      leaf(acc, m, tipp, ang, 0.40 * s, 0.40 * s, rng.uniform(-0.1, 0.3), rng.uniform(-0.7, -0.2), tip=0.62, cup=0.22, rng=rng, ruffle=0.10)
      if 2 <= k <= 6 and k % 2 == 0:
        a2 = ang + math.pi + rng.uniform(-0.6, 0.6)
        d2 = np.array([math.cos(a2), math.sin(a2), 0.0])
        ln = rng.uniform(0.20, 0.30) * (1.0 if k < 6 else 0.6)
        top = p + d2 * 0.07 + (0, 0, -0.03)
        cp = [top, top + (0, 0, -0.03), top + (0, 0, -0.4 * ln), top + (0, 0, -0.85 * ln), top + (0, 0, -ln)]
        sweep(B, F_CUKE, [f.pt(*c) for c in cp], [0.008, 0.021, 0.024, 0.022, 0.009], n=10)
        if k == 6:
          star(acc, FLOWER_Y, cp[-1] + (0, 0, -0.004), 0.03, 5, 0.4)
    else:  # pepper
      for a3 in (ang, ang + 2.1, ang + 4.2):
        s = rng.uniform(0.8, 1.15)
        leaf(acc, LF_V2 if k % 2 else LF_V, p, a3, 0.30 * s, 0.14 * s, rng.uniform(0.0, 0.5), rng.uniform(-0.6, -0.1), tip=0.3, cup=0.22, rng=rng, ruffle=0.06)
      if 2 <= k <= 6 and (k % 2 == 0 or rng.random() < 0.35):
        a2 = ang + math.pi + rng.uniform(-0.6, 0.6)
        c = p + np.array([math.cos(a2), math.sin(a2), 0.0]) * 0.075 + (0, 0, -0.085)
        m = (F_PEPPER_R, F_PEPPER, F_PEPPER, F_PEPPER_G)[min(3, (k // 2 + int(rng.integers(0, 2))) % 4)]
        acc.blob(m, c, 0.043, (1.0, 0.92, 1.35))
        star(acc, LF_V2, c + (0, 0, 0.052), 0.03, 5, 0.25, two=False)
        acc.add(STEM, [p, c + (0, 0, 0.055), c + (0.006, 0.006, 0.055)], [(0, 1, 2)], two=True)
      if k == nn - 2:
        star(acc, FLOWER_W, p + (0.05 * side, 0.02, 0.02), 0.024, 5, -0.2)


def vine_row(B: Builder, f: Frame, rng, crop: str, row_no: int) -> None:
  v0, v1, zw, zg = L.VINE_V0, L.VINE_V1, L.VINE_WIRE_Z, L.VINE_GUTTER_Z
  ln = v1 - v0
  # hanging gutter (folded steel profile) on galvanised stands
  prism(B, WHITE, [(-0.135, zg), (-0.135, zg - 0.03), (-0.09, zg - 0.115), (0.09, zg - 0.115), (0.135, zg - 0.03), (0.135, zg)], v0, v1, f)
  for su in (-1, 1):
    B.box(WHITE, (su * 0.128, (v0 + v1) / 2, zg + 0.012), (0.012, ln, 0.024), frame=f)
  for v in np.linspace(v0 + 0.25, v1 - 0.25, 5):
    B.box(GALV, (0, v, (zg - 0.115) / 2 + 0.015), (0.045, 0.045, zg - 0.145), frame=f)
    B.box(GALV, (0, v, zg - 0.122), (0.22, 0.07, 0.012), frame=f)
    B.box(GALV, (0, v, 0.035), (0.46, 0.05, 0.03), frame=f)
    for su in (-1, 1):
      foot(B, f, su * 0.20, v, 0.022, 0.03)
      B.tube(GALV, f.pt(su * 0.19, v, 0.05), f.pt(0.0, v, 0.30), 0.008, n=4)
  # drain at the outer end: end cap, downpipe, floor collar
  B.box(WHITE, (0, v0 - 0.004, zg - 0.05), (0.27, 0.008, 0.14), frame=f)
  B.box(WHITE, (0, v1 + 0.004, zg - 0.05), (0.27, 0.008, 0.14), frame=f)
  pipe(B, PVC_G, [f.pt(0, v1 - 0.06, zg - 0.11), f.pt(0, v1 - 0.06, zg - 0.22), f.pt(0, v1 + 0.10, zg - 0.30), f.pt(0, v1 + 0.10, 0.02)], 0.025, n=8, bend=0.06, seg=2)
  B.cyl(PVC_G, f.pt(0, v1 + 0.10, 0.0), 0.045, 0.04, n=8)
  # substrate slabs in white wrap + drip line
  ns = 6
  sl = (ln - 0.16) / ns
  for k in range(ns):
    vc = v0 + 0.08 + (k + 0.5) * sl
    cbox(B, SLABWRAP, (0, vc, zg + 0.04), (0.16, sl - 0.03, 0.078), frame=f, bev=0.014)
    B.box(zone_mat(L.ZONE_BY_KEY["care"]), (0, vc, zg + 0.04), (0.164, 0.10, 0.05), frame=f)
  B.tube(BLACK, f.pt(0.105, v0 + 0.05, zg + 0.035), f.pt(0.105, v1 - 0.05, zg + 0.035), 0.008, n=5)
  # crop wire + hangers from the roof truss
  B.tube(GALV, f.pt(0, v0 - 0.1, zw), f.pt(0, v1 + 0.1, zw), 0.006, n=4)
  for v in np.linspace(v0 + 0.4, v1 - 0.4, 5):
    B.tube(GALV, f.pt(0, v, zw), f.pt(0, v, 4.21), 0.004, n=3, caps=False)
  # heating pipe rails (double as the cart / trolley track) with a return bend at the outer end
  rz, rr = 0.09, 0.0255
  arc = [(0.38 * math.cos(a), v1 + 0.3 + 0.38 * math.sin(a), rz) for a in np.linspace(0, math.pi, 9)]
  pts = [(0.38, v0 - 0.3, 0.0), (0.38, v0 - 0.3, rz), (0.38, v0 - 0.1, rz)] + arc + [(-0.38, v0 - 0.1, rz), (-0.38, v0 - 0.3, rz), (-0.38, v0 - 0.3, 0.0)]
  P = fillet([f.pt(*p) for p in pts[:3]], 0.06, 2)[:-1] + [f.pt(*p) for p in arc] + fillet([f.pt(*p) for p in pts[-3:]], 0.06, 2)[1:]
  sweep(B, STAINLESS, P, rr, n=8)
  for su in (-1, 1):
    for v in np.arange(v0 + 0.3, v1 + 0.2, 1.24):
      B.box(GALV, (su * 0.38, v, 0.032), (0.07, 0.05, 0.064), frame=f)
    B.cyl(DARK, f.pt(su * 0.38, v0 - 0.3, 0.0), 0.045, 0.02, n=8)
  # plants
  acc = Acc()
  for v in np.arange(v0 + 0.25, v1 - 0.1, 0.46):
    cbox(B, ROCKWOOL, (0, v, zg + 0.125), (0.10, 0.10, 0.095), frame=f, bev=0.008)
    B.tube(BLACK, f.pt(0.105, v + 0.05, zg + 0.04), f.pt(0.03, v + 0.02, zg + 0.175), 0.003, n=3, caps=False)
    vine_plant(B, acc, f, float(v), rng, crop, zg + 0.17, zw)
  acc.flush(B, f)
  # row marker hanging at the Loop end
  fs = f.sub(0, v0 - 0.32)
  sign_plate(B, fs, f"ROW {row_no}  {crop.upper()}", 2.42, 0.86, 0.17, 0.085, accent=zone_mat(L.ZONE_BY_KEY["care"], "glow"), t=0.012)
  for su in (-1, 1):
    B.tube(GALV, fs.pt(su * 0.38, 0.006, 2.50), fs.pt(su * 0.38, 0.006, 4.20), 0.004, n=3, caps=False)


def build_zone_care(B: Builder) -> None:
  B.group = "zone_care"
  zn = L.ZONE_BY_KEY["care"]; fz = zframe(zn); rng = np.random.default_rng(41)
  v0, v1 = L.VINE_V0, L.VINE_V1
  for i, (u, crop) in enumerate(zip(L.VINE_ROWS_U, L.VINE_CROPS)):
    vine_row(B, fz.sub(u, 0), rng, crop, i + 1)
  # drain collectors at the outer end (one per row pair, never crossing the cart aisle)
  for sg in (-1, 1):
    ua, ub = sg * L.VINE_ROWS_U[-1], sg * L.VINE_ROWS_U[-2]
    pipe(B, PVC_G, [fz.pt(ua, v1 + 0.10, 0.05), fz.pt(ua, v1 + 0.86, 0.05), fz.pt(ub, v1 + 0.86, 0.05), fz.pt(ub, v1 + 0.10, 0.05)], 0.035, n=8, bend=0.12, seg=3)
    B.cyl(DARK, fz.pt(0.5 * (ua + ub), v1 + 0.86, 0.0), 0.11, 0.10, n=10)
  # roof truss: portal posts on base plates, ring beams, cross beams with knee braces, top-light fixtures
  vm, sx, sy, zt = 0.5 * (v0 + v1), 8.6, v1 - v0 + 0.6, 4.25
  for su in (-1, 1):
    for v in (vm - sy / 2, vm, vm + sy / 2):
      base_plate(B, fz, su * sx / 2, v, 0.22, yaw=0.0)
      cbox(B, WHITE, (su * sx / 2, v, zt / 2), (0.10, 0.10, zt), frame=fz, bev=0.008)
      B.tube(WHITE, fz.pt(su * sx / 2, v, zt - 0.7), fz.pt(su * (sx / 2 - 0.7), v, zt - 0.03), 0.022, n=6)
    B.box(WHITE, (su * sx / 2, vm, zt + 0.02), (0.10, sy + 0.10, 0.14), frame=fz)
  for v in list(np.linspace(v0 + 0.4, v1 - 0.4, 5)) + [vm - sy / 2, vm + sy / 2]:
    B.box(WHITE, (0, v, zt + 0.02), (sx, 0.06, 0.12), frame=fz)
  B.box(GALV, (-sx / 2 + 0.25, vm, zt + 0.10), (0.20, sy, 0.012), frame=fz)        # cable tray
  for sv in (-1, 1):
    B.box(GALV, (-sx / 2 + 0.25 + sv * 0.10, vm, zt + 0.13), (0.006, sy, 0.05), frame=fz)
  B.tube(BLACK, fz.pt(-sx / 2 + 0.25, vm - sy / 2, zt + 0.118), fz.pt(-sx / 2 + 0.25, vm + sy / 2, zt + 0.118), 0.012, n=5)
  for v in np.linspace(v0 + 0.4, v1 - 0.4, 5):
    for u in (-2.2, 0.0, 2.2):
      cbox(B, DARK, (u, v, zt - 0.115), (0.96, 0.17, 0.05), frame=fz, bev=0.01)
      B.box(LED_W, (u, v, zt - 0.142), (0.90, 0.12, 0.008), frame=fz)
      for dv in (-0.05, 0.0, 0.05):
        B.box(ALU, (u, v + dv, zt - 0.08), (0.9, 0.006, 0.022), frame=fz)
      for du in (-0.36, 0.36):
        B.tube(GALV, fz.pt(u + du, v, zt - 0.09), fz.pt(u + du, v, zt - 0.03), 0.005, n=4, caps=False)
  # bumblebee hives on stands at the Loop-side corners
  for u in (-4.15, 4.15):
    fh = fz.sub(u, -2.2)
    base_plate(B, fh, 0, 0, 0.18)
    B.box(GALV, (0, 0, 0.21), (0.045, 0.045, 0.42), frame=fh)
    B.box(GALV, (0, 0, 0.425), (0.38, 0.46, 0.012), frame=fh)
    cbox(B, CARD, (0, 0, 0.56), (0.34, 0.42, 0.26), frame=fh, bev=0.008)
    cbox(B, YELLOW, (0, 0, 0.705), (0.37, 0.45, 0.04), frame=fh, bev=0.008)
    B.box(BLACK, (0, -0.211, 0.49), (0.05, 0.004, 0.022), frame=fh)
    B.box(WHITE, (0, -0.2115, 0.60), (0.18, 0.003, 0.09), frame=fh)
    B.text(DARK, "BOMBUS", fh.sub(0, -0.2135), 0.035, z=0.59, depth=0.002)


def sprout(acc: Acc, base, s: float, rng, material: str = LF_L) -> None:
  """Cotyledon pair: two tiny double-sided blades."""
  b = np.asarray(base, float)
  a = rng.uniform(0, 3.14)
  d = np.array([math.cos(a), math.sin(a), 0.0]); n = np.array([-d[1], d[0], 0.0])
  top = b + (0, 0, 0.7 * s)
  vs = [top]
  for sg in (-1, 1):
    vs += [top + sg * d * 0.5 * s + n * 0.22 * s + (0, 0, 0.18 * s), top + sg * d * s + (0, 0, 0.1 * s), top + sg * d * 0.5 * s - n * 0.22 * s + (0, 0, 0.18 * s)]
  acc.add(material, vs, [(0, 1, 2, 3), (0, 6, 5, 4)], two=True)


def plug_tray(B: Builder, acc: Acc, f: Frame, c, su: float, sv: float, nu: int, nv: int, rng, age: float) -> None:
  """Black propagation tray with substrate and a grid of young plants. age 0 (just sprouted) .. 1."""
  u, v, z = c
  B.box(TRAY_K, (u, v, z + 0.02), (su, sv, 0.04), frame=f)
  B.add(SOIL, [(u - su / 2 + 0.012, v - sv / 2 + 0.012, z + 0.0405), (u + su / 2 - 0.012, v - sv / 2 + 0.012, z + 0.0405),
               (u + su / 2 - 0.012, v + sv / 2 - 0.012, z + 0.0405), (u - su / 2 + 0.012, v + sv / 2 - 0.012, z + 0.0405)], [(0, 1, 2, 3)], f)
  for i in range(nu):
    for j in range(nv):
      p = (u - su / 2 + (i + 0.5) * su / nu + rng.uniform(-0.006, 0.006), v - sv / 2 + (j + 0.5) * sv / nv + rng.uniform(-0.006, 0.006), z + 0.041)
      if age < 0.3:
        sprout(acc, p, 0.034 + 0.04 * age, rng, LF_Y if age < 0.08 else LF_L)
      else:
        seedling(acc, p, 0.04 + 0.07 * age, rng, LF_L if age < 0.65 else LF_G, n=2 if age < 0.8 else 3)


# ----------------------------------------------------------------------------
# 1 SEED: vault, germination chambers, sowing line
# ----------------------------------------------------------------------------
def germination_chamber(B: Builder, fc: Frame, rng, glow: str, no: int) -> None:
  W, Dp, H = 1.15, 0.85, 2.40
  yb, yf = 0.05 + Dp / 2, 0.05 - Dp / 2                       # back / front planes (front faces -v)
  # insulated carcass: plinth with vent grille + kick plate, side walls, back, roof with control fascia
  cbox(B, WHITE, (0, 0.05, 0.15), (W, Dp, 0.30), frame=fc, bev=0.012)
  B.box(TREAD, (0, yf - 0.004, 0.10), (W - 0.06, 0.008, 0.16), frame=fc)
  for k in range(6):
    B.box(BLACK, (-0.3 + 0.12 * k, yf - 0.003, 0.235), (0.085, 0.006, 0.022), frame=fc)
  for su in (-1, 1):
    cbox(B, WHITE, (su * (W / 2 - 0.03), 0.05, 1.29), (0.06, Dp, 1.98), frame=fc, bev=0.008)
    foot(B, fc, su * (W / 2 - 0.08), yf + 0.08, 0.0, 0.04); foot(B, fc, su * (W / 2 - 0.08), yb - 0.08, 0.0, 0.04)
  cbox(B, WHITE, (0, yb - 0.03, 1.29), (W - 0.12, 0.06, 1.98), frame=fc, bev=0.006)
  cbox(B, WHITE, (0, 0.05, 2.34), (W, Dp, 0.12), frame=fc, bev=0.012)
  B.box(DARK, (0, yb - 0.062, 1.29), (W - 0.12, 0.004, 1.98), frame=fc)
  B.box(DARK, (0, yf - 0.006, 2.34), (W - 0.10, 0.012, 0.085), frame=fc)
  B.box(SCREEN, (-0.30, yf - 0.013, 2.34), (0.30, 0.004, 0.06), frame=fc)
  B.text(UI_G, ("24.0 C  95%", "23.5 C  92%", "25.0 C  96%")[no % 3], fc.sub(-0.30, yf - 0.016), 0.03, z=2.328, depth=0.002)
  B.box(glow, (0.22, yf - 0.013, 2.34), (0.42, 0.004, 0.014), frame=fc)
  B.cyl(RED, fc.pt(0.50, yf - 0.012, 2.325), 0.016, 0.03, n=8)
  # shelves: wire deck, tray, sprouts, LED strip under the shelf above
  acc = Acc()
  for s in range(6):
    z = 0.40 + s * 0.305
    B.box(GALV, (0, 0.05, z), (W - 0.12, Dp - 0.14, 0.012), frame=fc)
    plug_tray(B, acc, fc, (-0.26, 0.02, z + 0.006), 0.48, 0.56, 5, 3, rng, 0.04 * ((s + no) % 4))
    plug_tray(B, acc, fc, (0.26, 0.02, z + 0.006), 0.48, 0.56, 5, 3, rng, 0.04 * ((s + no + 2) % 4))
    B.box(LED_M, (0, 0.0, z + 0.286), (W - 0.2, 0.03, 0.008), frame=fc)
  for su in (-1, 1):
    B.box(LED_M, (su * (W / 2 - 0.085), yb - 0.07, 1.29), (0.02, 0.008, 1.8), frame=fc)
  acc.flush(B, fc)
  # glazed door: aluminium frame, glass, pull handle, hinges
  z0, z1, yd = 0.32, 2.26, yf - 0.012
  for su in (-1, 1):
    B.box(ALU, (su * (W / 2 - 0.045), yd, (z0 + z1) / 2), (0.05, 0.03, z1 - z0), frame=fc)
  for zz in (z0 + 0.025, z1 - 0.025):
    B.box(ALU, (0, yd, zz), (W - 0.14, 0.03, 0.05), frame=fc)
  B.add(GLASS, [(-W / 2 + 0.07, yd, z0 + 0.05), (W / 2 - 0.07, yd, z0 + 0.05), (W / 2 - 0.07, yd, z1 - 0.05), (-W / 2 + 0.07, yd, z1 - 0.05)], [(0, 1, 2, 3)], fc, double=True)
  pipe(B, STAINLESS, [fc.pt(W / 2 - 0.045, yd - 0.015, 1.05), fc.pt(W / 2 - 0.045, yd - 0.06, 1.05), fc.pt(W / 2 - 0.045, yd - 0.06, 1.55), fc.pt(W / 2 - 0.045, yd - 0.015, 1.55)],
       0.011, n=6, bend=0.03, seg=2)
  for zz in (0.55, 2.05):
    B.cyl(DARK, fc.pt(-W / 2 + 0.012, yd - 0.012, zz - 0.05), 0.014, 0.10, n=6)


def build_zone_seed(B: Builder) -> None:
  B.group = "zone_seed"
  zn = L.ZONE_BY_KEY["seed"]; fz = zframe(zn); rng = np.random.default_rng(51)
  acc_m, glow = zone_mat(zn), zone_mat(zn, "glow")
  vglass = mat("vault_glass", (0.80, 0.90, 0.96, 0.22), specular=0.9, shininess=0.9)
  # ---- seed vault: hexagonal glass pod with drawer walls and a glowing carousel core ----
  u, v, r = L.SEED_VAULT
  fv = fz.sub(u, v)
  hexp = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in range(0, 360, 60)]
  B.poly(CONCRETE, [(1.07 * x, 1.07 * y) for x, y in hexp], 0.0, 0.07, frame=fv)
  B.poly(CONCRETE, [(1.02 * x, 1.02 * y) for x, y in hexp], 0.07, 0.18, frame=fv)
  B.poly(DARK, [(0.96 * x, 0.96 * y) for x, y in hexp], 0.18, 0.186, frame=fv)
  B.poly(acc_m, [(1.07 * x, 1.07 * y) for x, y in hexp], 3.3, 3.5, frame=fv)
  B.poly(WHITE, [(1.10 * x, 1.10 * y) for x, y in hexp], 3.5, 3.54, frame=fv)
  B.lathe(WHITE, fv.pt(0, 0, 3.54), [(1.25, 0.0), (1.25, 0.10), (0.75, 0.30), (0.30, 0.36), (0.0, 0.36)], n=24)
  B.lathe(DARK, fv.pt(0, 0, 3.54), [(1.27, 0.03), (1.27, 0.07)], n=24)
  for i in range(6):
    (x0, y0), (x1, y1) = hexp[i], hexp[(i + 1) % 6]
    a = math.atan2(y0, x0)
    cbox(B, WHITE, (x0, y0, 1.74), (0.11, 0.11, 3.12), frame=fv, bev=0.01, yaw=a)
    cbox(B, DARK, (x0, y0, 0.25), (0.15, 0.15, 0.14), frame=fv, bev=0.01, yaw=a)
    B.tube(glow, fv.pt(1.075 * x0, 1.075 * y0, 3.285), fv.pt(1.075 * x1, 1.075 * y1, 3.285), 0.016, n=4)
    if i != 4:  # door bay faces the Loop
      B.add(vglass, [(x0, y0, 0.18), (x1, y1, 0.18), (x1, y1, 3.3), (x0, y0, 3.3)], [(0, 1, 2, 3)], frame=fv, double=True)
      for zz in (1.22, 2.30):
        B.tube(ALU, fv.pt(x0, y0, zz), fv.pt(x1, y1, zz), 0.022, n=4)
      B.tube(DARK, fv.pt(x0, y0, 0.21), fv.pt(x1, y1, 0.21), 0.03, n=4)
  # door bay: header glazing, portal frame, two sliding leaves parked half open, floor track, keypad
  fd = fv.sub(0, -r * math.cos(math.radians(30)))
  hw = r * 0.5
  B.add(vglass, [(-hw, 0, 2.45), (hw, 0, 2.45), (hw, 0, 3.3), (-hw, 0, 3.3)], [(0, 1, 2, 3)], frame=fd, double=True)
  cbox(B, DARK, (0, 0, 2.42), (2 * hw - 0.1, 0.10, 0.10), frame=fd, bev=0.01)
  B.box(STAINLESS, (0, -0.03, 0.184), (2 * hw - 0.1, 0.06, 0.01), frame=fd)
  for sg in (-1, 1):
    xc = sg * (hw - 0.36)
    B.add(vglass, [(xc - 0.28, -0.035, 0.2), (xc + 0.28, -0.035, 0.2), (xc + 0.28, -0.035, 2.36), (xc - 0.28, -0.035, 2.36)], [(0, 1, 2, 3)], frame=fd, double=True)
    for dx in (-0.28, 0.28):
      B.box(ALU, (xc + dx, -0.035, 1.28), (0.035, 0.03, 2.16), frame=fd)
    B.box(ALU, (xc, -0.035, 2.345), (0.6, 0.03, 0.035), frame=fd)
    B.box(ALU, (xc, -0.035, 0.215), (0.6, 0.03, 0.035), frame=fd)
  cbox(B, DARK, (hw + 0.02, -0.12, 1.25), (0.12, 0.05, 0.20), frame=fd, bev=0.008)
  B.box(UI_C, (hw + 0.02, -0.147, 1.29), (0.08, 0.003, 0.06), frame=fd)
  sign_plate(B, fd.sub(0, -0.07), "SEED VAULT", 2.86, 2.1, 0.44, 0.26, accent=glow, t=0.03)
  # carousel core + picker mast
  B.cyl(DARK, fv.pt(0, 0, 0.18), 0.55, 3.0, n=24)
  for k in range(9):
    B.lathe(glow if k % 3 == 0 else STAINLESS, fv.pt(0, 0, 0.45 + 0.3 * k), [(0.552, 0.0), (0.60, 0.0), (0.60, 0.05), (0.552, 0.05)], n=24)
  for k in range(12):
    a = 2 * math.pi * k / 12
    B.tube(STAINLESS, fv.pt(0.575 * math.cos(a), 0.575 * math.sin(a), 0.45), fv.pt(0.575 * math.cos(a), 0.575 * math.sin(a), 2.90), 0.012, n=4)
  B.lathe(STAINLESS, fv.pt(0, 0, 3.18), [(0.62, 0.0), (0.62, 0.04), (0.2, 0.10), (0.0, 0.10)], n=24)
  post(B, fv, 0.0, -0.86, 0.186, 3.2, 0.06, slots=(0, 1, 3))
  cbox(B, YELLOW, (0.0, -0.80, 1.55), (0.20, 0.10, 0.16), frame=fv, bev=0.012)
  B.box(STAINLESS, (0.0, -0.72, 1.55), (0.14, 0.08, 0.012), frame=fv)
  B.box(LED_GREEN, (0.07, -0.853, 1.60), (0.02, 0.004, 0.02), frame=fv)
  # drawer cabinets on the three walls opposite the door
  for i in (0, 1, 2):
    a = math.radians(60 * i + 30)
    fc = fv.sub(0.78 * r * math.cos(a) * 0.98, 0.78 * r * math.sin(a) * 0.98, a + math.pi / 2)
    cbox(B, WHITE, (0, 0, 1.25), (1.5, 0.36, 2.1), frame=fc, bev=0.012)
    B.box(DARK, (0, 0, 0.19), (1.42, 0.30, 0.02), frame=fc)
    for row in range(7):
      for col in range(5):
        cx, cz = -0.58 + col * 0.29, 0.42 + row * 0.27
        hot = (row * 3 + col * 2 + i) % 7 == 0
        B.box(acc_m if hot else GREY, (cx, 0.186, cz), (0.255, 0.014, 0.225), frame=fc)
        B.add(STAINLESS, [(cx + 0.06, 0.1935, cz - 0.06), (cx - 0.06, 0.1935, cz - 0.06), (cx - 0.06, 0.20, cz - 0.045), (cx + 0.06, 0.20, cz - 0.045)], [(0, 1, 2, 3)], fc, double=True)
        B.add(TRAY, [(cx + 0.05, 0.1935, cz + 0.035), (cx - 0.05, 0.1935, cz + 0.035), (cx - 0.05, 0.1935, cz + 0.075), (cx + 0.05, 0.1935, cz + 0.075)], [(0, 1, 2, 3)], fc)
  # ---- germination chambers ----
  for k, (cu, cv) in enumerate(L.SEED_CHAMBERS):
    germination_chamber(B, fz.sub(cu, cv), rng, glow, k)
  cu, cv = L.SEED_CHAMBERS[1]
  sign_plate(B, fz.sub(cu, cv - 0.40), "GERMINATION", 2.56, 1.9, 0.26, 0.15, accent=glow, t=0.03)
  for su in (-0.8, 0.8):
    B.box(DARK, (cu + su, cv - 0.385, 2.42), (0.03, 0.03, 0.06), frame=fz)
  # ---- sowing line: stainless table with belt lane, gantry brackets, tray de-stacker, seed hopper ----
  su, sv, sl, sw, sz = L.SEED_LINE
  ft = fz.sub(su, sv)
  cbox(B, STAINLESS, (0, 0, sz - 0.02), (sl, sw, 0.04), frame=ft, bev=0.006)
  for sg in (-1, 1):
    B.box(GALV, (0, sg * (sw / 2 - 0.05), sz - 0.075), (sl - 0.1, 0.03, 0.07), frame=ft)
    B.box(GALV, (sg * (sl / 2 - 0.05), 0, sz - 0.075), (0.03, sw - 0.13, 0.07), frame=ft)
    B.box(STAINLESS, (0, sg * 0.17, sz + 0.009), (sl - 0.24, 0.012, 0.018), frame=ft)
    B.box(GALV, (0, sg * (sw / 2 - 0.08), 0.22), (sl - 0.2, 0.03, 0.03), frame=ft)
  B.box(RUBBER, (0, 0, sz + 0.001), (sl - 0.3, 0.30, 0.002), frame=ft)
  B.box(STAINLESS, (0, 0, 0.245), (sl - 0.24, sw - 0.16, 0.012), frame=ft)
  for sx in (-sl / 2 + 0.1, -sl / 6, sl / 6, sl / 2 - 0.1):
    for sy in (-sw / 2 + 0.08, sw / 2 - 0.08):
      foot(B, ft, sx, sy, 0.04)
      post(B, ft, sx, sy, 0.04, sz - 0.04, 0.05, slots=(0, 1, 2, 3))
  for ex in (-1, 1):
    for sg in (-1, 1):
      B.box(GALV, (ex * (sl / 2 - 0.03), sg * (sw / 2 + 0.05), sz - 0.006), (0.12, 0.14, 0.012), frame=ft)
      B.box(GALV, (ex * (sl / 2 - 0.03), sg * (sw / 2 + 0.006), sz - 0.07), (0.10, 0.012, 0.12), frame=ft)
  hazard(B, ft, (-sl / 2 - 0.1, -sw / 2 - 0.22), (sl / 2 + 0.1, -sw / 2 - 0.22), 0.10)
  # tray de-stacker on the vault side of the table
  fdk = ft.sub(-1.3, 1.02)
  cbox(B, DARK, (0, 0, 0.19), (0.74, 0.50, 0.34), frame=fdk, bev=0.012)
  for sx in (-1, 1):
    for sy in (-1, 1):
      foot(B, fdk, sx * 0.30, sy * 0.19, 0.02, 0.03)
      post(B, fdk, sx * 0.34, sy * 0.22, 0.36, 1.42, 0.035, slots=())
  for zz in (0.9, 1.40):
    for sy in (-1, 1):
      B.box(ALU, (0, sy * 0.22, zz), (0.68, 0.02, 0.03), frame=fdk)
    for sx in (-1, 1):
      B.box(ALU, (sx * 0.34, 0, zz), (0.02, 0.44, 0.03), frame=fdk)
  for k in range(16):
    cbox(B, TRAY_K, (rng.uniform(-0.006, 0.006), rng.uniform(-0.004, 0.004), 0.385 + k * 0.042), (0.58, 0.34, 0.034), frame=fdk, bev=0.006)
  B.add(STAINLESS, [(-0.26, -0.26, 1.02), (0.26, -0.26, 1.02), (0.26, -0.56, sz + 0.02), (-0.26, -0.56, sz + 0.02)], [(0, 1, 2, 3)], fdk, double=True)
  B.box(LED_GREEN, (0.30, -0.253, 0.30), (0.03, 0.004, 0.03), frame=fdk)
  # bulk seed hopper with vacuum line to the gantry, and the line's control cabinet
  fh = ft.sub(1.15, 1.02)
  for sx in (-1, 1):
    for sy in (-1, 1):
      foot(B, fh, sx * 0.24, sy * 0.24, 0.03, 0.03)
      B.box(GALV, (sx * 0.24, sy * 0.24, 0.52), (0.035, 0.035, 0.98), frame=fh)
    B.box(GALV, (sx * 0.24, 0, 0.30), (0.03, 0.48, 0.03), frame=fh)
    B.box(GALV, (0, sx * 0.24, 0.30), (0.48, 0.03, 0.03), frame=fh)
  hv = [(-0.07, -0.07, 0.55), (0.07, -0.07, 0.55), (0.07, 0.07, 0.55), (-0.07, 0.07, 0.55), (-0.28, -0.28, 1.0), (0.28, -0.28, 1.0), (0.28, 0.28, 1.0), (-0.28, 0.28, 1.0)]
  B.add(acc_m, hv, _orient(hv, [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]), fh)
  cbox(B, acc_m, (0, 0, 1.17), (0.58, 0.58, 0.34), frame=fh, bev=0.02)
  cbox(B, DARK, (0, 0, 1.365), (0.62, 0.62, 0.05), frame=fh, bev=0.012)
  B.cyl(STAINLESS, fh.pt(0, 0, 0.46), 0.05, 0.09, n=10)
  B.box(GLASS, (0, -0.292, 1.17), (0.08, 0.004, 0.24), frame=fh)
  B.text(DARK, "SEED", fh.sub(-0.16, -0.293), 0.07, z=1.05, depth=0.003)
  pipe(B, BLACK, [fh.pt(0, 0, 0.46), fh.pt(0, 0, 0.36), fh.pt(0, -0.42, 0.36), fh.pt(0, -0.42, sz - 0.10), fh.pt(0, -0.52, sz - 0.10)], 0.022, n=8, bend=0.10, seg=3)
  fcb = ft.sub(1.86, 1.0)
  cbox(B, GREY, (0, 0, 0.62), (0.42, 0.30, 1.16), frame=fcb, bev=0.012)
  B.box(DARK, (0, 0, 0.03), (0.38, 0.26, 0.06), frame=fcb)
  B.box(SCREEN, (0, -0.152, 0.95), (0.26, 0.004, 0.18), frame=fcb)
  for k, m in enumerate((UI_G, UI_C, UI_A)):
    B.box(m, (-0.08 + 0.02 * k, -0.155, 0.90 + 0.04 * k), (0.06 + 0.04 * k, 0.002, 0.016), frame=fcb)
  B.cyl(RED, fcb.pt(0.12, -0.152, 0.70), 0.028, 0.03, n=10)
  B.box(YELLOW, (0.12, -0.151, 0.715), (0.10, 0.002, 0.10), frame=fcb)
  B.box(STAINLESS, (-0.17, -0.16, 0.6), (0.014, 0.02, 0.12), frame=fcb)
  B.lathe(LED_GREEN, fcb.pt(0, 0, 1.20), [(0.035, 0.0), (0.035, 0.06), (0.0, 0.07)], n=10)


# ----------------------------------------------------------------------------
# 2 PROPAGATE: ebb-and-flow nursery benches
# ----------------------------------------------------------------------------
def build_zone_propagate(B: Builder) -> None:
  B.group = "zone_propagate"
  zn = L.ZONE_BY_KEY["propagate"]; fz = zframe(zn); rng = np.random.default_rng(61)
  v0, v1, w, tz = L.NURSERY_V0, L.NURSERY_V1, L.NURSERY_BENCH_W, L.NURSERY_TOP_Z
  vm, ln = (v0 + v1) / 2, v1 - v0
  mat_wet = mat("z_bench_mat", (0.20, 0.26, 0.24, 1), specular=0.5, shininess=0.7, roughness=0.5, tex="rubber_tread", tile=0.5)
  for bi, u in enumerate(L.NURSERY_BENCH_U):
    f = fz.sub(u, vm)
    # flood tray: floor + lips, capillary mat (the middle bench is mid-flood)
    B.box(TRAY, (0, 0, tz - 0.015), (w, ln, 0.03), frame=f)
    for sg in (-1, 1):
      cbox(B, TRAY, (sg * (w / 2 - 0.012), 0, tz + 0.025), (0.024, ln, 0.06), frame=f, bev=0.006)
      cbox(B, TRAY, (0, sg * (ln / 2 - 0.012), tz + 0.025), (w - 0.048, 0.024, 0.06), frame=f, bev=0.006)
    B.add(mat_wet, [(-w / 2 + 0.03, -ln / 2 + 0.03, tz + 0.002), (w / 2 - 0.03, -ln / 2 + 0.03, tz + 0.002),
                    (w / 2 - 0.03, ln / 2 - 0.03, tz + 0.002), (-w / 2 + 0.03, ln / 2 - 0.03, tz + 0.002)], [(0, 1, 2, 3)], f)
    if bi == 1:
      B.add(WATER, [(-w / 2 + 0.03, -ln / 2 + 0.03, tz + 0.012), (w / 2 - 0.03, -ln / 2 + 0.03, tz + 0.012),
                    (w / 2 - 0.03, ln / 2 - 0.03, tz + 0.012), (-w / 2 + 0.03, ln / 2 - 0.03, tz + 0.012)], [(0, 1, 2, 3)], f)
    # aluminium under-frame on levelling feet
    for sg in (-1, 1):
      B.box(ALU, (sg * (w / 2 - 0.08), 0, tz - 0.06), (0.04, ln - 0.1, 0.06), frame=f)
      B.box(ALU, (sg * (w / 2 - 0.10), 0, 0.22), (0.03, ln - 0.4, 0.03), frame=f)
    for sv in np.linspace(-ln / 2 + 0.2, ln / 2 - 0.2, 4):
      B.box(ALU, (0, sv, tz - 0.06), (w - 0.2, 0.04, 0.05), frame=f)
      B.box(ALU, (0, sv, 0.22), (w - 0.2, 0.03, 0.03), frame=f)
      for su in (-w / 2 + 0.1, w / 2 - 0.1):
        foot(B, f, su, sv, 0.04)
        post(B, f, su, sv, 0.04, tz - 0.09, 0.05, slots=(0, 1, 2, 3))
    # fill + drain plumbing at the Loop end
    pipe(B, PVC_G, [f.pt(0.2, -ln / 2 + 0.25, tz - 0.03), f.pt(0.2, -ln / 2 + 0.25, tz - 0.22), f.pt(0.2, -ln / 2 + 0.25, 0.02)], 0.025, n=8)
    B.cyl(PVC_G, f.pt(0.2, -ln / 2 + 0.25, 0.0), 0.05, 0.03, n=8)
    cbox(B, RED, (0.2, -ln / 2 + 0.215, tz - 0.25), (0.09, 0.02, 0.025), frame=f, bev=0.005)
    pipe(B, PVC_B, [f.pt(-0.2, -ln / 2 + 0.25, 0.02), f.pt(-0.2, -ln / 2 + 0.25, tz - 0.14), f.pt(-0.2, -ln / 2 - 0.06, tz - 0.14), f.pt(-0.2, -ln / 2 - 0.06, tz + 0.10),
                    f.pt(-0.2, -ln / 2 + 0.05, tz + 0.10)], 0.016, n=6, bend=0.04, seg=2)
    # centre lane: plug trays, youngest at the Loop end; side lanes: saucers under the potted herbs + small trays
    acc = Acc()
    n_tr = int((ln - 0.1) // 0.62)
    for t in range(n_tr):
      age = min(1.0, (t + bi * 1.5) / (n_tr + 2))
      plug_tray(B, acc, f, (0, -ln / 2 + 0.36 + t * 0.62, tz + 0.003), 0.34, 0.54, 4, 5, rng, age)
    for r, pv in enumerate(np.arange(-ln / 2 + 0.3, ln / 2 - 0.2, 0.62)):
      for sg in (-1, 1):
        B.lathe(TRAY_K, f.pt(sg * 0.38, float(pv), tz + 0.003), [(0.0, 0.004), (0.14, 0.004), (0.16, 0.02), (0.15, 0.0)], n=12)
        if (r + (sg > 0) + bi) % 2 == 0 and pv + 0.31 < ln / 2 - 0.15:
          plug_tray(B, acc, f, (sg * 0.50, float(pv) + 0.31, tz + 0.003), 0.26, 0.22, 3, 2, rng, min(1.0, (r + bi) / 10 + 0.1))
        # plant tag
        B.add(TRAY, [(sg * 0.60, float(pv) - 0.03, tz + 0.01), (sg * 0.60, float(pv) + 0.03, tz + 0.01), (sg * 0.62, float(pv) + 0.03, tz + 0.12), (sg * 0.62, float(pv) - 0.03, tz + 0.12)],
              [(0, 1, 2, 3)], f, double=True)
    acc.flush(B, f)
    # LED fixture on end posts
    for sv in (-ln / 2 + 0.1, ln / 2 - 0.1):
      post(B, f, 0, sv, tz + 0.055, 1.90, 0.04, slots=(2, 3))
      B.box(ALU, (0, sv, 1.86), (0.72, 0.03, 0.03), frame=f)
    B.box(ALU, (0, 0, 1.895), (0.05, ln - 0.16, 0.04), frame=f)
    for su in (-0.3, 0.3):
      led_bar(B, f, (su, 0, 1.79), ln - 0.5, "v", LED_M if bi != 1 else LED_W, w=0.09)
      for sv in (-ln / 4, ln / 4):
        B.box(ALU, (su / 2, sv, 1.86), (0.34, 0.02, 0.02), frame=f)
        B.tube(GALV, f.pt(su, sv, 1.82), f.pt(su, sv, 1.86), 0.004, n=4, caps=False)
    B.tube(BLACK, f.pt(0.012, -ln / 2 + 0.075, tz + 0.1), f.pt(0.012, -ln / 2 + 0.075, 1.88), 0.007, n=4)
  # misting-boom runway on posts (the boom itself is a MuJoCo slider riding rails 0.15 m inboard)
  zb = L.NURSERY_BOOM_Z
  for su in (-3.55, 3.55):
    sg = 1 if su > 0 else -1
    B.box(WHITE, (su, vm, zb), (0.08, ln + 0.5, 0.12), frame=fz)
    B.box(DARK, (su - sg * 0.042, vm, zb), (0.004, ln + 0.44, 0.05), frame=fz)
    for sv in (v0 - 0.2, vm, v1 + 0.2):
      base_plate(B, fz, su, sv, 0.2)
      cbox(B, WHITE, (su, sv, (zb - 0.06) / 2), (0.08, 0.08, zb - 0.06), frame=fz, bev=0.008)
      B.box(GALV, (su - sg * 0.095, sv, zb - 0.04), (0.12, 0.06, 0.012), frame=fz)
      B.tube(WHITE, fz.pt(su, sv - 0.35 if sv > vm else sv + 0.35, zb - 0.06), fz.pt(su, sv, zb - 0.5), 0.018, n=5)
    for sv in (v0 - 0.25, v1 + 0.25):
      cbox(B, YELLOW, (su - sg * 0.12, sv, zb + 0.01), (0.10, 0.04, 0.12), frame=fz, bev=0.008)


# ----------------------------------------------------------------------------
# R RESET: water + nutrients
# ----------------------------------------------------------------------------
def water_silo(B: Builder, fz: Frame, u: float, v: float, label: str, acc_m: str) -> None:
  R, Hc = 1.05, 3.6
  c = fz.pt(u, v, 0.0)
  fs = fz.sub(u, v)
  B.lathe(CONCRETE, c, [(1.20, 0.0), (1.20, 0.09), (1.17, 0.12), (0.0, 0.12)], n=32)
  B.lathe(STAINLESS, c, [(R + 0.02, 0.12), (R + 0.02, 0.20), (R, 0.22), (R, Hc), (0.60, Hc + 0.42), (0.32, Hc + 0.50), (0.0, Hc + 0.50)], n=32)
  for z in (0.95, 1.85, 2.75, Hc):                              # girth weld seams / stiffening rings
    B.lathe(STAINLESS, c, [(R, z - 0.018), (R + 0.012, z - 0.008), (R + 0.012, z + 0.008), (R, z + 0.018)], n=32)
  B.box(STAINLESS, (0.74, 0.74, 1.9), (0.012, 0.03, 3.3), frame=fs, yaw=math.pi / 4)   # vertical seam strap
  for k in range(12):
    a = 2 * math.pi * k / 12
    B.cyl(DARK, (c[0] + 1.125 * math.cos(a), c[1] + 1.125 * math.sin(a), 0.12), 0.016, 0.014, n=6)
  # manway + vent on the roof, guard rail around the crown
  B.lathe(STAINLESS, fs.pt(0.0, 0.0, Hc + 0.50), [(0.30, 0.0), (0.30, 0.07), (0.26, 0.10), (0.0, 0.12)], n=16)
  pipe(B, STAINLESS, [fs.pt(0.55, 0.3, Hc + 0.36), fs.pt(0.55, 0.3, Hc + 0.75), fs.pt(0.75, 0.3, Hc + 0.75), fs.pt(0.75, 0.3, Hc + 0.62)], 0.04, n=8, bend=0.08, seg=3)
  B.lathe(GALV, fs.pt(0, 0, Hc + 0.9), [(R - 0.07, -0.02), (R - 0.05, 0.0), (R - 0.07, 0.02), (R - 0.09, 0.0), (R - 0.07, -0.02)], n=32)
  for k in range(10):
    a = 2 * math.pi * (k + 0.5) / 10
    B.tube(GALV, fs.pt((R - 0.07) * math.cos(a), (R - 0.07) * math.sin(a), Hc + 0.03), fs.pt((R - 0.07) * math.cos(a), (R - 0.07) * math.sin(a), Hc + 0.9), 0.015, n=5)
  # name band + label facing the Loop
  B.lathe(acc_m, fz.pt(u, v, 1.2), [(R + 0.008, 0.0), (R + 0.008, 0.35)], n=32)
  B.text(SIGN_TXT, label, fz.sub(u, v - R - 0.02), 0.17, z=1.29)
  # access ladder with safety hoops (Loop side, offset from the label)
  la = math.radians(-58)
  fl = fs.sub((R + 0.14) * math.cos(la), (R + 0.14) * math.sin(la), la + math.pi / 2)
  for sg in (-1, 1):
    B.tube(GALV, fl.pt(sg * 0.22, 0, 0.35), fl.pt(sg * 0.22, 0, Hc + 0.95), 0.018, n=6)
    for z in (0.6, 2.0, 3.4):
      B.tube(GALV, fl.pt(sg * 0.22, 0, z), fl.pt(sg * 0.22, 0.14, z), 0.012, n=4)
  for z in np.arange(0.55, Hc + 0.8, 0.30):
    B.tube(GALV, fl.pt(-0.22, 0, z), fl.pt(0.22, 0, z), 0.012, n=5, caps=False)
  for z in (2.3, 2.9, 3.5, 4.1):
    sweep(B, GALV, [fl.pt(0.22 + 0.13 * (1 - math.cos(t)) - 0.13 + 0.13 * 0, -0.36 * math.sin(t), z) if False else fl.pt(0.33 * math.cos(t), -0.36 * math.sin(t) - 0.0, z) for t in np.linspace(0, math.pi, 9)], 0.01, n=4)
  for a in (0.5, 1.57, 2.64):
    B.tube(GALV, fl.pt(0.33 * math.cos(a), -0.36 * math.sin(a), 2.3), fl.pt(0.33 * math.cos(a), -0.36 * math.sin(a), 4.1), 0.008, n=4, caps=False)
  # sight gauge
  ga = math.radians(-118)
  gx, gy = (R + 0.07) * math.cos(ga), (R + 0.07) * math.sin(ga)
  B.tube(mat("z_gauge", (0.35, 0.75, 0.95, 0.55), specular=0.9, shininess=0.9), fs.pt(gx, gy, 0.6), fs.pt(gx, gy, 3.2), 0.022, n=8)
  B.tube(PVC_B, fs.pt(gx, gy, 0.6), fs.pt(gx, gy, 2.1 if label == "RAIN" else 1.5), 0.016, n=6)
  for z in (0.58, 3.2):
    B.tube(STAINLESS, fs.pt(gx, gy, z), fs.pt(R * math.cos(ga), R * math.sin(ga), z), 0.022, n=6)
    B.cyl(STAINLESS, fs.pt(gx, gy, z - 0.03), 0.03, 0.06, n=8)
  # outlet nozzle, gate valve with handwheel, flanged line to the manifold
  y0 = -R
  for (ya, yb, rr) in ((y0 + 0.05, y0 - 0.10, 0.085), (y0 - 0.10, y0 - 0.13, 0.13), (y0 - 0.13, y0 - 0.16, 0.13)):
    B.tube(STAINLESS, fs.pt(0, ya, 0.37), fs.pt(0, yb, 0.37), rr, n=12)
  cbox(B, PVC_B, (0, y0 - 0.26, 0.40), (0.20, 0.20, 0.26), frame=fs, bev=0.03)
  B.tube(STAINLESS, fs.pt(0, y0 - 0.26, 0.53), fs.pt(0, y0 - 0.26, 0.70), 0.014, n=6)
  B.lathe(RED, fs.pt(0, y0 - 0.26, 0.70), [(0.10, -0.012), (0.115, 0.0), (0.10, 0.012), (0.085, 0.0), (0.10, -0.012)], n=12)
  for a in (0, math.pi / 2):
    B.tube(RED, fs.pt(0.1 * math.cos(a), y0 - 0.26 + 0.1 * math.sin(a), 0.70), fs.pt(-0.1 * math.cos(a), y0 - 0.26 - 0.1 * math.sin(a), 0.70), 0.008, n=4)
  pipe(B, PVC_B, [fs.pt(0, y0 - 0.34, 0.37), fs.pt(0, y0 - 0.55, 0.37), fs.pt(0, y0 - 0.75, 0.25), fs.pt(0, 0.4 - v, 0.25)], 0.07, n=10, bend=0.12, seg=3)
  for yy in (y0 - 0.37, y0 - 0.9):
    B.tube(PVC_B, fs.pt(0, yy, 0.37 if yy > y0 - 0.5 else 0.25), fs.pt(0, yy - 0.03, 0.37 if yy > y0 - 0.5 else 0.25), 0.10, n=12)
  for yy in (y0 - 1.0, 0.75 - v):
    B.box(GALV, (0, yy, 0.09), (0.20, 0.05, 0.18), frame=fs)


def build_zone_reset(B: Builder) -> None:
  B.group = "zone_reset"
  zn = L.ZONE_BY_KEY["reset"]; fz = zframe(zn); rng = np.random.default_rng(71)
  acc_m, glow = zone_mat(zn), zone_mat(zn, "glow")
  for u, label in ((-1.45, "RAIN"), (1.45, "RECLAIM")):
    water_silo(B, fz, u, 3.0, label, acc_m)
  # manifold joining the two silos, with tees, flanges and a transfer pump
  B.tube(PVC_B, fz.pt(-1.45, 0.4, 0.25), fz.pt(1.45, 0.4, 0.25), 0.07, n=10)
  for u in (-1.45, 1.45):
    B.lathe(PVC_B, fz.pt(u, 0.4, 0.25), [(0.0, -0.10), (0.075, -0.09), (0.10, 0.0), (0.075, 0.09), (0.0, 0.10)], n=10)
  for u in (-0.9, -0.3, 0.45):
    B.tube(PVC_B, fz.pt(u, 0.4, 0.25), fz.pt(u + 0.035, 0.4, 0.25), 0.10, n=12)
    B.box(GALV, (u + 0.2, 0.4, 0.09), (0.05, 0.20, 0.18), frame=fz)
  fp = fz.sub(0.92, 0.64)
  cbox(B, DARK, (0, 0, 0.04), (0.62, 0.34, 0.08), frame=fp, bev=0.01)
  B.tube(acc_m, fp.pt(-0.26, 0, 0.22), fp.pt(0.06, 0, 0.22), 0.11, n=14)
  for k in range(5):
    B.tube(DARK, fp.pt(-0.22 + 0.055 * k, 0, 0.22), fp.pt(-0.205 + 0.055 * k, 0, 0.22), 0.122, n=14)
  B.tube(STAINLESS, fp.pt(0.06, 0, 0.22), fp.pt(0.12, 0, 0.22), 0.05, n=10)
  B.tube(PVC_B, fp.pt(0.12, 0, 0.22), fp.pt(0.24, 0, 0.22), 0.14, n=14)
  pipe(B, PVC_B, [fp.pt(0.18, 0, 0.30), fp.pt(0.18, 0, 0.48), fp.pt(0.18, -0.24, 0.48), fp.pt(0.18, -0.24, 0.27)], 0.04, n=8, bend=0.07, seg=3)
  cbox(B, GREY, (-0.20, 0, 0.36), (0.12, 0.10, 0.06), frame=fp, bev=0.008)
  # ---- living-water polishing pond (reed bed) at the Loop side ----
  pc = fz.pt(0, -2.3, 0)
  B.lathe(CONCRETE, pc, [(1.76, 0.0), (1.76, 0.36), (1.80, 0.38), (1.80, 0.44), (1.77, 0.46), (1.60, 0.46), (1.57, 0.44), (1.57, 0.30)], n=40)
  B.lathe(DARK, pc, [(1.765, 0.0), (1.765, 0.05)], n=40)
  B.disk(WATER, (pc[0], pc[1]), 1.575, 0.405, n=40)
  B.disk(mat("z_pond_bed", (0.16, 0.30, 0.30, 1), specular=0.1), (pc[0], pc[1]), 1.575, 0.30, n=40)
  acc = Acc()
  for k in range(15):
    a, rr = rng.uniform(0, 6.28), rng.uniform(0.75, 1.45)
    base = np.array([pc[0] + rr * math.cos(a), pc[1] + rr * math.sin(a), 0.38])
    for j in range(6):
      hh = rng.uniform(0.55, 1.15)
      leaf(acc, (LF_REED, LF_G, LF_D)[(k + j) % 3], base + (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0), rng.uniform(0, 6.28), hh, 0.05,
           rng.uniform(1.25, 1.5), rng.uniform(0.6, 1.3), tip=0.25, cup=0.5)
    if k % 3 == 0:
      B.tube(STEM, tuple(base), tuple(base + (0.02, 0.01, 1.05)), 0.006, n=4)
      B.tube(mat("z_cattail", (0.36, 0.22, 0.12, 1), specular=0.05), tuple(base + (0.02, 0.01, 0.95)), tuple(base + (0.022, 0.011, 1.14)), 0.017, n=6)
  for k in range(9):
    a, rr = rng.uniform(0, 6.28), rng.uniform(0.1, 0.9)
    c = np.array([pc[0] + rr * math.cos(a), pc[1] + rr * math.sin(a), 0.409])
    r0, a0 = rng.uniform(0.10, 0.17), rng.uniform(0, 6.28)
    vs = [c] + [c + (r0 * math.cos(a0 + t), r0 * math.sin(a0 + t), 0) for t in np.linspace(0.25, 6.03, 10)]
    acc.add(LF_D if k % 2 else LF_G, vs, [(0, i, i + 1) for i in range(1, 10)])
    if k % 4 == 0:
      star(acc, FLOWER_W, c + (0.04, 0.03, 0.03), 0.06, 7, -0.5)
      acc.blob(FLOWER_Y, c + (0.04, 0.03, 0.035), 0.014)
  acc.flush(B)
  fpd = Frame(pc[0], pc[1], 0.0)
  for k in range(48):                                            # guide line for the UV-C robot orbit
    if k % 2 == 0:
      B.sector(glow, 2.23, 2.27, k * 7.5, (k + 1) * 7.5, 0.0, 0.011, seg_deg=4, frame=fpd)
  # ---- nutrient dosing wall ----
  fd = fz.sub(0, 1.3)
  for su in (-1, 1):
    base_plate(B, fd, su * 0.95, 0.06, 0.16)
    post(B, fd, su * 0.95, 0.06, 0.012, 2.05, 0.06, slots=(2, 3))
  cbox(B, WHITE, (0, 0, 1.12), (2.2, 0.05, 1.85), frame=fd, bev=0.008)
  cbox(B, STAINLESS, (0, -0.25, 0.05), (2.1, 0.46, 0.10), frame=fd, bev=0.008)
  B.box(TREAD, (0, -0.25, 0.101), (2.02, 0.38, 0.004), frame=fd)
  B.tube(PVC_B, fd.pt(-1.0, -0.06, 1.47), fd.pt(1.02, -0.06, 1.47), 0.022, n=8)
  pipe(B, PVC_B, [fd.pt(1.02, -0.06, 1.47), fd.pt(1.06, -0.06, 1.47), fd.pt(1.06, -0.06, 0.03)], 0.022, n=8, bend=0.04, seg=2)
  for k, (col, tag) in enumerate((((0.92, 0.30, 0.20), "A"), ((0.20, 0.62, 0.92), "B"), ((0.32, 0.80, 0.34), "PH"), ((0.96, 0.80, 0.22), "CA"))):
    uu = -0.75 + k * 0.5
    m = mat(f"dose_{k}", (*col, 1), specular=0.5, shininess=0.6, roughness=0.4, tex="plastic_grain", tile=0.5)
    B.lathe(m, fd.pt(uu, -0.25, 0.105), [(0.0, 0.0), (0.17, 0.0), (0.18, 0.02), (0.18, 0.66), (0.15, 0.76), (0.07, 0.80), (0.07, 0.84), (0.0, 0.84)], n=16)
    for z in (0.26, 0.48):
      B.lathe(m, fd.pt(uu, -0.25, 0.105 + z), [(0.18, -0.02), (0.187, 0.0), (0.18, 0.02)], n=16)
    B.cyl(BLACK, fd.pt(uu, -0.25, 0.945), 0.08, 0.035, n=12)
    B.box(WHITE, (uu, -0.433, 0.52), (0.16, 0.004, 0.11), frame=fd, yaw=0.0)
    B.text(DARK, tag, fd.sub(uu, -0.436), 0.07, z=0.49, depth=0.002)
    cbox(B, DARK, (uu, -0.07, 1.20), (0.16, 0.10, 0.20), frame=fd, bev=0.01)
    B.box(m, (uu, -0.122, 1.24), (0.11, 0.004, 0.07), frame=fd)
    B.cyl(STAINLESS, fd.pt(uu, -0.10, 1.10), 0.03, 0.0, n=6)
    pipe(B, TAPE, [fd.pt(uu - 0.03, -0.25, 0.98), fd.pt(uu - 0.03, -0.25, 1.06), fd.pt(uu - 0.03, -0.09, 1.06), fd.pt(uu - 0.03, -0.09, 1.10)], 0.006, n=4, bend=0.03, seg=2)
    B.tube(TAPE, fd.pt(uu + 0.04, -0.07, 1.30), fd.pt(uu + 0.04, -0.07, 1.46), 0.006, n=4, caps=False)
  cbox(B, GREY, (0, -0.06, 1.66), (0.74, 0.07, 0.24), frame=fd, bev=0.01)
  B.box(SCREEN, (-0.12, -0.097, 1.66), (0.42, 0.004, 0.18), frame=fd)
  B.text(UI_C, "EC 1.8   PH 5.9", fd.sub(-0.12, -0.10), 0.042, z=1.675, depth=0.002)
  B.text(UI_G, "DOSING  AUTO", fd.sub(-0.12, -0.10), 0.028, z=1.615, depth=0.002)
  for k, m in enumerate((LED_GREEN, UI_A, RED)):
    B.cyl(m, fd.pt(0.20 + 0.06 * k, -0.095, 1.66), 0.016, 0.0, n=8)
    B.box(m, (0.20 + 0.06 * k, -0.098, 1.66), (0.03, 0.006, 0.03), frame=fd)
  B.text(SIGN_TXT, "FERTIGATION", fd.sub(0, -0.027), 0.13, z=1.84)
  hazard(B, fd, (-1.1, -0.56), (1.1, -0.56), 0.08)
  # ---- wash-down station under the basin (stainless stand, backsplash, tap) ----
  fs = fz.sub(-1.59, 1.05)
  cbox(B, STAINLESS, (0, 0, 0.885), (0.58, 0.80, 0.03), frame=fs, bev=0.006)
  B.box(STAINLESS, (0, 0.39, 1.06), (0.58, 0.015, 0.32), frame=fs)
  B.box(STAINLESS, (0, 0, 0.46), (0.50, 0.72, 0.015), frame=fs)
  for sx in (-1, 1):
    for sy in (-1, 1):
      foot(B, fs, sx * 0.25, sy * 0.36, 0.03, 0.028)
      B.box(STAINLESS, (sx * 0.25, sy * 0.36, 0.45), (0.04, 0.04, 0.84), frame=fs)
  pipe(B, STAINLESS, [fs.pt(0, 0.36, 0.9), fs.pt(0, 0.36, 1.22), fs.pt(0, 0.20, 1.22), fs.pt(0, 0.20, 1.16)], 0.014, n=6, bend=0.05, seg=3)


# ----------------------------------------------------------------------------
# 5 HARVEST: table-top strawberry rows
# ----------------------------------------------------------------------------
def _berry(acc: Acc, c, r: float, ripe: bool) -> None:
  v = _ICO_V.copy()
  t = (v[:, 2] + 1) / 2                                  # 0 tip .. 1 shoulder
  v[:, 0] *= r * (0.35 + 0.65 * t ** 0.7); v[:, 1] *= r * (0.35 + 0.65 * t ** 0.7); v[:, 2] *= r * 1.25
  acc.add(F_BERRY if ripe else F_BERRY_W, v + np.asarray(c, float), _ICO_F)
  star(acc, LF_D, np.asarray(c, float) + (0, 0, r * 1.18), r * 1.05, 5, 0.25, two=False)


def strawberry_plant(acc: Acc, base, rng, reach: float = 0.2) -> None:
  b = np.asarray(base, float)
  a0 = rng.uniform(0, 6.28)
  nl = 4
  for k in range(nl):
    a = a0 + 2 * math.pi * k / nl + rng.uniform(-0.4, 0.4)
    d = np.array([math.cos(a), math.sin(a), 0.0])
    out = rng.uniform(0.07, 0.13)
    top = b + d * out + (0, 0, rng.uniform(0.10, 0.19))
    acc.add(STEM, [b + (0, 0, 0.0), b + (0.006, 0.006, 0.0), top], [(0, 1, 2)], two=True)
    m = (LF_G, LF_D, LF_G, LF_L)[int(rng.integers(0, 4))]
    s = rng.uniform(0.85, 1.15)
    for da in (-1.15, 0.0, 1.15):
      leaf(acc, m, top, a + da, 0.085 * s, 0.075 * s, rng.uniform(-0.1, 0.35), rng.uniform(-0.6, -0.1), tip=0.75, cup=0.3)
  for side in (-1, 1):
    n = int(rng.integers(1, 4))
    if n == 0:
      continue
    root = b + (side * 0.06, rng.uniform(-0.03, 0.03), 0.02)
    edge = np.array([b[0] + side * (reach - 0.03), root[1], b[2] - 0.005])
    acc.add(STEM, [root, root + (0, 0.005, 0.0), edge + (0, 0.005, 0), edge], [(0, 1, 2, 3)], two=True)
    for j in range(n):
      ripe = rng.random() < 0.65
      r = 0.019 if ripe else 0.014
      c = edge + (side * (0.012 + 0.02 * j), rng.uniform(-0.07, 0.07), -0.05 - 0.035 * j - 0.03 * rng.random())
      acc.add(STEM, [edge, edge + (0, 0.004, 0), c + (0, 0, r * 1.2)], [(0, 1, 2)], two=True)
      _berry(acc, c, r, ripe)
  if rng.random() < 0.45:
    c = b + (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(0.12, 0.17))
    star(acc, FLOWER_W, c, 0.02, 5, -0.15)
    acc.add(FLOWER_Y, [c + (0.006, 0, 0.004), c + (-0.003, 0.005, 0.004), c + (-0.003, -0.005, 0.004)], [(0, 1, 2)], two=True)


def plastic_crate(B: Builder, f: Frame, c, size, material: str) -> None:
  """Open-top stacking crate: floor, four walls with a rim and dark hand holes."""
  (u, v, z), (sx, sy, sz) = c, size
  t = 0.012
  B.box(material, (u, v, z + t / 2), (sx, sy, t), frame=f)
  for sg in (-1, 1):
    B.box(material, (u + sg * (sx / 2 - t / 2), v, z + sz / 2), (t, sy, sz), frame=f)
    B.box(material, (u, v + sg * (sy / 2 - t / 2), z + sz / 2), (sx - 2 * t, t, sz), frame=f)
    B.box(BLACK, (u + sg * (sx / 2 + 0.0005), v, z + sz * 0.72), (0.002, 0.11, 0.03), frame=f)
    B.box(BLACK, (u, v + sg * (sy / 2 + 0.0005), z + sz * 0.72), (0.11, 0.002, 0.03), frame=f)
  B.box(material, (u, v, z + sz - 0.008), (sx + 0.012, sy + 0.012, 0.016), frame=f) if False else None
  for sg in (-1, 1):
    B.box(material, (u + sg * (sx / 2), v, z + sz - 0.009), (0.018, sy + 0.018, 0.018), frame=f)
    B.box(material, (u, v + sg * (sy / 2), z + sz - 0.009), (sx - 0.018, 0.018, 0.018), frame=f)


def build_zone_harvest(B: Builder) -> None:
  B.group = "zone_harvest"
  zn = L.ZONE_BY_KEY["harvest"]; fz = zframe(zn); rng = np.random.default_rng(81)
  acc_m, glow = zone_mat(zn), zone_mat(zn, "glow")
  v0, v1, zg = L.BERRY_V0, L.BERRY_V1, L.BERRY_GUTTER_Z
  vm, ln = (v0 + v1) / 2, v1 - v0
  for ri, u in enumerate(L.BERRY_ROWS_U):
    f = fz.sub(u, vm)
    # table-top gutter on galvanised stands
    prism(B, WHITE, [(-0.17, zg), (-0.17, zg - 0.035), (-0.11, zg - 0.14), (0.11, zg - 0.14), (0.17, zg - 0.035), (0.17, zg)], -ln / 2, ln / 2, f)
    for sv in np.linspace(-ln / 2 + 0.1, ln / 2 - 0.1, 5):
      B.box(GALV, (0, sv, (zg - 0.14) / 2 + 0.02), (0.05, 0.05, zg - 0.18), frame=f)
      B.box(GALV, (0, sv, zg - 0.147), (0.26, 0.08, 0.012), frame=f)
      B.box(GALV, (0, sv, 0.035), (0.50, 0.06, 0.03), frame=f)
      for su in (-1, 1):
        foot(B, f, su * 0.22, sv, 0.022, 0.03)
        B.tube(GALV, f.pt(su * 0.21, sv, 0.05), f.pt(0.0, sv, 0.42), 0.008, n=4)
        B.tube(GALV, f.pt(su * 0.165, sv, zg - 0.03), f.pt(su * 0.205, sv, zg + 0.005), 0.005, n=4)     # truss-support brackets
    for su in (-1, 1):
      B.tube(TAPE, f.pt(su * 0.205, -ln / 2 + 0.05, zg + 0.005), f.pt(su * 0.205, ln / 2 - 0.05, zg + 0.005), 0.004, n=4)
    # coir grow bags + drip line + drain
    nb = 5
    bl = (ln - 0.1) / nb
    for k in range(nb):
      vc = -ln / 2 + 0.05 + (k + 0.5) * bl
      cbox(B, SLABWRAP, (0, vc, zg + 0.035), (0.26, bl - 0.03, 0.07), frame=f, bev=0.016)
      B.box(acc_m, (0, vc, zg + 0.035), (0.264, 0.12, 0.045), frame=f)
    B.tube(BLACK, f.pt(0.0, -ln / 2 + 0.03, zg + 0.078), f.pt(0.0, ln / 2 - 0.03, zg + 0.078), 0.007, n=5)
    pipe(B, PVC_G, [f.pt(0, ln / 2 - 0.05, zg - 0.13), f.pt(0, ln / 2 - 0.05, zg - 0.24), f.pt(0, ln / 2 + 0.07, zg - 0.30), f.pt(0, ln / 2 + 0.07, 0.02)], 0.022, n=8, bend=0.05, seg=2)
    B.cyl(PVC_G, f.pt(0, ln / 2 + 0.07, 0.0), 0.04, 0.03, n=8)
    for sg in (-1, 1):
      B.box(WHITE, (0, sg * (ln / 2 + 0.004), zg - 0.06), (0.34, 0.008, 0.16), frame=f)
    acc = Acc()
    for sv in np.arange(-ln / 2 + 0.15, ln / 2 - 0.1, 0.27):
      pu = rng.uniform(-0.03, 0.03)
      B.disk(SOIL, (pu, float(sv)), 0.05, zg + 0.0712, n=8, frame=f)
      strawberry_plant(acc, (pu, float(sv), zg + 0.072), rng, reach=0.235)
    acc.flush(B, f)
    sign_plate(B, f.sub(0, -ln / 2 - 0.02), f"ROW {ri + 1}", zg - 0.34, 0.30, 0.11, 0.06, accent=glow, t=0.012)
  # tote staging rack at the Loop side (clear of the porter's lane and the zone totem)
  fr = fz.sub(2.2, -4.15)
  rw, rd, rh = 2.2, 0.6, 1.5
  for su in (-1, 1):
    for sv in (-1, 1):
      foot(B, fr, su * rw / 2, sv * rd / 2, 0.04)
      post(B, fr, su * rw / 2, sv * rd / 2, 0.04, rh, 0.045, slots=(0 if su > 0 else 1, 3 if sv < 0 else 2))
    B.box(ALU, (su * rw / 2, 0, rh - 0.02), (0.045, rd, 0.04), frame=fr)
  for lv in (0.42, 0.94):
    for sv in (-1, 1):
      B.box(ALU, (0, sv * rd / 2, lv - 0.03), (rw, 0.03, 0.05), frame=fr)
    B.box(GALV, (0, 0, lv - 0.006), (rw - 0.05, rd - 0.03, 0.012), frame=fr)
    for k in range(3):
      plastic_crate(B, fr, (-0.72 + k * 0.72, 0, lv), (0.60, 0.40, 0.24), acc_m if (k + (lv > 0.5)) % 2 else CRATE_G)
  plastic_crate(B, fr, (-0.72, 0, 0.94 + 0.245), (0.60, 0.40, 0.24), CRATE_G)
  B.box(ALU, (0, -rd / 2, rh - 0.02), (rw, 0.03, 0.04), frame=fr)
  B.box(ALU, (0, rd / 2, rh - 0.02), (rw, 0.03, 0.04), frame=fr)
  sign_plate(B, fr.sub(0, -rd / 2 - 0.03), "TOTE RETURN", rh - 0.02, 0.9, 0.14, 0.07, accent=glow, t=0.012)
  bump_rail(B, fr, (-rw / 2, -rd / 2 - 0.25), (rw / 2, -rd / 2 - 0.25), h=0.26)
# ----------------------------------------------------------------------------
# Shared bits for the pack house, cold store, Harvest Hall and entrance
# ----------------------------------------------------------------------------
COPPER = mat("z_copper", (0.80, 0.47, 0.30, 1), specular=0.8, shininess=0.85, roughness=0.3, metallic=1.0)
FILM = mat("z_stretch_film", (0.86, 0.93, 0.97, 0.30), specular=0.9, shininess=0.9)
CANVAS_S = mat("z_canvas_stripe", (0.80, 0.50, 0.84, 1), specular=0.05, shininess=0.1, roughness=0.9, tex="zones_canvas", tile=0.5)
COLD_FLOOR = mat("cold_floor", (0.80, 0.88, 0.94, 1), specular=0.5, shininess=0.6, roughness=0.35, tex="concrete", tile=2.0)
_BOX_F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def beam(B: Builder, material: str, p0, p1, w: float, h: float) -> None:
  """Rectangular section member between two world points (w across, h in the vertical plane)."""
  a, b = np.asarray(p0, float), np.asarray(p1, float)
  t = _unit(b - a)
  s = np.cross(t, (0.0, 0.0, 1.0))
  s = _unit(s) if np.linalg.norm(s) > 1e-6 else np.array([1.0, 0.0, 0.0])
  up = np.cross(s, t)
  vs = [p + s * (i * w / 2) + up * (j * h / 2) for p in (a, b) for (i, j) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
  B.add(material, vs, _orient(vs, _BOX_F))


def bollard(B: Builder, f: Frame, u: float, v: float, h: float = 0.95, r: float = 0.07) -> None:
  B.lathe(YELLOW, f.pt(u, v, 0.0), [(r + 0.05, 0.0), (r + 0.05, 0.012), (r, 0.014), (r, h - 0.03), (0.6 * r, h), (0.0, h)], n=12)
  for z in (0.55, 0.75):
    B.cyl(BLACK, (u, v, z), r + 0.002, 0.07, n=12, frame=f)


def ui_bars(B: Builder, f: Frame, u0: float, z0: float, w: float, heights, material: str, gap: float = 0.3, v: float = -0.003) -> None:
  """Bar chart drawn on a screen face (frame faces local -v)."""
  n = len(heights)
  bw = w / n
  for k, hh in enumerate(heights):
    B.box(material, (u0 + (k + 0.5) * bw, v, z0 + hh / 2), (bw * (1 - gap), 0.004, hh), frame=f)


def ui_line(B: Builder, f: Frame, pts, material: str, t: float = 0.012, v: float = -0.004) -> None:
  for (a, b) in zip(pts[:-1], pts[1:]):
    d = _unit(np.array([b[0] - a[0], b[1] - a[1]]))
    n = np.array([-d[1], d[0]]) * t / 2
    B.add(material, [(a[0] - n[0], v, a[1] - n[1]), (b[0] - n[0], v, b[1] - n[1]), (b[0] + n[0], v, b[1] + n[1]), (a[0] + n[0], v, a[1] + n[1])],
          [(0, 1, 2, 3)], f, double=True)


def carton(B: Builder, f: Frame, c, size=(0.5, 0.4, 0.3), yaw: float = 0.0) -> None:
  cbox(B, CARD, c, size, frame=f, bev=0.006, yaw=yaw)
  B.box(TAPE, (c[0], c[1], c[2] + size[2] / 2 + 0.0008), (size[0] * 0.999, 0.05, 0.0016), frame=f, yaw=yaw)


def pallet(B: Builder, f: Frame, c, sx: float = 1.0, sy: float = 0.8) -> None:
  u, v, z = c
  for dv in (-sy / 2 + 0.05, 0.0, sy / 2 - 0.05):
    B.box(TIMBER_D, (u, v + dv, z + 0.05), (sx, 0.10, 0.10), frame=f)
  for k in range(5):
    B.box(TIMBER, (u - sx / 2 + 0.06 + k * (sx - 0.12) / 4, v, z + 0.111), (0.11, sy, 0.022), frame=f)


# ----------------------------------------------------------------------------
# 6 PACK house
# ----------------------------------------------------------------------------
def build_zone_pack(B: Builder) -> None:
  B.group = "zone_pack"
  zn = L.ZONE_BY_KEY["pack"]; fz = zframe(zn); rng = np.random.default_rng(91)
  acc_m, glow = zone_mat(zn), zone_mat(zn, "glow")
  f = fz.sub(0, 0.9)
  sx, sy, hz, rise = 10.0, 6.4, 4.0, 0.9
  us = np.linspace(-sx / 2, sx / 2, 4)
  # ---- steel portal frames: chamfered columns on bolted base plates, rafters, ridge, purlins ----
  for u in us:
    for sg in (-1, 1):
      v = sg * sy / 2
      base_plate(B, f, u, v, size=0.30, t=0.016)
      cbox(B, WHITE, (u, v, hz / 2 + 0.016), (0.14, 0.14, hz), frame=f, bev=0.014)
      cbox(B, acc_m, (u, v, 0.32), (0.155, 0.155, 0.6), frame=f, bev=0.014)          # impact sleeve
      beam(B, WHITE, f.pt(u, v, hz - 0.02), f.pt(u, 0, hz + rise), 0.10, 0.16)
      gv = [(u + du, v, hz - 0.55) for du in (-0.006, 0.006)] + [(u + du, v - sg * 0.55, hz + 0.02) for du in (-0.006, 0.006)] + [(u + du, v, hz - 0.05) for du in (-0.006, 0.006)]
      B.add(GREY, gv, _orient(gv, [(0, 2, 4), (1, 3, 5), (0, 2, 3, 1), (2, 4, 5, 3), (4, 0, 1, 5)]), f)   # haunch gusset
  B.box(WHITE, (0, 0, hz + rise + 0.02), (sx + 0.6, 0.10, 0.14), frame=f)                 # ridge beam
  for sg in (-1, 1):
    B.box(WHITE, (0, sg * sy / 2, hz - 0.06), (sx, 0.08, 0.14), frame=f)                 # eaves beams
    B.box(GALV, (0, sg * (sy / 2 + 0.34), hz - 0.02), (sx + 0.7, 0.12, 0.09), frame=f)   # gutters
    pipe(B, GALV, [f.pt(sx / 2 + 0.2, sg * (sy / 2 + 0.34), hz - 0.06), f.pt(sx / 2 + 0.2, sg * (sy / 2 + 0.34), hz - 0.4),
                   f.pt(sx / 2 + 0.085, sg * sy / 2, hz - 0.7), f.pt(sx / 2 + 0.085, sg * sy / 2, 0.05)], 0.035, n=8, bend=0.1)
    for t in (0.2, 0.4, 0.6, 0.8):                                                        # purlins
      B.box(GREY, (0, sg * sy / 2 * (1 - t), hz + rise * t + 0.09), (sx + 0.6, 0.05, 0.06), frame=f)
    B.add(ROOF_ETFE, [f.pt(-sx / 2 - 0.3, sg * (sy / 2 + 0.3), hz + 0.06), f.pt(sx / 2 + 0.3, sg * (sy / 2 + 0.3), hz + 0.06),
                      f.pt(sx / 2 + 0.3, 0, hz + rise + 0.145), f.pt(-sx / 2 - 0.3, 0, hz + rise + 0.145)], [(0, 1, 2, 3)], double=True)
  # wind bracing in the two end bays of the back wall
  for (ua, ub) in ((us[0], us[1]), (us[2], us[3])):
    for (za, zb) in ((0.3, hz - 0.3), (hz - 0.3, 0.3)):
      B.tube(GREY, f.pt(ua, sy / 2, za), f.pt(ub, sy / 2, zb), 0.012, n=5)
  # suspended linear high-bay lights
  for u in (-3.3, 0.0, 3.3):
    for v in (-1.5, 1.5):
      led_bar(B, f, (u, v, 3.45), 1.6, along="u", w=0.09)
      for du in (-0.6, 0.6):
        B.tube(DARK, f.pt(u + du, v, 3.48), f.pt(u + du, v, hz + rise * (1 - abs(v) / (sy / 2)) + 0.06), 0.004, n=4)
  # fascia sign
  cbox(B, SIGN_BG, (0, -sy / 2 - 0.075, hz - 0.45), (5.2, 0.07, 0.62), frame=f, bev=0.01)
  B.box(glow, (0, -sy / 2 - 0.112, hz - 0.72), (4.9, 0.006, 0.02), frame=f)
  B.text(SIGN_TXT, "PACK HOUSE", f.sub(0, -sy / 2 - 0.112), 0.34, z=hz - 0.56)
  for du in (-2.2, 2.2):
    B.box(DARK, (du, -sy / 2 - 0.02, hz - 0.3), (0.05, 0.05, 0.5), frame=f)
  # ---- produce wash flume ----
  fw = f.sub(-3.2, 0.6)
  cbox(B, STAINLESS, (0, 0, 0.55), (2.6, 1.0, 0.5), frame=fw, bev=0.02)
  for (c, s) in (((0, -0.5, 0.815), (2.68, 0.06, 0.03)), ((0, 0.5, 0.815), (2.68, 0.06, 0.03)), ((-1.31, 0, 0.815), (0.06, 0.94, 0.03)), ((1.31, 0, 0.815), (0.06, 0.94, 0.03))):
    B.box(STAINLESS, c, s, frame=fw)
  B.box(WATER, (0, 0, 0.806), (2.56, 0.94, 0.012), frame=fw)
  for su in (-1.15, 1.15):
    for sv in (-0.4, 0.4):
      B.box(STAINLESS, (su, sv, 0.175), (0.05, 0.05, 0.25), frame=fw)
      foot(B, fw, su, sv, h=0.05)
    B.box(STAINLESS, (su, 0, 0.14), (0.03, 0.8, 0.03), frame=fw)
  B.box(STAINLESS, (0, 0, 0.14), (2.3, 0.03, 0.03), frame=fw)
  acc = Acc()
  for k in range(14):
    m = (F_TOMATO, F_PEPPER, F_CUKE, F_PEPPER_R, F_TOMATO_O)[k % 5]
    c = fw.pt(rng.uniform(-1.15, 1.15), rng.uniform(-0.36, 0.36), 0.815)
    acc.blob(m, c, 0.042, scale=(1.0, 1.0, 0.85) if m != F_CUKE else (2.4, 0.7, 0.7))
  acc.flush(B)
  for su in (-0.55, 0.45):                                                                # spray arches
    pipe(B, STAINLESS, [fw.pt(su, -0.5, 0.83), fw.pt(su, -0.5, 1.28), fw.pt(su, 0.5, 1.28), fw.pt(su, 0.5, 0.83)], 0.018, n=8, bend=0.12)
    for sv in (-0.3, -0.1, 0.1, 0.3):
      B.cyl(PVC_B, (su, sv, 1.225), 0.014, 0.04, n=6, frame=fw)
  pipe(B, PVC_B, [fw.pt(-1.45, 0.25, 0.0), fw.pt(-1.45, 0.25, 0.62), fw.pt(-1.28, 0.25, 0.62)], 0.03, n=8, bend=0.08)
  B.cyl(RED, (-1.45, 0.25, 0.42), 0.055, 0.012, n=10, frame=fw)
  B.box(GREY, (-1.42, -0.3, 0.6), (0.05, 0.05, 1.2), frame=fw)                            # control pedestal
  cbox(B, GREY, (-1.42, -0.3, 1.32), (0.12, 0.34, 0.30), frame=fw, bev=0.01)
  fsc = fw.sub(-1.36, -0.3, math.pi / 2)
  B.box(SCREEN, (0, 0, 1.36), (0.2, 0.004, 0.12), frame=fsc)
  ui_bars(B, fsc, -0.08, 1.32, 0.16, (0.03, 0.06, 0.045, 0.07), UI_C)
  for k, m in enumerate((LED_GREEN, UI_A, RED)):
    B.cyl(m, fsc.pt(-0.06 + 0.06 * k, 0.0, 1.22), 0.012, 0.012, n=8)
  hazard(B, fw, (-1.5, -0.72), (1.5, -0.72), 0.08)
  # ---- pallet stretch wrapper with a wrapped pallet of cartons ----
  fp = f.sub(2.45, 1.95)
  B.lathe(GALV, fp.pt(0, 0, 0), [(0.74, 0.0), (0.74, 0.05), (0.70, 0.07), (0.0, 0.07)], n=28)
  B.disk(TREAD, fp.pt(0, 0, 0)[:2], 0.69, 0.072, n=28)
  cbox(B, YELLOW, (0, 0.95, 0.06), (0.5, 0.5, 0.12), frame=fp, bev=0.01)
  cbox(B, YELLOW, (0, 0.98, 1.2), (0.20, 0.14, 2.2), frame=fp, bev=0.012)
  B.box(BLACK, (0, 0.905, 1.2), (0.03, 0.006, 2.0), frame=fp)
  cbox(B, DARK, (0, 0.84, 1.05), (0.30, 0.14, 0.22), frame=fp, bev=0.01)                  # film carriage
  B.cyl(TRAY, (0.2, 0.80, 0.82), 0.055, 0.5, n=12, frame=fp)
  B.cyl(DARK, (0.2, 0.80, 0.80), 0.02, 0.56, n=6, frame=fp)
  cbox(B, GREY, (-0.19, 0.94, 1.45), (0.16, 0.10, 0.26), frame=fp, bev=0.008)
  B.box(SCREEN, (-0.19, 0.888, 1.49), (0.11, 0.004, 0.08), frame=fp)
  B.cyl(RED, (-0.19, 0.875, 1.36), 0.02, 0.02, n=8, frame=fp)
  pallet(B, fp, (0, 0, 0.072))
  for lvl in range(3):
    for (du, dv) in ((-0.25, -0.2), (0.25, -0.2), (-0.25, 0.2), (0.25, 0.2)):
      carton(B, fp, (du, dv, 0.072 + 0.123 + 0.15 + 0.3 * lvl), (0.49, 0.39, 0.3))
  B.box(FILM, (0, 0, 0.072 + 0.123 + 0.46), (1.02, 0.82, 0.94), frame=fp)
  # ---- carton stacks + flat-packed blanks ----
  for (u, v, n) in ((3.6, 1.9, 4), (4.2, 1.9, 3), (3.6, 1.3, 5)):
    for k in range(n):
      carton(B, f, (u, v, 0.15 + k * 0.301), yaw=float(rng.uniform(-0.06, 0.06)))
  for k in range(3):
    B.box(CARD, (4.3, 1.2, 0.03 + 0.062 * k), (0.62, 0.48, 0.058), frame=f, yaw=0.04 * (k - 1))
  for du in (-0.18, 0.18):
    B.box(BLACK, (4.3 + du, 1.2, 0.095), (0.014, 0.49, 0.192), frame=f)
  # floor: pallet staging bay outline at the dispatch side
  for (c, s) in (((3.7, -2.35, 0.012), (1.5, 0.06, 0.004)), ((3.7, -1.05, 0.012), (1.5, 0.06, 0.004)), ((2.95, -1.7, 0.012), (0.06, 1.3, 0.004)), ((4.45, -1.7, 0.012), (0.06, 1.3, 0.004))):
    B.box(YELLOW, c, s, frame=f)


# ----------------------------------------------------------------------------
# 7 STORE + SHIP: glass cold room and dock
# ----------------------------------------------------------------------------
def build_zone_store(B: Builder) -> None:
  B.group = "zone_store"
  zn = L.ZONE_BY_KEY["store"]; fz = zframe(zn)
  acc_m, glow = zone_mat(zn), zone_mat(zn, "glow")
  u, v, sx, sy, h = L.COLD_ROOM
  f = fz.sub(u, v)
  hx, hy = sx / 2, sy / 2
  B.box(COLD_FLOOR, (0, 0, 0.012), (sx, sy, 0.012), frame=f)
  # insulated kerb, corner posts, mullions and transoms
  for sg in (-1, 1):
    cbox(B, WHITE, (0, sg * hy, 0.10), (sx + 0.10, 0.16, 0.2), frame=f, bev=0.015)
    B.box(ALU, (0, sg * hy, 2.6), (sx, 0.05, 0.06), frame=f)
    for du in (-1.1, 0.0, 1.1):
      post(B, f, du, sg * hy, 0.2, h, t=0.05, slots=(2, 3))
  cbox(B, WHITE, (-hx, 0, 0.10), (0.16, sy - 0.16, 0.2), frame=f, bev=0.015)
  B.box(ALU, (-hx, 0, 2.6), (0.05, sy, 0.06), frame=f)
  for dv in (-1.2, 0.0, 1.2):
    post(B, f, -hx, dv, 0.2, h, t=0.05, slots=(0, 1))
  for sg in (-1, 1):
    cbox(B, WHITE, (hx, sg * (hy + 1.0) / 2, 0.10), (0.16, hy - 1.0 - 0.08, 0.2), frame=f, bev=0.015)
    B.box(ALU, (hx, sg * (hy + 1.0) / 2, 2.6), (0.05, hy - 1.0, 0.06), frame=f)
    for su in (-1, 1):
      cbox(B, WHITE, (su * hx, sg * hy, h / 2), (0.16, 0.16, h), frame=f, bev=0.016)
  # roof slab with accent fascia, ceiling lights
  cbox(B, WHITE, (0, 0, h + 0.10), (sx + 0.3, sy + 0.3, 0.2), frame=f, bev=0.02)
  for sg in (-1, 1):
    B.box(glow, (0, sg * (hy + 0.152), h + 0.03), (sx + 0.2, 0.006, 0.025), frame=f)
    B.box(glow, (sg * (hx + 0.152), 0, h + 0.03), (0.006, sy + 0.2, 0.025), frame=f)
  for du in (-1.2, 0.3, 1.5):
    led_bar(B, f, (du, -0.3, h - 0.05), 3.4, along="v", w=0.08)
  # glazing
  def pane(a, b, z0=0.2, z1=h):
    B.add(COLD_GLASS, [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)], [(0, 1, 2, 3)], frame=f, double=True)
  pane((-hx, -hy), (hx, -hy)); pane((-hx, hy), (hx, hy)); pane((-hx, -hy), (-hx, hy))
  pane((hx, -hy), (hx, -1.0)); pane((hx, 1.0), (hx, hy)); pane((hx, -1.0), (hx, 1.0), 2.66, h)
  # doorway toward the forklift lane: stainless frame, strip curtain, threshold, bollards
  for sg in (-1, 1):
    cbox(B, STAINLESS, (hx, sg * 1.05, 1.33), (0.12, 0.10, 2.66), frame=f, bev=0.01)
    bollard(B, f, hx + 0.26, sg * 1.42)
  cbox(B, STAINLESS, (hx, 0, 2.66), (0.14, 2.2, 0.12), frame=f, bev=0.01)
  B.box(DARK, (hx + 0.03, 0, 2.585), (0.03, 2.0, 0.03), frame=f)
  for k in range(12):
    y0 = -0.99 + k * 0.165
    xo = hx + (0.024 if k % 2 else 0.036)
    B.add(STRIP, [(xo, y0, 0.03), (xo, y0 + 0.2, 0.03), (xo, y0 + 0.2, 2.58), (xo, y0, 2.58)], [(0, 1, 2, 3)], frame=f, double=True)
  B.box(TREAD, (hx + 0.05, 0, 0.008), (0.5, 2.0, 0.016), frame=f)
  hazard(B, f, (hx + 0.36, -1.0), (hx + 0.36, 1.0), 0.08, z=0.018)
  # temperature controller beside the door
  ft = f.sub(hx + 0.085, 1.62, math.pi / 2)
  cbox(B, DARK, (0, 0.02, 1.55), (0.42, 0.04, 0.30), frame=ft, bev=0.008)
  B.box(SCREEN, (0, -0.002, 1.58), (0.34, 0.004, 0.16), frame=ft)
  B.text(UI_C, "2.0 C", ft.sub(0, -0.005), 0.085, depth=0.003, z=1.545)
  for k, m in enumerate((LED_GREEN, UI_C, UI_A)):
    B.box(m, (-0.12 + 0.12 * k, -0.002, 1.445), (0.05, 0.004, 0.02), frame=ft)
  # evaporator hung under the ceiling on the back wall, fed by copper lines from the roof unit
  fe = f.sub(-0.1, hy - 0.42)
  cbox(B, GREY, (0, 0, h - 0.42), (1.6, 0.5, 0.42), frame=fe, bev=0.015)
  for du in (-0.5, 0.0, 0.5):
    B.tube(DARK, fe.pt(du, -0.252, h - 0.42), fe.pt(du, -0.262, h - 0.42), 0.17, n=14)
    B.tube(BLACK, fe.pt(du, -0.262, h - 0.42), fe.pt(du, -0.266, h - 0.42), 0.15, n=14)
    B.tube(ALU, fe.pt(du, -0.266, h - 0.42), fe.pt(du, -0.275, h - 0.42), 0.04, n=8)
  for du in (-0.7, 0.7):
    B.box(DARK, (du, 0, h - 0.12), (0.03, 0.03, 0.2), frame=fe)
  # roof condensing unit
  fr = f.sub(-0.8, 0.6)
  z0 = h + 0.2
  for dv in (-0.4, 0.4):
    B.box(DARK, (0, dv, z0 + 0.04), (1.5, 0.08, 0.08), frame=fr)
  cbox(B, GREY, (0, 0, z0 + 0.43), (1.6, 1.1, 0.7), frame=fr, bev=0.02)
  for du in (-0.4, 0.4):
    B.lathe(DARK, fr.pt(du, 0, z0 + 0.78), [(0.30, 0.0), (0.30, 0.05), (0.27, 0.05), (0.27, 0.0)], n=18)
    B.disk(BLACK, fr.pt(du, 0, 0)[:2], 0.27, z0 + 0.785, n=18)
    for k in range(3):
      a = k * math.pi / 3
      B.box(ALU, (du, 0, z0 + 0.82), (0.54, 0.014, 0.008), frame=fr, yaw=a)
    B.cyl(ALU, (du, 0, z0 + 0.79), 0.05, 0.045, n=8, frame=fr)
  for k in range(7):
    B.box(DARK, (0, -0.553, z0 + 0.2 + 0.07 * k), (1.3, 0.008, 0.03), frame=fr)
  for dv in (0.0, 0.07):
    pipe(B, COPPER, [fr.pt(0.3 + dv, 0.55, z0 + 0.3), fr.pt(0.3 + dv, 0.9, z0 + 0.3), fr.pt(0.3 + dv, 0.9, z0 + 0.06),
                     f.pt(-0.5 + dv, hy + 0.22, h + 0.26), f.pt(-0.5 + dv, hy + 0.22, h - 0.4), f.pt(-0.5 + dv, hy - 0.17, h - 0.4)], 0.014, n=6, bend=0.06)
  # signage
  cbox(B, SIGN_BG, (0, -hy - 0.11, h - 0.45), (3.4, 0.05, 0.56), frame=f, bev=0.008)
  B.box(glow, (0, -hy - 0.137, h - 0.69), (3.2, 0.005, 0.018), frame=f)
  B.text(SIGN_TXT, "COLD ROOM  2 C", f.sub(0, -hy - 0.137), 0.30, z=h - 0.56)
  # forklift lane to the dock door
  ul = L.FORKLIFT_LANE_U
  for du in (-0.75, 0.75):
    B.box(YELLOW, (ul + du, 2.6, 0.013), (0.09, 10.4, 0.004), frame=fz)
  hazard(B, fz, (ul - 0.7, L.FORKLIFT_DROP_V + 0.9), (ul + 0.7, L.FORKLIFT_DROP_V + 0.9), 0.14, z=0.013)
  hazard(B, fz, (ul - 0.7, L.FORKLIFT_PICK_V - 0.9), (ul + 0.7, L.FORKLIFT_PICK_V - 0.9), 0.14, z=0.013)
  for k in range(4):                                                                     # direction chevrons
    vv = 0.4 + 1.5 * k
    B.add(YELLOW, [(ul - 0.3, vv, 0.013), (ul, vv + 0.3, 0.013), (ul + 0.3, vv, 0.013), (ul + 0.3, vv + 0.14, 0.013), (ul, vv + 0.44, 0.013), (ul - 0.3, vv + 0.14, 0.013)],
          [(0, 5, 4, 1), (1, 4, 3, 2)], fz, double=True)
  B.text(mat("lane_text", (0.96, 0.78, 0.10, 1)), "ROBOT FORKLIFT LANE", fz.sub(ul + 1.15, 2.4, math.pi / 2), 0.20, upright=False, depth=0.004, z=0.012)
  B.text(SIGN_TXT, "DISPATCH DOCK", fz.sub(0, 8.0, math.pi), 0.34, z=2.95)


# ----------------------------------------------------------------------------
# 8 HARVEST HALL
# ----------------------------------------------------------------------------
_STAND_TXT = ("FRESH TODAY", "PICKED AT DAWN", "GROWN RIGHT HERE", "ZERO FOOD MILES", "TASTE THE LOOP")


def market_stand(B: Builder, f: Frame, width: float = 2.1, label: str = "FRESH TODAY") -> None:
  """Three-step timber display stand under a striped awning, front toward local -v.
  Shelf tops stay at z = 0.445 + 0.30 k (the produce props are placed on them)."""
  for k in range(3):
    cbox(B, TIMBER, (0, 0.22 * k, 0.42 + 0.30 * k), (width, 0.46, 0.05), frame=f, bev=0.006)
    B.box(TIMBER_D, (0, 0.22 * k + 0.20, 0.215 + 0.30 * k), (width - 0.1, 0.03, 0.36), frame=f)
    for j in range(4):                                                                    # chalk price cards
      B.box(CHALK_BD, (-0.79 + j * 0.525, 0.22 * k - 0.234, 0.40 + 0.30 * k), (0.11, 0.006, 0.07), frame=f)
      B.box(CHALK, (-0.79 + j * 0.525, 0.22 * k - 0.2375, 0.40 + 0.30 * k), (0.06, 0.002, 0.012), frame=f)
  for sg in (-1, 1):
    cbox(B, TIMBER_D, (sg * (width / 2 - 0.035), 0.22, 0.52), (0.05, 0.90, 1.04), frame=f, bev=0.006)
    cbox(B, TIMBER_D, (sg * (width / 2 + 0.03), 0.66, 1.085), (0.05, 0.05, 2.17), frame=f, bev=0.005)
    cbox(B, TIMBER_D, (sg * (width / 2 + 0.03), -0.28, 0.975), (0.05, 0.05, 1.95), frame=f, bev=0.005)
    beam(B, TIMBER_D, f.pt(sg * (width / 2 + 0.03), 0.80, 2.172), f.pt(sg * (width / 2 + 0.03), -0.55, 1.902), 0.04, 0.05)
  B.box(CHALK_BD, (0, -0.2, 0.215), (width - 0.16, 0.016, 0.33), frame=f)
  B.box(TIMBER_D, (0, -0.2, 0.025), (width - 0.1, 0.03, 0.05), frame=f)
  B.text(CHALK, label, f.sub(0, -0.209), 0.105, depth=0.003, z=0.175)
  for (vv, zz) in ((0.80, 2.172), (-0.55, 1.902)):
    B.box(TIMBER_D, (0, vv, zz), (width + 0.34, 0.04, 0.04), frame=f)
  n = 7
  w = (width + 0.4) / n
  for k in range(n):
    m = CANVAS if k % 2 == 0 else CANVAS_S
    x0, x1 = -(width + 0.4) / 2 + k * w, -(width + 0.4) / 2 + (k + 1) * w
    B.add(m, [(x0, -0.6, 1.915), (x1, -0.6, 1.915), (x1, 0.84, 2.203), (x0, 0.84, 2.203)], [(0, 1, 2, 3)], f, double=True)
    B.add(m, [(x0, -0.6, 1.915), (x1, -0.6, 1.915), (x1, -0.6, 1.82), ((x0 + x1) / 2, -0.6, 1.75), (x0, -0.6, 1.82)], [(0, 4, 3, 2, 1)], f, double=True)


def build_zone_hall(B: Builder) -> None:
  B.group = "zone_hall"
  zn = L.ZONE_BY_KEY["hall"]; fz = zframe(zn)
  acc_m, glow = zone_mat(zn), zone_mat(zn, "glow")
  cu, cv = L.HALL_CENTER
  fc = fz.sub(cu, cv)
  R = L.HALL_CANOPY_R
  # timber deck with a dark border board and an accent inlay
  B.cyl(TIMBER, fc.pt(0, 0, 0), R + 0.4, 0.02, n=48)
  B.cyl(TIMBER_D, fc.pt(0, 0, 0), R + 0.5, 0.012, n=48)
  B.sector(acc_m, R + 0.24, R + 0.30, 0, 360, 0.02, 0.0225, seg_deg=7.5, frame=fc)
  B.sector(DARK, 1.30, 1.36, 0, 360, 0.02, 0.0225, seg_deg=10, frame=fc)
  # six tree columns: concrete footing, steel shoe, tapered timber shaft, collar, three branches
  for k in range(6):
    a = math.radians(60 * k + 30)
    px, py = (R - 0.5) * math.cos(a), (R - 0.5) * math.sin(a)
    B.lathe(CONCRETE, fc.pt(px, py, 0.02), [(0.24, 0.0), (0.24, 0.08), (0.20, 0.12), (0.0, 0.12)], n=14)
    B.lathe(DARK, fc.pt(px, py, 0.14), [(0.15, 0.0), (0.15, 0.24), (0.135, 0.26), (0.0, 0.26)], n=12)
    B.lathe(TIMBER, fc.pt(px, py, 0.40), [(0.12, 0.0), (0.115, 1.6), (0.10, 2.9)], n=12)
    B.lathe(DARK, fc.pt(px, py, 3.12), [(0.125, 0.0), (0.125, 0.12), (0.0, 0.12)], n=12)
    for da in (-0.5, 0.0, 0.5):
      B.tube(TIMBER, fc.pt(px, py, 3.2), fc.pt(px * 0.72 + 0.9 * math.cos(a + da * 2), py * 0.72 + 0.9 * math.sin(a + da * 2), 4.2), 0.05, n=6, r1=0.038)
  # rafters, membrane, ring beams
  for k in range(48):
    a = math.radians(k * 7.5)
    beam(B, TIMBER if k % 2 else TIMBER_D, fc.pt(1.0 * math.cos(a), 1.0 * math.sin(a), 4.55), fc.pt((R + 0.5) * math.cos(a), (R + 0.5) * math.sin(a), 4.15), 0.05, 0.11)
  vs = []
  for k in range(48):
    a = math.radians(k * 7.5 + 3.75)
    vs.append(fc.pt(0.95 * math.cos(a), 0.95 * math.sin(a), 4.625)); vs.append(fc.pt((R + 0.62) * math.cos(a), (R + 0.62) * math.sin(a), 4.205))
  B.add(ROOF_ETFE, vs, [(2 * k, 2 * k + 1, (2 * k + 3) % 96, (2 * k + 2) % 96) for k in range(48)], double=True)
  B.sector(TIMBER_D, R + 0.38, R + 0.56, 0, 360, 4.06, 4.20, seg_deg=7.5, frame=fc)
  B.sector(glow, R + 0.30, R + 0.38, 0, 360, 4.06, 4.10, seg_deg=7.5, frame=fc)
  B.sector(DARK, 0.88, 1.06, 0, 360, 4.48, 4.66, seg_deg=15, frame=fc)
  # festoon bulbs under the ring beam + pendant lamps
  acc = Acc()
  for k in range(30):
    a = math.radians(12 * k + 6)
    c = fc.pt((R + 0.2) * math.cos(a), (R + 0.2) * math.sin(a), 3.93)
    B.add(LED_WARM, [(c[0] + 0.035 * dx, c[1] + 0.035 * dy, c[2] + 0.045 * dz) for (dx, dy, dz) in
                     ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))],
          [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)])
    B.tube(BLACK, (c[0], c[1], c[2] + 0.04), (c[0], c[1], 4.06), 0.008, n=4)
  for k in range(6):
    a = math.radians(60 * k)
    c = fc.pt(2.05 * math.cos(a), 2.05 * math.sin(a), 3.05)
    B.tube(BLACK, (c[0], c[1], c[2] + 0.2), (c[0], c[1], 4.40), 0.005, n=4)
    B.lathe(DARK, c, [(0.0, 0.22), (0.035, 0.21), (0.05, 0.13), (0.19, 0.0), (0.18, 0.0), (0.04, 0.12), (0.0, 0.125)], n=14)
    acc.blob(LED_WARM, (c[0], c[1], c[2] + 0.05), 0.05)
  acc.flush(B)
  # market stands in an arc on the outer half, open toward the Loop
  for k, a_deg in enumerate((18, 54, 90, 126, 162)):
    a = math.radians(a_deg)
    market_stand(B, fc.sub(3.35 * math.cos(a), 3.35 * math.sin(a), a - math.pi / 2), label=_STAND_TXT[k])
  # hero plinth under the rotating "today's harvest" display (turntable disc starts at z = 0.58)
  B.lathe(CONCRETE, fc.pt(0, 0, 0.02), [(0.86, 0.0), (0.86, 0.07), (0.95, 0.09), (0.95, 0.47), (0.92, 0.50), (0.0, 0.50)], n=36)
  B.sector(glow, 0.865, 0.94, 0, 360, 0.085, 0.095, seg_deg=10, frame=fc)
  B.lathe(acc_m, fc.pt(0, 0, 0.52), [(0.0, 0.0), (0.98, 0.0), (1.0, 0.012), (1.0, 0.03), (0.98, 0.04), (0.0, 0.04)], n=36)
  for k in range(24):
    a = math.radians(15 * k)
    B.box(TIMBER, (0.957 * math.cos(a), 0.957 * math.sin(a), 0.30), (0.014, 0.16, 0.34), frame=fc, yaw=a)
  # sign hung from the ring beam facing the Loop
  fsn = fc.sub(0, -R - 0.42)
  cbox(B, SIGN_BG, (0, 0, 3.72), (5.4, 0.10, 0.62), frame=fsn, bev=0.012)
  B.box(glow, (0, -0.052, 3.46), (5.1, 0.006, 0.02), frame=fsn)
  B.text(SIGN_TXT, "TODAY'S HARVEST", fsn.sub(0, -0.055), 0.40, z=3.56)
  for du in (-2.0, 2.0):
    B.box(DARK, (du, 0.0, 4.07), (0.04, 0.04, 0.10), frame=fsn)
  for du in (-2.6, 2.6):
    cbox(B, DARK, (du, 0.02, 2.02), (0.08, 0.08, 4.04), frame=fsn, bev=0.008)
    base_plate(B, fsn, du, 0.02, size=0.2, material=DARK)
  # arrivals plinth where the Harvest Express conveyor ends (top stays at z = 0.75)
  ex, ey = L.express_point(L.EXPRESS_LEN + 0.75)
  fa = Frame(ex, ey, math.radians(L.EXPRESS_DIR_DEG) - math.pi / 2)        # +v = conveyor travel direction
  B.box(DARK, (0, 0, 0.03), (1.40, 1.40, 0.06), frame=fa)
  B.box(TIMBER_D, (0, 0, 0.39), (1.46, 1.46, 0.66), frame=fa)
  for sg in (-1, 1):
    for k in range(9):                                                      # vertical slat cladding
      du = -0.68 + 0.17 * k
      B.box(TIMBER, (du, sg * 0.737, 0.39), (0.13, 0.014, 0.64), frame=fa)
      B.box(TIMBER, (sg * 0.737, du, 0.39), (0.014, 0.13, 0.64), frame=fa)
    for s2 in (-1, 1):
      B.box(DARK, (sg * 0.735, s2 * 0.735, 0.39), (0.05, 0.05, 0.66), frame=fa)
  # accent rim at z = 0.75 around the conveyor's own deck plate (fleet.py express_deck, 1.48 m square, top 0.75);
  # the field inside the rim sits just below that plate so the two never z-fight
  for sg in (-1, 1):
    B.box(acc_m, (0, sg * 0.762, 0.735), (1.56, 0.036, 0.03), frame=fa)
    B.box(acc_m, (sg * 0.762, 0, 0.735), (0.036, 1.488, 0.03), frame=fa)
  B.box(acc_m, (0, 0, 0.7225), (1.49, 1.49, 0.005), frame=fa)
  B.box(glow, (0, -0.752, 0.09), (1.3, 0.006, 0.02), frame=fa)
  cbox(B, SIGN_BG, (0, 0.9, 1.75), (1.9, 0.06, 0.46), frame=fa, bev=0.008)
  for sg in (-1, 1):
    cbox(B, DARK, (sg * 0.9, 0.9, 0.98), (0.05, 0.05, 1.96), frame=fa, bev=0.006)
    base_plate(B, fa, sg * 0.9, 0.9, size=0.16, material=DARK)
  B.text(SIGN_TXT, "ARRIVALS", fa.sub(0, 0.865), 0.24, z=1.65)
  B.text(glow, "FRESH FROM THE COLD DOCK", fa.sub(0, 0.865), 0.07, z=1.54)


# ----------------------------------------------------------------------------
# i ENTRANCE: relief map of the Loop + welcome wall + mission control deck
# ----------------------------------------------------------------------------
def build_zone_entrance(B: Builder) -> None:
  B.group = "zone_entrance"
  zn = L.ZONE_BY_KEY["entrance"]; fz = zframe(zn)
  g_grow, g_care = zone_mat(L.ZONE_BY_KEY["grow"], "glow"), zone_mat(L.ZONE_BY_KEY["care"], "glow")
  # ---- relief map table: the whole campus at 1:16 under a little glass dome ----
  fm = fz.sub(-1.5, -2.2)
  s = 1.0 / 16.0
  B.lathe(CONCRETE, fm.pt(0, 0, 0), [(1.08, 0.0), (1.08, 0.06), (1.20, 0.09), (1.20, 0.80), (1.14, 0.86), (0.0, 0.86)], n=40)
  B.sector(g_care, 1.09, 1.19, 0, 360, 0.062, 0.075, seg_deg=9, frame=fm)
  B.lathe(DARK, fm.pt(0, 0, 0.86), [(0.0, 0.0), (1.56, 0.0), (1.62, 0.02), (1.62, 0.05), (0.0, 0.05)], n=48)
  B.lathe(ALU, fm.pt(0, 0, 0.86), [(1.62, 0.015), (1.645, 0.02), (1.645, 0.07), (1.62, 0.075), (1.60, 0.07), (1.60, 0.05)], n=48)
  f0 = Frame(fm.x, fm.y, 0.0, 0.91)
  B.sector(mat("map_base", (0.86, 0.86, 0.83, 1), roughness=0.7, tex="concrete", tile=1.0), 0, L.DOME_BASE_R * s, 0, 360, 0, 0.004, seg_deg=6, frame=f0)
  B.sector(SIGN_TXT, L.LOOP_R_IN * s, L.LOOP_R_OUT * s, 0, 360, 0, 0.012, seg_deg=6, frame=f0)
  B.sector(DARK, L.DOME_BASE_R * s, L.DOME_BASE_R * s + 0.02, 0, 360, 0, 0.03, seg_deg=6, frame=f0)
  cbox(B, mat("core_line", (0.10, 0.45, 0.32, 1)), (0, 0, 0.016), (2 * L.CORE_HALF_X * s, 2 * L.CORE_HALF_Y * s, 0.024), frame=f0, bev=0.004)
  for z in L.ZONES:
    B.sector(zone_mat(z), L.ZONE_R_IN * s, L.ZONE_R_OUT * s, z.theta - z.span / 2 + 0.6, z.theta + z.span / 2 - 0.6, 0, 0.02, seg_deg=4, frame=f0)
    x, y = L.polar(L.ZONE_R_MID * s, z.theta)
    B.text(DARK, z.number, Frame(fm.x + x, fm.y + y - 0.05, 0.0, 0.91), 0.16, upright=False, depth=0.006, z=0.02)
  hx, hy = L.polar(L.ZONE_R_MID * s, 180.0)
  red = mat("you_are_here", (0.95, 0.15, 0.15, 1), emission=0.7)
  B.lathe(red, (fm.x + hx, fm.y + hy, 0.93), [(0.0, 0.0), (0.012, 0.05), (0.04, 0.10), (0.03, 0.135), (0.0, 0.145)], n=10)
  rd, hd = L.DOME_BASE_R * s, 0.85
  B.lathe(GLASS, (fm.x, fm.y, 0.94), [(rd * math.cos(t), hd * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)], n=32)
  # ---- welcome wall ----
  fw = fz.sub(1.9, -2.6)
  cbox(B, DARK, (0, 0, 0.05), (2.76, 0.30, 0.10), frame=fw, bev=0.012)
  cbox(B, SIGN_BG, (0, 0, 1.55), (2.6, 0.16, 2.9), frame=fw, bev=0.012)
  for sg in (-1, 1):
    cbox(B, ALU, (sg * 1.33, 0, 1.55), (0.06, 0.22, 2.94), frame=fw, bev=0.008)
  B.box(g_grow, (0, 0, 3.012), (2.6, 0.12, 0.024), frame=fw)
  for k in range(20):
    B.box(TIMBER, (-1.2 + 2.4 * k / 19, -0.088, 0.56), (0.085, 0.022, 0.86), frame=fw)
  B.box(g_grow, (0, -0.085, 2.2), (2.2, 0.01, 0.02), frame=fw)
  B.text(SIGN_TXT, "ROBOFARM ONE", fw.sub(0, -0.081), 0.26, z=2.40)
  B.text(SIGN_TXT, "THE INDOOR FARM OF THE FUTURE", fw.sub(0, -0.081), 0.095, z=2.02)
  for i, line in enumerate(("SEED TO SHELF UNDER ONE DOME", "FOLLOW THE LOOP CLOCKWISE", "1 SEED  2 PROPAGATE  3 GROW  4 CARE", "5 HARVEST  6 PACK  7 STORE  8 HARVEST HALL")):
    B.text(SIGN_TXT if i < 2 else g_grow, line, fw.sub(0, -0.081), 0.075, z=1.74 - i * 0.2)
  # ---- mission control: raised deck, glass balustrade, console arc, video wall ----
  fmc = fz.sub(0.0, 2.6)
  B.lathe(DARK, fmc.pt(0, 0, 0), [(2.24, 0.0), (2.24, 0.04), (2.30, 0.06), (2.30, 0.28), (2.28, 0.30), (0.0, 0.30)], n=48)
  B.sector(g_care, 2.25, 2.33, 0, 360, 0.045, 0.058, seg_deg=7.5, frame=fmc)
  B.sector(RUBBER, 0.0, 2.1, 0, 360, 0.30, 0.304, seg_deg=7.5, frame=fmc)
  B.sector(ALU, 2.1, 2.14, 0, 360, 0.30, 0.306, seg_deg=7.5, frame=fmc)
  cbox(B, DARK, (0, -2.42, 0.075), (1.5, 0.45, 0.15), frame=fmc, bev=0.012)
  B.box(TREAD, (0, -2.42, 0.152), (1.44, 0.40, 0.006), frame=fmc)
  for (a0, a1) in ((196, 252), (288, 344)):
    B.sector(GLASS, 2.195, 2.205, a0 + 1, a1 - 1, 0.40, 1.28, seg_deg=7, frame=fmc)
    B.sector(ALU, 2.17, 2.23, a0, a1, 1.30, 1.34, seg_deg=7, frame=fmc)
    for a in np.linspace(a0, a1, 5):
      ar = math.radians(a)
      B.cyl(ALU, (2.2 * math.cos(ar), 2.2 * math.sin(ar), 0.30), 0.022, 1.0, n=8, frame=fmc)
  # console arc facing the video wall (+v)
  B.sector(WHITE, 1.22, 1.80, 38, 142, 1.02, 1.06, seg_deg=6.5, frame=fmc)
  B.sector(DARK, 1.76, 1.79, 38, 142, 0.30, 1.02, seg_deg=6.5, frame=fmc)
  B.sector(g_care, 1.79, 1.795, 40, 140, 0.36, 0.38, seg_deg=6.5, frame=fmc)
  for a in (38.5, 64, 90, 116, 141.5):
    ar = math.radians(a)
    B.box(DARK, (1.50 * math.cos(ar), 1.50 * math.sin(ar), 0.66), (0.5, 0.03, 0.72), frame=fmc, yaw=ar)
  charts = ((0.05, 0.11, 0.08, 0.14, 0.10), (0.12, 0.07, 0.10, 0.05, 0.09), (0.06, 0.09, 0.13, 0.11, 0.15))
  for k, a in enumerate((52, 71, 90, 109, 128)):
    ar = math.radians(a)
    fs = fmc.sub(1.62 * math.cos(ar), 1.62 * math.sin(ar), ar - math.pi / 2, 0.30)
    B.cyl(DARK, (0, 0.03, 0.76), 0.09, 0.012, n=12, frame=fs)
    B.box(DARK, (0, 0.03, 0.86), (0.04, 0.02, 0.2), frame=fs)
    cbox(B, DARK, (0, 0, 1.08), (0.54, 0.03, 0.33), frame=fs, bev=0.006)
    B.box(SCREEN, (0, -0.016, 1.08), (0.50, 0.004, 0.29), frame=fs)
    um = (UI_C, UI_G, UI_A)[k % 3]
    ui_bars(B, fs, -0.22, 0.97, 0.2, charts[k % 3], um, v=-0.02)
    for j in range(3):
      B.box((UI_G, UI_C, UI_A)[(j + k) % 3], (0.12, -0.02, 1.16 - 0.06 * j), (0.18 - 0.04 * j, 0.004, 0.018), frame=fs)
    ui_line(B, fs, [(0.02, 0.99), (0.08, 1.02), (0.14, 1.00), (0.22, 1.05)], UI_C if um != UI_C else UI_G, t=0.008, v=-0.02)
    cbox(B, DARK, (0, -0.30, 0.772), (0.38, 0.13, 0.016), frame=fs, bev=0.004)            # keyboard
    B.box(GREY, (0, -0.30, 0.781), (0.34, 0.10, 0.003), frame=fs)
  for a in (64, 90, 116):                                                                 # operator chairs
    ar = math.radians(a)
    fch = fmc.sub(0.80 * math.cos(ar), 0.80 * math.sin(ar), ar - math.pi / 2, 0.304)
    for j in range(5):
      aj = 2 * math.pi * j / 5
      B.box(DARK, (0.13 * math.cos(aj), 0.13 * math.sin(aj), 0.035), (0.26, 0.035, 0.025), frame=fch, yaw=aj)
    B.cyl(ALU, (0, 0, 0.04), 0.022, 0.40, n=8, frame=fch)
    cbox(B, RUBBER, (0, 0, 0.47), (0.46, 0.44, 0.07), frame=fch, bev=0.02)
    cbox(B, RUBBER, (0, -0.21, 0.80), (0.42, 0.06, 0.46), frame=fch, bev=0.02)
    B.box(DARK, (0, -0.225, 0.54), (0.06, 0.02, 0.14), frame=fch)
  # video wall
  fv = fmc.sub(0, 2.0)
  for sg in (-1, 1):
    cbox(B, DARK, (sg * 2.0, 0.02, 1.75), (0.10, 0.10, 3.5), frame=fv, bev=0.01)
    base_plate(B, fv, sg * 2.0, 0.02, size=0.24, material=DARK)
  cbox(B, DARK, (0, 0.02, 2.3), (3.92, 0.10, 1.62), frame=fv, bev=0.012)
  cbox(B, SIGN_BG, (0, 0.02, 3.26), (3.92, 0.08, 0.30), frame=fv, bev=0.008)
  B.text(SIGN_TXT, "MISSION CONTROL", fv.sub(0, -0.022), 0.2, z=3.17)
  B.box(g_care, (0, -0.032, 3.115), (3.9, 0.006, 0.014), frame=fv)
  for k in range(3):
    fs = fv.sub(-1.28 + k * 1.28, -0.034)
    B.box(SCREEN, (0, 0, 2.3), (1.24, 0.006, 1.5), frame=fs)
    B.box((UI_G, UI_C, UI_A)[k], (0, -0.004, 3.0), (1.1, 0.004, 0.012), frame=fs)
  fs = fv.sub(-1.28, -0.034)
  B.text(UI_G, "YIELD TODAY", fs.sub(-0.52, -0.004), 0.085, depth=0.003, align="LEFT", z=2.86)
  ui_bars(B, fs, -0.52, 1.68, 1.04, (0.42, 0.66, 0.5, 0.84, 0.72, 0.95, 0.6, 0.78), UI_G)
  ui_line(B, fs, [(-0.52, 2.2), (-0.3, 2.42), (-0.05, 2.36), (0.2, 2.62), (0.52, 2.72)], UI_A, t=0.016, v=-0.008)
  B.box(UI_G, (0, -0.004, 1.66), (1.08, 0.004, 0.008), frame=fs)
  fs = fv.sub(0, -0.034)
  B.text(UI_C, "ROBOFARM ONE", fs.sub(0, -0.004), 0.12, depth=0.003, z=2.80)
  B.text(SIGN_TXT, "12 ROBOTS ONLINE", fs.sub(0, -0.004), 0.07, depth=0.003, z=2.64)
  for j, z in enumerate(L.ZONES):                                                         # one status tile per zone
    cu_, cz_ = -0.42 + 0.28 * (j % 4), 2.36 - 0.26 * (j // 4)
    B.box(zone_mat(z, "glow"), (cu_, -0.004, cz_), (0.24, 0.004, 0.2), frame=fs)
    B.text(DARK, z.number, fs.sub(cu_, -0.007), 0.11, depth=0.003, z=cz_ - 0.05)
  fs = fv.sub(1.28, -0.034)
  B.text(UI_A, "CLIMATE", fs.sub(-0.52, -0.004), 0.085, depth=0.003, align="LEFT", z=2.86)
  for j, (lab, frac, m) in enumerate((("TEMP 22 C", 0.62, UI_A), ("RH 68", 0.68, UI_C), ("CO2 900", 0.8, UI_G), ("EC 1.8", 0.45, UI_C), ("PH 5.9", 0.55, UI_G))):
    zz = 2.62 - 0.2 * j
    B.text(SIGN_TXT, lab, fs.sub(-0.52, -0.004), 0.055, depth=0.003, align="LEFT", z=zz)
    B.box(DARK, (0.22, -0.004, zz + 0.025), (0.6, 0.003, 0.05), frame=fs)
    B.box(m, (-0.08 + 0.3 * frac, -0.006, zz + 0.025), (0.6 * frac, 0.004, 0.036), frame=fs)
  ui_line(B, fs, [(-0.52, 1.72), (-0.34, 1.80), (-0.16, 1.74), (0.04, 1.62 + 0.24), (0.26, 1.78), (0.52, 1.9)], UI_C, t=0.014, v=-0.008)


STEPS = [("zone_grow", build_zone_grow), ("zone_care", build_zone_care), ("zone_seed", build_zone_seed),
         ("zone_propagate", build_zone_propagate), ("zone_reset", build_zone_reset), ("zone_harvest", build_zone_harvest),
         ("zone_pack", build_zone_pack), ("zone_store", build_zone_store), ("zone_hall", build_zone_hall),
         ("zone_entrance", build_zone_entrance)]
