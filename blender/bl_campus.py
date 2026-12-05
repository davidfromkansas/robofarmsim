"""Dome, floors, wayfinding and landscape of RoboFarm One (Blender side).

The campus shell: geodesic glass dome on a concrete ring wall, the suspended light halo, The Loop
promenade and zone floors, wayfinding, and the grounds outside (lawn, service road, delivery truck).
Layout comes from campus_layout.py; textures from tex_common.py (shared) and tex_shell.py (shell_*).
"""
from __future__ import annotations

import math
import os
import sys

import bmesh
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import campus_layout as L
from bl_core import Builder, Frame, WORLD, mat, mix

# shared neutrals
CONCRETE = mat("concrete", (0.74, 0.74, 0.72, 1), specular=0.1, shininess=0.1)
WHITE = mat("white_steel", (0.94, 0.95, 0.96, 1), specular=0.5, shininess=0.7)
DARK = mat("dark_steel", (0.17, 0.19, 0.22, 1), specular=0.4, shininess=0.6)
GREY = mat("grey_steel", (0.56, 0.59, 0.62, 1), specular=0.5, shininess=0.7)
TIMBER = mat("timber", (0.74, 0.53, 0.33, 1), specular=0.08, shininess=0.1)
TIMBER_D = mat("timber_dark", (0.50, 0.33, 0.20, 1), specular=0.08, shininess=0.1)
GLASS = mat("glass_clear", (0.78, 0.92, 0.97, 0.20), specular=0.9, shininess=0.9)
SOIL = mat("soil", (0.22, 0.16, 0.11, 1), specular=0.02, shininess=0.02)
LEAF = mat("leaf", (0.20, 0.55, 0.18, 1), specular=0.12, shininess=0.2)
LEAF_L = mat("leaf_light", (0.45, 0.74, 0.22, 1), specular=0.12, shininess=0.2)
LEAF_D = mat("leaf_dark", (0.10, 0.36, 0.14, 1), specular=0.12, shininess=0.2)
LEAF_R = mat("leaf_red", (0.48, 0.12, 0.22, 1), specular=0.12, shininess=0.2)
SIGN_BG = mat("sign_panel", (0.10, 0.12, 0.14, 1), specular=0.2, shininess=0.3)
SIGN_TXT = mat("sign_text", (0.97, 0.97, 0.94, 1), emission=0.55, specular=0.0)
LED_W = mat("led_white", (1.0, 0.98, 0.92, 1), emission=1.0, specular=0.0)
LED_M = mat("led_magenta", (0.98, 0.40, 0.95, 1), emission=1.0, specular=0.0)
WATER = mat("water", (0.16, 0.50, 0.66, 0.78), specular=0.9, shininess=0.9)
FLOOR_LOOP = mat("floor_loop", (0.93, 0.92, 0.88, 1), specular=0.22, shininess=0.45, roughness=0.35, tex="concrete", tile=3.2)
GRASS = mat("grass", (1.0, 1.0, 1.0, 1), specular=0.02, shininess=0.02, roughness=0.95, tex="shell_grass", tile=6.0)
ASPHALT = mat("asphalt", (1.0, 1.0, 1.0, 1), specular=0.06, shininess=0.08, roughness=0.9, tex="shell_asphalt", tile=3.0)


def zone_mat(z: L.Zone, kind: str = "accent") -> str:
  if kind == "accent":
    return mat(f"zone_{z.key}", (*z.color, 1), specular=0.15, shininess=0.3)
  if kind == "glow":
    return mat(f"zone_{z.key}_glow", (*z.color, 1), emission=0.9, specular=0.0)
  if kind == "paint":   # worn floor paint in the zone colour
    return mat(f"zone_{z.key}_paint", (*mix(z.color, (1, 1, 1), 0.08), 1), specular=0.12, shininess=0.25, roughness=0.6,
               tex="metal_painted", tile=0.9)
  return mat(f"zone_{z.key}_floor", (*mix((0.72, 0.73, 0.71), z.color, 0.42), 1), specular=0.3, shininess=0.6,
             roughness=0.3, tex="shell_resin", tile=3.0)


def zframe(z) -> Frame:
  cx, cy, yaw = L.zone_frame(z)
  return Frame(cx, cy, yaw)




# ----------------------------------------------------------------------------
# Shell-only materials (textured). The neutrals above are shared with bl_zones and stay as they are.
# ----------------------------------------------------------------------------
STRUT = mat("dome_strut", (0.95, 0.96, 0.97, 1), specular=0.45, shininess=0.6, roughness=0.4, tex="plastic_grain", tile=1.2)
CAP = mat("dome_cap", (0.30, 0.33, 0.36, 1), specular=0.5, shininess=0.7, roughness=0.35, metallic=0.8)
S_CONC = mat("shell_concrete", (0.82, 0.82, 0.80, 1), specular=0.1, shininess=0.12, roughness=0.75, tex="concrete", tile=2.6)
S_CONC_D = mat("shell_concrete_dark", (0.50, 0.51, 0.51, 1), specular=0.08, shininess=0.1, roughness=0.85, tex="concrete", tile=2.6)
S_STEEL = mat("shell_steel", (0.80, 0.82, 0.84, 1), specular=0.7, shininess=0.8, roughness=0.3, metallic=1.0, tex="steel_brushed", tile=0.8)
S_BRASS = mat("shell_brass", (0.86, 0.68, 0.36, 1), specular=0.75, shininess=0.8, roughness=0.3, metallic=1.0, tex="steel_brushed", tile=0.8)
S_GALV = mat("shell_galv", (0.74, 0.77, 0.80, 1), specular=0.5, shininess=0.6, roughness=0.45, metallic=0.9, tex="galvanized", tile=0.6)
S_WHITE = mat("shell_white_paint", (0.95, 0.96, 0.97, 1), specular=0.45, shininess=0.6, roughness=0.4, tex="plastic_grain", tile=1.2)
S_DARK = mat("shell_dark_paint", (0.16, 0.18, 0.21, 1), specular=0.4, shininess=0.6, roughness=0.45, tex="metal_painted", tile=1.4)
S_GRATE = mat("shell_grate", (0.30, 0.32, 0.34, 1), specular=0.5, shininess=0.6, roughness=0.5, metallic=0.9, tex="rubber_tread", tile=0.5)
S_TACT = mat("shell_tactile", (0.80, 0.80, 0.77, 1), specular=0.5, shininess=0.6, roughness=0.4, tex="shell_tactile", tile=0.4)
S_TACT_Y = mat("shell_tactile_yellow", (0.98, 0.80, 0.16, 1), specular=0.2, shininess=0.3, roughness=0.6, tex="shell_tactile", tile=0.4)
P_WHITE = mat("shell_paint_white", (0.96, 0.96, 0.93, 1), specular=0.1, shininess=0.2, roughness=0.6, tex="metal_painted", tile=0.9)
P_YELLOW = mat("shell_paint_yellow", (0.98, 0.78, 0.12, 1), specular=0.1, shininess=0.2, roughness=0.6, tex="metal_painted", tile=0.9)
JOINT = mat("shell_joint", (0.33, 0.33, 0.32, 1), specular=0.05, shininess=0.05, roughness=0.9)
S_RESIN_D = mat("shell_resin_dark", (0.36, 0.38, 0.40, 1), specular=0.3, shininess=0.6, roughness=0.3, tex="shell_resin", tile=3.0)
PAVER = mat("shell_paver", (1.0, 1.0, 1.0, 1), specular=0.12, shininess=0.2, roughness=0.65, tex="shell_paver", tile=2.4)
PAVER_D = mat("shell_paver_dark", (0.42, 0.43, 0.45, 1), specular=0.15, shininess=0.25, roughness=0.6, tex="shell_paver", tile=2.4)
GRAVEL = mat("shell_gravel", (1.0, 1.0, 1.0, 1), specular=0.05, shininess=0.05, roughness=0.9, tex="shell_gravel", tile=1.1)
MULCH = mat("shell_mulch", (0.50, 0.36, 0.25, 1), specular=0.03, shininess=0.03, roughness=0.95, tex="shell_gravel", tile=0.7)
FIELD = mat("shell_field", (1.0, 0.86, 0.58, 1), specular=0.02, shininess=0.02, roughness=0.95, tex="shell_grass", tile=9.0)
BARK = mat("shell_bark", (1.0, 1.0, 1.0, 1), specular=0.04, shininess=0.05, roughness=0.9, tex="shell_bark", tile=0.9)
S_TIMBER = mat("shell_timber", (0.92, 0.78, 0.60, 1), specular=0.1, shininess=0.15, roughness=0.7, tex="shell_bark", tile=0.45)
FOL = (mat("shell_foliage_mid", (0.62, 0.94, 0.48, 1), specular=0.08, shininess=0.15, roughness=0.7, tex="shell_foliage", tile=1.1),
       mat("shell_foliage_dark", (0.42, 0.70, 0.40, 1), specular=0.08, shininess=0.15, roughness=0.7, tex="shell_foliage", tile=1.1),
       mat("shell_foliage_light", (0.78, 0.98, 0.42, 1), specular=0.08, shininess=0.15, roughness=0.7, tex="shell_foliage", tile=1.1),
       mat("shell_foliage_olive", (0.74, 0.82, 0.52, 1), specular=0.08, shininess=0.15, roughness=0.7, tex="shell_foliage", tile=1.1))
FOL_RED = mat("shell_foliage_red", (0.80, 0.30, 0.42, 1), specular=0.08, shininess=0.15, roughness=0.7, tex="shell_foliage", tile=1.1)
BLOOM = (mat("shell_bloom_white", (0.98, 0.97, 0.92, 1), specular=0.05, shininess=0.1),
         mat("shell_bloom_violet", (0.62, 0.42, 0.90, 1), specular=0.05, shininess=0.1),
         mat("shell_bloom_gold", (0.99, 0.78, 0.18, 1), specular=0.05, shininess=0.1))
SIGN_FACE = mat("sign_face", (0.16, 0.19, 0.23, 1), emission=0.12, specular=0.5, shininess=0.8)
LED_WARM = mat("shell_led_warm", (1.0, 0.90, 0.70, 1), emission=1.0, specular=0.0)
LED_RED = mat("shell_led_red", (0.95, 0.10, 0.08, 1), emission=0.8, specular=0.2)
LED_AMBER = mat("shell_led_amber", (1.0, 0.62, 0.10, 1), emission=0.8, specular=0.2)
TYRE = mat("shell_tyre", (0.12, 0.12, 0.13, 1), specular=0.1, shininess=0.15, roughness=0.85, tex="rubber_tread", tile=0.35)


# ----------------------------------------------------------------------------
# Modelling helpers (real Blender bevels, oriented boxes / lathes, foliage)
# ----------------------------------------------------------------------------
_MESH_CACHE: dict = {}


def _bm_arrays(bm):
  bm.verts.ensure_lookup_table()
  bm.verts.index_update()
  return (np.array([v.co[:] for v in bm.verts], dtype=np.float64).reshape(-1, 3),
          [tuple(v.index for v in f.verts) for f in bm.faces])


def _bevel_box(sx: float, sy: float, sz: float, bev: float, segs: int):
  """Unit-centred box with bevelled edges (Blender bevel op), cached."""
  key = ("box", round(sx, 4), round(sy, 4), round(sz, 4), round(bev, 4), segs)
  if key not in _MESH_CACHE:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts[:])
    b = min(bev, 0.49 * min(sx, sy, sz))
    if b > 1e-5:
      bmesh.ops.bevel(bm, geom=bm.edges[:], offset=b, offset_type="OFFSET", segments=segs, profile=0.5, affect="EDGES")
      _flatten_big_faces(bm)
    _MESH_CACHE[key] = _bm_arrays(bm)
    bm.free()
  return _MESH_CACHE[key]


def _flatten_big_faces(bm, min_area: float = 0.12) -> None:
  """Insets the large flat faces by a hair so their normals stay flat next to smooth-shaded bevels."""
  big = [f for f in bm.faces if f.calc_area() > min_area]
  if big:
    bmesh.ops.inset_individual(bm, faces=big, thickness=0.004, use_even_offset=True)


def bbox(B: Builder, material, center, size, bev: float = 0.012, frame=None, yaw: float = 0.0, segs: int = 2, group=None) -> None:
  """Box with rounded (2-segment) bevels so edges catch the light (segs=1 gives a plain box for small parts)."""
  vs, fs = _bevel_box(size[0], size[1], size[2], bev if segs > 1 else 0.0, segs)   # segs=1: plain box (cheap)
  c, s = math.cos(yaw), math.sin(yaw)
  out = np.stack([center[0] + c * vs[:, 0] - s * vs[:, 1], center[1] + s * vs[:, 0] + c * vs[:, 1], center[2] + vs[:, 2]], 1)
  B.add(material, out, fs, frame, group)


def bprism(B: Builder, material, pts, a0: float, a1: float, bev: float = 0.0, frame=None, axis: str = "u", segs: int = 2,
           group=None) -> None:
  """Extrudes a (v, z) profile along local u (axis='u') or a (u, z) profile along local v, then bevels."""
  bm = bmesh.new()
  if axis == "u":
    vs = [bm.verts.new((a0, p[0], p[1])) for p in pts]
    d = (a1 - a0, 0, 0)
  else:
    vs = [bm.verts.new((p[0], a0, p[1])) for p in pts]
    d = (0, a1 - a0, 0)
  f = bm.faces.new(vs)
  r = bmesh.ops.extrude_face_region(bm, geom=[f])
  bmesh.ops.translate(bm, vec=d, verts=[e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)])
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
  if bev > 1e-5:
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bev, offset_type="OFFSET", segments=segs, profile=0.5, affect="EDGES")
    _flatten_big_faces(bm)
  v, fs = _bm_arrays(bm)
  bm.free()
  B.add(material, v, fs, frame, group)


def _unit(v):
  v = np.asarray(v, float)
  return v / max(np.linalg.norm(v), 1e-12)


def obox(B: Builder, material, p0, p1, up, w: float, h: float, off: float = 0.0, caps: bool = False, group=None,
         skip: int = -1) -> None:
  """Rectangular bar from p0 to p1: `w` across, `h` along `up` (made square to the bar), shifted `off` along up."""
  p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
  x = _unit(p1 - p0)
  z = np.asarray(up, float); z = _unit(z - z.dot(x) * x)
  y = np.cross(z, x)
  vs = [p + z * (off + sz * h / 2) + y * (sy * w / 2) for p in (p0, p1) for sy, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
  fs = [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4) if k != skip]
  if caps:
    fs += [(3, 2, 1, 0), (4, 5, 6, 7)]
  B.add(material, vs, fs, None, group)


def olathe(B: Builder, material, center, axis, profile, n: int = 12, frame=None, group=None) -> None:
  """Revolves [(r, t), ...] around an arbitrary axis (t runs along it). Outward faces: t rising at the rim."""
  a = _unit(axis)
  ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
  e1 = _unit(np.cross(ref, a)); e2 = np.cross(a, e1)
  c = np.asarray(center, float)
  m = len(profile)
  vs, fs = [], []
  for k in range(n):
    ang = 2 * math.pi * k / n
    d = math.cos(ang) * e1 + math.sin(ang) * e2
    for r, t in profile:
      vs.append(c + r * d + t * a)
  for k in range(n):
    k2 = (k + 1) % n
    for j in range(m - 1):
      fs.append((k * m + j, k2 * m + j, k2 * m + j + 1, k * m + j + 1))
  B.add(material, vs, fs, frame, group)


def bolt(B: Builder, p, axis, r: float = 0.018, h: float = 0.014, material=None, frame=None) -> None:
  p = np.asarray(p, float)
  B.tube(material or S_GALV, p, p + _unit(axis) * h, r, n=6, frame=frame)


def stud(B: Builder, p, axis, r: float = 0.014, h: float = 0.006, material=None, frame=None) -> None:
  """Flat fixing cap (one octagon, 8 vertices) sitting `h` proud of a surface, facing along `axis`."""
  a = _unit(axis)
  ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
  e1 = _unit(np.cross(ref, a)); e2 = np.cross(a, e1)
  c = np.asarray(p, float) + a * h
  B.add(material or S_GALV, [c + r * (math.cos(k * math.pi / 4) * e1 + math.sin(k * math.pi / 4) * e2) for k in range(8)],
        [tuple(range(8))], frame)


def arc_strip(B: Builder, material, r0, r1, a0, a1, z, seg_deg: float = 3.0, frame=None, center=(0.0, 0.0), group=None) -> None:
  """Flat ring segment lying on the floor at height z."""
  B.sector(material, r0, r1, a0, a1, z - 0.004, z, seg_deg=seg_deg, frame=frame, center=center, group=group)


def radial_strip(B: Builder, material, ang_deg, r0, r1, width, z, group=None) -> None:
  """Thin straight floor strip along a radius (joints, trims)."""
  c, s = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
  hw = width / 2
  vs = [(r0 * c + hw * s, r0 * s - hw * c, z), (r1 * c + hw * s, r1 * s - hw * c, z),
        (r1 * c - hw * s, r1 * s + hw * c, z), (r0 * c - hw * s, r0 * s + hw * c, z)]
  B.add(material, vs, [(0, 1, 2, 3)], None, group)


def floor_rect(B: Builder, material, center, size, z, frame=None, yaw: float = 0.0, group=None) -> None:
  """Up-facing rectangle (paint marks, inlays): one quad, no sides."""
  cx, cy = center
  hx, hy = size[0] / 2, size[1] / 2
  c, s = math.cos(yaw), math.sin(yaw)
  vs = [(cx + c * dx - s * dy, cy + s * dx + c * dy, z) for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
  B.add(material, vs, [(0, 1, 2, 3)], frame, group)


def _ico(sub: int):
  key = ("ico", sub)
  if key not in _MESH_CACHE:
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    _MESH_CACHE[key] = _bm_arrays(bm)
    bm.free()
  return _MESH_CACHE[key]


def blob(B: Builder, material, center, size, rng, noise: float = 0.22, sub: int = 2, frame=None, flat_base: bool = False) -> None:
  """Lumpy foliage mass: displaced icosphere, smooth shaded (textured with leaves)."""
  vs, fs = _ico(sub)
  k = 1.0 + 0.2 * noise * (rng.random(len(vs)) - 0.5) * 2.0
  # low-frequency lobes so it is not a ball
  ph = rng.uniform(0, 6.28, 3)
  k = k * (1.0 + noise * (0.6 * np.sin(2.6 * vs[:, 0] + ph[0]) * np.sin(2.3 * vs[:, 1] + ph[1]) + 0.4 * np.sin(3.0 * vs[:, 2] + ph[2])))
  v = vs * k[:, None] * np.asarray(size, float)[None, :]
  if flat_base:      # squash the underside instead of clipping it (keeps the shading smooth)
    v[:, 2] = np.where(v[:, 2] < 0, v[:, 2] * 0.45, v[:, 2])
  B.add(material, v + np.asarray(center, float)[None, :], fs, frame)


class Leaves:
  """Collects curved leaf blades and emits them as one double-sided mesh per material."""

  def __init__(self) -> None:
    self.v: dict[str, list] = {}
    self.f: dict[str, list] = {}

  def blade(self, material, base, heading: float, length: float, width: float, rise: float, droop: float, segs: int = 3,
            tip: float = 0.0, twist: float = 0.0) -> None:
    """A strap/leaf leaving `base` along `heading`: climbs `rise`, bends down by `droop` at the tip."""
    vs = self.v.setdefault(material, []); fs = self.f.setdefault(material, [])
    i0 = len(vs)
    ch, sh = math.cos(heading), math.sin(heading)
    for k in range(segs + 1):
      t = k / segs
      d = length * t
      z = rise * t - droop * t * t
      w = width * (math.sin(math.pi * (0.12 + 0.88 * t) ** 0.8) if k < segs else tip)
      lift = twist * w
      cx, cy = base[0] + ch * d, base[1] + sh * d
      vs.append((cx - sh * w / 2, cy + ch * w / 2, base[2] + z + lift))
      vs.append((cx + sh * w / 2, cy - ch * w / 2, base[2] + z - lift))
    for k in range(segs):
      a = i0 + 2 * k
      fs.append((a, a + 1, a + 3, a + 2))

  def quad(self, material, pts) -> None:
    vs = self.v.setdefault(material, []); fs = self.f.setdefault(material, [])
    i0 = len(vs)
    vs.extend(pts)
    fs.append(tuple(range(i0, i0 + len(pts))))

  def flush(self, B: Builder, frame=None, group=None) -> None:
    for m, vs in self.v.items():
      if vs:
        B.add(m, vs, self.f[m], frame, group, double=True)
    self.v.clear(); self.f.clear()


def plant_fern(Lv: Leaves, material, base, rng, size: float = 1.0, n: int = 8) -> None:
  """Arching fronds / strap leaves radiating from a crown."""
  a0 = rng.uniform(0, 6.28)
  for k in range(n):
    a = a0 + 2 * math.pi * k / n + rng.uniform(-0.25, 0.25)
    ln = size * rng.uniform(0.75, 1.15)
    Lv.blade(material, base, a, ln * 0.85, 0.22 * size, ln * 0.95, ln * 0.75, segs=3, twist=0.25)


def plant_grass(Lv: Leaves, material, base, rng, size: float = 1.0, n: int = 12) -> None:
  """Ornamental grass tussock: many thin upright blades."""
  for k in range(n):
    a = rng.uniform(0, 6.28)
    ln = size * rng.uniform(0.6, 1.1)
    b = (base[0] + 0.08 * size * math.cos(a), base[1] + 0.08 * size * math.sin(a), base[2])
    Lv.blade(material, b, a, ln * 0.42, 0.05 * size, ln, ln * 0.35, segs=2)


def plant_hosta(Lv: Leaves, material, base, rng, size: float = 1.0, n: int = 9) -> None:
  """Broad-leaf rosette in two whorls."""
  a0 = rng.uniform(0, 6.28)
  for k in range(n):
    a = a0 + 2.399 * k
    ring = 0.55 + 0.45 * (k / n)
    ln = size * ring * rng.uniform(0.85, 1.1)
    Lv.blade(material, base, a, ln * 0.8, 0.42 * ln, ln * (1.0 - 0.7 * ring) + 0.12 * size, ln * 0.30, segs=2, twist=0.12)


def plant_blooms(Lv: Leaves, leaf, bloom, base, rng, size: float = 1.0, n: int = 7) -> None:
  """Low flowering clump: small leaves plus flower heads on short stems."""
  for k in range(n):
    a = rng.uniform(0, 6.28)
    Lv.blade(leaf, base, a, 0.30 * size, 0.10 * size, 0.22 * size, 0.10 * size, segs=2)
  for k in range(2 * n):
    a = rng.uniform(0, 6.28); d = rng.uniform(0.02, 0.30) * size
    x, y, z = base[0] + d * math.cos(a), base[1] + d * math.sin(a), base[2] + size * rng.uniform(0.20, 0.40)
    r = 0.028 * size * rng.uniform(0.8, 1.3)
    Lv.quad(bloom, [(x + r, y, z), (x, y + r, z + 0.008), (x - r, y, z), (x, y - r, z + 0.008)])


def tree(B: Builder, base, height: float, rng, kind: int = 0) -> None:
  """Broadleaf tree: flared textured trunk, forked limbs, canopy of leafy masses with loose leaf cards."""
  x, y, z0 = base
  th = height * rng.uniform(0.34, 0.42)
  r0 = 0.020 * height + 0.045
  lean = (rng.uniform(-0.04, 0.04) * height, rng.uniform(-0.04, 0.04) * height)
  B.lathe(BARK, (x, y, z0), [(r0 * 1.9, -0.05), (r0 * 1.45, 0.10), (r0 * 1.12, 0.35), (r0, 0.9), (r0 * 0.9, th * 0.7)], n=9)
  top = np.array([x + lean[0], y + lean[1], z0 + th])
  B.tube(BARK, (x, y, z0 + th * 0.7), top, r0 * 0.9, n=8, caps=False, r1=r0 * 0.7)
  fol = (FOL[0], FOL[1], FOL[2], FOL[3])[kind % 4]
  fol2 = (FOL[1], FOL[0], FOL[0], FOL[1])[kind % 4]
  cr = height * 0.30
  nb = 5
  a0 = rng.uniform(0, 6.28)
  cz = z0 + th + cr * 0.75
  centres = [(top[0], top[1], cz + cr * 0.35, 1.0)]
  for k in range(nb):
    a = a0 + 2 * math.pi * k / nb + rng.uniform(-0.3, 0.3)
    d = cr * rng.uniform(0.75, 1.05)
    tip = np.array([top[0] + d * math.cos(a), top[1] + d * math.sin(a), z0 + th + cr * rng.uniform(0.35, 0.8)])
    B.tube(BARK, top - (0, 0, 0.05), tip, r0 * 0.5, n=5, caps=False, r1=r0 * 0.2)
    centres.append((tip[0], tip[1], tip[2] + cr * 0.12, rng.uniform(0.60, 0.80)))
  Lv = Leaves()
  for i, (cx, cy, czz, s) in enumerate(centres):
    sz = (cr * s * rng.uniform(0.9, 1.1), cr * s * rng.uniform(0.9, 1.1), cr * s * rng.uniform(0.62, 0.78))
    blob(B, fol if i % 2 == 0 else fol2, (cx, cy, czz), sz, rng, noise=0.16)
    # loose leaf sprays breaking the silhouette
    for _ in range(3):
      a = rng.uniform(0, 6.28); e = rng.uniform(-0.3, 1.1)
      px = cx + sz[0] * 0.92 * math.cos(a) * math.cos(e); py = cy + sz[1] * 0.92 * math.sin(a) * math.cos(e)
      pz = czz + sz[2] * 0.92 * math.sin(e)
      Lv.blade(fol2 if i % 2 == 0 else fol, (px, py, pz), a + rng.uniform(-0.5, 0.5), cr * 0.34, cr * 0.20, cr * 0.10 * e, cr * 0.10,
               segs=2, twist=0.3)
  Lv.flush(B)


def conifer(B: Builder, base, height: float, rng) -> None:
  """Narrow evergreen for the boundary shelter belt (cheap, read from afar)."""
  x, y, z0 = base
  B.cyl(BARK, (x, y, z0), 0.035 * height, height * 0.22, n=6)
  m = FOL[1]
  rng.random()
  r = height * rng.uniform(0.17, 0.22)
  for k in range(2):
    zb = z0 + height * (0.14 + 0.34 * k)
    s = 1.0 - 0.30 * k
    B.lathe(m, (x, y, zb), [(r * s * 0.55, -0.02 * height), (r * s, 0.03 * height), (r * s * 0.5, 0.2 * height),
                             (0.0, height * (0.50 if k < 1 else 0.52))], n=10)


def path_light(B: Builder, p, frame=None, h: float = 0.85) -> None:
  """Low bollard luminaire with a glowing collar."""
  x, y = p
  B.cyl(S_GALV, (x, y, 0.0), 0.085, 0.015, n=10, frame=frame)
  B.cyl(S_DARK, (x, y, 0.015), 0.05, h - 0.14, n=10, frame=frame)
  B.cyl(LED_WARM, (x, y, h - 0.125), 0.046, 0.085, n=10, frame=frame)
  B.lathe(S_DARK, (x, y, h - 0.04), [(0.052, 0.0), (0.068, 0.012), (0.068, 0.03), (0.0, 0.045)], n=10, frame=frame)


def bollard(B: Builder, p, frame=None, h: float = 0.95) -> None:
  """Stainless security bollard with a reflective band."""
  x, y = p
  B.cyl(S_GALV, (x, y, 0.0), 0.13, 0.012, n=12, frame=frame)
  B.lathe(S_STEEL, (x, y, 0.012), [(0.075, 0.0), (0.075, h - 0.05), (0.06, h - 0.012), (0.0, h)], n=12, frame=frame)
  B.cyl(P_YELLOW, (x, y, h - 0.24), 0.078, 0.07, n=12, frame=frame)


# ----------------------------------------------------------------------------
def _dome_sphere():
  a, h = L.DOME_BASE_R, L.DOME_HEIGHT - L.DOME_KNEE_Z
  rho = (a * a + h * h) / (2 * h)
  return rho, L.DOME_HEIGHT - rho


def _portal(B: Builder, g: float, w: float, zone_key: str, outside: str, inside: str, dock: bool) -> None:
  """Door portal through the ring wall at angle g (half-width w degrees)."""
  a = L.DOME_BASE_R
  hw = a * math.sin(math.radians(w))
  cx, cy = L.polar(a * math.cos(math.radians(w)), g)
  P = Frame(cx, cy, math.radians(g) - math.pi / 2)        # +v = outward, +u along the wall
  zn = L.ZONE_BY_KEY[zone_key]
  glow = zone_mat(zn, "glow")
  for sgn in (-1, 1):
    bbox(B, S_GALV, (sgn * hw, 0, 0.015), (0.62, 0.62, 0.03), 0.006, frame=P, segs=1)
    for bu, bv in ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)):
      bolt(B, (sgn * hw + bu, bv, 0.03), (0, 0, 1), 0.022, 0.016, frame=P)
    bbox(B, S_DARK, (sgn * hw, 0, 1.72), (0.44, 0.44, 3.38), 0.035, frame=P)
    B.box(glow, (sgn * (hw - 0.222), 0, 1.75), (0.012, 0.10, 2.7), frame=P)
    if dock:   # hazard bands + rubber dock bumpers
      for k in range(3):
        bbox(B, P_YELLOW, (sgn * hw, 0, 0.35 + 0.34 * k), (0.452, 0.452, 0.15), 0.035, frame=P)
      bbox(B, TYRE, (sgn * (hw - 0.05), 0.30, 0.55), (0.30, 0.16, 0.50), 0.03, frame=P)
  bbox(B, S_DARK, (0, 0, 3.40), (2 * hw + 0.44, 0.44, 0.44), 0.035, frame=P)
  B.box(LED_W, (0, 0, 3.172), (2 * hw - 0.6, 0.10, 0.02), frame=P)
  B.box(SIGN_FACE, (0, 0.221, 3.40), (2 * hw - 0.5, 0.008, 0.30), frame=P)
  B.box(SIGN_FACE, (0, -0.221, 3.40), (2 * hw - 0.5, 0.008, 0.30), frame=P)
  B.text(SIGN_TXT, outside, P.sub(0, 0.226, math.pi), 0.20, z=3.33)
  B.text(SIGN_TXT, inside, P.sub(0, -0.226), 0.16, z=3.345)
  if dock:
    bbox(B, S_GALV, (0, 0.02, 3.80), (2 * hw + 0.30, 0.50, 0.36), 0.03, frame=P)       # roller shutter housing
    for sgn in (-1, 1):
      B.box(S_GALV, (sgn * (hw - 0.26), 0.02, 1.8), (0.07, 0.09, 3.2), frame=P)           # shutter guide rails
      B.box(LED_AMBER, (sgn * (hw + 0.0), 0.235, 3.05), (0.16, 0.03, 0.10), frame=P)     # dock signal lamps
    B.box(LED_WARM, (0, 0.30, 3.60), (1.2, 0.10, 0.04), frame=P)
  else:      # glass entrance canopy on tapered steel fins
    for u in (-hw, -hw / 3, hw / 3, hw):
      bprism(B, S_DARK, [(0.20, 3.64), (2.55, 3.80), (2.55, 3.85), (0.20, 3.98)], u - 0.03, u + 0.03, 0.008, frame=P, segs=1)
    B.box(GLASS, (0, 1.45, 3.90), (2 * hw + 1.4, 2.5, 0.024), frame=P, group="dome_glass")
    B.box(S_STEEL, (0, 2.68, 3.90), (2 * hw + 1.4, 0.04, 0.05), frame=P)
    B.box(LED_WARM, (0, 0.30, 3.60), (2 * hw - 0.8, 0.08, 0.03), frame=P)


def build_dome(B: Builder) -> None:
  B.group = "dome"
  a = L.DOME_BASE_R
  rho, cz = _dome_sphere()
  C = np.array([0.0, 0.0, cz])
  bm = bmesh.new()
  bmesh.ops.create_icosphere(bm, subdivisions=L.DOME_SUBDIV, radius=rho)
  bmesh.ops.translate(bm, verts=bm.verts[:], vec=(0, 0, cz))
  geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
  bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, L.DOME_KNEE_Z), plane_no=(0, 0, 1), clear_inner=True)
  # open the oculus
  kill = [v for v in bm.verts if math.hypot(v.co.x, v.co.y) < L.OCULUS_R * 0.8 and v.co.z > L.DOME_HEIGHT - 1.0]
  bmesh.ops.delete(bm, geom=kill, context="VERTS")
  bm.verts.ensure_lookup_table()
  bm.verts.index_update()
  verts = np.array([tuple(v.co) for v in bm.verts])
  # --- glazing: three subtly different tints so panes do not read as one sheet ---------------------
  tints = (mat("dome_glass", (0.80, 0.93, 0.99, 0.14), specular=0.9, shininess=0.95, roughness=0.08, tex="wear_glass", tile=3.1),
           mat("dome_glass_b", (0.74, 0.90, 0.98, 0.17), specular=0.9, shininess=0.95, roughness=0.08, tex="wear_glass", tile=2.7),
           mat("dome_glass_c", (0.84, 0.95, 0.96, 0.115), specular=0.9, shininess=0.95, roughness=0.08, tex="wear_glass", tile=3.7))
  rng = np.random.default_rng(5)
  by_tint: list[list] = [[], [], []]
  for f in bm.faces:
    by_tint[int(rng.choice(3, p=(0.5, 0.28, 0.22)))].append(tuple(v.index for v in f.verts))
  for m, fl in zip(tints, by_tint):
    used = sorted({i for f in fl for i in f})
    remap = {i: k for k, i in enumerate(used)}
    B.add(m, verts[used], [tuple(remap[i] for i in f) for f in fl], double=True, group="dome_glass")
  # --- mullions (inside), pressure caps (outside), hub nodes ---------------------------------------
  knee = L.DOME_KNEE_Z + 0.02
  for e in bm.edges:
    p0, p1 = np.array(e.verts[0].co), np.array(e.verts[1].co)
    if p0[2] < knee and p1[2] < knee:
      continue                      # the ring beam takes these
    n = _unit(0.5 * (p0 + p1) - C)
    obox(B, STRUT, p0, p1, n, 0.065, 0.13, off=-0.075, skip=2)       # face against the glass is hidden by the cap
    obox(B, CAP, p0, p1, n, 0.105, 0.034, off=0.004)
  base_nodes = []
  for v in bm.verts:
    p = np.array(v.co)
    if p[2] < knee:
      base_nodes.append(math.degrees(math.atan2(p[1], p[0])))
      continue
    n = _unit(p - C)
    olathe(B, STRUT, p, n, [(0.0, -0.165), (0.13, -0.165), (0.15, -0.012)], n=6)
    olathe(B, CAP, p, n, [(0.13, 0.0), (0.0, 0.05)], n=6)
  bm.free()
  # --- ring wall the glass sits on, with a West entrance and a South-West dock opening -------------
  gaps = [(180.0, 7.5), (L.ZONE_BY_KEY["store"].theta, 5.0)]
  segs = []
  marks = sorted([((g - w) % 360, (g + w) % 360) for g, w in gaps])
  for i, (s0, s1) in enumerate(marks):
    nxt = marks[(i + 1) % len(marks)][0]
    a0, a1 = s1, nxt if nxt > s1 else nxt + 360
    segs.append((a0, a1))

  def in_gap(ang: float, pad: float = 0.0) -> bool:
    return any(abs((ang - g + 180) % 360 - 180) < w + pad for g, w in gaps)

  for a0, a1 in segs:
    B.sector(S_CONC_D, a - 0.31, a + 0.31, a0, a1, 0.0, 1.05, seg_deg=4)                 # recessed core (shows in the joints)
    B.sector(S_CONC_D, a - 0.40, a + 0.40, a0, a1, 0.0, 0.14, seg_deg=4)                 # plinth course
    npan = max(1, round((a1 - a0) / 6.0))
    d = (a1 - a0) / npan
    for i in range(npan):                                                               # precast panels with shadow joints
      B.sector(S_CONC, a - 0.35, a + 0.35, a0 + i * d + 0.11, a0 + (i + 1) * d - 0.11, 0.14, 1.045, seg_deg=3)
    B.sector(S_CONC, a - 0.43, a + 0.43, a0, a1, 1.045, 1.10, seg_deg=4)                 # coping
    B.sector(STRUT, a - 0.20, a + 0.20, a0, a1, 1.10, 1.25, seg_deg=4)                   # steel tension ring
    B.sector(CAP, a + 0.20, a + 0.235, a0, a1, 1.10, 1.135, seg_deg=4)                   # drip flashing
  for ang in base_nodes:                                                                # bolted node plates on the ring
    if in_gap(ang, 0.6):
      continue
    x, y = L.polar(a, ang)
    fn = Frame(x, y, math.radians(ang) - math.pi / 2)
    for sv in (1, ):
      B.box(CAP, (0, sv * 0.212, 1.185), (0.36, 0.024, 0.21), frame=fn)
      for bu, bz in ((-0.12, 1.13), (0.12, 1.13), (-0.12, 1.24), (0.12, 1.24)):
        stud(B, (bu, sv * 0.224, bz), (0, sv, 0), 0.026, 0.006, S_STEEL, frame=fn)
  # frit / dust band at the foot of the glazing (two translucent courses fading upwards)
  frit = (mat("dome_glass_frit", (0.66, 0.68, 0.62, 0.30), specular=0.3, shininess=0.4),
          mat("dome_glass_frit_hi", (0.70, 0.73, 0.68, 0.13), specular=0.3, shininess=0.4))
  zs = (1.25, 1.62, 2.15)
  rr = [math.sqrt(rho * rho - (z - cz) ** 2) - 0.015 for z in zs]
  for a0, a1 in segs:
    n = max(1, int((a1 - a0) / 3.0))
    for j in range(2):
      vs, fs = [], []
      for i in range(n + 1):
        t = math.radians(a0 + (a1 - a0) * i / n)
        vs.append((rr[j] * math.cos(t), rr[j] * math.sin(t), zs[j]))
        vs.append((rr[j + 1] * math.cos(t), rr[j + 1] * math.sin(t), zs[j + 1]))
      for i in range(n):
        fs.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
      B.add(frit[j], vs, fs, double=True, group="dome_glass")
  # door portals
  _portal(B, 180.0, 7.5, "entrance", "ROBOFARM ONE", "THE LOOP  -  START HERE", dock=False)
  _portal(B, L.ZONE_BY_KEY["store"].theta, 5.0, "store", "DOCK 01  DISPATCH", "SHIPPING", dock=True)
  # --- oculus "sun ring": compression ring, light ring, radial blades, vent cowl -------------------
  zt = L.DOME_HEIGHT - 0.25
  r0, r1 = L.OCULUS_R * 0.78, L.OCULUS_R * 0.86
  B.lathe(STRUT, (0, 0, 0), [(r0 + 0.03, zt - 0.5), (r1 - 0.03, zt - 0.5), (r1, zt - 0.47), (r1, zt - 0.03), (r1 - 0.03, zt),
                             (r0 + 0.03, zt), (r0, zt - 0.03), (r0, zt - 0.47), (r0 + 0.03, zt - 0.5)], n=36)
  B.lathe(CAP, (0, 0, 0), [(r1, zt - 0.30), (r1 + 0.05, zt - 0.30), (r1 + 0.05, zt - 0.20), (r1, zt - 0.20)], n=36)
  B.sector(LED_W, L.OCULUS_R * 0.70, L.OCULUS_R * 0.78, 0, 360, zt - 0.46, zt - 0.40, seg_deg=10)
  B.sector(CAP, L.OCULUS_R * 0.69, L.OCULUS_R * 0.70, 0, 360, zt - 0.50, zt - 0.38, seg_deg=10)
  for k in range(24):
    ang = k * 15.0
    x0, y0 = L.polar(r0, ang); x1, y1 = L.polar(0.42, ang)
    if k % 2 == 0:
      obox(B, STRUT, (x0, y0, zt - 0.25), (x1, y1, zt + 0.38), (0, 0, 1), 0.035, 0.16, caps=False)
    else:
      B.tube(S_STEEL, (x0, y0, zt - 0.42), (x1, y1, zt + 0.30), 0.012, n=5, caps=False)      # tie rods
    bolt(B, (L.polar(r1 + 0.05, ang)[0], L.polar(r1 + 0.05, ang)[1], zt - 0.25), (x0, y0, 0), 0.03, 0.02)
  B.lathe(STRUT, (0, 0, zt), [(0.0, 0.14), (0.44, 0.16), (0.52, 0.22), (0.52, 0.46), (0.44, 0.52), (0.0, 0.54)], n=16)
  for k in range(3):                                                                    # vent cowl louvres under the hub
    B.lathe(CAP, (0, 0, zt), [(0.58 + 0.16 * k, 0.02 - 0.06 * k), (0.86 + 0.16 * k, 0.10 - 0.06 * k),
                              (0.86 + 0.16 * k, 0.115 - 0.06 * k), (0.58 + 0.16 * k, 0.035 - 0.06 * k),
                              (0.58 + 0.16 * k, 0.02 - 0.06 * k)], n=24)


def build_halo(B: Builder) -> None:
  """Suspended light ring above the Loop: each arc glows in its zone's colour."""
  B.group = "halo"
  r, z = 0.5 * (L.LOOP_R_IN + L.LOOP_R_OUT), 4.6
  ri, ro = r - 0.32, r + 0.32
  # extruded aluminium body with a planting trough on top (closed profile, CCW in (r, z))
  prof = [(ri + 0.03, z), (ro - 0.03, z), (ro, z + 0.03), (ro, z + 0.13), (ro - 0.03, z + 0.16), (ro - 0.07, z + 0.16),
          (ro - 0.07, z + 0.09), (ri + 0.07, z + 0.09), (ri + 0.07, z + 0.16), (ri + 0.03, z + 0.16), (ri, z + 0.13),
          (ri, z + 0.03), (ri + 0.03, z)]
  B.lathe(S_WHITE, (0, 0, 0), prof, n=120)
  arc_strip(B, SOIL, ri + 0.07, ro - 0.07, 0, 360, z + 0.125, seg_deg=6)
  # shadow-gap rails either side of the light channel
  B.sector(S_DARK, r - 0.275, r - 0.245, 0, 360, z - 0.085, z, seg_deg=3)
  B.sector(S_DARK, r + 0.245, r + 0.275, 0, 360, z - 0.085, z, seg_deg=3)
  fins = Leaves()
  for zn in L.ZONES:
    a0, a1 = zn.theta - zn.span / 2 + 0.6, zn.theta + zn.span / 2 - 0.6
    B.sector(zone_mat(zn, "glow"), r - 0.245, r + 0.245, a0, a1, z - 0.03, z, seg_deg=3)      # diffuser
    # divider blocks between zone arcs
    for ae in (a0 - 0.6, ):
      x, y = L.polar(r, ae)
      bbox(B, S_WHITE, (x, y, z - 0.045), (0.56, 0.16, 0.09), 0.012, yaw=math.radians(ae), segs=1)
    # anti-glare louvre blades under the diffuser
    nf = max(2, int((a1 - a0) / 1.5))
    for k in range(1, nf):
      t = math.radians(a0 + (a1 - a0) * k / nf)
      c, s = math.cos(t), math.sin(t)
      fins.quad(S_DARK, [((r - 0.245) * c, (r - 0.245) * s, z - 0.03), ((r + 0.245) * c, (r + 0.245) * s, z - 0.03),
                         ((r + 0.245) * c, (r + 0.245) * s, z - 0.08), ((r - 0.245) * c, (r - 0.245) * s, z - 0.08)])
  fins.flush(B)
  # trailing planters on top + hangers up to the dome
  B.double = True
  rng = np.random.default_rng(3)
  vines = Leaves()
  for k in range(120):
    ang = k * 3.0 + rng.uniform(-0.8, 0.8)
    x, y = L.polar(r + rng.uniform(-0.17, 0.17), ang)
    m = (LEAF, LEAF_L, LEAF_D)[k % 3]
    leaf_tuft(B, m, (x, y, z + 0.125), 0.30 + 0.12 * rng.random(), 0.32, rng)
    if k % 2 == 0:      # trailing strands spilling over the rim
      side = 1 if rng.random() < 0.5 else -1
      rr = r + side * 0.30
      px, py = L.polar(rr, ang)
      vines.blade((LEAF, LEAF_D, LEAF_L)[k % 3], (px, py, z + 0.15), math.radians(ang) + (0 if side > 0 else math.pi),
                  0.10, 0.11, 0.03, rng.uniform(0.35, 0.85), segs=3, tip=0.02)
  B.double = False
  vines.flush(B)
  rho, cz = _dome_sphere()
  for k in range(12):
    x, y = L.polar(r, k * 30 + 15)
    p0 = np.array([x, y, z + 0.16])
    d = _unit(np.array([x * 1.18, y * 1.18, 10.6]) - p0)
    # run the rod up to the glazing (ray / dome sphere intersection)
    oc = p0 - np.array([0, 0, cz])
    bq = oc.dot(d)
    t = -bq + math.sqrt(bq * bq - (oc.dot(oc) - (rho - 0.16) ** 2))
    p1 = p0 + d * t
    ang = math.radians(k * 30 + 15)
    bbox(B, S_GALV, (x, y, z + 0.185), (0.16, 0.10, 0.05), 0.008, yaw=ang, segs=1)             # clevis bracket
    B.tube(S_STEEL, p0 + (0, 0, 0.02), p1, 0.010, n=5, caps=False)
    B.tube(S_GALV, p0 + d * 0.45, p0 + d * 0.75, 0.024, n=6)                                    # turnbuckle
    B.tube(S_GALV, p1 - d * 0.10, p1, 0.05, n=8)                                                # node clamp
    if k % 3 == 0:        # power feed dropping beside the rod
      B.tube(DARK, p0 + (0.03, 0.03, 0.02), p1 + (0.03, 0.03, 0), 0.006, n=4, caps=False)


def leaf_tuft(B: Builder, material: str, base, r: float, h: float, rng, n: int = 5) -> None:
  """Small rosette of leaf blades (double-sided quads)."""
  bx, by, bz = base
  vs, fs = [], []
  a0 = rng.uniform(0, 6.28)
  for k in range(n):
    a = a0 + 2 * math.pi * k / n
    ca, sa = math.cos(a), math.sin(a)
    w = 0.42 * r
    tip = (bx + r * ca, by + r * sa, bz + h * (0.55 + 0.5 * rng.random()))
    mid_l = (bx + 0.55 * r * ca - w * sa, by + 0.55 * r * sa + w * ca, bz + h * 0.62)
    mid_r = (bx + 0.55 * r * ca + w * sa, by + 0.55 * r * sa - w * ca, bz + h * 0.62)
    i = len(vs)
    vs += [(bx, by, bz), mid_r, tip, mid_l]
    fs.append((i, i + 1, i + 2, i + 3))
  B.add(material, vs, fs, double=True)


def build_floors(B: Builder) -> None:
  B.group = "floor"
  ri, ro = L.LOOP_R_IN, L.LOOP_R_OUT
  rm = 0.5 * (ri + ro)
  # --- The Loop: polished concrete, saw-cut joints, inlaid metal, lane paint, tactile thresholds -----
  B.sector(FLOOR_LOOP, ri, ro, 0, 360, 0.0, 0.008, seg_deg=3)
  B.sector(S_DARK, ri - 0.06, ri, 0, 360, 0.0, 0.010, seg_deg=3)
  B.sector(S_DARK, ro, ro + 0.06, 0, 360, 0.0, 0.010, seg_deg=3)
  arc_strip(B, S_STEEL, ri - 0.075, ri - 0.06, 0, 360, 0.0105)
  arc_strip(B, S_STEEL, ro + 0.06, ro + 0.075, 0, 360, 0.0105)
  arc_strip(B, S_BRASS, ri + 0.20, ri + 0.225, 0, 360, 0.0105)            # inlaid brass lines
  arc_strip(B, S_BRASS, ro - 0.225, ro - 0.20, 0, 360, 0.0105)
  for k in range(72):                                                     # saw-cut expansion joints every 5 degrees
    radial_strip(B, JOINT, k * 5.0 + 2.5, ri, ro, 0.012, 0.0098)
  arc_strip(B, JOINT, rm - 0.006, rm + 0.006, 0, 360, 0.0098)
  # trench drain between the Loop and the zone floors
  arc_strip(B, S_GRATE, ro + 0.085, L.ZONE_R_IN - 0.02, 0, 360, 0.0075)
  arc_strip(B, S_STEEL, L.ZONE_R_IN - 0.02, L.ZONE_R_IN - 0.004, 0, 360, 0.0105)
  # worn dashed robot-lane line along the outer third of the Loop
  rl = ro - 0.52
  for k in range(120):
    a0 = k * 3.0 + 0.45
    if any(abs((a0 + 1.05 - zn.theta + 180) % 360 - 180) < 5.2 for zn in L.ZONES):
      continue
    arc_strip(B, P_WHITE, rl - 0.03, rl + 0.03, a0, a0 + 2.1, 0.0115, seg_deg=1.05)
  for zn in L.ZONES:
    a0, a1 = zn.theta - zn.span / 2, zn.theta + zn.span / 2
    acc, paint = zone_mat(zn), zone_mat(zn, "paint")
    # --- zone floor: tinted resin with borders, trims, control joints and a slot drain --------------
    B.sector(zone_mat(zn, "floor"), L.ZONE_R_IN, L.ZONE_R_OUT, a0, a1, 0.0, 0.008, seg_deg=3)
    B.sector(acc, L.ZONE_R_IN, L.ZONE_R_IN + 0.32, a0, a1, 0.0, 0.012, seg_deg=3)
    B.sector(acc, L.ZONE_R_OUT - 0.12, L.ZONE_R_OUT, a0, a1, 0.0, 0.012, seg_deg=3)
    arc_strip(B, S_STEEL, L.ZONE_R_IN + 0.32, L.ZONE_R_IN + 0.34, a0, a1, 0.0125)
    arc_strip(B, S_STEEL, L.ZONE_R_OUT - 0.14, L.ZONE_R_OUT - 0.12, a0, a1, 0.0125)
    for ae in (a0, a1):                                                    # dark resin margins + steel divider strips
      sg = 1 if ae == a0 else -1
      B.sector(S_RESIN_D, L.ZONE_R_IN + 0.34, L.ZONE_R_OUT - 0.14, min(ae, ae + sg * 0.45), max(ae, ae + sg * 0.45),
               0.0, 0.0105, seg_deg=3)
      radial_strip(B, S_STEEL, ae + sg * 0.45, L.ZONE_R_IN + 0.34, L.ZONE_R_OUT - 0.14, 0.016, 0.0118)
    nj = max(2, round(zn.span / 9.0))
    for k in range(1, nj):
      radial_strip(B, JOINT, a0 + zn.span * k / nj, L.ZONE_R_IN + 0.34, L.ZONE_R_OUT - 0.50, 0.010, 0.0098)
    arc_strip(B, JOINT, L.ZONE_R_MID - 0.005, L.ZONE_R_MID + 0.005, a0 + 0.45, a1 - 0.45, 0.0098)
    rd = L.ZONE_R_OUT - 0.42                                               # slot drain with stainless edges
    arc_strip(B, S_GRATE, rd - 0.05, rd + 0.05, a0 + 0.45, a1 - 0.45, 0.0105)
    arc_strip(B, S_STEEL, rd - 0.064, rd - 0.05, a0 + 0.45, a1 - 0.45, 0.0118)
    arc_strip(B, S_STEEL, rd + 0.05, rd + 0.064, a0 + 0.45, a1 - 0.45, 0.0118)
    # tactile threshold where the zone opens onto the Loop
    arc_strip(B, S_TACT, ro - 0.20 + 0.0, ro - 0.0, zn.theta - 3.2, zn.theta + 3.2, 0.0122, seg_deg=1.6)
    # clockwise chevrons on the Loop in the zone colour
    n = max(2, int(zn.span // 9))
    for k in range(n):
      ang = a1 - (k + 0.5) * zn.span / n
      if abs(ang - zn.theta) < 4.5:
        continue  # leave room for the station dot
      chevron(B, paint, rm, ang, 0.014)
    # station dot + numeral on the Loop: steel bezel, zone ring, dark resin field
    x, y = L.polar(rm, zn.theta)
    f = Frame(x, y, math.radians(zn.theta) - math.pi / 2)
    B.disk(S_STEEL, (0, 0), 0.82, 0.0145, n=40, frame=f)
    B.disk(acc, (0, 0), 0.78, 0.016, n=40, frame=f)
    B.disk(S_STEEL, (0, 0), 0.625, 0.0175, n=40, frame=f)
    B.disk(DARK, (0, 0), 0.60, 0.019, n=40, frame=f)
    B.text(SIGN_TXT, zn.number, f.sub(0, -0.36), 0.74, upright=False, depth=0.006, z=0.019)
    # zone title lying on the inner band of the wedge
    fz = zframe(zn)
    half = -0.5 * (L.ZONE_R_OUT - L.ZONE_R_IN)
    B.text(DARK, zn.title, fz.sub(0, half + 0.55), 0.62, upright=False, depth=0.006, z=0.009)
  # Robot Works core: outline + station labels
  hx, hy = L.CORE_HALF_X, L.CORE_HALF_Y
  core = mat("core_line", (0.10, 0.45, 0.32, 1))
  for (cx, cy, sx, sy) in ((0, hy, 2 * hx + 0.1, 0.1), (0, -hy, 2 * hx + 0.1, 0.1), (hx, 0, 0.1, 2 * hy), (-hx, 0, 0.1, 2 * hy)):
    B.box(core, (cx, cy, 0.005), (sx, sy, 0.010))
  for code, label, sx, sy in L.CORE_STATIONS:
    north = sy > 0
    f = Frame(sx, sy + (0.75 if north else -0.75), math.pi if north else 0.0)
    floor_rect(B, S_STEEL, (0, 0.11), (2.13, 0.70), 0.0105, frame=f)
    B.box(SIGN_BG, (0, 0.11, 0.006), (2.05, 0.62, 0.012), frame=f)
    B.text(mat("core_code", (0.35, 0.95, 0.62, 1), emission=0.6), code, f.sub(0, 0.12), 0.26, upright=False, depth=0.006, z=0.012)
    B.text(SIGN_TXT, label, f.sub(0, -0.12), 0.15, upright=False, depth=0.006, z=0.012)
  # spokes: short paths joining core and Loop at the four compass points
  for ang in (0, 90, 180, 270):
    r_in = 5.4 if ang in (0, 180) else 3.6
    B.sector(FLOOR_LOOP, r_in, ri, ang - 6, ang + 6, 0.0, 0.007, seg_deg=3)
    for sg in (-1, 1):
      radial_strip(B, S_DARK, ang + sg * 6, r_in, ri - 0.06, 0.05, 0.0095)
      radial_strip(B, S_BRASS, ang + sg * 4.6, r_in + 0.1, ri - 0.06, 0.02, 0.0095)
    for rj in np.arange(r_in + 0.9, ri - 0.3, 0.9):
      arc_strip(B, JOINT, rj - 0.006, rj + 0.006, ang - 6, ang + 6, 0.0092)
    arc_strip(B, S_TACT, ri - 0.46, ri - 0.06, ang - 5.6, ang + 5.6, 0.0105, seg_deg=1.9)     # tactile strip at the Loop


def chevron(B: Builder, material: str, r: float, ang_deg: float, z: float, size: float = 0.42) -> None:
  x, y = L.polar(r, ang_deg)
  f = Frame(x, y, math.radians(ang_deg) - math.pi / 2)   # +u = clockwise travel
  s, t = size, 0.16
  pts = [(-s * 0.5, s), (-s * 0.5 + t, s), (s * 0.5, 0), (-s * 0.5 + t, -s), (-s * 0.5, -s), (s * 0.5 - t, 0)]
  # split the concave chevron into two convex quads
  B.add(material, [(*pts[0], z), (*pts[1], z), (*pts[2], z), (*pts[5], z)], [(3, 2, 1, 0)], frame=f, double=True)
  B.add(material, [(*pts[5], z), (*pts[2], z), (*pts[3], z), (*pts[4], z)], [(3, 2, 1, 0)], frame=f, double=True)


def build_wayfinding(B: Builder) -> None:
  B.group = "signage"
  for zn in L.ZONES:
    acc, glow = zone_mat(zn), zone_mat(zn, "glow")
    fz = zframe(zn)
    half_v = 0.5 * (L.ZONE_R_OUT - L.ZONE_R_IN)
    # --- gateway arch over the Loop at the zone's upstream edge ----------------
    a_in = zn.theta + zn.span / 2 + 1.0
    rm = 0.5 * (L.LOOP_R_IN + L.LOOP_R_OUT)
    x, y = L.polar(rm, a_in)
    fa = Frame(x, y, math.radians(a_in) - math.pi)   # sign faces visitors arriving clockwise
    w = L.LOOP_R_OUT - L.LOOP_R_IN + 0.5
    for sgn in (-1, 1):
      u = sgn * w / 2
      bbox(B, S_GALV, (u, 0, 0.012), (0.30, 0.30, 0.024), 0.005, frame=fa, segs=1)            # base plate + anchors
      for bu, bv in ((-0.11, -0.11), (0.11, 0.11)):
        bolt(B, (u + bu, bv, 0.024), (0, 0, 1), 0.016, 0.014, frame=fa)
      bbox(B, S_WHITE, (u, 0, 1.762), (0.14, 0.14, 3.476), 0.018, frame=fa)
      bbox(B, acc, (u, 0, 0.29), (0.18, 0.18, 0.50), 0.018, frame=fa)
      B.box(glow, (u, 0, 0.56), (0.15, 0.15, 0.03), frame=fa)
      bbox(B, S_GALV, (u, 0, 3.51), (0.17, 0.17, 0.03), 0.006, frame=fa, segs=1)              # post cap
      # brackets tying the sign cabinet to the post
      for bz in (3.02, 3.42):
        B.box(S_GALV, (u - sgn * 0.10, 0, bz), (0.10, 0.125, 0.035), frame=fa)
    cw = w + 0.14
    bbox(B, SIGN_BG, (0, 0, 3.22), (cw, 0.10, 0.62), 0.012, frame=fa)                         # sign cabinet
    B.box(S_STEEL, (0, 0, 3.545), (cw + 0.02, 0.125, 0.03), frame=fa)                         # brushed frame, top + bottom
    B.box(S_STEEL, (0, 0, 2.925), (cw + 0.02, 0.125, 0.03), frame=fa)
    for sv in (-1, 1):                                                                        # backlit faces
      B.box(SIGN_FACE, (0, sv * 0.0505, 3.22), (cw - 0.36, 0.006, 0.50), frame=fa)
      for su in (-1, 1):                                                                      # stand-off fixings
        for sz in (-1, 1):
          stud(B, (su * (cw / 2 - 0.10), sv * 0.0535, 3.22 + sz * 0.22), (0, sv, 0), 0.016, 0.004, S_STEEL, frame=fa)
    B.box(glow, (0, 0, 2.88), (cw, 0.12, 0.06), frame=fa)
    B.box(S_DARK, (0, 0, 2.842), (cw - 0.2, 0.05, 0.016), frame=fa)                           # downlight slot
    label = zn.title if zn.number == "i" else f"{zn.number}  {zn.title}"
    hgt = 0.34 if len(label) <= 12 else 0.24
    B.text(SIGN_TXT, label, fa.sub(0, -0.056), hgt, z=3.22 - hgt * 0.36)
    B.text(SIGN_TXT, label, fa.sub(0, 0.056, math.pi), hgt, z=3.22 - hgt * 0.36)
    # --- totem at the inner edge of the zone ------------------------------------
    u0 = -0.5 * 2 * L.ZONE_R_IN * math.sin(math.radians(zn.span / 2)) + 0.75
    ft = fz.sub(u0, -half_v + 0.95)
    bbox(B, S_GALV, (0, 0, 0.012), (1.36, 0.38, 0.024), 0.005, frame=ft, segs=1)              # floor plate + anchors
    for bu in (-0.63, 0.63):
      for bv in (-0.15, 0.15):
        bolt(B, (bu, bv, 0.024), (0, 0, 1), 0.016, 0.014, frame=ft)
    bbox(B, acc, (0, 0, 0.075), (1.25, 0.26, 0.10), 0.012, frame=ft)                          # plinth
    B.box(S_DARK, (0, 0, 0.14), (1.10, 0.12, 0.04), frame=ft)                                 # shadow gap
    bbox(B, SIGN_BG, (0, 0, 1.78), (1.15, 0.16, 3.24), 0.016, frame=ft)                       # monolith
    bbox(B, acc, (0, 0, 3.47), (1.21, 0.22, 0.14), 0.016, frame=ft)                           # cap
    B.box(glow, (0, 0, 3.385), (1.17, 0.18, 0.03), frame=ft)                                  # light reveal under the cap
    for su in (-1, 1):                                                                        # edge-lit side reveals
      B.box(glow, (su * 0.576, 0, 1.75), (0.006, 0.05, 2.9), frame=ft)
    for sv in (-1, 1):
      B.box(SIGN_FACE, (0, sv * 0.0795, 2.32), (1.03, 0.006, 1.86), frame=ft)                 # backlit face panel
      B.box(S_STEEL, (0, sv * 0.0795, 0.72), (1.03, 0.006, 0.90), frame=ft)                   # brushed kick panel
      for su in (-1, 1):
        for bz in (0.34, 3.18):
          stud(B, (su * 0.475, sv * 0.0825, bz), (0, sv, 0), 0.014, 0.004, S_STEEL, frame=ft)
    for face, sgn in ((ft.sub(0, -0.081), 1), (ft.sub(0, 0.081, math.pi), -1)):
      B.text(glow, zn.number, face, 0.62, z=2.62)
      t_h = 0.20 if len(zn.title) <= 9 else 0.145
      B.text(SIGN_TXT, zn.title, face, t_h, z=2.26)
      B.text(SIGN_TXT, zn.subtitle, face, 0.060 if len(zn.subtitle) > 24 else 0.072, z=2.08)
      B.box(glow, (0, -0.004, 1.98), (0.9, 0.006, 0.014), frame=face)
      for i, task in enumerate(("ROBOTS AT WORK",) + zn.tasks):
        B.text(glow if i == 0 else SIGN_TXT, task, face, 0.062 if i == 0 else 0.055, z=1.82 - 0.16 * i)


def _planting_bed(B: Builder, rng, spots, z: float, frame=None) -> None:
  """Layered planting: `spots` is a list of (x, y, layer) with layer 0 front (low), 1 middle, 2 back (tall)."""
  Lv = Leaves()
  for x, y, layer in spots:
    pick = rng.random()
    base = (x, y, z)
    if layer == 2:
      if pick < 0.45:
        plant_fern(Lv, FOL[int(rng.integers(0, 2))], base, rng, size=rng.uniform(1.0, 1.5), n=6)
      elif pick < 0.8:
        plant_grass(Lv, FOL[3] if rng.random() < 0.5 else FOL[2], base, rng, size=rng.uniform(1.0, 1.5), n=7)
      else:
        s = rng.uniform(0.42, 0.6)
        blob(B, FOL[1], (x, y, z + s * 0.75), (s, s, s * 1.05), rng, frame=frame, flat_base=True)
    elif layer == 1:
      if pick < 0.38:
        s = rng.uniform(0.28, 0.42)
        blob(B, FOL[int(rng.integers(0, 3))], (x, y, z + s * 0.6), (s * 1.15, s * 1.15, s * 0.85), rng, frame=frame, flat_base=True)
      elif pick < 0.75:
        plant_hosta(Lv, FOL[2] if rng.random() < 0.45 else FOL[0], base, rng, size=rng.uniform(0.5, 0.72), n=6)
      elif pick < 0.9:
        plant_hosta(Lv, FOL_RED, base, rng, size=rng.uniform(0.36, 0.5), n=6)
      else:
        plant_fern(Lv, FOL[0], base, rng, size=rng.uniform(0.6, 0.85), n=7)
    else:
      if pick < 0.4:
        plant_blooms(Lv, FOL[0], BLOOM[int(rng.integers(0, 3))], base, rng, size=rng.uniform(0.8, 1.2), n=4)
      elif pick < 0.75:
        s = rng.uniform(0.22, 0.34)
        blob(B, FOL[2] if rng.random() < 0.5 else FOL[3], (x, y, z + s * 0.35), (s * 1.5, s * 1.5, s * 0.75), rng,
             frame=frame, flat_base=True)
      else:
        plant_grass(Lv, FOL[2], base, rng, size=rng.uniform(0.4, 0.6), n=7)
  Lv.flush(B, frame)


def build_landscape(B: Builder) -> None:
  """Perimeter planter inside the dome, lawn + service road + delivery truck outside."""
  B.group = "landscape"
  a = L.DOME_BASE_R
  P = L.PLANTER_R_IN
  store = L.ZONE_BY_KEY["store"].theta
  rng = np.random.default_rng(11)
  # --- perimeter planter: board-clad retaining edge, lit cap rail, mulch, layered planting -----------
  for a0, a1 in ((-173, store - 6), (store + 6, 173)):
    B.sector(S_CONC_D, P - 0.01, P + 0.14, a0, a1, 0.0, 0.08, seg_deg=4)                 # kick course
    B.sector(S_TIMBER, P, P + 0.14, a0, a1, 0.08, 0.52, seg_deg=4)                       # board cladding
    B.sector(TIMBER_D, P - 0.035, P + 0.175, a0, a1, 0.52, 0.565, seg_deg=4)             # cap rail
    B.sector(LED_WARM, P - 0.03, P - 0.004, a0, a1, 0.492, 0.52, seg_deg=4)              # light wash under the cap
    B.sector(MULCH, P + 0.14, a - 0.36, a0, a1, 0.0, 0.50, seg_deg=4)
    joints = Leaves()
    ang = a0 + 0.4
    while ang < a1:                                                                     # board joints
      c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
      c2, s2 = math.cos(math.radians(ang + 0.035)), math.sin(math.radians(ang + 0.035))
      r = P - 0.002
      joints.quad(JOINT, [(r * c, r * s, 0.085), (r * c2, r * s2, 0.085), (r * c2, r * s2, 0.488), (r * c, r * s, 0.488)])
      ang += 1.2
    joints.flush(B)
    spots = []
    ang = a0 + 0.9
    while ang < a1 - 0.6:
      for layer, rr in ((0, P + 0.50), (1, P + 1.22), (2, P + 1.98)):
        x, y = L.polar(rr + rng.uniform(-0.16, 0.16), ang + rng.uniform(-0.5, 0.5) + 0.5 * layer)
        spots.append((x, y, layer))
      ang += 2.45
    _planting_bed(B, rng, spots, 0.50)
  # --- outside: gravel margin, lawn, field ring, shelter belt --------------------------------------------
  B.sector(GRAVEL, a + 0.43, a + 1.25, 0, 360, 0.0, 0.006, seg_deg=4)
  B.sector(S_GALV, a + 1.25, a + 1.28, 0, 360, 0.0, 0.03, seg_deg=4)
  B.sector(GRASS, a + 1.28, 50.0, 0, 360, 0.0, 0.006, seg_deg=6)
  B.sector(FIELD, 50.0, 62.0, 0, 360, 0.0, 0.006, seg_deg=6)
  # clipped hedge + evergreen shelter belt closing the view (kept inside r = 62 so the model extent is unchanged),
  # with a gap where the service road leaves the site
  road_ang = store + 90.0 - math.degrees(math.atan2(34.0, a + 0.36 + 15.0))
  prof = [(52.3, 0.0), (52.6, 1.1), (53.2, 1.55), (53.8, 1.1), (54.1, 0.0)]
  n = 84
  vs, fs = [], []
  for k in range(n + 1):
    t = math.radians(road_ang + 5.0 + (350.0) * k / n)
    vs += [(r * math.cos(t), r * math.sin(t), z) for r, z in prof]
  m = len(prof)
  for k in range(n):
    fs += [(k * m + j, (k + 1) * m + j, (k + 1) * m + j + 1, k * m + j + 1) for j in range(m - 1)]
  # (own collection: a ring-symmetric mesh keeps MuJoCo's bounding sphere, and so the model extent, inside the lawn's)
  B.group = "landscape_belt"
  B.add(FOL[1], vs, fs)
  for k in range(56):
    ang = k * 360 / 56 + rng.uniform(-1.2, 1.2)
    if abs((ang - road_ang + 180) % 360 - 180) < 6.5:
      continue
    x, y = L.polar(55.6 + rng.uniform(-0.7, 0.7), ang)
    conifer(B, (x, y, 0.0), rng.uniform(6.0, 9.0), rng)
  B.group = "landscape"
  # --- service yard: asphalt apron + road, kerbs, markings, bollards, lighting, truck ---------------------
  fx, fy = L.polar(a + 0.36, store)
  fr = Frame(fx, fy, math.radians(store) - math.pi / 2)    # +v = outward
  B.box(ASPHALT, (0, 9.0, 0.008), (9.0, 18.0, 0.016), frame=fr)
  B.box(ASPHALT, (14.0, 15.0, 0.008), (40.0, 6.0, 0.016), frame=fr)
  kz = 0.07
  for cu, cv, su, sv in ((-4.58, 9.45, 0.16, 17.1), (4.58, 6.45, 0.16, 11.1), (14.7, 18.08, 38.7, 0.16), (19.3, 11.92, 29.6, 0.16),
                         (34.08, 15.0, 0.16, 6.3)):
    bbox(B, S_CONC, (cu, cv, kz), (su, sv, 0.14), 0.02, frame=fr)                                             # kerbs
  for k in range(6):
    floor_rect(B, P_YELLOW, (-3.0 + k * 1.2, 2.2), (0.12, 3.6), 0.018, frame=fr)
  for cv in (0.4, 4.0):
    floor_rect(B, P_YELLOW, (0, cv), (6.12, 0.12), 0.018, frame=fr)
  for su in (-1, 1):                                                                                          # truck bay guides
    floor_rect(B, P_WHITE, (su * 1.75, 10.6), (0.12, 9.6), 0.018, frame=fr)
    floor_rect(B, P_WHITE, (14.5 + 0.0, 15.0 + su * 2.7), (38.0, 0.12), 0.018, frame=fr)                      # road edge lines
  for k in range(9):
    floor_rect(B, P_WHITE, (7.0 + k * 3.0, 15.0), (1.6, 0.12), 0.018, frame=fr)                               # centre dashes
  B.text(P_WHITE, "DOCK 01", fr.sub(0, 4.55), 0.62, upright=False, depth=0.004, z=0.017)
  floor_rect(B, S_GRATE, (-3.9, 8.0), (0.45, 2.6), 0.0175, frame=fr)                                          # yard drain
  floor_rect(B, S_GRATE, (3.9, 8.0), (0.45, 2.6), 0.0175, frame=fr)
  floor_rect(B, S_TACT_Y, (0, 0.12), (5.2, 0.4), 0.0185, frame=fr)
  for su in (-1, 1):
    for cv in (0.9, 2.6, 4.3):
      bollard(B, (su * 4.1, cv), frame=fr)
  for cu, cv, sgn in ((-5.1, 12.5, 1), (5.1, 10.0, -1), (20.0, 18.6, 0), (30.0, 11.4, 2)):                    # yard lights
    arm = {1: (1.3, 0.0), -1: (-1.3, 0.0), 0: (0.0, -1.3), 2: (0.0, 1.3)}[sgn]
    B.cyl(S_CONC, (cu, cv, 0.0), 0.22, 0.25, n=10, frame=fr)
    B.cyl(S_GALV, (cu, cv, 0.25), 0.075, 5.9, n=10, frame=fr, r1=0.05)
    B.tube(S_GALV, (cu, cv, 6.1), (cu + arm[0], cv + arm[1], 6.3), 0.04, n=8, frame=fr)
    bbox(B, S_DARK, (cu + arm[0] * 1.15, cv + arm[1] * 1.15, 6.31), (0.34 + abs(arm[0]) * 0.3, 0.34 + abs(arm[1]) * 0.3, 0.09),
         0.02, frame=fr)
    B.box(LED_WARM, (cu + arm[0] * 1.15, cv + arm[1] * 1.15, 6.258), (0.24 + abs(arm[0]) * 0.3, 0.24 + abs(arm[1]) * 0.3, 0.02),
          frame=fr)
  truck(B, fr.sub(0.0, 6.4, 0.0))
  # --- West entrance: paved forecourt with planting beds, lights, bollards and a monument sign ------------
  ex, ey = L.polar(a + 0.36, 180.0)
  fe = Frame(ex, ey, math.pi / 2)
  B.box(PAVER, (0, 6.0, 0.008), (5.0, 12.0, 0.016), frame=fe)
  for su in (-1, 1):
    floor_rect(B, PAVER_D, (su * 2.36, 6.0), (0.28, 12.0), 0.018, frame=fe)
  floor_rect(B, PAVER_D, (0, 11.86), (4.44, 0.28), 0.018, frame=fe)
  floor_rect(B, S_TACT_Y, (0, 0.5), (4.3, 0.4), 0.0185, frame=fe)
  floor_rect(B, S_GRATE, (0, 0.14), (4.44, 0.16), 0.0185, frame=fe)                                           # threshold drain
  for su in (-1, 1):
    cu = su * 3.5
    B.box(MULCH, (cu, 6.2, 0.06), (1.8, 9.4, 0.12), frame=fe)
    for (bu, bv, sx, sy) in ((cu - 0.95, 6.2, 0.12, 9.64), (cu + 0.95, 6.2, 0.12, 9.64), (cu, 1.44, 2.02, 0.12), (cu, 10.96, 2.02, 0.12)):
      bbox(B, S_CONC, (bu, bv, 0.09), (sx, sy, 0.18), 0.02, frame=fe)
    spots = []
    for v in np.arange(1.9, 10.7, 0.62):
      spots.append((cu - su * 0.55 + rng.uniform(-0.1, 0.1), v + rng.uniform(-0.15, 0.15), 0))
      spots.append((cu + su * 0.05 + rng.uniform(-0.12, 0.12), v + 0.3 + rng.uniform(-0.15, 0.15), 1))
      if int(v * 10) % 2 == 0:
        spots.append((cu + su * 0.55 + rng.uniform(-0.1, 0.1), v + rng.uniform(-0.2, 0.2), 2))
    _planting_bed(B, rng, spots, 0.12, frame=fe)
    for v in (2.2, 4.6, 7.0, 9.4):
      path_light(B, (su * 2.72, v), frame=fe)
    for v, hgt in ((3.6, 5.2), (8.6, 6.0)):
      px, py, _ = fe.pt(cu + su * 0.2, v)
      tree(B, (px, py, 0.1), hgt, rng, kind=2 if v < 5 else 0)
  for u in (-1.5, 0.0, 1.5):
    bollard(B, (u, 12.5), frame=fe)
  fm = fe.sub(4.6, 13.2)                                                                                      # monument sign
  bbox(B, S_CONC_D, (0, 0, 0.06), (3.3, 0.62, 0.12), 0.015, frame=fm)
  bbox(B, S_CONC, (0, 0, 0.62), (3.1, 0.36, 1.0), 0.02, frame=fm)
  B.box(zone_mat(L.ZONE_BY_KEY["grow"], "glow"), (0, 0, 0.135), (3.14, 0.40, 0.03), frame=fm)
  B.box(S_STEEL, (0, 0.183, 0.66), (2.9, 0.006, 0.70), frame=fm)
  B.text(S_DARK, "ROBOFARM ONE", fm.sub(0, 0.188, math.pi), 0.26, z=0.66)
  B.text(S_DARK, "THE INDOOR FARM OF THE FUTURE", fm.sub(0, 0.188, math.pi), 0.085, z=0.47)
  # --- parkland trees on the lawn ---------------------------------------------------------------------------
  for k in range(26):
    ang = k * 360 / 26 + rng.uniform(-4, 4)
    if abs(((ang - store + 180) % 360) - 180) < 22 or abs(((ang - 180 + 180) % 360) - 180) < 12:
      continue
    x, y = L.polar(a + 5 + rng.uniform(0, 14), ang)
    tree(B, (x, y, 0.0), 4.2 + 3.2 * rng.random(), rng, kind=k)
  for k in range(40):                                                                                         # shrub drifts
    ang = rng.uniform(0, 360)
    if abs(((ang - store + 180) % 360) - 180) < 24 or abs(((ang - 180 + 180) % 360) - 180) < 14:
      continue
    x, y = L.polar(a + rng.uniform(2.4, 22.0), ang)
    for j in range(int(rng.integers(2, 5))):
      s = rng.uniform(0.35, 0.8)
      blob(B, FOL[int(rng.integers(0, 4))], (x + rng.uniform(-0.9, 0.9), y + rng.uniform(-0.9, 0.9), s * 0.45),
           (s * 1.2, s * 1.2, s * 0.8), rng, flat_base=True)


def _wheel(B: Builder, f: Frame, u: float, v: float, side: int, r: float = 0.5) -> None:
  ax = (side, 0, 0)
  c = (u, v, r)
  k = r / 0.5
  olathe(B, TYRE, c, ax, [(0.29 * k, -0.13), (0.43 * k, -0.15), (0.485 * k, -0.12), (0.50 * k, -0.06), (0.50 * k, 0.06),
                          (0.485 * k, 0.12), (0.43 * k, 0.15), (0.29 * k, 0.13)], n=20, frame=f)
  olathe(B, S_GALV, c, ax, [(0.30 * k, 0.125), (0.27 * k, 0.10), (0.25 * k, 0.03), (0.12 * k, 0.02), (0.10 * k, 0.075),
                            (0.0, 0.085)], n=20, frame=f)
  for i in range(6):
    t = i * math.pi / 3
    bolt(B, (u + side * 0.022, v + 0.175 * k * math.cos(t), r + 0.175 * k * math.sin(t)), ax, 0.018, 0.02, S_STEEL, frame=f)


def truck(B: Builder, f: Frame) -> None:
  """Electric reefer box truck backed up to the dock (rear faces local -v)."""
  body = mat("truck_box", (0.96, 0.97, 0.98, 1), specular=0.4, shininess=0.5, roughness=0.4, tex="plastic_grain", tile=1.5)
  cab = mat("truck_cab", (0.13, 0.62, 0.42, 1), specular=0.5, shininess=0.7, roughness=0.35, tex="plastic_grain", tile=1.5)
  glass = mat("truck_glass", (0.12, 0.16, 0.2, 1), specular=0.9, shininess=0.9)
  # chassis: ladder frame, battery pack, under-run guards
  for su in (-1, 1):
    B.box(DARK, (su * 0.43, 3.9, 0.62), (0.12, 7.5, 0.20), frame=f)
    bbox(B, DARK, (su * 1.16, 7.4, 1.06), (0.36, 1.30, 0.08), 0.02, frame=f)                # front wing
    bbox(B, DARK, (su * 1.16, 1.2, 0.98), (0.20, 1.30, 0.05), 0.012, frame=f)               # rear wheel guard
    bbox(B, TYRE, (su * 1.14, 0.55, 0.50), (0.34, 0.02, 0.42), 0.004, frame=f, segs=1)      # mud flap
    B.tube(S_GALV, (su * 1.22, 2.2, 0.48), (su * 1.22, 4.5, 0.48), 0.03, n=6, frame=f)      # side under-run rail
    B.tube(S_GALV, (su * 1.22, 2.2, 0.66), (su * 1.22, 4.5, 0.66), 0.03, n=6, frame=f)
    bbox(B, S_GALV, (su * 1.15, 7.72, 0.40), (0.22, 0.62, 0.04), 0.008, frame=f, segs=1)    # cab step
  bbox(B, S_DARK, (-0.86, 3.35, 0.47), (0.56, 1.7, 0.40), 0.03, frame=f)                    # battery pack
  bbox(B, S_DARK, (0.86, 3.35, 0.47), (0.56, 1.7, 0.40), 0.03, frame=f)
  B.box(zone_mat(L.ZONE_BY_KEY["grow"], "glow"), (-1.143, 3.35, 0.56), (0.006, 0.5, 0.03), frame=f)   # charge status
  for v in (1.2, 5.2, 7.4):
    B.tube(DARK, (-1.0, v, 0.5), (1.0, v, 0.5), 0.07, n=8, frame=f, caps=False)             # axles
    for su in (-1, 1):
      _wheel(B, f, su * 1.14, v, su)
  # insulated box body: bevelled shell, aluminium rails, panel seams, livery
  bbox(B, body, (0, 3.2, 2.05), (2.5, 6.2, 2.7), 0.045, frame=f)
  B.box(S_GALV, (0, 3.2, 0.73), (2.53, 6.23, 0.09), frame=f)
  B.box(S_GALV, (0, 3.2, 3.385), (2.53, 6.23, 0.045), frame=f)
  B.box(cab, (0, 3.2, 3.42), (2.3, 6.0, 0.03), frame=f)
  for su in (-1, 1):
    for k in range(1, 5):
      B.box(JOINT, (su * 1.2515, 0.1 + k * 1.24, 2.05), (0.004, 0.014, 2.5), frame=f)
      for bz in (0.95, 1.5, 2.05, 2.6, 3.15):
        stud(B, (su * 1.2515, 0.1 + k * 1.24 + 0.05, bz), (su, 0, 0), 0.014, 0.004, S_GALV, frame=f)
    B.box(cab, (su * 1.2515, 3.2, 1.06), (0.004, 6.0, 0.30), frame=f)
    B.box(zone_mat(L.ZONE_BY_KEY["propagate"]), (su * 1.2515, 3.2, 1.26), (0.004, 6.0, 0.05), frame=f)
    fs = f.sub(su * 1.2565, 3.2, su * math.pi / 2)
    B.text(cab, "ROBOFARM ONE", fs, 0.42, z=2.3)
    B.text(DARK, "HARVESTED TODAY", fs, 0.2, z=1.85)
    for k in range(4):
      B.box(LED_AMBER, (su * 1.255, 0.9 + k * 1.55, 0.73), (0.012, 0.10, 0.035), frame=f)   # side markers
  # rear: twin doors, lock rods, hinges, lights, plate, under-run bar
  for su in (-1, 1):
    bbox(B, body, (su * 0.605, 0.085, 2.05), (1.17, 0.05, 2.52), 0.012, frame=f, segs=1)
    for uu in (0.22, 0.95):
      B.tube(S_STEEL, (su * uu, 0.048, 0.82), (su * uu, 0.048, 3.30), 0.016, n=6, frame=f)
      B.box(S_DARK, (su * uu, 0.04, 1.55), (0.05, 0.03, 0.22), frame=f)
      for bz in (0.86, 3.26):
        B.box(S_GALV, (su * uu, 0.05, bz), (0.07, 0.03, 0.05), frame=f)
    for bz in (1.0, 1.7, 2.4, 3.1):
      B.box(S_GALV, (su * 1.215, 0.07, bz), (0.07, 0.05, 0.12), frame=f)                    # hinges
    B.box(LED_RED, (su * 0.98, 0.055, 0.60), (0.34, 0.03, 0.11), frame=f)
    B.box(LED_AMBER, (su * 0.74, 0.055, 0.60), (0.12, 0.03, 0.11), frame=f)
    B.box(LED_RED, (su * 0.9, 0.07, 3.385), (0.16, 0.03, 0.035), frame=f)
    B.tube(S_DARK, (su * 0.7, 0.16, 0.56), (su * 0.7, 0.10, 0.40), 0.03, n=6, frame=f)
  B.box(S_GALV, (0, 0.085, 0.715), (2.5, 0.06, 0.07), frame=f)
  bbox(B, DARK, (0, 0.12, 0.60), (2.44, 0.10, 0.17), 0.012, frame=f, segs=1)
  B.box(P_WHITE, (0, 0.066, 0.60), (0.52, 0.006, 0.12), frame=f)
  B.text(DARK, "RF1 FARM", f.sub(0, 0.062), 0.07, z=0.572)
  B.tube(S_DARK, (-1.2, 0.10, 0.40), (1.2, 0.10, 0.40), 0.045, n=8, frame=f)
  # roof condenser of the refrigeration unit
  bbox(B, S_GALV, (0, 5.35, 3.52), (1.7, 1.1, 0.20), 0.03, frame=f)
  for u in (-0.42, 0.42):
    B.cyl(DARK, (u, 5.35, 3.62), 0.30, 0.012, n=16, frame=f)
    B.cyl(S_GALV, (u, 5.35, 3.632), 0.07, 0.01, n=8, frame=f)
  for k in range(5):
    B.box(LED_AMBER, (-0.9 + k * 0.45, 6.295, 3.36), (0.09, 0.03, 0.03), frame=f)
  # cab: one bevelled shell from a side profile, then glazing, doors, lamps, mirrors
  bprism(B, cab, [(6.40, 0.55), (8.30, 0.55), (8.36, 0.75), (8.36, 1.42), (8.10, 2.42), (7.92, 2.58), (6.40, 2.58)],
         -1.2, 1.2, 0.05, frame=f)
  bprism(B, cab, [(6.46, 2.57), (7.86, 2.57), (6.95, 3.30), (6.46, 3.38)], -1.12, 1.12, 0.04, frame=f)       # roof fairing
  d = np.array([-0.26, 1.0]); d /= np.linalg.norm(d)
  nn = np.array([d[1], -d[0]])
  ln = math.hypot(0.26, 1.0)

  def ws(u, t, lift=0.014):
    p = np.array([8.36, 1.42]) + d * (t * ln) + nn * lift
    return (u, p[0], p[1])

  B.quad(glass, ws(-1.06, 0.08), ws(1.06, 0.08), ws(1.0, 0.93), ws(-1.0, 0.93), frame=f, double=True)
  for su in (-1, 1):
    B.tube(DARK, ws(su * 0.15, 0.10, 0.03), ws(su * 0.75, 0.52, 0.03), 0.012, n=4, frame=f)   # wipers
    uu = su * 1.204
    B.add(glass, [(uu, 7.30, 1.50), (uu, 8.24, 1.50), (uu, 8.03, 2.36), (uu, 7.30, 2.36)], [(0, 1, 2, 3)], frame=f, double=True)
    B.add(glass, [(uu, 6.62, 1.62), (uu, 7.14, 1.62), (uu, 7.14, 2.30), (uu, 6.62, 2.30)], [(0, 1, 2, 3)], frame=f, double=True)
    for vv in (7.22, 8.30):
      B.box(JOINT, (su * 1.2015, vv, 1.50), (0.004, 0.012, 1.80), frame=f)                  # door shut lines
    B.box(JOINT, (su * 1.2015, 7.76, 0.62), (0.004, 1.08, 0.012), frame=f)
    bbox(B, S_DARK, (su * 1.215, 7.36, 1.36), (0.03, 0.16, 0.04), 0.008, frame=f, segs=1)   # handle
    B.tube(S_DARK, (su * 1.18, 8.16, 2.02), (su * 1.50, 8.30, 2.02), 0.016, n=5, frame=f)   # mirror arms
    B.tube(S_DARK, (su * 1.18, 8.16, 1.62), (su * 1.50, 8.30, 1.62), 0.016, n=5, frame=f)
    bbox(B, S_DARK, (su * 1.52, 8.31, 1.82), (0.09, 0.15, 0.50), 0.03, frame=f)
    B.box(glass, (su * 1.52, 8.232, 1.82), (0.07, 0.006, 0.42), frame=f)
    bbox(B, LED_W, (su * 0.90, 8.365, 1.00), (0.40, 0.04, 0.15), 0.012, frame=f, segs=1)    # headlamps
    B.box(LED_AMBER, (su * 0.90, 8.37, 0.885), (0.40, 0.03, 0.04), frame=f)
    B.box(LED_W, (su * 0.82, 8.475, 0.56), (0.16, 0.012, 0.06), frame=f)                    # fog lamps
    B.box(LED_AMBER, (su * 0.55, 7.2, 2.60), (0.08, 0.05, 0.03), frame=f)
  bbox(B, S_DARK, (0, 8.37, 0.56), (2.44, 0.20, 0.26), 0.04, frame=f)                       # bumper
  B.box(S_DARK, (0, 8.365, 1.02), (1.30, 0.02, 0.40), frame=f)                              # grille
  for k in range(4):
    B.box(S_GALV, (0, 8.378, 0.88 + k * 0.095), (1.22, 0.012, 0.028), frame=f)
  B.box(P_WHITE, (0, 8.474, 0.56), (0.52, 0.006, 0.12), frame=f)
  B.text(cab, "RF1", f.sub(0, 8.39, math.pi), 0.13, z=1.26)
