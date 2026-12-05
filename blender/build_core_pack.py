"""Robotics-core furniture pack:  python blender/build_core_pack.py

Builds the visual-only detail meshes that dress the six working stations (lab benches, roller
conveyor frames, robot pedestals, bins, trellises, NFT plumbing, wash tunnel, cold-dock portal,
hopper stand, HVLS fan mount) and exports them to assets/packs/core/ (manifest.json + meshes/).

Every prop is modelled in local coordinates (origin on the floor under its anchor). The manifest
carries a "props" table telling facility_spec._add_core_dressing where each prop goes, which
primitive geom it must line up with ("check": if the station layout changed, that prop is skipped
and the old primitives stay) and which visual-only primitives it replaces ("drop").

Rules baked in here (see vision.py): neutral colours only, nothing above bench height that could
sit in a station camera's region of interest, nothing in the aisle |y| < 0.88.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: F401  (must precede bmesh inside bl_core)
import numpy as np

import bl_core as C

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "assets", "packs", "core")

T = 0.78          # BENCH_Z
UND = 0.74        # underside of the 40 mm bench slab
PI = math.pi

# ---------------------------------------------------------------------------- materials (all neutral)
SS = C.mat("core_stainless", (0.80, 0.82, 0.84, 1), specular=0.75, shininess=0.72, roughness=0.34, metallic=0.9,
           tex="core_stainless", tile=0.45)
ALU = C.mat("core_alu", (0.74, 0.77, 0.80, 1), specular=0.55, shininess=0.5, roughness=0.5, metallic=0.8,
            tex="core_alu", tile=0.35)
DALU = C.mat("core_alu_dark", (0.27, 0.30, 0.34, 1), specular=0.5, shininess=0.5, roughness=0.5, metallic=0.7,
             tex="core_alu", tile=0.35)
DARK = C.mat("core_dark", (0.17, 0.18, 0.20, 1), specular=0.35, shininess=0.4, roughness=0.55, metallic=0.3,
             tex="core_powdercoat", tile=0.5)
PAINT = C.mat("core_paint", (0.80, 0.82, 0.83, 1), specular=0.4, shininess=0.45, roughness=0.5, metallic=0.2,
              tex="core_powdercoat", tile=0.5)
BLUE = C.mat("core_bluegrey", (0.40, 0.47, 0.56, 1), specular=0.4, shininess=0.45, roughness=0.5, metallic=0.2,
             tex="core_powdercoat", tile=0.5)
GALV = C.mat("core_galv", (0.74, 0.77, 0.79, 1), specular=0.5, shininess=0.5, roughness=0.45, metallic=0.8,
             tex="galvanized", tile=0.09)
PERF = C.mat("core_perf", (0.76, 0.78, 0.80, 1), specular=0.45, shininess=0.45, roughness=0.5, metallic=0.7,
             tex="core_perf", tile=0.20)
PVC = C.mat("core_pvc", (0.63, 0.65, 0.67, 1), specular=0.3, shininess=0.4, roughness=0.6,
            tex="plastic_grain", tile=0.3)
TANK = C.mat("core_tank", (0.36, 0.38, 0.41, 1), specular=0.3, shininess=0.4, roughness=0.6,
             tex="plastic_grain", tile=0.3)
RUB = C.mat("core_rubber", (0.06, 0.06, 0.07, 1), specular=0.15, shininess=0.2, roughness=0.8,
            tex="plastic_grain", tile=0.2)

B = C.Builder()
PROPS: dict[str, dict] = {}


# ---------------------------------------------------------------------------- modelling helpers
def hull(m, verts, faces) -> None:
  """Convex solid from vertex index sets: each face is angle-sorted and wound outward."""
  v = np.asarray(verts, float)
  c = v.mean(0)
  out = []
  for f in faces:
    p = v[list(f)]
    fc = p.mean(0)
    n = np.cross(p[1] - p[0], p[2] - p[0])
    if np.linalg.norm(n) < 1e-12:
      continue
    n /= np.linalg.norm(n)
    if np.dot(n, fc - c) < 0:
      n = -n
    e1 = p[0] - fc
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ang = np.arctan2((p - fc) @ e2, (p - fc) @ e1)
    out.append(tuple(int(f[i]) for i in np.argsort(ang)))
  B.add(m, v, out)


def cbox(m, c, s, ch=0.004) -> None:
  """Box with every edge chamfered (bevels catch the light)."""
  hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
  ch = min(ch, 0.45 * min(hx, hy, hz))
  h = (hx, hy, hz)
  verts, idx = [], {}
  for ci, sg in enumerate([(a, b, d) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]):
    for ax in range(3):
      p = [sg[k] * (h[k] - (0 if k == ax else ch)) + c[k] for k in range(3)]
      idx[(sg, ax)] = len(verts)
      verts.append(p)
  corners = [(a, b, d) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
  faces = []
  for ax in range(3):
    for sgn in (-1, 1):
      faces.append([idx[(cn, ax)] for cn in corners if cn[ax] == sgn])
  for i, c1 in enumerate(corners):
    faces.append([idx[(c1, 0)], idx[(c1, 1)], idx[(c1, 2)]])
    for c2 in corners[i + 1:]:
      diff = [k for k in range(3) if c1[k] != c2[k]]
      if len(diff) == 1:
        e, f = [k for k in range(3) if k != diff[0]]
        faces.append([idx[(c1, e)], idx[(c1, f)], idx[(c2, f)], idx[(c2, e)]])
  hull(m, verts, faces)


def bar(m, p0, p1, w, h, ch=0.004, up=(0, 0, 1)) -> None:
  """Rectangular tube / flat bar from p0 to p1 with chamfered long edges. w across, h along `up`."""
  p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
  a = p1 - p0
  a /= np.linalg.norm(a)
  u = np.asarray(up, float)
  if abs(np.dot(a, u)) > 0.95:
    u = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
  s = np.cross(u, a); s /= np.linalg.norm(s)
  u = np.cross(a, s)
  ch = min(ch, 0.4 * min(w, h))
  hw, hh = w / 2, h / 2
  if ch <= 1e-5:
    prof = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
  else:
    prof = [(-hw + ch, -hh), (hw - ch, -hh), (hw, -hh + ch), (hw, hh - ch), (hw - ch, hh), (-hw + ch, hh), (-hw, hh - ch), (-hw, -hh + ch)]
  n = len(prof)
  verts = [p0 + x * s + y * u for x, y in prof] + [p1 + x * s + y * u for x, y in prof]
  faces = [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)] + [list(range(n)), list(range(n, 2 * n))]
  hull(m, verts, faces)


def box(m, c, s) -> None:
  B.box(m, c, s)


def rod(m, p0, p1, r, n=10, r1=None, caps=True) -> None:
  B.tube(m, p0, p1, r, n, None, caps, r1)


def hexhead(m, p, d, r=0.006, h=0.004) -> None:
  """Bolt head / nut at p, standing out along direction d."""
  p = np.asarray(p, float); d = np.asarray(d, float)
  B.tube(m, p, p + d / np.linalg.norm(d) * h, r, 6)


def cable(m, pts, r=0.006, n=6) -> None:
  B.path_tube(m, [tuple(p) for p in pts], r, n)


def level_foot(x, y, z_leg=0.045) -> None:
  B.lathe(DARK, (x, y, 0), [(0, 0), (0.028, 0), (0.031, 0.003), (0.031, 0.009), (0.013, 0.017), (0, 0.017)], n=10)
  rod(SS, (x, y, 0.015), (x, y, z_leg + 0.004), 0.007, 6)
  rod(SS, (x, y, z_leg - 0.012), (x, y, z_leg), 0.014, 6)


def anchor_bolt(x, y, z) -> None:
  rod(GALV, (x, y, z), (x, y, z + 0.003), 0.016, 8)
  rod(GALV, (x, y, z + 0.003), (x, y, z + 0.012), 0.010, 6)
  rod(GALV, (x, y, z + 0.012), (x, y, z + 0.019), 0.005, 6)


def rot180(group: str) -> None:
  for (g, _m), b in B.buckets.items():
    if g == group:
      for v in b[0]:
        v[:, 0] *= -1
        v[:, 1] *= -1


def prop(group: str, **kw) -> None:
  PROPS[group] = kw


def inst(pos, yaw=0.0, check=None, drop=(), drop_prefix=()) -> dict:
  d = {"pos": [round(float(x), 4) for x in pos], "yaw": round(float(yaw), 5), "drop": list(drop), "drop_prefix": list(drop_prefix)}
  if check:
    d["check"] = check
  return d


def chk(geom, pos, size) -> dict:
  return {"geom": geom, "pos": [round(float(x), 5) for x in pos], "size": [round(float(x), 5) for x in size]}


# ---------------------------------------------------------------------------- lab bench
def control_box(x, hy) -> None:
  """Operator station hung on the front apron: grey e-stop, two buttons, status window."""
  yc = -hy + 0.058
  yf = yc - 0.035
  cbox(PAINT, (x, yc, 0.652), (0.15, 0.07, 0.15), 0.006)
  rod(DARK, (x - 0.04, yf, 0.688), (x - 0.04, yf - 0.005, 0.688), 0.021, 12)       # e-stop collar
  rod(GALV, (x - 0.04, yf - 0.005, 0.688), (x - 0.04, yf - 0.012, 0.688), 0.011, 10)
  rod(GALV, (x - 0.04, yf - 0.012, 0.688), (x - 0.04, yf - 0.019, 0.688), 0.018, 12, r1=0.014)
  rod(DARK, (x + 0.012, yf, 0.695), (x + 0.012, yf - 0.006, 0.695), 0.010, 10)
  rod(BLUE, (x + 0.045, yf, 0.695), (x + 0.045, yf - 0.006, 0.695), 0.010, 10)
  rod(SS, (x + 0.012, yf, 0.662), (x + 0.012, yf - 0.004, 0.662), 0.008, 10)        # key switch
  rod(SS, (x + 0.045, yf, 0.662), (x + 0.045, yf - 0.004, 0.662), 0.008, 10)
  box(DARK, (x + 0.005, yf - 0.001, 0.612), (0.11, 0.002, 0.036))                    # status window
  box(BLUE, (x - 0.04, yf - 0.001, 0.648), (0.045, 0.002, 0.012))                    # label plate
  hexhead(DARK, (x, yc, 0.577), (0, 0, -1), 0.012, 0.014)                            # cable gland
  cable(RUB, [(x, yc, 0.566), (x, yc, 0.53), (x, yc + 0.07, 0.50), (x, yc + 0.20, 0.56), (x, yc + 0.26, 0.70)], 0.006)


def din_cabinet(x, ly, to_floor=True) -> None:
  """Wall-mount style electrical enclosure under the rear of the bench."""
  w, d, h = 0.38, 0.15, 0.40
  yb = ly + 0.012                       # rear (door) face
  yc = yb - d / 2
  zc = 0.47
  cbox(PAINT, (x, yc, zc), (w, d, h), 0.006)
  cbox(PAINT, (x, yb + 0.004, zc), (w - 0.035, 0.010, h - 0.035), 0.003)            # door leaf
  for dz in (-0.12, 0.12):
    rod(SS, (x - w / 2 + 0.012, yb + 0.011, zc + dz - 0.022), (x - w / 2 + 0.012, yb + 0.011, zc + dz + 0.022), 0.006, 8)
  rod(DARK, (x + w / 2 - 0.05, yb + 0.009, zc), (x + w / 2 - 0.05, yb + 0.016, zc), 0.013, 10)     # quarter-turn latch
  box(SS, (x + w / 2 - 0.05, yb + 0.018, zc), (0.006, 0.004, 0.034))
  for k in range(5):                                                               # louvre vent
    box(DARK, (x - 0.02, yb + 0.010, zc - 0.155 + k * 0.014), (0.16, 0.004, 0.006))
  box(BLUE, (x - 0.06, yb + 0.010, zc + 0.14), (0.12, 0.003, 0.03))                 # rating plate
  box(DARK, (x + 0.05, yb + 0.010, zc + 0.06), (0.07, 0.003, 0.045))                # window
  for dx in (-0.06, 0.06):                                                         # hangers to the slab
    bar(GALV, (x + dx * 2.5, yc, zc + h / 2), (x + dx * 2.5, yc, UND), 0.03, 0.005, 0.0)
  for k, dx in enumerate((-0.12, -0.06, 0.0)):
    hexhead(DARK, (x + dx, yc, zc - h / 2), (0, 0, -1), 0.012, 0.016)
    if to_floor:
      cable(RUB, [(x + dx, yc, zc - h / 2 - 0.014), (x + dx, yc, 0.07), (x + dx, yc - 0.03, 0.02), (x - 0.06, yc - 0.07, 0.016)], 0.008)
  if to_floor:
    cbox(DARK, (x - 0.06, yc - 0.10, 0.02), (0.20, 0.08, 0.04), 0.006)             # floor box


def bench(name, center, size, shelf=True, tray=False, ctrl=None, cabs=(), rot=False, mid_legs=(), cab_floor=True) -> None:
  g = f"core_bench_{name}"
  B.group = g
  sx, sy = size
  hx, hy = sx / 2, sy / 2
  lx, ly = hx - 0.04, hy - 0.04
  leg_xy = [(sgx * lx, sgy * ly) for sgx in (-1, 1) for sgy in (-1, 1)] + [(mx, sgy * ly) for mx in mid_legs for sgy in (-1, 1)]
  for x, y in leg_xy:
    bar(SS, (x, y, 0.045), (x, y, UND), 0.05, 0.05, 0.007, up=(0, 1, 0))
    level_foot(x, y)
  # apron frame right under the slab
  for sgy in (-1, 1):
    bar(SS, (-lx + 0.025, sgy * ly, 0.708), (lx - 0.025, sgy * ly, 0.708), 0.028, 0.062, 0.004)
  for sgx in (-1, 1):
    bar(SS, (sgx * lx, -ly + 0.025, 0.708), (sgx * lx, ly - 0.025, 0.708), 0.028, 0.062, 0.004)
  # stainless edge banding around the slab (top stays 0.5 mm under the work surface) + radiused corners
  zt = T - 0.0005
  zc, hh = (0.7385 + zt) / 2, zt - 0.7385
  for sgy in (-1, 1):
    bar(SS, (-hx - 0.001, sgy * (hy + 0.0008), zc), (hx + 0.001, sgy * (hy + 0.0008), zc), 0.008, hh, 0.0022)
  for sgx in (-1, 1):
    bar(SS, (sgx * (hx + 0.0008), -hy - 0.001, zc), (sgx * (hx + 0.0008), hy + 0.001, zc), 0.008, hh, 0.0022, up=(0, 0, 1))
  for sgx in (-1, 1):
    for sgy in (-1, 1):
      rod(SS, (sgx * (hx + 0.0005), sgy * (hy + 0.0005), 0.7385), (sgx * (hx + 0.0005), sgy * (hy + 0.0005), zt), 0.0062, 8)
  # lower stretchers
  for sgx in (-1, 1):
    bar(SS, (sgx * lx, -ly + 0.025, 0.15), (sgx * lx, ly - 0.025, 0.15), 0.03, 0.03, 0.004)
  if shelf or mid_legs:
    for sgy in (-1, 1):
      bar(SS, (-lx + 0.025, sgy * ly, 0.15), (lx - 0.025, sgy * ly, 0.15), 0.03, 0.03, 0.004)
  else:
    bar(SS, (-lx + 0.015, 0, 0.15), (lx - 0.015, 0, 0.15), 0.03, 0.03, 0.004)
  if shelf:
    cbox(PERF, (0, 0, 0.172), (2 * lx - 0.02, 2 * ly - 0.02, 0.012), 0.003)
    for sgy in (-1, 1):
      bar(SS, (-lx + 0.03, sgy * (ly - 0.014), 0.186), (lx - 0.03, sgy * (ly - 0.014), 0.186), 0.006, 0.018, 0.002)
  if tray:
    yt = ly - 0.10
    x0, x1 = -lx + 0.07, lx - 0.07
    box(PERF, ((x0 + x1) / 2, yt, 0.60), (x1 - x0, 0.09, 0.004))
    for s in (-1, 1):
      box(PERF, ((x0 + x1) / 2, yt + s * 0.045, 0.62), (x1 - x0, 0.004, 0.044))
    nh = max(2, int(round((x1 - x0) / 0.45)) + 1)
    for k in range(nh):
      xh = x0 + 0.03 + (x1 - x0 - 0.06) * k / (nh - 1)
      for s in (-1, 1):
        bar(GALV, (xh, yt + s * 0.048, 0.60), (xh, yt + s * 0.048, UND), 0.022, 0.004, 0.0, up=(0, 1, 0))
    # cable loom lying in the tray, dropping down the rear leg into a floor box
    for k, (dy, r) in enumerate(((-0.02, 0.007), (0.0, 0.006), (0.022, 0.005))):
      cable(RUB, [(x0 + 0.02 + 0.03 * k, yt + dy, 0.602 + r), (x1 - 0.03, yt + dy, 0.602 + r), (lx - 0.035, ly - 0.035 + dy * 0.4, 0.57),
                  (lx - 0.035, ly - 0.035 + dy * 0.4, 0.06), (lx - 0.06, ly - 0.07, 0.02)], r)
    cbox(DARK, (lx - 0.09, ly - 0.09, 0.02), (0.12, 0.09, 0.04), 0.006)
  if ctrl is not None:
    control_box(ctrl, hy)
  for cx in cabs:
    din_cabinet(cx, ly, cab_floor)
  if rot:
    rot180(g)
  prop(g, instances=[inst((center[0], center[1], 0), 0.0, chk(f"{name}_top", (center[0], center[1], T - 0.02), (hx, hy, 0.02)),
                          drop_prefix=[f"{name}_leg_"])])


# ---------------------------------------------------------------------------- roller conveyor frame
def conveyor(name, x0, x1, yc, width, roller_r, pitch, supports, drive_x, ends=(True, True)) -> None:
  g = f"core_conv_{name}"
  B.group = g
  L = x1 - x0
  hl, hy = L / 2, width / 2
  n_roll = max(4, int(round(L / pitch)))
  zt, zb = T + 0.003, T - 0.075
  xe = hl + 0.02
  for s in (-1, 1):
    # T-slot style extruded side rail: web + three outer lands (two shadowed slots between them)
    box(DALU, (0, s * (hy + 0.012), (zt + zb) / 2), (2 * xe, 0.016, zt - zb))
    for za, zb2 in ((T - 0.028, zt), (T - 0.058, T - 0.036), (zb, T - 0.066)):
      box(DALU, (0, s * (hy + 0.023), (za + zb2) / 2), (2 * xe, 0.006, zb2 - za))
    for i in range(1, n_roll, 2):      # roller axle bolts
      xr = -hl + (i + 0.5) * L / n_roll
      hexhead(SS, (xr, s * (hy + 0.026), T - roller_r), (0, s, 0), 0.0052, 0.0035)
    for ex in (-1, 1):                  # rail end caps
      box(DARK, (ex * (xe + 0.0015), s * (hy + 0.015), (zt + zb) / 2 - 0.001), (0.003, 0.024, zt - zb - 0.002))
  box(GALV, (0, 0, T - 0.052), (L, 2 * hy + 0.008, 0.003))          # belly pan under the rollers
  for k, ex in enumerate((-1, 1)):
    if ends[k]:
      cbox(DARK, (ex * (xe + 0.006), 0, T - 0.041), (0.006, 2 * hy + 0.05, 0.068), 0.002)
  # H-frame supports
  yl = hy + 0.004
  for sx in supports:
    for s in (-1, 1):
      bar(DARK, (sx, s * yl, 0.010), (sx, s * yl, zb), 0.04, 0.04, 0.006, up=(0, 1, 0))
      cbox(SS, (sx, s * (yl + 0.004), 0.005), (0.11, 0.075, 0.010), 0.002)
      for dx in (-0.04, 0.04):
        hexhead(GALV, (sx + dx, s * (yl + 0.008), 0.010), (0, 0, 1), 0.008, 0.007)
      box(GALV, (sx, s * (yl + 0.021), zb - 0.03), (0.07, 0.004, 0.09))         # rail gusset plate
      for dz in (-0.055, -0.01):
        hexhead(SS, (sx - 0.02, s * (yl + 0.023), zb + dz), (0, s, 0), 0.006, 0.004)
        hexhead(SS, (sx + 0.02, s * (yl + 0.023), zb + dz), (0, s, 0), 0.006, 0.004)
    bar(DARK, (sx, -yl + 0.02, zb - 0.02), (sx, yl - 0.02, zb - 0.02), 0.04, 0.03, 0.004)
    bar(DARK, (sx, -yl + 0.02, 0.20), (sx, yl - 0.02, 0.20), 0.03, 0.03, 0.004)
    bar(GALV, (sx + 0.022, -yl + 0.01, 0.215), (sx + 0.022, yl - 0.01, zb - 0.035), 0.005, 0.025, 0.0)
  # drive unit slung under the bed
  xd, zd = drive_x, T - 0.145
  cbox(DARK, (xd, 0, zd), (0.11, 0.10, 0.11), 0.008)
  rod(BLUE, (xd + 0.055, 0, zd), (xd + 0.215, 0, zd), 0.046, 16)
  for k in range(6):
    rod(BLUE, (xd + 0.075 + k * 0.022, 0, zd), (xd + 0.083 + k * 0.022, 0, zd), 0.053, 16)
  rod(DARK, (xd + 0.215, 0, zd), (xd + 0.255, 0, zd), 0.052, 16, r1=0.044)
  cbox(DARK, (xd + 0.135, 0.058, zd), (0.07, 0.03, 0.055), 0.004)                 # terminal box
  cbox(PAINT, (xd, hy - 0.014, T - 0.105), (0.10, 0.022, 0.125), 0.008)           # chain guard
  for dz in (-0.045, 0.045):
    hexhead(SS, (xd, hy - 0.003, T - 0.105 + dz), (0, 1, 0), 0.005, 0.003)
  for dx in (-0.04, 0.04):
    bar(DARK, (xd + dx, -hy - 0.004, T - 0.083), (xd + dx, hy + 0.004, T - 0.083), 0.03, 0.012, 0.002)
  sx_near = min(supports, key=lambda s: abs(s - (xd + 0.135)))
  cable(RUB, [(xd + 0.135, 0.073, zd), (xd + 0.135, hy + 0.012, zd + 0.03), (xd + 0.135, hy + 0.012, zb - 0.009),
              (sx_near + 0.03, hy + 0.012, zb - 0.009), (sx_near + 0.028, hy + 0.012, 0.03)], 0.007)
  cx = (x0 + x1) / 2
  prop(g, instances=[inst((cx, yc, 0), 0.0, chk(f"{name}_frame_north", (cx, yc + hy + 0.014, T - 0.025), (hl + 0.02, 0.012, 0.028)),
                          drop=[f"{name}_frame_north", f"{name}_frame_south"], drop_prefix=[f"{name}_leg_"])])


# ---------------------------------------------------------------------------- robot pedestal
def pedestal(tag, r, h, places) -> None:
  g = f"core_pedestal_{tag}"
  B.group = g
  a, c = 0.17, 0.035
  pts = [(a - c, -a), (a, -a + c), (a, a - c), (a - c, a), (-a + c, a), (-a, a - c), (-a, -a + c), (-a + c, -a)]
  n = len(pts)
  zt = 0.014
  verts = [(x, y, 0) for x, y in pts] + [(x * 0.985, y * 0.985, zt) for x, y in pts]
  hull(SS, verts, [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)] + [list(range(n, 2 * n))])
  for sx in (-1, 1):
    for sy in (-1, 1):
      anchor_bolt(sx * 0.128, sy * 0.128, zt)
  # column with weld collar; machined top flange
  B.lathe(PAINT, (0, 0, 0), [(r + 0.014, zt), (r + 0.014, zt + 0.008), (r, zt + 0.022), (r, h - 0.019)], n=28)
  B.lathe(SS, (0, 0, 0), [(r - 0.004, h - 0.021), (r + 0.022, h - 0.021), (r + 0.022, h - 0.003), (r + 0.019, h), (0, h)], n=28)
  for k in range(6):
    an = PI / 6 + k * PI / 3
    hexhead(GALV, ((r + 0.012) * math.cos(an), (r + 0.012) * math.sin(an), h - 0.021), (0, 0, -1), 0.007, 0.008)
  for k in range(4):                                   # gussets toward the plate corners
    an = PI / 4 + k * PI / 2
    ca, sa = math.cos(an), math.sin(an)
    tx, ty = -sa * 0.004, ca * 0.004
    tri = [(r - 0.003, zt), (r + 0.055, zt), (r - 0.003, zt + 0.13)]
    verts = [(ca * rr + sgn * tx, sa * rr + sgn * ty, z) for sgn in (-1, 1) for rr, z in tri]
    hull(PAINT, verts, [[0, 1, 2], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [0, 2, 5, 3]])
  # service cover with screws, rating plate (front = +x)
  B.sector(SS, r - 0.002, r + 0.003, -24, 24, 0.20, 0.44, seg_deg=6)
  for an in (-20, 20):
    for z in (0.215, 0.425):
      ca, sa = math.cos(math.radians(an)), math.sin(math.radians(an))
      hexhead(DARK, ((r + 0.002) * ca, (r + 0.002) * sa, z), (ca, sa, 0), 0.005, 0.004)
  B.sector(BLUE, r - 0.002, r + 0.0025, -9, 9, 0.485, 0.525, seg_deg=6)
  # cable gland + flexible conduit to a floor box (back = -x)
  hexhead(DARK, (-(r - 0.003), 0, 0.10), (-1, 0, 0), 0.018, 0.03)
  cable(RUB, [(-(r + 0.02), 0, 0.10), (-(r + 0.06), 0, 0.095), (-(r + 0.095), 0, 0.06), (-(r + 0.105), 0, 0.03), (-0.31, 0, 0.022)], 0.011, 8)
  cbox(DARK, (-0.34, 0, 0.022), (0.09, 0.08, 0.044), 0.006)
  insts = []
  for pname, (x, y), toward in places:
    yaw = math.atan2(toward[1], toward[0]) + PI      # mesh back (-x) points along `toward`
    insts.append(inst((x, y, 0), yaw, chk(f"{pname}_column", (x, y, h / 2), (r, h / 2, 0)),
                      drop=[f"{pname}_flange", f"{pname}_column", f"{pname}_top_plate"]))
  prop(g, instances=insts)


# ---------------------------------------------------------------------------- bin trim
def bin_trim(tag, ix, iy, h, places, wt=0.008) -> None:
  g = f"core_bin_{tag}"
  B.group = g
  ox, oy = ix / 2 + wt, iy / 2 + wt
  zr = h - 0.0055
  for s in (-1, 1):
    bar(SS, (-ox - 0.002, s * (oy + 0.002), zr), (ox + 0.002, s * (oy + 0.002), zr), 0.007, 0.010, 0.003)     # rolled rim
    bar(SS, (s * (ox + 0.002), -oy - 0.002, zr), (s * (ox + 0.002), oy + 0.002, zr), 0.007, 0.010, 0.003)
    bar(SS, (-ox, s * (oy + 0.001), 0.006), (ox, s * (oy + 0.001), 0.006), 0.005, 0.012, 0.0015)             # base skirt
    bar(SS, (s * (ox + 0.001), -oy, 0.006), (s * (ox + 0.001), oy, 0.006), 0.005, 0.012, 0.0015)
    for f in (-0.28, 0.28):                                                                                   # pressed ribs
      box(SS, (f * 2 * ox, s * (oy + 0.0012), (h - 0.012) / 2 + 0.004), (0.009, 0.0026, h - 0.022))
      box(SS, (s * (ox + 0.0012), f * 2 * oy, (h - 0.012) / 2 + 0.004), (0.0026, 0.009, h - 0.022))
    for s2 in (-1, 1):
      rod(SS, (s * (ox + 0.001), s2 * (oy + 0.001), 0.0), (s * (ox + 0.001), s2 * (oy + 0.001), h - 0.0005), 0.0055, 8)
  insts = [inst((x, y, T), 0.0, chk(f"{nm}_floor", (x, y, T + wt / 2), (ox, oy, wt / 2))) for nm, (x, y) in places]
  prop(g, instances=insts)


# ---------------------------------------------------------------------------- vine trellis
def trellis(tag, cx, y, post_xs, bar_half, led_half, back) -> None:
  """back = +1/-1: the side (in y) facing away from the station's head camera; wires and cable go there."""
  g = f"core_trellis_{tag}"
  B.group = g
  zbar = 1.50
  for px in post_xs:
    x = px - cx
    rod(GALV, (x, 0, T), (x, 0, zbar), 0.014, 12)
    rod(SS, (x, 0, T), (x, 0, T + 0.006), 0.038, 14)
    rod(SS, (x, 0, T + 0.006), (x, 0, T + 0.03), 0.019, 12, r1=0.0155)
    for k in range(4):
      an = PI / 4 + k * PI / 2
      hexhead(GALV, (x + 0.027 * math.cos(an), 0.027 * math.sin(an), T + 0.006), (0, 0, 1), 0.005, 0.004)
    # tee clamp: sleeve on the bar + socket on the post, set screws
    rod(SS, (x - 0.032, 0, zbar), (x + 0.032, 0, zbar), 0.0215, 12)
    rod(SS, (x, 0, zbar - 0.07), (x, 0, zbar - 0.012), 0.0195, 12)
    hexhead(DARK, (x, back * 0.019, zbar - 0.045), (0, back, 0), 0.005, 0.005)
    hexhead(DARK, (x + 0.018, 0, zbar + 0.021), (0, 0, 1), 0.005, 0.004)
    # stand-off eye bolt carrying the tension wire, behind the vine plane
    rod(GALV, (x, back * 0.012, 1.46), (x, back * 0.05, 1.46), 0.004, 6)
    rod(GALV, (x, back * 0.046, 1.452), (x, back * 0.046, 1.468), 0.007, 8)
  rod(GALV, (-bar_half, 0, zbar), (bar_half, 0, zbar), 0.016, 12)
  for s in (-1, 1):
    rod(DARK, (s * bar_half, 0, zbar), (s * (bar_half + 0.008), 0, zbar), 0.0175, 12)
  xa, xb = post_xs[0] - cx, post_xs[-1] - cx
  rod(GALV, (xa, back * 0.046, 1.46), (xb, back * 0.046, 1.46), 0.0016, 4, caps=False)
  rod(SS, (xa + 0.05, back * 0.046, 1.46), (xa + 0.12, back * 0.046, 1.46), 0.005, 6)        # turnbuckle
  # LED bar housing: extruded heat sink above the emitter, end caps
  cbox(ALU, (0, 0, 1.5535), (2 * led_half + 0.03, 0.064, 0.012), 0.003)
  for fy in (-0.024, -0.012, 0.0, 0.012, 0.024):
    box(ALU, (0, fy, 1.566), (2 * led_half + 0.01, 0.003, 0.014))
  for s in (-1, 1):
    box(ALU, (0, s * 0.0285, 1.5445), (2 * led_half + 0.03, 0.004, 0.012))
    cbox(DARK, (s * (led_half + 0.009), 0, 1.541), (0.014, 0.066, 0.040), 0.003)
  # driver cable down the last post into a bench grommet
  xp = xb
  cable(RUB, [(led_half + 0.016, back * 0.02, 1.545), (xp + 0.004, back * 0.024, 1.52), (xp, back * 0.0185, 1.44), (xp, back * 0.0185, T + 0.035),
              (xp, back * 0.05, T + 0.004)], 0.003, 5)
  for z in (0.95, 1.2, 1.4):
    rod(SS, (xp, back * 0.006, z - 0.006), (xp, back * 0.006, z + 0.006), 0.0215, 10)       # cable clips
  rod(DARK, (xp, back * 0.05, T), (xp, back * 0.05, T + 0.004), 0.012, 10)
  prop(g, instances=[inst((cx, y, 0), 0.0, chk(f"{tag}_trellis_bar", (cx, y, 1.50), (bar_half, 0.018, 0.018)),
                          drop=[f"{tag}_trellis_bar"], drop_prefix=[f"{tag}_trellis_post_"])])


# ---------------------------------------------------------------------------- one-off props
def nft_plumbing() -> None:
  g = "core_nft_plumbing"
  B.group = g
  hx = 0.63
  # reservoir on the under-shelf
  tc = (0.26, 0.04, 0.30)
  cbox(TANK, tc, (0.46, 0.34, 0.24), 0.012)
  cbox(DARK, (tc[0], tc[1], 0.428), (0.48, 0.36, 0.022), 0.006)
  for s in (-1, 1):
    for dx in (-0.15, -0.05, 0.05, 0.15):
      bar(TANK, (tc[0] + dx, tc[1] + s * 0.172, 0.20), (tc[0] + dx, tc[1] + s * 0.172, 0.40), 0.03, 0.008, 0.003, up=(0, 1, 0))
  rod(DARK, (0.40, 0.04, 0.439), (0.40, 0.04, 0.455), 0.045, 14)
  rod(DARK, (0.40, 0.04, 0.455), (0.40, 0.04, 0.462), 0.02, 8)
  # pump riser, valve, feed line under the slab to a manifold with four risers (one per channel)
  rod(DARK, (0.10, 0.04, 0.439), (0.10, 0.04, 0.47), 0.03, 12)
  cable(PVC, [(0.10, 0.04, 0.46), (0.10, 0.04, 0.705), (-0.55, 0.04, 0.705)], 0.013, 10)
  rod(PVC, (0.10, 0.04, 0.69), (0.10, 0.04, 0.72), 0.017, 10)
  rod(PVC, (0.085, 0.04, 0.705), (0.115, 0.04, 0.705), 0.017, 10)
  rod(DARK, (0.10, 0.04, 0.555), (0.10, 0.04, 0.605), 0.02, 10)
  bar(BLUE, (0.10, 0.04, 0.58), (0.10, -0.03, 0.58), 0.012, 0.016, 0.003)
  rod(PVC, (-0.55, -0.27, 0.705), (-0.55, 0.27, 0.705), 0.013, 10)
  rod(PVC, (-0.55, 0.025, 0.705), (-0.55, 0.055, 0.705), 0.017, 10)
  for cy in (-0.24, -0.08, 0.08, 0.24):
    rod(PVC, (-0.55, cy, 0.705), (-0.55, cy, UND), 0.009, 8)
    rod(PVC, (-0.55, cy - 0.012, 0.705), (-0.55, cy + 0.012, 0.705), 0.016, 10)
  # return gutter along the outlet edge, down-pipe back to the tank
  xg = hx + 0.031
  box(PVC, (xg, 0, 0.732), (0.05, 0.62, 0.004))
  for dx in (-0.023, 0.023):
    box(PVC, (xg + dx, 0, 0.7535), (0.004, 0.62, 0.043))
  for s in (-1, 1):
    box(PVC, (xg, s * 0.31, 0.7525), (0.05, 0.004, 0.045))
    cbox(SS, (xg - 0.012, s * 0.2, 0.722), (0.03, 0.03, 0.018), 0.003)
  rod(PVC, (xg, -0.22, 0.732), (xg, -0.22, 0.71), 0.024, 10)
  cable(PVC, [(xg, -0.22, 0.72), (xg, -0.22, 0.52), (0.44, -0.06, 0.47), (0.44, -0.06, 0.43)], 0.019, 10)
  rod(PVC, (xg, -0.22, 0.505), (xg, -0.22, 0.54), 0.024, 10)
  rod(DARK, (0.44, -0.06, 0.439), (0.44, -0.06, 0.452), 0.03, 12)
  # nutrient dosing controller on the outlet-side frame
  cbox(PAINT, (0.575, 0.18, 0.50), (0.05, 0.18, 0.22), 0.006)
  box(DARK, (0.601, 0.18, 0.545), (0.002, 0.11, 0.06))
  for k in range(3):
    rod((DARK, BLUE, GALV)[k], (0.600, 0.13 + 0.05 * k, 0.455), (0.606, 0.13 + 0.05 * k, 0.455), 0.011, 10)
    cable(RUB, [(0.56, 0.13 + 0.05 * k, 0.39), (0.56, 0.13 + 0.05 * k, 0.36), (0.44, 0.10 + 0.02 * k, 0.45)], 0.004, 5)
  prop(g, instances=[inst((-1.28, 1.70, 0), 0.0, chk("nft_table_top", (-1.28, 1.70, T - 0.02), (0.63, 0.42, 0.02)))])


def wash_frame() -> None:
  g = "core_wash_frame"
  B.group = g
  px, py, zt = 0.264, 0.176, 1.036
  for sx in (-1, 1):
    for sy in (-1, 1):
      bar(SS, (sx * px, sy * py, 0.70), (sx * px, sy * py, zt), 0.016, 0.016, 0.003, up=(0, 1, 0))
      bar(SS, (sx * px, sy * 0.136, 0.712), (sx * px, sy * py, 0.712), 0.016, 0.012, 0.002)
      hexhead(GALV, (sx * px, sy * (py + 0.008), 0.712), (0, sy, 0), 0.005, 0.004)
  for sy in (-1, 1):
    bar(SS, (-px, sy * py, zt), (px, sy * py, zt), 0.016, 0.016, 0.003)
    bar(SS, (-px, sy * py, T - 0.004), (px, sy * py, T - 0.004), 0.012, 0.012, 0.002)
  for sx in (-1, 1):
    bar(SS, (sx * px, -py, zt), (sx * px, py, zt), 0.016, 0.016, 0.003)
  # spray bars with nozzles, cross-over and supply riser with a shut-off valve
  zs = 0.986
  for sy in (-1, 1):
    rod(SS, (-0.235, sy * 0.085, zs), (0.235, sy * 0.085, zs), 0.007, 8)
    for k in range(5):
      xn = -0.19 + k * 0.095
      rod(DARK, (xn, sy * 0.085, zs - 0.005), (xn, sy * 0.085, zs - 0.022), 0.0065, 8, r1=0.003)
  rod(SS, (0.20, -0.085, zs), (0.20, 0.196, zs), 0.007, 8)
  cable(SS, [(0.20, 0.196, zs), (0.20, 0.196, 0.012)], 0.009, 8)
  rod(DARK, (0.20, 0.196, 0.56), (0.20, 0.196, 0.61), 0.016, 10)
  bar(BLUE, (0.20, 0.196, 0.585), (0.20, 0.265, 0.585), 0.012, 0.016, 0.003)
  rod(SS, (0.20, 0.196, 0.0), (0.20, 0.196, 0.012), 0.03, 12)
  for z in (0.30, 0.86):
    rod(GALV, (0.20, 0.196, z - 0.008), (0.20, 0.196, z + 0.008), 0.013, 8)
  prop(g, instances=[inst((3.12, 1.70, 0), 0.0, chk("wash_tunnel_roof", (3.12, 1.70, T + 0.24), (0.26, 0.17, 0.012)))])


def portal_trim() -> None:
  g = "core_cold_portal"
  B.group = g
  # sliding-door frame: jambs, meeting stiles, head and bottom rails
  for y in (-0.615, 0.615):
    bar(DALU, (0, y, 0.06), (0, y, 1.98), 0.05, 0.062, 0.006, up=(1, 0, 0))
  for y in (-0.016, 0.016):
    bar(DALU, (0, y, 0.10), (0, y, 1.94), 0.028, 0.058, 0.004, up=(1, 0, 0))
  bar(DALU, (0, -0.60, 1.955), (0, 0.60, 1.955), 0.062, 0.05, 0.006)
  bar(DALU, (0, -0.60, 0.085), (0, 0.60, 0.085), 0.062, 0.05, 0.006)
  for sx in (-1, 1):
    for sy in (-1, 1):
      box(SS, (sx * 0.0275, sy * 0.315, 0.225), (0.004, 0.55, 0.23))                 # kick plates
      xh = sx * 0.07
      rod(SS, (xh, sy * 0.075, 0.86), (xh, sy * 0.075, 1.30), 0.011, 10)             # pull handles
      for z in (0.92, 1.24):
        rod(SS, (sx * 0.026, sy * 0.075, z), (xh, sy * 0.075, z), 0.007, 8)
  cbox(SS, (0, 0, 0.004), (0.36, 1.22, 0.008), 0.003)                                # threshold
  for sy in (-1,):   # south pillar only: the north pillar's aisle face is already at Y = -0.87, nothing may stick out further
    cbox(SS, (0, sy * 0.70, 0.07), (0.288, 0.168, 0.14), 0.004)                      # pillar skirts
    cbox(DARK, (0, sy * 0.70, 1.933), (0.286, 0.166, 0.014), 0.002)                  # shadow reveal under the header
  cbox(DARK, (0.146, -0.70, 1.26), (0.014, 0.075, 0.12), 0.003)                      # access keypad
  box(BLUE, (0.154, -0.70, 1.285), (0.002, 0.052, 0.036))
  for k in range(6):
    box(GALV, (0.154, -0.716 + 0.016 * (k % 3), 1.245 - 0.016 * (k // 3)), (0.003, 0.01, 0.01))
  bar(SS, (0.163, -0.77, 1.944), (0.163, 0.76, 1.944), 0.01, 0.012, 0.002)           # drip edge
  for z in (2.04, 2.12):
    bar(ALU, (0.168, -0.68, z), (0.168, 0.68, z), 0.018, 0.012, 0.002)               # light-strip bezel
  prop(g, instances=[inst((-4.06, -1.65, 0), 0.0, chk("cold_room_glass_door", (-4.06, -1.65, 1.02), (0.025, 0.62, 0.96)))])


def hopper_stand() -> None:
  g = "core_hopper_stand"
  B.group = g
  zp = T + 0.19
  yp = 0.10
  for s in (-1, 1):
    x = s * 0.205
    bar(DARK, (x, yp, 0.010), (x, yp, zp + 0.035), 0.04, 0.04, 0.006, up=(0, 1, 0))
    cbox(SS, (x, yp, 0.005), (0.10, 0.12, 0.010), 0.002)
    for dy in (-0.042, 0.042):
      hexhead(GALV, (x, yp + dy, 0.010), (0, 0, 1), 0.008, 0.007)
    cbox(SS, (x, yp / 2 - 0.006, zp), (0.012, yp + 0.05, 0.05), 0.003)               # pivot plate
    rod(SS, (s * 0.162, 0, zp), (s * 0.222, 0, zp), 0.008, 10)                       # pivot pin
    rod(GALV, (s * 0.212, 0, zp), (s * 0.218, 0, zp), 0.015, 6)
  bar(DARK, (-0.185, yp, 0.30), (0.185, yp, 0.30), 0.03, 0.03, 0.004)
  bar(DARK, (-0.185, yp, 0.72), (0.185, yp, 0.72), 0.03, 0.03, 0.004)
  bar(GALV, (-0.185, yp + 0.018, 0.32), (0.185, yp + 0.018, 0.70), 0.005, 0.025, 0.0, up=(0, 1, 0))
  cbox(BLUE, (0.255, 0, zp), (0.06, 0.07, 0.085), 0.006)                             # gate actuator
  cbox(DARK, (0.255, 0, zp + 0.05), (0.04, 0.045, 0.018), 0.003)
  cable(RUB, [(0.255, 0.03, zp - 0.04), (0.245, yp, zp - 0.10), (0.232, yp, 0.03)], 0.006)
  prop(g, instances=[inst((2.22, -1.28, 0), 0.0, {"body": "bruised_hopper_gate", "pos": [2.22, -1.28, round(zp, 5)]})])


def fan_mount() -> None:
  g = "core_fan_mount"
  B.group = g
  # origin = fan hub (z = 10.6); the old drop rod ran 2.6 m up to the oculus
  B.lathe(PAINT, (0, 0, 0), [(0.09, 0.02), (0.17, 0.07), (0.17, 0.26), (0.15, 0.30), (0.075, 0.40), (0.05, 0.44)], n=24)
  for k in range(8):
    an = k * PI / 4
    bar(PAINT, (0.172 * math.cos(an), 0.172 * math.sin(an), 0.09), (0.172 * math.cos(an), 0.172 * math.sin(an), 0.25), 0.012, 0.008, 0.002,
        up=(math.cos(an), math.sin(an), 0))
  rod(GALV, (0, 0, 0.40), (0, 0, 2.42), 0.05, 16, caps=False)
  for z in (0.46, 1.40, 2.36):
    B.lathe(SS, (0, 0, z), [(0.05, -0.03), (0.075, -0.02), (0.075, 0.02), (0.05, 0.03)], n=16)
    for k in range(6):
      an = k * PI / 3
      hexhead(DARK, (0.064 * math.cos(an), 0.064 * math.sin(an), 0.02), (0, 0, 1), 0.007, 0.006) if z == 1.40 else None
  B.lathe(PAINT, (0, 0, 0), [(0.05, 2.36), (0.20, 2.50), (0.23, 2.58), (0.23, 2.60), (0, 2.60)], n=24)
  cable(DARK, [(0.15, 0, 0.30), (0.10, 0, 0.60), (0.10, 0, 2.30), (0.19, 0, 2.50)], 0.006, 5)   # safety cable
  prop(g, instances=[inst((0, 0, 10.6), 0.0, chk("hvls_fan_drop_rod", (0, 0, 11.9), (0.05, 1.3, 0)), drop=["hvls_fan_drop_rod"])])


# ---------------------------------------------------------------------------- the core layout
def build_all() -> None:
  # benches: (name, centre, size, options). rot=True for the south line (front faces the aisle).
  bench("prop_bench", (-3.55, 1.66), (1.28, 0.72), tray=True, ctrl=0.28, cabs=(-0.22,))
  bench("prop_return_stand", (-3.80, 1.12), (0.36, 0.30))
  bench("nft_table", (-1.28, 1.70), (1.26, 0.84), ctrl=-0.44)
  bench("nft_spent_stand", (-1.40, 1.12), (0.36, 0.28))
  bench("care_bench", (0.75, 1.78), (1.10, 0.64), tray=True, ctrl=0.30, cabs=(-0.24,))
  bench("wash_infeed_bench", (2.48, 1.66), (0.56, 0.62), ctrl=-0.08)
  bench("wash_outfeed_stand", (3.78, 1.38), (0.44, 0.42))
  bench("harvest_bench", (2.85, -1.86), (1.04, 0.44), tray=False, cabs=(0.22,), rot=True)
  bench("packing_bench", (0.55, -2.02), (2.90, 0.62), shelf=False, cabs=(-0.62, 0.60), rot=True, mid_legs=(-0.30, 0.30))
  bench("crate_pickup_table", (-0.68, -1.72), (0.50, 0.44), rot=True)
  bench("cold_dock_table", (-3.25, -1.65), (1.25, 0.80), tray=True, ctrl=0.30, cabs=(-0.26,), rot=True)

  conveyor("transfer_belt", -2.90, -1.92, 1.70, 0.22, 0.012, 0.022, supports=(-0.39, 0.39), drive_x=-0.12, ends=(False, False))
  conveyor("wash_belt", 2.74, 3.64, 1.70, 0.22, 0.012, 0.022, supports=(-0.30, 0.28), drive_x=-0.14, ends=(False, True))
  conveyor("harvest_belt", -0.38, 3.15, -1.50, 0.24, 0.013, 0.0235, supports=(-1.685, -0.85, 0.0, 0.85, 1.685), drive_x=-1.42)

  pedestal("panda", 0.125, 0.64, [
      ("so101_loader_pedestal", (-4.12, 1.24), (-1, 0)),
      ("so101_qc_pedestal", (-3.12, 2.26), (0, 1)),
      ("wxai_north_pedestal", (-1.60, 2.34), (0, 1)),
      ("wxai_south_pedestal", (-1.00, 1.16), (1, 0)),
      ("so101_wash_pedestal", (2.48, 2.28), (0, 1)),
  ])
  pedestal("ur5e", 0.115, 0.72, [
      ("yam_qc_pedestal", (1.68, -2.08), (0, -1)),
      ("yam_pack_pedestal", (0.55, -2.08), (0, -1)),
      ("yam_pallet_pedestal", (-0.36, -2.08), (0, -1)),
  ])

  bin_trim("12x11", 0.12, 0.11, 0.07, [("prop_reject_bin", (-2.95, 1.46))])
  bin_trim("16x14", 0.16, 0.14, 0.09, [("yam_qc_compost_chute", (1.94, -1.80))])   # not the care chute: it sits right behind a vine leaf in the care head camera
  bin_trim("12x12", 0.12, 0.12, 0.075, [("wash_waste_chute", (2.26, 1.54))])

  trellis("care", 0.75, 1.88, (0.24, 1.26), 0.54, 0.50, back=-1)
  trellis("harvest", 2.85, -1.82, (2.38, 3.32), 0.50, 0.46, back=+1)

  nft_plumbing()
  wash_frame()
  portal_trim()
  hopper_stand()
  fan_mount()


def weld_uvs(path: str) -> int:
  """The exporter writes one `vt` per face corner, which makes OBJ loaders emit three vertices per
  triangle. Share identical UVs per vertex instead; returns the vertex count a loader will produce."""
  with open(path, "r", encoding="utf-8") as fh:
    lines = fh.read().splitlines()
  head, vts, faces = [], [], []
  for ln in lines:
    if ln.startswith("vt "):
      vts.append(ln)
    elif ln.startswith("f "):
      faces.append(ln.split()[1:])
    else:
      head.append(ln)
  if not vts:
    return sum(1 for ln in head if ln.startswith("v "))
  new_vt: dict[str, int] = {}
  pairs = set()
  out_f = []
  for f in faces:
    toks = []
    for tk in f:
      vi, ti = tk.split("/")[:2]
      k = new_vt.setdefault(vts[int(ti) - 1], len(new_vt) + 1)
      toks.append(f"{vi}/{k}")
      pairs.add((vi, k))
    out_f.append("f " + " ".join(toks))
  with open(path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(head + list(new_vt.keys()) + out_f) + "\n")
  return len(pairs)


if __name__ == "__main__":
  C.reset_scene()
  build_all()
  B.realize()
  mesh_dir = os.path.join(OUT, "meshes")
  if os.path.isdir(mesh_dir):
    shutil.rmtree(mesh_dir)
  man = C.export_scene(mesh_dir, "manifest.json")
  os.remove(os.path.join(mesh_dir, "manifest.json"))
  for me in man["meshes"]:
    me["verts"] = weld_uvs(os.path.join(mesh_dir, me["obj"]))
  man["props"] = PROPS
  # build id: changes whenever a mesh changes, so facility_spec's geom names (and with them the
  # static-batch cache fingerprint) change too
  hsh = hashlib.md5()
  for me in man["meshes"]:
    with open(os.path.join(mesh_dir, me["obj"]), "rb") as fh:
      hsh.update(fh.read())
  hsh.update(json.dumps(PROPS, sort_keys=True).encode())
  man["build_id"] = hsh.hexdigest()[:6]
  with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(man, fh, indent=1)
  by = {}
  for me in man["meshes"]:
    by[me["group"]] = by.get(me["group"], 0) + me["verts"]
  for k, v in sorted(by.items()):
    print(f"{k:34s} {v:6d}")
  placed = sum(v * len(PROPS[k]["instances"]) for k, v in by.items())
  print("meshes", len(man["meshes"]), "unique verts", sum(by.values()), "placed verts", placed, "build", man["build_id"])
