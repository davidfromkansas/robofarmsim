"""Dome, floors, wayfinding and landscape of RoboFarm One (Blender side)."""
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
FLOOR_LOOP = mat("floor_loop", (0.90, 0.89, 0.85, 1), specular=0.15, shininess=0.3)
GRASS = mat("grass", (0.34, 0.52, 0.26, 1), specular=0.02, shininess=0.02)
ASPHALT = mat("asphalt", (0.20, 0.21, 0.22, 1), specular=0.05, shininess=0.05)


def zone_mat(z: L.Zone, kind: str = "accent") -> str:
  if kind == "accent":
    return mat(f"zone_{z.key}", (*z.color, 1), specular=0.15, shininess=0.3)
  if kind == "glow":
    return mat(f"zone_{z.key}_glow", (*z.color, 1), emission=0.9, specular=0.0)
  return mat(f"zone_{z.key}_floor", (*mix((0.62, 0.63, 0.61), z.color, 0.45), 1), specular=0.1, shininess=0.2)


def zframe(z) -> Frame:
  cx, cy, yaw = L.zone_frame(z)
  return Frame(cx, cy, yaw)


# ----------------------------------------------------------------------------
def build_dome(B: Builder) -> None:
  B.group = "dome"
  a, h = L.DOME_BASE_R, L.DOME_HEIGHT - L.DOME_KNEE_Z
  rho = (a * a + h * h) / (2 * h)
  cz = L.DOME_HEIGHT - rho
  bm = bmesh.new()
  bmesh.ops.create_icosphere(bm, subdivisions=L.DOME_SUBDIV, radius=rho)
  bmesh.ops.translate(bm, verts=bm.verts[:], vec=(0, 0, cz))
  geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
  bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, L.DOME_KNEE_Z), plane_no=(0, 0, 1), clear_inner=True)
  # open the oculus
  kill = [v for v in bm.verts if math.hypot(v.co.x, v.co.y) < L.OCULUS_R * 0.8 and v.co.z > L.DOME_HEIGHT - 1.0]
  bmesh.ops.delete(bm, geom=kill, context="VERTS")
  bm.verts.ensure_lookup_table()
  verts = [tuple(v.co) for v in bm.verts]
  faces = [tuple(v.index for v in f.verts) for f in bm.faces]
  glass = mat("dome_glass", (0.80, 0.93, 0.99, 0.14), specular=0.9, shininess=0.95)
  B.add(glass, verts, faces, double=True, group="dome_glass")
  strut = mat("dome_strut", (0.95, 0.96, 0.97, 1), specular=0.45, shininess=0.6)
  for e in bm.edges:
    p0, p1 = e.verts[0].co, e.verts[1].co
    B.tube(strut, tuple(p0), tuple(p1), 0.05, n=5, caps=False)
  for v in bm.verts:  # hub nodes
    B.lathe(strut, tuple(v.co), [(0.0, -0.09), (0.09, 0.0), (0.0, 0.09)], n=5)
  bm.free()
  # ring wall the glass sits on, with a West entrance and a South-West dock opening
  gaps = [(180.0, 7.5), (L.ZONE_BY_KEY["store"].theta, 5.0)]
  edges = sorted([(g - w) % 360 for g, w in gaps] + [(g + w) % 360 for g, w in gaps])
  # build wall segments between gap ends
  segs = []
  marks = sorted([((g - w) % 360, (g + w) % 360) for g, w in gaps])
  for i, (s0, s1) in enumerate(marks):
    nxt = marks[(i + 1) % len(marks)][0]
    a0, a1 = s1, nxt if nxt > s1 else nxt + 360
    segs.append((a0, a1))
  for a0, a1 in segs:
    B.sector(CONCRETE, a - 0.35, a + 0.35, a0, a1, 0.0, L.DOME_KNEE_Z, seg_deg=4)
    B.sector(strut, a - 0.42, a + 0.42, a0, a1, L.DOME_KNEE_Z, L.DOME_KNEE_Z + 0.12, seg_deg=4)
  # door portals
  for g, w in gaps:
    for sgn in (-1, 1):
      x, y = L.polar(a, g + sgn * w)
      B.cyl(DARK, (x, y, 0), 0.22, 3.4, n=10)
    xa, ya = L.polar(a, g - w); xb, yb = L.polar(a, g + w)
    B.tube(DARK, (xa, ya, 3.4), (xb, yb, 3.4), 0.22, n=10)
  # oculus "sun ring"
  zt = L.DOME_HEIGHT - 0.25
  B.sector(strut, L.OCULUS_R * 0.78, L.OCULUS_R * 0.86, 0, 360, zt - 0.5, zt, seg_deg=10)
  B.sector(LED_W, L.OCULUS_R * 0.70, L.OCULUS_R * 0.78, 0, 360, zt - 0.46, zt - 0.40, seg_deg=10)
  for k in range(12):
    x0, y0 = L.polar(L.OCULUS_R * 0.78, k * 30); x1, y1 = L.polar(0.5, k * 30)
    B.tube(strut, (x0, y0, zt - 0.25), (x1, y1, zt + 0.35), 0.03, n=4, caps=False)
  B.cyl(strut, (0, 0, zt + 0.2), 0.5, 0.3, n=12)


def build_halo(B: Builder) -> None:
  """Suspended light ring above the Loop: each arc glows in its zone's colour."""
  B.group = "halo"
  r, z = 0.5 * (L.LOOP_R_IN + L.LOOP_R_OUT), 4.6
  B.sector(WHITE, r - 0.32, r + 0.32, 0, 360, z, z + 0.16, seg_deg=4)
  for zn in L.ZONES:
    a0, a1 = zn.theta - zn.span / 2 + 0.6, zn.theta + zn.span / 2 - 0.6
    B.sector(zone_mat(zn, "glow"), r - 0.24, r + 0.24, a0, a1, z - 0.035, z, seg_deg=3)
  # trailing planters on top + hangers up to the dome
  B.double = True
  rng = np.random.default_rng(3)
  for k in range(120):
    ang = k * 3.0 + rng.uniform(-0.8, 0.8)
    x, y = L.polar(r + rng.uniform(-0.2, 0.2), ang)
    m = (LEAF, LEAF_L, LEAF_D)[k % 3]
    leaf_tuft(B, m, (x, y, z + 0.16), 0.30 + 0.12 * rng.random(), 0.32, rng)
  B.double = False
  for k in range(12):
    x, y = L.polar(r, k * 30 + 15)
    B.tube(GREY, (x, y, z + 0.16), (x * 1.18, y * 1.18, 10.6), 0.012, n=4, caps=False)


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
  B.sector(FLOOR_LOOP, L.LOOP_R_IN, L.LOOP_R_OUT, 0, 360, 0.0, 0.008, seg_deg=3)
  B.sector(DARK, L.LOOP_R_IN - 0.06, L.LOOP_R_IN, 0, 360, 0.0, 0.010, seg_deg=3)
  B.sector(DARK, L.LOOP_R_OUT, L.LOOP_R_OUT + 0.06, 0, 360, 0.0, 0.010, seg_deg=3)
  rm = 0.5 * (L.LOOP_R_IN + L.LOOP_R_OUT)
  for zn in L.ZONES:
    a0, a1 = zn.theta - zn.span / 2, zn.theta + zn.span / 2
    B.sector(zone_mat(zn, "floor"), L.ZONE_R_IN, L.ZONE_R_OUT, a0, a1, 0.0, 0.008, seg_deg=3)
    B.sector(zone_mat(zn), L.ZONE_R_IN, L.ZONE_R_IN + 0.32, a0, a1, 0.0, 0.012, seg_deg=3)
    B.sector(zone_mat(zn), L.ZONE_R_OUT - 0.12, L.ZONE_R_OUT, a0, a1, 0.0, 0.012, seg_deg=3)
    # clockwise chevrons on the Loop in the zone colour
    n = max(2, int(zn.span // 9))
    for k in range(n):
      ang = a1 - (k + 0.5) * zn.span / n
      if abs(ang - zn.theta) < 4.5:
        continue  # leave room for the station dot
      chevron(B, zone_mat(zn), rm, ang, 0.014)
    # station dot + numeral on the Loop
    x, y = L.polar(rm, zn.theta)
    f = Frame(x, y, math.radians(zn.theta) - math.pi / 2)
    B.disk(zone_mat(zn), (0, 0), 0.78, 0.016, n=36, frame=f)
    B.disk(DARK, (0, 0), 0.60, 0.019, n=36, frame=f)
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
    B.box(SIGN_BG, (0, 0.11, 0.006), (2.05, 0.62, 0.012), frame=f)
    B.text(mat("core_code", (0.35, 0.95, 0.62, 1), emission=0.6), code, f.sub(0, 0.12), 0.26, upright=False, depth=0.006, z=0.012)
    B.text(SIGN_TXT, label, f.sub(0, -0.12), 0.15, upright=False, depth=0.006, z=0.012)
  # spokes: short paths joining core and Loop at the four compass points
  for ang in (0, 90, 180, 270):
    B.sector(FLOOR_LOOP, 5.4 if ang in (0, 180) else 3.6, L.LOOP_R_IN, ang - 6, ang + 6, 0.0, 0.007, seg_deg=3)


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
      B.box(WHITE, (sgn * w / 2, 0, 1.75), (0.14, 0.14, 3.5), frame=fa)
      B.box(acc, (sgn * w / 2, 0, 0.25), (0.18, 0.18, 0.5), frame=fa)
    B.box(SIGN_BG, (0, 0, 3.22), (w + 0.14, 0.10, 0.62), frame=fa)
    B.box(glow, (0, 0, 2.88), (w + 0.14, 0.12, 0.06), frame=fa)
    label = zn.title if zn.number == "i" else f"{zn.number}  {zn.title}"
    hgt = 0.34 if len(label) <= 12 else 0.24
    B.text(SIGN_TXT, label, fa.sub(0, -0.056), hgt, z=3.22 - hgt * 0.36)
    B.text(SIGN_TXT, label, fa.sub(0, 0.056, math.pi), hgt, z=3.22 - hgt * 0.36)
    # --- totem at the inner edge of the zone ------------------------------------
    u0 = -0.5 * 2 * L.ZONE_R_IN * math.sin(math.radians(zn.span / 2)) + 0.75
    ft = fz.sub(u0, -half_v + 0.95)
    B.box(SIGN_BG, (0, 0, 1.7), (1.15, 0.16, 3.4), frame=ft)
    B.box(acc, (0, 0, 3.47), (1.21, 0.22, 0.14), frame=ft)
    B.box(acc, (0, 0, 0.06), (1.25, 0.26, 0.12), frame=ft)
    for face, sgn in ((ft.sub(0, -0.081), 1), (ft.sub(0, 0.081, math.pi), -1)):
      B.text(glow, zn.number, face, 0.62, z=2.62)
      t_h = 0.20 if len(zn.title) <= 9 else 0.145
      B.text(SIGN_TXT, zn.title, face, t_h, z=2.26)
      B.text(SIGN_TXT, zn.subtitle, face, 0.060 if len(zn.subtitle) > 24 else 0.072, z=2.08)
      B.box(glow, (0, 0.004, 1.98), (0.9, 0.006, 0.014), frame=face)
      for i, task in enumerate(("ROBOTS AT WORK",) + zn.tasks):
        B.text(glow if i == 0 else SIGN_TXT, task, face, 0.062 if i == 0 else 0.055, z=1.82 - 0.16 * i)


def build_landscape(B: Builder) -> None:
  """Perimeter planter inside the dome, lawn + service road + delivery truck outside."""
  B.group = "landscape"
  a = L.DOME_BASE_R
  store = L.ZONE_BY_KEY["store"].theta
  rng = np.random.default_rng(11)
  for a0, a1 in ((-173, store - 6), (store + 6, 173)):
    a0n, a1n = a0, a1
    B.sector(TIMBER_D, L.PLANTER_R_IN, L.PLANTER_R_IN + 0.14, a0n, a1n, 0.0, 0.55, seg_deg=4)
    B.sector(SOIL, L.PLANTER_R_IN + 0.14, a - 0.36, a0n, a1n, 0.0, 0.50, seg_deg=4)
    B.double = True
    ang = a0n + 0.8
    while ang < a1n - 0.5:
      for rr in (L.PLANTER_R_IN + 0.55, L.PLANTER_R_IN + 1.25, L.PLANTER_R_IN + 1.95):
        x, y = L.polar(rr + rng.uniform(-0.15, 0.15), ang + rng.uniform(-0.5, 0.5))
        m = (LEAF, LEAF_D, LEAF_L, LEAF, LEAF_R)[int(rng.integers(0, 5))]
        leaf_tuft(B, m, (x, y, 0.50), 0.42 + 0.3 * rng.random(), 0.55 + 0.5 * rng.random(), rng, n=6)
      ang += 1.55
    B.double = False
  # outside: lawn ring, apron and road to the dock, truck
  B.sector(GRASS, a + 0.36, 62.0, 0, 360, 0.0, 0.006, seg_deg=6)
  fx, fy = L.polar(a + 0.36, store)
  fr = Frame(fx, fy, math.radians(store) - math.pi / 2)    # +v = outward
  B.box(ASPHALT, (0, 9.0, 0.008), (9.0, 18.0, 0.016), frame=fr)
  B.box(ASPHALT, (14.0, 15.0, 0.008), (40.0, 6.0, 0.016), frame=fr)
  for k in range(6):
    B.box(WHITE, (-3.0 + k * 1.2, 2.2, 0.018), (0.12, 3.6, 0.004), frame=fr)
  truck(B, fr.sub(0.0, 6.4, 0.0))
  # West entrance apron + path
  ex, ey = L.polar(a + 0.36, 180.0)
  fe = Frame(ex, ey, math.pi / 2)
  B.box(FLOOR_LOOP, (0, 6.0, 0.008), (5.0, 12.0, 0.016), frame=fe)
  # lawn trees outside (simple stylised)
  for k in range(26):
    ang = k * 360 / 26 + rng.uniform(-4, 4)
    if abs(((ang - store + 180) % 360) - 180) < 22 or abs(((ang - 180 + 180) % 360) - 180) < 12:
      continue
    x, y = L.polar(a + 5 + rng.uniform(0, 14), ang)
    hgt = 3.5 + 3 * rng.random()
    B.cyl(TIMBER_D, (x, y, 0), 0.16, hgt * 0.45, n=6)
    B.lathe((LEAF, LEAF_D, LEAF_L)[k % 3], (x, y, hgt * 0.35), [(0.0, 0.0), (hgt * 0.30, hgt * 0.18), (hgt * 0.34, hgt * 0.42), (hgt * 0.2, hgt * 0.62), (0.0, hgt * 0.70)], n=7)


def truck(B: Builder, f: Frame) -> None:
  """Electric reefer box truck backed up to the dock (rear faces local -v)."""
  body = mat("truck_box", (0.96, 0.97, 0.98, 1), specular=0.4, shininess=0.5)
  cab = mat("truck_cab", (0.13, 0.62, 0.42, 1), specular=0.5, shininess=0.7)
  B.box(body, (0, 3.2, 2.05), (2.5, 6.2, 2.7), frame=f)
  B.box(cab, (0, 7.35, 1.55), (2.4, 2.0, 2.1), frame=f)
  B.box(mat("truck_glass", (0.12, 0.16, 0.2, 1), specular=0.9, shininess=0.9), (0, 8.36, 1.95), (2.1, 0.04, 0.8), frame=f)
  B.box(DARK, (0, 3.6, 0.62), (2.3, 7.6, 0.25), frame=f)
  for v in (1.2, 5.2, 7.4):
    for sgn in (-1, 1):
      B.tube(DARK, (sgn * 1.05, v, 0.5), (sgn * 1.3, v, 0.5), 0.5, n=14, frame=f)
  B.box(cab, (0, 3.2, 3.42), (2.5, 6.2, 0.05), frame=f)
  fs = f.sub(-1.256, 3.2, -math.pi / 2)
  B.text(cab, "ROBOFARM ONE", fs, 0.42, z=2.3)
  B.text(DARK, "HARVESTED TODAY", fs, 0.2, z=1.85)
