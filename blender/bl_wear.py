"""Signs of use for RoboFarm One: floor wear decals and the small clutter every working farm has.

Nothing here is new architecture. It is the layer that stops the campus looking computer-clean:
tyre tracks where the tug, forklift and trolleys run, dried stains and wet patches in the wet zones,
dust along the edges, and fire points, hose reels, cleaning stations, wrapped pallets, conduit runs
and rack location labels. Everything is visual-only and stays outside the robotics core.

Decals are thin translucent slabs just above the floor (MuJoCo cannot alpha-test textures).
"""
from __future__ import annotations

import math

import numpy as np

import campus_layout as L
from bl_core import Builder, Frame, mat

Z0, Z1 = 0.0172, 0.0186          # decal slab, above every floor marking

TYRE = mat("wear_tyre_mark", (0.07, 0.07, 0.08, 0.34), specular=0.05, shininess=0.05, roughness=0.9)
TYRE_L = mat("wear_tyre_mark_light", (0.09, 0.09, 0.10, 0.17), specular=0.05, shininess=0.05, roughness=0.9)
STAIN = mat("wear_stain", (0.33, 0.27, 0.20, 0.20), specular=0.05, shininess=0.05, roughness=0.8)
WET = mat("wear_wet", (0.08, 0.12, 0.15, 0.30), specular=0.95, shininess=0.95, roughness=0.04)
DUST = mat("wear_dust", (0.80, 0.75, 0.66, 0.22), specular=0.02, shininess=0.02, roughness=0.95)

GALV = mat("wear_conduit", (0.74, 0.77, 0.80, 1), specular=0.5, shininess=0.6, roughness=0.45, metallic=0.9, tex="galvanized", tile=0.5)
BOX_G = mat("wear_jbox", (0.62, 0.65, 0.67, 1), specular=0.3, shininess=0.4, roughness=0.5, tex="plastic_grain", tile=0.5)
RED = mat("wear_fire_red", (0.80, 0.08, 0.06, 1), specular=0.5, shininess=0.7, roughness=0.35, tex="metal_painted", tile=0.5)
BLACK = mat("wear_black_rubber", (0.07, 0.07, 0.08, 1), specular=0.1, shininess=0.2, roughness=0.8, tex="rubber_tread", tile=0.3)
WHITE = mat("wear_sign_white", (0.95, 0.95, 0.92, 1), specular=0.2, shininess=0.3, roughness=0.5, tex="metal_painted", tile=0.6)
YELLOW = mat("wear_hivis_yellow", (0.98, 0.80, 0.10, 1), specular=0.3, shininess=0.4, roughness=0.5, tex="plastic_grain", tile=0.5)
BLUE = mat("wear_hose_blue", (0.10, 0.34, 0.72, 1), specular=0.3, shininess=0.5, roughness=0.45, tex="plastic_grain", tile=0.4)
GREEN = mat("wear_sign_green", (0.05, 0.50, 0.26, 1), specular=0.2, shininess=0.3, roughness=0.5, tex="metal_painted", tile=0.6)
STEEL = mat("wear_steel", (0.78, 0.80, 0.82, 1), specular=0.7, shininess=0.8, roughness=0.3, metallic=1.0, tex="steel_brushed", tile=0.6)
GRATE = mat("wear_grate", (0.26, 0.28, 0.30, 1), specular=0.5, shininess=0.6, roughness=0.5, metallic=0.9, tex="rubber_tread", tile=0.25)
PALLET = mat("wear_pallet_timber", (0.80, 0.66, 0.46, 1), specular=0.06, shininess=0.1, roughness=0.8, tex="zones_wood", tile=0.8)
KRAFT = mat("wear_carton", (0.78, 0.62, 0.44, 1), specular=0.05, shininess=0.08, roughness=0.85, tex="zones_kraft", tile=0.8)
WRAP = mat("wear_shrink_wrap", (0.92, 0.95, 0.97, 0.26), specular=0.95, shininess=0.9, roughness=0.12)
LABEL = mat("wear_label", (0.97, 0.97, 0.94, 1), specular=0.1, shininess=0.2, roughness=0.6)
INK = mat("wear_label_ink", (0.05, 0.05, 0.06, 1), specular=0.1, shininess=0.2, roughness=0.6)
BRISTLE = mat("wear_bristle", (0.72, 0.58, 0.30, 1), specular=0.05, shininess=0.05, roughness=0.9)


def _zf(key: str) -> Frame:
  cx, cy, yaw = L.zone_frame(key)
  return Frame(cx, cy, yaw)


def _in_core(x: float, y: float, m: float = 0.3) -> bool:
  return -4.6 - m < x < 4.4 + m and -3.0 - m < y < 3.0 + m


def _blob(B: Builder, material: str, x: float, y: float, r: float, rng, z0=Z0, z1=Z1, squash: float = 1.0, n: int = 14) -> None:
  """Irregular puddle / stain outline."""
  if _in_core(x, y, r):
    return
  a0 = rng.uniform(0, 6.28)
  ph = rng.uniform(0, 6.28, 3)
  pts = []
  for k in range(n):
    a = 2 * math.pi * k / n
    rr = r * (1 + 0.22 * math.sin(2 * a + ph[0]) + 0.13 * math.sin(3 * a + ph[1]) + 0.08 * math.sin(5 * a + ph[2]))
    px, py = rr * math.cos(a), rr * squash * math.sin(a)
    pts.append((x + px * math.cos(a0) - py * math.sin(a0), y + px * math.sin(a0) + py * math.cos(a0)))
  B.poly(material, pts, z0, z1)


def _strip(B: Builder, material: str, f: Frame, u0, v0, u1, v1, w: float, rng, gap: float = 0.25) -> None:
  """Broken straight tyre mark between two zone-local points."""
  L_ = math.hypot(u1 - u0, v1 - v0)
  yaw = math.atan2(v1 - v0, u1 - u0)
  s = 0.0
  while s < L_:
    seg = min(rng.uniform(0.6, 2.4), L_ - s)
    if rng.random() > gap:
      c = s + seg / 2
      B.box(material, (u0 + math.cos(yaw) * c, v0 + math.sin(yaw) * c, (Z0 + Z1) / 2), (seg, w, Z1 - Z0), frame=f, yaw=yaw)
    s += seg + rng.uniform(0.02, 0.3)


def build_wear_decals(B: Builder) -> None:
  B.group = "wear_decals"
  rng = np.random.default_rng(7)
  # --- The Loop: twin wheel tracks of the tray tug, plus trolley and pallet-jack arcs ---------------------
  for r0 in (7.65 - 0.21, 7.65 + 0.21):
    a = 0.0
    while a < 360.0:
      seg = rng.uniform(6, 28)
      if rng.random() > 0.22:
        B.sector(TYRE if rng.random() < 0.45 else TYRE_L, r0 - 0.035, r0 + 0.035, a, min(a + seg, 360.0), Z0, Z1, seg_deg=2.5)
      a += seg + rng.uniform(0.3, 3.0)
  for _ in range(46):
    r0 = rng.uniform(7.35, 9.05); a = rng.uniform(0, 360); w = rng.uniform(0.02, 0.05)
    B.sector(TYRE_L if rng.random() < 0.7 else TYRE, r0 - w, r0 + w, a, a + rng.uniform(3, 16), Z0, Z1, seg_deg=2.5)
  for _ in range(26):          # dried spills and shoe-borne dirt
    r0 = rng.uniform(7.4, 9.0); a = math.radians(rng.uniform(0, 360))
    _blob(B, STAIN, r0 * math.cos(a), r0 * math.sin(a), rng.uniform(0.10, 0.34), rng, squash=rng.uniform(0.5, 1.0))
  # dust that brushes never reach: against the Loop kerbs and the zone outer edge
  B.sector(DUST, L.LOOP_R_IN + 0.01, L.LOOP_R_IN + 0.10, 0, 360, Z0, Z1, seg_deg=3)
  B.sector(DUST, L.LOOP_R_OUT - 0.10, L.LOOP_R_OUT - 0.01, 0, 360, Z0, Z1, seg_deg=3)
  B.sector(DUST, L.ZONE_R_OUT - 0.50, L.ZONE_R_OUT - 0.13, 0, 360, Z0, Z1, seg_deg=3)
  # --- zones: service-trolley marks along the front aisle, random scuffs, stains ---------------------------
  wet = {"reset": 9, "pack": 6, "propagate": 5, "grow": 3, "care": 3, "harvest": 2}
  for z in L.ZONES:
    f = _zf(z.key)
    half = math.radians(z.span / 2)
    wu = (L.ZONE_R_IN + 1.2) * math.sin(half) - 0.5
    for dv in (-0.19, 0.19):
      _strip(B, TYRE_L, f, -wu, -4.1 + dv, wu, -4.1 + dv, 0.05, rng, gap=0.35)
    for _ in range(int(4 + z.span / 6)):
      u = rng.uniform(-wu, wu); v = rng.uniform(-4.6, 3.5); ang = rng.uniform(0, 3.14); ln = rng.uniform(0.3, 1.6)
      _strip(B, TYRE_L, f, u, v, u + ln * math.cos(ang), v + ln * math.sin(ang), rng.uniform(0.025, 0.06), rng, gap=0.1)
    for _ in range(int(3 + z.span / 9)):
      u = rng.uniform(-wu, wu); v = rng.uniform(-4.6, 4.5)
      x, y, _z = f.pt(u, v)
      _blob(B, STAIN, x, y, rng.uniform(0.12, 0.42), rng, squash=rng.uniform(0.45, 1.0))
    for _ in range(wet.get(z.key, 0)):
      u = rng.uniform(-wu, wu) * 0.8; v = rng.uniform(-4.4, 1.5)
      x, y, _z = f.pt(u, v)
      _blob(B, WET, x, y, rng.uniform(0.10, 0.38), rng, z0=Z1, z1=Z1 + 0.0012, squash=rng.uniform(0.5, 1.0))
  # --- store: forklift wheel tracks along its lane with turning arcs at both ends ----------------------------
  f = _zf("store")
  for du in (-0.46, 0.46):
    for k in range(2):
      _strip(B, TYRE if k == 0 else TYRE_L, f, L.FORKLIFT_LANE_U + du + 0.03 * k, L.FORKLIFT_PICK_V - 0.6,
             L.FORKLIFT_LANE_U + du - 0.02 * k, L.FORKLIFT_DROP_V + 0.4, 0.085, rng, gap=0.18)
  for v_end, sgn in ((L.FORKLIFT_PICK_V - 0.4, -1), (L.FORKLIFT_DROP_V + 0.2, 1)):
    for rr in (0.55, 1.45):
      c = f.sub(L.FORKLIFT_LANE_U + 1.0, v_end)
      B.sector(TYRE_L, rr - 0.045, rr + 0.045, 180 if sgn > 0 else 100, 260 if sgn > 0 else 180, Z0, Z1, seg_deg=5,
               frame=c)


def _fire_point(B: Builder, f: Frame) -> None:
  """Extinguisher on a post with its sign."""
  B.box(GALV, (0, 0, 0.012), (0.24, 0.24, 0.024), frame=f)
  B.box(GALV, (0, 0, 0.80), (0.06, 0.06, 1.56), frame=f)
  B.box(RED, (0, -0.036, 1.34), (0.26, 0.012, 0.36), frame=f)
  B.box(WHITE, (0, -0.043, 1.38), (0.14, 0.004, 0.16), frame=f)
  B.box(RED, (0, -0.046, 1.38), (0.05, 0.004, 0.10), frame=f)
  B.box(WHITE, (0, -0.043, 1.22), (0.20, 0.004, 0.035), frame=f)
  # cylinder, neck, valve, handle, hose and horn
  prof = [(0.0, 0.34), (0.068, 0.34), (0.075, 0.36), (0.075, 0.76), (0.066, 0.80), (0.03, 0.84), (0.026, 0.88), (0.0, 0.88)]
  B.lathe(RED, (0, -0.115, 0), prof, n=16, frame=f)
  B.box(BLACK, (0, -0.115, 0.90), (0.05, 0.05, 0.05), frame=f)
  B.box(BLACK, (0.035, -0.115, 0.935), (0.13, 0.022, 0.014), frame=f)
  B.box(STEEL, (0.03, -0.115, 0.915), (0.11, 0.018, 0.010), frame=f)
  B.cyl(WHITE, (-0.026, -0.14, 0.885), 0.018, 0.012, n=10, frame=f)
  B.path_tube(BLACK, [(0.03, -0.115, 0.90), (0.10, -0.12, 0.86), (0.115, -0.13, 0.70), (0.10, -0.135, 0.52)], 0.011, frame=f)
  B.tube(BLACK, (0.10, -0.135, 0.52), (0.10, -0.137, 0.40), 0.016, 8, frame=f, r1=0.03)
  B.box(WHITE, (0, -0.191, 0.60), (0.09, 0.003, 0.12), frame=f)
  B.box(GALV, (0, -0.06, 0.52), (0.17, 0.10, 0.012), frame=f)
  B.box(GALV, (0, -0.07, 0.30), (0.19, 0.14, 0.02), frame=f)


def _hose_station(B: Builder, f: Frame, rng) -> None:
  """Floor drain with a wash-down hose reel on a post, hose trailing to the drain."""
  B.box(STEEL, (0.9, 0.0, 0.010), (0.36, 0.36, 0.006), frame=f)
  B.box(GRATE, (0.9, 0.0, 0.0135), (0.30, 0.30, 0.004), frame=f)
  for k in range(7):
    B.box(STEEL, (0.9 - 0.12 + 0.04 * k, 0.0, 0.016), (0.012, 0.29, 0.003), frame=f)
  B.box(GALV, (0, 0, 0.012), (0.26, 0.26, 0.024), frame=f)
  B.box(GALV, (0, 0, 0.62), (0.07, 0.07, 1.2), frame=f)
  B.tube(BOX_G, (-0.09, -0.07, 1.0), (0.09, -0.07, 1.0), 0.06, 12, frame=f)
  for sx in (-0.085, 0.085):
    B.tube(GALV, (sx - 0.006, -0.07, 1.0), (sx + 0.006, -0.07, 1.0), 0.20, 20, frame=f)
  B.tube(BLUE, (-0.07, -0.07, 1.0), (0.07, -0.07, 1.0), 0.15, 18, frame=f)
  for k in range(5):
    B.tube(INK, (-0.066 + 0.028 * k, -0.07, 1.0), (-0.062 + 0.028 * k, -0.07, 1.0), 0.153, 18, frame=f)
  B.box(GALV, (0, -0.035, 1.0), (0.21, 0.02, 0.06), frame=f)
  pts = [(0.05, -0.20, 0.90), (0.10, -0.28, 0.45), (0.14, -0.33, 0.06), (0.30, -0.36, 0.035)]
  for k in range(1, 9):
    t = k / 8
    pts.append((0.30 + 0.55 * t + 0.10 * math.sin(6.0 * t + rng.uniform(0, 1)), -0.36 + 0.34 * t + 0.12 * math.sin(4.0 * t), 0.035))
  B.path_tube(BLUE, pts, 0.014, frame=f)
  B.tube(STEEL, pts[-1], (pts[-1][0] + 0.10, pts[-1][1] + 0.03, 0.04), 0.012, 8, frame=f, r1=0.007)
  B.box(GREEN, (0, -0.037, 1.36), (0.22, 0.008, 0.16), frame=f)
  B.box(WHITE, (0, -0.042, 1.36), (0.16, 0.003, 0.03), frame=f)


def _cleaning_station(B: Builder, f: Frame, rng) -> None:
  """Mop bucket with wringer, broom leaning on a rail, wet-floor A-frame."""
  # bucket on castors
  B.lathe(YELLOW, (0, 0, 0.06), [(0.0, 0.0), (0.15, 0.0), (0.19, 0.30), (0.20, 0.31), (0.185, 0.31), (0.148, 0.02), (0.0, 0.02)], n=14, frame=f)
  for a in range(4):
    c, s = math.cos(a * 1.5708 + 0.78), math.sin(a * 1.5708 + 0.78)
    B.tube(BLACK, (0.13 * c - 0.012, 0.13 * s, 0.03), (0.13 * c + 0.012, 0.13 * s, 0.03), 0.03, 10, frame=f)
  B.box(YELLOW, (0, 0.12, 0.42), (0.26, 0.12, 0.16), frame=f)
  B.tube(STEEL, (0.14, 0.12, 0.44), (0.20, 0.12, 0.74), 0.011, 8, frame=f)
  B.tube(BLACK, (0.20, 0.12, 0.74), (0.21, 0.12, 0.84), 0.016, 8, frame=f)
  B.tube(STEEL, (-0.02, -0.02, 0.10), (-0.10, -0.30, 1.38), 0.012, 8, frame=f)     # mop handle
  B.lathe(WHITE, (-0.02, -0.02, 0.07), [(0.0, 0.0), (0.09, 0.0), (0.07, 0.10), (0.02, 0.14), (0.0, 0.14)], n=10, frame=f)
  # broom leaning on a two-post rail
  for sx in (0.45, 1.05):
    B.box(GALV, (sx, -0.32, 0.5), (0.04, 0.04, 1.0), frame=f)
  B.box(GALV, (0.75, -0.32, 0.98), (0.64, 0.04, 0.04), frame=f)
  B.tube(PALLET, (0.70, 0.02, 0.06), (0.74, -0.30, 1.42), 0.013, 8, frame=f)
  B.box(BLUE, (0.70, 0.03, 0.065), (0.34, 0.06, 0.04), frame=f, yaw=0.2)
  B.box(BRISTLE, (0.70, 0.03, 0.025), (0.33, 0.07, 0.05), frame=f, yaw=0.2)
  B.box(YELLOW, (0.92, -0.25, 0.30), (0.26, 0.012, 0.36), frame=f)     # dust pan board
  # wet floor A-frame
  for sy, tilt in ((-0.09, 1), (0.09, -1)):
    B.add(YELLOW, [(1.42, sy + 0.09 * 0, 0.0), (1.72, sy, 0.0), (1.70, sy - tilt * 0.075, 0.62), (1.44, sy - tilt * 0.075, 0.62)],
          [(0, 1, 2, 3), (3, 2, 1, 0)], frame=f)
  B.box(INK, (1.57, -0.142, 0.36), (0.12, 0.004, 0.16), frame=f)
  B.box(YELLOW, (1.57, 0.0, 0.625), (0.27, 0.05, 0.02), frame=f)


def _pallet(B: Builder, f: Frame, rng, wrapped: bool = True, layers: int = 3) -> None:
  for dy in (-0.45, 0.0, 0.45):
    B.box(PALLET, (0, dy, 0.05), (1.2, 0.10, 0.09), frame=f)
  for k in range(5):
    B.box(PALLET, (-0.54 + 0.27 * k, 0, 0.106), (0.11, 1.0, 0.022), frame=f)
  for k in range(3):
    B.box(PALLET, (-0.5 + 0.5 * k, 0, 0.011), (0.10, 1.0, 0.022), frame=f)
  top = 0.118
  for lay in range(layers):
    off = 0.0 if lay % 2 == 0 else 0.3
    for i in range(3 if lay % 2 == 0 else 2):
      for j in range(2 if lay % 2 == 0 else 3):
        if lay % 2 == 0:
          cx, cy, sx, sy = -0.39 + 0.39 * i, -0.25 + 0.5 * j, 0.375, 0.485
        else:
          cx, cy, sx, sy = -0.29 + 0.58 * i, -0.33 + 0.33 * j, 0.565, 0.315
        jx, jy = rng.uniform(-0.008, 0.008, 2)
        B.box(KRAFT, (cx + jx, cy + jy, top + 0.15), (sx, sy, 0.295), frame=f, yaw=rng.uniform(-0.02, 0.02))
        B.box(LABEL, (cx + jx, cy + jy - sy / 2 - 0.002 if lay % 2 == 0 else cy + jy, top + 0.17), (0.10, 0.004, 0.07) if lay % 2 == 0 else (0.001, 0.001, 0.001), frame=f)
    top += 0.30
  if wrapped:
    B.box(WRAP, (0, 0, 0.118 + (top - 0.118) / 2 + 0.005), (1.215, 1.02, top - 0.118 + 0.02), frame=f)
    for k in range(3):   # film overlap bands
      B.box(WRAP, (0, 0, 0.25 + 0.27 * k), (1.222, 1.027, 0.05), frame=f)


def _conduit_ring(B: Builder) -> None:
  """Galvanised conduit pair clipped to the floor edge behind the zones, with junction boxes and drops."""
  r = L.ZONE_R_OUT + 0.22
  for dr, zc, rad in ((0.0, 0.07, 0.016), (0.05, 0.07, 0.016), (0.025, 0.115, 0.012)):
    for a0, a1 in ((-158.0, 170.0),):    # leave the West entrance and the dock side free
      a = a0
      while a < a1:
        b = min(a + 4.0, a1)
        p0 = (*L.polar(r + dr, a), zc); p1 = (*L.polar(r + dr, b), zc)
        if not (-140.0 < a < -124.0):     # dock portal gap
          B.tube(GALV, p0, p1, rad, 6, caps=False)
        a = b
  k = 0
  for a in np.arange(-152.0, 168.0, 9.0):
    if -142.0 < a < -122.0:
      continue
    x, y = L.polar(r + 0.025, a)
    f = Frame(x, y, math.radians(a) - math.pi / 2)
    B.box(GALV, (0, 0, 0.035), (0.10, 0.11, 0.07), frame=f)                     # saddle clip block
    if k % 3 == 0:
      B.box(BOX_G, (0, 0, 0.20), (0.22, 0.10, 0.18), frame=f)
      B.box(GALV, (0, -0.052, 0.20), (0.18, 0.006, 0.14), frame=f)
      B.box(YELLOW, (0.05, -0.056, 0.23), (0.05, 0.003, 0.04), frame=f)
      B.tube(GALV, (0, 0, 0.10), (0, 0, 0.12), 0.02, 8, frame=f)
      B.path_tube(BLACK, [(0.08, 0, 0.12), (0.12, -0.06, 0.05), (0.14, -0.30, 0.03), (0.10, -0.55, 0.03)], 0.009, frame=f)
    k += 1


def _rack_labels(B: Builder, rng) -> None:
  """Location labels with barcodes on the aisle end of every grow-rack tier, and bay number plates."""
  f = _zf("grow")
  v_end = 1.2 - L.RACK_LEN / 2 - 0.034
  for ri, (ru, rv) in enumerate(L.GROW_RACKS):
    for t in range(L.RACK_TIERS):
      z = L.RACK_BASE_Z + t * L.RACK_PITCH + 0.03
      for su in (-1, 1):
        u = ru + su * (L.RACK_DEPTH / 2 - 0.16)
        B.box(LABEL, (u, v_end, z), (0.15, 0.004, 0.055), frame=f)
        x = -0.062
        while x < 0.02:
          w = rng.choice((0.003, 0.005, 0.008))
          B.box(INK, (u + x + w / 2, v_end - 0.003, z + 0.006), (w, 0.002, 0.034), frame=f)
          x += w + rng.choice((0.003, 0.005))
        B.box(INK, (u + 0.048, v_end - 0.003, z), (0.03, 0.002, 0.03), frame=f)
    B.box(LABEL, (ru, v_end, L.RACK_HEIGHT - 0.10), (0.30, 0.006, 0.16), frame=f)
    B.text(INK, f"BAY {ri + 1:02d}", f.sub(ru, v_end - 0.006, math.pi, 0.0), 0.085, z=L.RACK_HEIGHT - 0.14)


def build_wear_clutter(B: Builder) -> None:
  B.group = "wear_clutter"
  rng = np.random.default_rng(11)
  for z in L.ZONES:
    r = L.ZONE_R_IN + 0.55
    # fire point just inside each zone, on the side visitors arrive from (higher angle = clockwise start)
    a = z.theta + z.span / 2 - 3.2
    x, y = L.polar(r, a)
    _fire_point(B, Frame(x, y, math.radians(a) + math.pi / 2))
    if z.key in ("reset", "pack", "propagate", "grow", "care", "harvest"):
      a = z.theta - z.span / 2 + 3.4
      x, y = L.polar(L.ZONE_R_OUT - 1.6 if z.key == "propagate" else r + 0.5, a)      # propagate: the cart run to the grow racks passes the Loop end
      _hose_station(B, Frame(x, y, math.radians(a) - math.pi / 2 + 0.35), rng)
    if z.key in ("seed", "care", "pack", "hall"):
      a = z.theta - z.span / 2 + 3.6
      x, y = L.polar(L.ZONE_R_OUT - 1.4, a)
      _cleaning_station(B, Frame(x, y, math.radians(a) + math.pi), rng)
  # wrapped and part-built pallets: store staging, pack-house out-feed, seed goods-in
  f = _zf("store")
  _pallet(B, f.sub(3.6, -3.2, 0.06), rng, True, 3)
  _pallet(B, f.sub(3.7, -1.7, -0.04), rng, True, 4)
  _pallet(B, f.sub(3.5, 4.6, 1.60), rng, False, 2)
  f = _zf("pack")
  _pallet(B, f.sub(-6.4, 3.6, 0.10), rng, True, 3)
  _pallet(B, f.sub(-6.3, 5.1, 1.55), rng, False, 1)
  f = _zf("seed")
  _pallet(B, f.sub(4.6, 5.2, 0.3), rng, True, 2)
  _conduit_ring(B)
  _rack_labels(B, rng)


STEPS = [("wear_decals", build_wear_decals), ("wear_clutter", build_wear_clutter)]
