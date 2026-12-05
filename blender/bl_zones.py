"""Lifecycle zone architecture of RoboFarm One (Blender side)."""
from __future__ import annotations

import math

import numpy as np

import campus_layout as L
from bl_campus import (CONCRETE, DARK, GLASS, GREY, LEAF, LEAF_D, LEAF_L, LEAF_R, LED_M, LED_W, SIGN_BG, SIGN_TXT, SOIL,
                       TIMBER, TIMBER_D, WATER, WHITE, leaf_tuft, zframe, zone_mat)
from bl_core import Builder, Frame, mat, mix

TRAY = mat("tray_white", (0.93, 0.94, 0.93, 1), specular=0.3, shininess=0.4)
TRAY_K = mat("tray_black", (0.09, 0.10, 0.11, 1), specular=0.2, shininess=0.3)
ROCKWOOL = mat("rockwool", (0.70, 0.66, 0.52, 1), specular=0.02, shininess=0.02)
STEM = mat("stem", (0.36, 0.52, 0.20, 1), specular=0.05, shininess=0.1)
F_TOMATO = mat("fruit_tomato", (0.86, 0.12, 0.08, 1), specular=0.6, shininess=0.8)
F_TOMATO_G = mat("fruit_tomato_green", (0.52, 0.68, 0.18, 1), specular=0.5, shininess=0.7)
F_PEPPER = mat("fruit_pepper", (0.98, 0.72, 0.06, 1), specular=0.6, shininess=0.8)
F_PEPPER_R = mat("fruit_pepper_red", (0.85, 0.10, 0.10, 1), specular=0.6, shininess=0.8)
F_CUKE = mat("fruit_cucumber", (0.14, 0.42, 0.14, 1), specular=0.4, shininess=0.6)
F_BERRY = mat("fruit_strawberry", (0.88, 0.08, 0.14, 1), specular=0.5, shininess=0.7)
F_BERRY_W = mat("fruit_strawberry_unripe", (0.90, 0.88, 0.62, 1), specular=0.4, shininess=0.6)
FLOWER_Y = mat("flower_yellow", (0.98, 0.86, 0.12, 1), emission=0.25)
FLOWER_W = mat("flower_white", (0.98, 0.98, 0.96, 1), emission=0.25)
STAINLESS = mat("stainless", (0.80, 0.82, 0.84, 1), specular=0.8, shininess=0.9)
BLUE_TANK = mat("tank_blue", (0.16, 0.38, 0.72, 1), specular=0.4, shininess=0.6)
COLD_GLASS = mat("cold_glass", (0.62, 0.84, 0.98, 0.28), specular=0.9, shininess=0.9)
CANVAS = mat("canopy_fabric", (0.97, 0.95, 0.90, 1), specular=0.05, shininess=0.1)
CRATE_G = mat("crate_green", (0.16, 0.50, 0.26, 1), specular=0.2, shininess=0.3)
CARD = mat("cardboard", (0.72, 0.56, 0.38, 1), specular=0.03, shininess=0.05)
YELLOW = mat("safety_yellow", (0.96, 0.78, 0.10, 1), specular=0.3, shininess=0.4)


def ball(B: Builder, material: str, c, r: float, n: int = 6, frame=None, sy: float = 1.0) -> None:
  B.lathe(material, c, [(0.0, -r * sy), (0.72 * r, -0.70 * r * sy), (r, 0.0), (0.72 * r, 0.70 * r * sy), (0.0, r * sy)], n=n, frame=frame)


def frame_box(B: Builder, material: str, f: Frame, sx: float, sy: float, z0: float, z1: float, t: float = 0.06) -> None:
  """Open rectangular post + beam frame (4 posts, top ring)."""
  for sgx in (-1, 1):
    for sgy in (-1, 1):
      B.box(material, (sgx * sx / 2, sgy * sy / 2, (z0 + z1) / 2), (t, t, z1 - z0), frame=f)
  for sg in (-1, 1):
    B.box(material, (0, sg * sy / 2, z1), (sx + t, t, t), frame=f)
    B.box(material, (sg * sx / 2, 0, z1), (t, sy + t, t), frame=f)


def lettuce(B: Builder, base, r: float, rng, kind: int = 0) -> None:
  m_out = (LEAF_L, LEAF, LEAF_R, LEAF_D)[kind % 4]
  m_in = (LEAF, LEAF_L, LEAF_L, LEAF)[kind % 4]
  leaf_tuft(B, m_out, base, r, r * 0.75, rng, n=6)
  leaf_tuft(B, m_in, (base[0], base[1], base[2] + 0.01), r * 0.6, r * 1.0, rng, n=5)


# ----------------------------------------------------------------------------
# 3 GROW
# ----------------------------------------------------------------------------
def grow_rack(B: Builder, f: Frame, rng, crop0: int = 0) -> None:
  Ln, D, T, P, Z0 = L.RACK_LEN, L.RACK_DEPTH, L.RACK_TIERS, L.RACK_PITCH, L.RACK_BASE_Z
  H = L.RACK_HEIGHT
  for sv in np.linspace(-Ln / 2, Ln / 2, 4):
    for su in (-D / 2, D / 2):
      B.box(WHITE, (su, sv, H / 2), (0.06, 0.06, H), frame=f)
  B.box(WHITE, (0, 0, H), (D + 0.06, Ln + 0.06, 0.06), frame=f)
  for t in range(T):
    z = Z0 + t * P
    B.box(TRAY, (0, 0, z), (D - 0.04, Ln - 0.04, 0.07), frame=f)       # NFT/flood tray
    B.box(TRAY_K, (0, 0, z + 0.036), (D - 0.14, Ln - 0.14, 0.004), frame=f)
    for su in (-D / 2, D / 2):                                          # tier beams
      B.box(GREY, (su, 0, z - 0.05), (0.04, Ln, 0.04), frame=f)
    led = LED_M if t % 2 == 0 else LED_W
    for su in (-0.22, 0.22):                                            # LED bars under the tier above
      B.box(led, (su, 0, z + P - 0.105), (0.05, Ln - 0.3, 0.018), frame=f)
    kind = (crop0 + t) % 4
    B.double = True
    for sv in np.arange(-Ln / 2 + 0.26, Ln / 2 - 0.2, 0.34):
      for su in (-0.21, 0.21):
        x, y, zz = f.pt(su + rng.uniform(-0.02, 0.02), sv + rng.uniform(-0.03, 0.03), z + 0.04)
        lettuce(B, (x, y, zz), 0.15 + 0.03 * rng.random(), rng, kind)
    B.double = False
  # nutrient riser + drain manifold on the inner end
  B.tube(BLUE_TANK, f.pt(0, -Ln / 2 - 0.12, 0.1), f.pt(0, -Ln / 2 - 0.12, H - 0.2), 0.035, n=6)


def build_zone_grow(B: Builder) -> None:
  B.group = "zone_grow"
  zn = L.ZONE_BY_KEY["grow"]; fz = zframe(zn); rng = np.random.default_rng(31)
  for i, (u, v) in enumerate(L.GROW_RACKS):
    grow_rack(B, fz.sub(u, v), rng, crop0=i)
  # shuttle rails in the two aisles + overhead gantry beams tying the rack pairs together
  for ua in L.GROW_SHUTTLE_AISLES:
    for du in (-0.28, 0.28):
      B.box(DARK, (ua + du, 1.2, 0.03), (0.05, L.RACK_LEN + 1.6, 0.06), frame=fz)
    B.box(YELLOW, (ua, 1.2 - L.RACK_LEN / 2 - 0.85, 0.012), (1.1, 0.10, 0.006), frame=fz)
    for sv in (-L.RACK_LEN / 2, 0, L.RACK_LEN / 2):
      B.box(WHITE, (ua, 1.2 + sv, L.RACK_HEIGHT + 0.03), (2.1 + L.RACK_DEPTH, 0.08, 0.08), frame=fz)
  # carousel plinths (the rotating towers themselves are MuJoCo bodies)
  for (u, v) in L.GROW_CAROUSELS:
    B.cyl(CONCRETE, (u, v, 0), 0.95, 0.10, n=28, frame=fz)
    B.cyl(zone_mat(zn), (u, v, 0.10), 1.0, 0.02, n=28, frame=fz)


# ----------------------------------------------------------------------------
# 4 CARE: high-wire vine house
# ----------------------------------------------------------------------------
def vine_row(B: Builder, f: Frame, rng, crop: str) -> None:
  v0, v1, zw, zg = L.VINE_V0, L.VINE_V1, L.VINE_WIRE_Z, L.VINE_GUTTER_Z
  ln = v1 - v0
  B.box(WHITE, (0, (v0 + v1) / 2, zg - 0.06), (0.26, ln, 0.12), frame=f)                # hanging gutter
  B.box(ROCKWOOL, (0, (v0 + v1) / 2, zg + 0.04), (0.16, ln - 0.1, 0.08), frame=f)       # substrate slabs
  for v in np.linspace(v0, v1, 4):
    B.box(GREY, (0, v, zw / 2 + 0.1), (0.05, 0.05, zw + 0.2), frame=f)
  B.tube(GREY, f.pt(0, v0, zw), f.pt(0, v1, zw), 0.008, n=4)
  for du in (-0.38, 0.38):                                                               # pipe rails (heating + cart track)
    B.tube(STAINLESS, f.pt(du, v0 - 0.3, 0.09), f.pt(du, v1 + 0.3, 0.09), 0.028, n=6)
  for v in np.arange(v0 + 0.25, v1 - 0.1, 0.46):
    sway = rng.uniform(-0.05, 0.05)
    pts = [f.pt(0, v, zg + 0.08)]
    for k in range(1, 7):
      zz = zg + 0.08 + (zw - zg - 0.1) * k / 6
      pts.append(f.pt(sway * math.sin(k * 1.3), v + 0.03 * math.sin(k * 2.1), zz))
    B.path_tube(STEM, pts, 0.012, n=4)
    B.double = True
    for k in range(1, 7):
      px, py, pz = pts[k]
      leaf_tuft(B, (LEAF, LEAF_D)[k % 2], (px, py, pz - 0.10), 0.30, 0.10, rng, n=4)
    B.double = False
    # fruit trusses
    for k in (1, 2, 3, 4):
      px, py, pz = pts[k]
      side = 1 if (k % 2) else -1
      ox, oy, _ = f.pt(0.10 * side, 0, 0); ox -= f.x; oy -= f.y
      if crop == "tomato":
        ripe = k <= 2
        for j in range(4):
          ball(B, F_TOMATO if (ripe or j == 0) else F_TOMATO_G, (px + ox * (1 + 0.25 * j), py + oy * (1 + 0.25 * j), pz - 0.16 - 0.055 * j), 0.036)
      elif crop == "pepper":
        ball(B, F_PEPPER if k % 2 else F_PEPPER_R, (px + ox, py + oy, pz - 0.20), 0.05, sy=1.35)
      else:
        B.tube(F_CUKE, (px + ox, py + oy, pz - 0.12), (px + ox, py + oy, pz - 0.40), 0.024, n=6)
    if crop != "cucumber":
      px, py, pz = pts[5]
      ball(B, FLOWER_Y if crop == "tomato" else FLOWER_W, (px + 0.05, py, pz - 0.05), 0.022, n=5)


def build_zone_care(B: Builder) -> None:
  B.group = "zone_care"
  zn = L.ZONE_BY_KEY["care"]; fz = zframe(zn); rng = np.random.default_rng(41)
  for u, crop in zip(L.VINE_ROWS_U, L.VINE_CROPS):
    vine_row(B, fz.sub(u, 0), rng, crop)
  # light truss frame over the rows with top-light bars
  vm = 0.5 * (L.VINE_V0 + L.VINE_V1)
  frame_box(B, WHITE, fz.sub(0, vm), 8.6, L.VINE_V1 - L.VINE_V0 + 0.6, 0.0, 4.25, t=0.09)
  for v in np.linspace(L.VINE_V0 + 0.4, L.VINE_V1 - 0.4, 5):
    B.box(GREY, (0, v, 4.25), (8.6, 0.04, 0.04), frame=fz)
    for u in (-2.2, 0.0, 2.2):
      B.box(LED_W, (u, v, 4.16), (0.9, 0.12, 0.03), frame=fz)
      B.box(DARK, (u, v, 4.19), (0.94, 0.16, 0.03), frame=fz)
  # bumblebee hive + scouting dock props
  for k, u in enumerate((-4.15, 4.15)):
    B.box(CARD, (u, -2.2, 0.55), (0.34, 0.42, 0.26), frame=fz)
    B.box(YELLOW, (u, -2.2, 0.70), (0.36, 0.44, 0.04), frame=fz)
    B.box(GREY, (u, -2.2, 0.21), (0.05, 0.05, 0.42), frame=fz)


# ----------------------------------------------------------------------------
# 1 SEED
# ----------------------------------------------------------------------------
def build_zone_seed(B: Builder) -> None:
  B.group = "zone_seed"
  zn = L.ZONE_BY_KEY["seed"]; fz = zframe(zn); rng = np.random.default_rng(51)
  acc, glow = zone_mat(zn), zone_mat(zn, "glow")
  # seed vault: hexagonal glass pod with drawer walls and a glowing core
  u, v, r = L.SEED_VAULT
  fv = fz.sub(u, v)
  hexp = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in range(0, 360, 60)]
  B.poly(CONCRETE, hexp, 0.0, 0.18, frame=fv)
  B.poly(acc, [(1.06 * x, 1.06 * y) for x, y in hexp], 3.3, 3.5, frame=fv)
  B.poly(WHITE, [(0.6 * x, 0.6 * y) for x, y in hexp], 3.5, 3.75, frame=fv)
  for i in range(6):
    (x0, y0), (x1, y1) = hexp[i], hexp[(i + 1) % 6]
    B.box(WHITE, (x0, y0, 1.75), (0.09, 0.09, 3.2), frame=fv)
    if i != 4:  # door bay faces the Loop
      B.add(mat("vault_glass", (0.80, 0.90, 0.96, 0.22), specular=0.9, shininess=0.9),
            [(x0, y0, 0.18), (x1, y1, 0.18), (x1, y1, 3.3), (x0, y0, 3.3)], [(0, 1, 2, 3)], frame=fv, double=True)
  B.cyl(DARK, (0, 0, 0.18), 0.55, 3.1, n=12, frame=fv)                     # seed carousel core
  for k in range(9):
    B.cyl(glow if k % 3 == 0 else STAINLESS, (0, 0, 0.45 + 0.3 * k), 0.60, 0.05, n=12, frame=fv)
  for i in (0, 1, 2):                                                       # drawer cabinets on three walls
    a = math.radians(60 * i + 30)
    fc = fv.sub(0.78 * r * math.cos(a) * 0.98, 0.78 * r * math.sin(a) * 0.98, a + math.pi / 2)
    B.box(WHITE, (0, 0, 1.25), (1.5, 0.36, 2.1), frame=fc)
    for row in range(7):
      for col in range(5):
        B.box(acc if (row + col) % 4 == 0 else GREY, (-0.58 + col * 0.29, 0.185, 0.42 + row * 0.27), (0.25, 0.012, 0.21), frame=fc)
  B.text(SIGN_TXT, "SEED VAULT", fv.sub(0, -r * 0.9), 0.30, z=3.02)
  # germination chambers
  for (cu, cv) in L.SEED_CHAMBERS:
    fc = fz.sub(cu, cv)
    B.box(DARK, (0, 0.05, 1.2), (1.15, 0.85, 2.4), frame=fc)
    B.box(LED_M, (0, -0.385, 1.25), (0.95, 0.02, 1.9), frame=fc)
    for s in range(6):
      B.box(TRAY, (0, -0.40, 0.42 + s * 0.32), (0.9, 0.05, 0.05), frame=fc)
      B.double = True
      for k in range(7):
        x, y, z = fc.pt(-0.36 + k * 0.12, -0.41, 0.445 + s * 0.32)
        leaf_tuft(B, LEAF_L, (x, y, z), 0.05, 0.08, rng, n=3)
      B.double = False
    B.add(GLASS, [(-0.5, -0.43, 0.3), (0.5, -0.43, 0.3), (0.5, -0.43, 2.25), (-0.5, -0.43, 2.25)], [(0, 1, 2, 3)], frame=fc, double=True)
    B.box(glow, (0, -0.43, 2.33), (1.15, 0.03, 0.06), frame=fc)
  B.text(SIGN_TXT, "GERMINATION", fz.sub(L.SEED_CHAMBERS[1][0], L.SEED_CHAMBERS[1][1] - 0.45), 0.16, z=2.42)
  # seeding line: table, tray de-stacker and stacked trays
  su, sv, sl, sw, sz = L.SEED_LINE
  ft = fz.sub(su, sv)
  B.box(STAINLESS, (0, 0, sz - 0.03), (sl, sw, 0.06), frame=ft)
  for sx in (-sl / 2 + 0.1, 0, sl / 2 - 0.1):
    for sy in (-sw / 2 + 0.08, sw / 2 - 0.08):
      B.box(GREY, (sx, sy, (sz - 0.06) / 2), (0.05, 0.05, sz - 0.06), frame=ft)
  for k in range(5):                                                        # tray stack waiting to be seeded
    B.box(TRAY_K, (-sl / 2 + 0.36, 0, sz + 0.02 + k * 0.035), (0.56, 0.30, 0.03), frame=ft)
  B.box(acc, (sl / 2 - 0.4, 0, sz + 0.20), (0.46, 0.5, 0.40), frame=ft)     # seed hopper
  B.box(DARK, (sl / 2 - 0.4, 0, sz + 0.44), (0.5, 0.54, 0.08), frame=ft)


# ----------------------------------------------------------------------------
# 2 PROPAGATE
# ----------------------------------------------------------------------------
def build_zone_propagate(B: Builder) -> None:
  B.group = "zone_propagate"
  zn = L.ZONE_BY_KEY["propagate"]; fz = zframe(zn); rng = np.random.default_rng(61)
  v0, v1, w, tz = L.NURSERY_V0, L.NURSERY_V1, L.NURSERY_BENCH_W, L.NURSERY_TOP_Z
  vm, ln = (v0 + v1) / 2, v1 - v0
  for bi, u in enumerate(L.NURSERY_BENCH_U):
    f = fz.sub(u, vm)
    B.box(WHITE, (0, 0, tz - 0.05), (w, ln, 0.10), frame=f)                  # ebb-and-flow bench
    B.box(mat("bench_water", (0.25, 0.50, 0.60, 1), specular=0.8, shininess=0.9), (0, 0, tz + 0.002), (w - 0.1, ln - 0.1, 0.004), frame=f)
    for sv in np.linspace(-ln / 2 + 0.2, ln / 2 - 0.2, 4):
      for su in (-w / 2 + 0.1, w / 2 - 0.1):
        B.box(GREY, (su, sv, (tz - 0.1) / 2), (0.05, 0.05, tz - 0.1), frame=f)
    # seedling trays: each tray is a 6 x 4 block of plugs at a different age down the bench
    n_tr = int(ln // 0.62)
    for t in range(n_tr):
      for col in (-1, 1):
        cx, cy = col * 0.36, -ln / 2 + 0.36 + t * 0.62
        B.box(TRAY_K, (cx, cy, tz + 0.025), (0.58, 0.54, 0.04), frame=f)
        age = (t + bi * 2) / (n_tr + 4)
        B.double = True
        for i in range(5):
          for j in range(5):
            x, y, z = f.pt(cx - 0.22 + i * 0.11, cy - 0.20 + j * 0.10, tz + 0.045)
            leaf_tuft(B, LEAF_L if age < 0.5 else LEAF, (x, y, z), 0.03 + 0.05 * age, 0.04 + 0.09 * age, rng, n=3)
        B.double = False
    # LED light bar over each bench
    for sv in (-ln / 2 + 0.1, ln / 2 - 0.1):
      B.box(GREY, (0, sv, (tz + 1.75) / 2 + 0.2), (0.04, 0.04, 1.75 - tz + 0.4), frame=f)
    B.box(DARK, (0, 0, 1.78), (0.5, ln, 0.05), frame=f)
    B.box(LED_M if bi != 1 else LED_W, (0, 0, 1.748), (0.42, ln - 0.1, 0.012), frame=f)
  # misting-boom runway rails on posts (the boom itself is a MuJoCo slider)
  zb = L.NURSERY_BOOM_Z
  for su in (-3.55, 3.55):
    B.box(WHITE, (su, vm, zb), (0.08, ln + 0.5, 0.10), frame=fz)
    for sv in (v0 - 0.2, vm, v1 + 0.2):
      B.box(WHITE, (su, sv, zb / 2), (0.08, 0.08, zb), frame=fz)


# ----------------------------------------------------------------------------
# R RESET: water + nutrients
# ----------------------------------------------------------------------------
def build_zone_reset(B: Builder) -> None:
  B.group = "zone_reset"
  zn = L.ZONE_BY_KEY["reset"]; fz = zframe(zn); rng = np.random.default_rng(71)
  acc = zone_mat(zn)
  for u, label in ((-1.45, "RAIN"), (1.45, "RECLAIM")):                     # two tall water silos
    B.lathe(STAINLESS, fz.pt(u, 3.0, 0.0), [(0.0, 0.0), (1.05, 0.0), (1.05, 3.6), (0.55, 4.1), (0.0, 4.15)], n=20)
    B.lathe(acc, fz.pt(u, 3.0, 1.2), [(1.06, 0.0), (1.06, 0.35)], n=20)
    B.text(SIGN_TXT, label, fz.sub(u, 3.0 - 1.075), 0.17, z=1.29)
    B.tube(BLUE_TANK, fz.pt(u, 1.9, 0.25), fz.pt(u, 0.4, 0.25), 0.07, n=8)
  B.tube(BLUE_TANK, fz.pt(-1.45, 0.4, 0.25), fz.pt(1.45, 0.4, 0.25), 0.07, n=8)
  # living-water polishing pond (reed bed) at the Loop side
  B.cyl(CONCRETE, fz.pt(0, -2.3, 0), 1.75, 0.45, n=28)
  B.cyl(WATER, fz.pt(0, -2.3, 0.40), 1.6, 0.06, n=28)
  B.double = True
  for k in range(26):
    a, rr = rng.uniform(0, 6.28), rng.uniform(0.3, 1.5)
    x, y, z = fz.pt(rr * math.cos(a), -2.3 + rr * math.sin(a), 0.46)
    leaf_tuft(B, (LEAF, LEAF_D, LEAF_L)[k % 3], (x, y, z), 0.16, 0.55 + 0.4 * rng.random(), rng, n=4)
  B.double = False
  # nutrient dosing wall
  fd = fz.sub(0, 1.3)
  B.box(WHITE, (0, 0, 1.0), (2.2, 0.3, 2.0), frame=fd)
  for k, col in enumerate(((0.9, 0.3, 0.2), (0.2, 0.6, 0.9), (0.3, 0.8, 0.3), (0.95, 0.8, 0.2))):
    B.cyl(mat(f"dose_{k}", (*col, 1), specular=0.4), (-0.75 + k * 0.5, -0.24, 0.3), 0.16, 0.9, n=10, frame=fd)
  B.text(SIGN_TXT, "FERTIGATION", fd.sub(0, -0.151), 0.16, z=1.65)


# ----------------------------------------------------------------------------
# 5 HARVEST: table-top strawberry rows
# ----------------------------------------------------------------------------
def build_zone_harvest(B: Builder) -> None:
  B.group = "zone_harvest"
  zn = L.ZONE_BY_KEY["harvest"]; fz = zframe(zn); rng = np.random.default_rng(81)
  v0, v1, zg = L.BERRY_V0, L.BERRY_V1, L.BERRY_GUTTER_Z
  vm, ln = (v0 + v1) / 2, v1 - v0
  for u in L.BERRY_ROWS_U:
    f = fz.sub(u, vm)
    B.box(WHITE, (0, 0, zg - 0.07), (0.34, ln, 0.14), frame=f)
    B.box(SOIL, (0, 0, zg + 0.005), (0.28, ln - 0.06, 0.01), frame=f)
    for sv in np.linspace(-ln / 2, ln / 2, 5):
      B.box(GREY, (0, sv, (zg - 0.14) / 2), (0.05, 0.05, zg - 0.14), frame=f)
      B.box(GREY, (0, sv, 0.02), (0.5, 0.06, 0.04), frame=f)
    for sv in np.arange(-ln / 2 + 0.15, ln / 2 - 0.1, 0.27):
      x, y, z = f.pt(rng.uniform(-0.04, 0.04), sv, zg + 0.01)
      B.double = True
      leaf_tuft(B, (LEAF, LEAF_D)[int(rng.integers(0, 2))], (x, y, z), 0.21, 0.20, rng, n=6)
      B.double = False
      for side in (-1, 1):
        for j in range(int(rng.integers(1, 4))):
          px, py, pz = f.pt(side * (0.20 + 0.03 * j), sv + rng.uniform(-0.09, 0.09), zg - 0.06 - 0.05 * j - 0.04 * rng.random())
          ripe = rng.random() < 0.7
          ball(B, F_BERRY if ripe else F_BERRY_W, (px, py, pz), 0.021 if ripe else 0.016, n=5, sy=1.25)
          B.tube(STEM, f.pt(side * 0.13, sv, zg), (px, py, pz + 0.02), 0.003, n=3, caps=False)
      if rng.random() < 0.4:
        ball(B, FLOWER_W, (x + 0.08, y, z + 0.16), 0.018, n=5)
  # tote staging rack at the Loop side
  fr = fz.sub(0, -4.0)
  frame_box(B, GREY, fr, 2.4, 0.6, 0.0, 1.5, t=0.04)
  for lv in (0.45, 0.95):
    B.box(GREY, (0, 0, lv), (2.4, 0.6, 0.03), frame=fr)
    for k in range(4):
      B.box(zone_mat(zn) if k % 2 else CRATE_G, (-0.9 + k * 0.6, 0, lv + 0.14), (0.5, 0.38, 0.24), frame=fr)


# ----------------------------------------------------------------------------
# 6 PACK house
# ----------------------------------------------------------------------------
def build_zone_pack(B: Builder) -> None:
  B.group = "zone_pack"
  zn = L.ZONE_BY_KEY["pack"]; fz = zframe(zn); rng = np.random.default_rng(91)
  acc = zone_mat(zn)
  f = fz.sub(0, 0.9)
  sx, sy, hz = 10.0, 6.4, 4.0
  for u in np.linspace(-sx / 2, sx / 2, 4):                                  # portal frames
    for v in (-sy / 2, sy / 2):
      B.box(WHITE, (u, v, hz / 2), (0.14, 0.14, hz), frame=f)
    B.tube(WHITE, f.pt(u, -sy / 2, hz), f.pt(u, 0, hz + 0.9), 0.07, n=6)
    B.tube(WHITE, f.pt(u, sy / 2, hz), f.pt(u, 0, hz + 0.9), 0.07, n=6)
  roof = mat("roof_etfe", (0.92, 0.96, 0.98, 0.42), specular=0.6, shininess=0.7)
  for sg in (-1, 1):
    B.add(roof, [f.pt(-sx / 2 - 0.3, sg * (sy / 2 + 0.3), hz - 0.05), f.pt(sx / 2 + 0.3, sg * (sy / 2 + 0.3), hz - 0.05),
                 f.pt(sx / 2 + 0.3, 0, hz + 0.95), f.pt(-sx / 2 - 0.3, 0, hz + 0.95)], [(0, 1, 2, 3)], double=True)
  B.box(SIGN_BG, (0, -sy / 2, hz - 0.45), (5.2, 0.08, 0.6), frame=f)
  B.text(SIGN_TXT, "PACK HOUSE", f.sub(0, -sy / 2 - 0.045), 0.36, z=hz - 0.58)
  # produce wash flume
  fw = f.sub(-3.2, 0.6)
  B.box(STAINLESS, (0, 0, 0.55), (2.6, 1.0, 0.5), frame=fw)
  B.box(WATER, (0, 0, 0.805), (2.5, 0.9, 0.01), frame=fw)
  for sxx in (-1.2, 1.2):
    for syy in (-0.42, 0.42):
      B.box(GREY, (sxx, syy, 0.15), (0.06, 0.06, 0.3), frame=fw)
  for k in range(10):
    c = (F_TOMATO, F_PEPPER, F_CUKE, F_PEPPER_R)[k % 4]
    px, py, pz = fw.pt(rng.uniform(-1.1, 1.1), rng.uniform(-0.35, 0.35), 0.82)
    ball(B, c, (px, py, pz), 0.04)
  # carton stacks + pallet of finished boxes
  for (u, v, n) in ((3.6, 1.9, 4), (4.2, 1.9, 3), (3.6, 1.3, 5)):
    for k in range(n):
      B.box(CARD, (u, v, 0.16 + k * 0.31), (0.5, 0.4, 0.3), frame=f, yaw=rng.uniform(-0.06, 0.06))


# ----------------------------------------------------------------------------
# 7 STORE + SHIP: glass cold room and dock
# ----------------------------------------------------------------------------
def build_zone_store(B: Builder) -> None:
  B.group = "zone_store"
  zn = L.ZONE_BY_KEY["store"]; fz = zframe(zn)
  acc, glow = zone_mat(zn), zone_mat(zn, "glow")
  u, v, sx, sy, h = L.COLD_ROOM
  f = fz.sub(u, v)
  B.box(mat("cold_floor", (0.80, 0.88, 0.94, 1), specular=0.5, shininess=0.6), (0, 0, 0.012), (sx, sy, 0.012), frame=f)
  frame_box(B, WHITE, f, sx, sy, 0.0, h, t=0.14)
  B.box(WHITE, (0, 0, h + 0.10), (sx + 0.3, sy + 0.3, 0.16), frame=f)
  B.box(glow, (0, 0, h - 0.02), (sx - 0.3, sy - 0.3, 0.02), frame=f)
  walls = [((-sx / 2, -sy / 2), (sx / 2, -sy / 2)), ((-sx / 2, sy / 2), (sx / 2, sy / 2)), ((-sx / 2, -sy / 2), (-sx / 2, sy / 2))]
  for (a, b) in walls:
    B.add(COLD_GLASS, [(a[0], a[1], 0.05), (b[0], b[1], 0.05), (b[0], b[1], h), (a[0], a[1], h)], [(0, 1, 2, 3)], frame=f, double=True)
  # +u wall: glass with a strip-curtain doorway facing the forklift lane
  B.add(COLD_GLASS, [(sx / 2, -sy / 2, 0.05), (sx / 2, -1.0, 0.05), (sx / 2, -1.0, h), (sx / 2, -sy / 2, h)], [(0, 1, 2, 3)], frame=f, double=True)
  B.add(COLD_GLASS, [(sx / 2, 1.0, 0.05), (sx / 2, sy / 2, 0.05), (sx / 2, sy / 2, h), (sx / 2, 1.0, h)], [(0, 1, 2, 3)], frame=f, double=True)
  B.add(COLD_GLASS, [(sx / 2, -1.0, 2.6), (sx / 2, 1.0, 2.6), (sx / 2, 1.0, h), (sx / 2, -1.0, h)], [(0, 1, 2, 3)], frame=f, double=True)
  strip = mat("strip_curtain", (0.70, 0.90, 0.98, 0.45), specular=0.7, shininess=0.8)
  for k in range(9):
    B.add(strip, [(sx / 2 + 0.01, -0.96 + k * 0.22, 0.05), (sx / 2 + 0.01, -0.78 + k * 0.22, 0.05), (sx / 2 + 0.01, -0.78 + k * 0.22, 2.6), (sx / 2 + 0.01, -0.96 + k * 0.22, 2.6)],
          [(0, 1, 2, 3)], frame=f, double=True)
  B.box(SIGN_BG, (0, -sy / 2 - 0.05, h - 0.45), (3.4, 0.06, 0.55), frame=f)
  B.text(SIGN_TXT, "COLD ROOM  2 C", f.sub(0, -sy / 2 - 0.085), 0.30, z=h - 0.56)
  # chiller unit on the roof
  B.box(GREY, (-0.8, 0.6, h + 0.55), (1.6, 1.1, 0.7), frame=f)
  B.cyl(DARK, f.pt(-0.8, 0.6, h + 0.9), 0.42, 0.06, n=14)
  # forklift lane markings to the dock door
  ul = L.FORKLIFT_LANE_U
  for du in (-0.75, 0.75):
    B.box(YELLOW, (ul + du, 2.6, 0.013), (0.09, 10.4, 0.004), frame=fz)
  for k in range(7):
    B.box(YELLOW, (ul, L.FORKLIFT_DROP_V + 0.9, 0.013), (1.5 - 0.0, 0.09, 0.004), frame=fz) if k == 0 else None
  B.box(YELLOW, (ul, L.FORKLIFT_PICK_V - 0.9, 0.013), (1.5, 0.09, 0.004), frame=fz)
  B.text(mat("lane_text", (0.96, 0.78, 0.10, 1)), "ROBOT FORKLIFT LANE", fz.sub(ul + 1.15, 2.4, math.pi / 2), 0.20, upright=False, depth=0.004, z=0.012)
  B.text(SIGN_TXT, "DISPATCH DOCK", fz.sub(0, 8.0, math.pi), 0.34, z=2.95)


# ----------------------------------------------------------------------------
# 8 HARVEST HALL
# ----------------------------------------------------------------------------
def market_stand(B: Builder, f: Frame, width: float = 2.1) -> None:
  """Three-step timber display stand, front toward local -v."""
  for k in range(3):
    B.box(TIMBER, (0, 0.22 * k, 0.42 + 0.30 * k), (width, 0.46, 0.05), frame=f)
    B.box(TIMBER_D, (0, 0.22 * k + 0.21, 0.24 + 0.30 * k), (width, 0.04, 0.36), frame=f)
  for sg in (-1, 1):
    B.box(TIMBER_D, (sg * (width / 2 - 0.03), 0.22, 0.52), (0.06, 0.92, 1.04), frame=f)
  B.box(CANVAS, (0, 0.20, 2.02), (width + 0.3, 1.2, 0.04), frame=f)
  for sg in (-1, 1):
    B.box(TIMBER_D, (sg * (width / 2), 0.66, 1.0), (0.05, 0.05, 2.0), frame=f)
    B.box(TIMBER_D, (sg * (width / 2), -0.28, 1.0), (0.05, 0.05, 2.0), frame=f)


def build_zone_hall(B: Builder) -> None:
  B.group = "zone_hall"
  zn = L.ZONE_BY_KEY["hall"]; fz = zframe(zn)
  acc, glow = zone_mat(zn), zone_mat(zn, "glow")
  cu, cv = L.HALL_CENTER
  fc = fz.sub(cu, cv)
  R = L.HALL_CANOPY_R
  # timber floor disc + radial slat canopy on six tree columns
  B.cyl(TIMBER, fc.pt(0, 0, 0), R + 0.4, 0.02, n=40)
  B.cyl(TIMBER_D, fc.pt(0, 0, 0), R + 0.5, 0.012, n=40)
  for k in range(6):
    a = math.radians(60 * k + 30)
    px, py = (R - 0.5) * math.cos(a), (R - 0.5) * math.sin(a)
    B.tube(TIMBER, fc.pt(px, py, 0), fc.pt(px, py, 3.3), 0.11, n=8)
    for da in (-0.5, 0.0, 0.5):
      B.tube(TIMBER, fc.pt(px, py, 3.2), fc.pt(px * 0.72 + 0.9 * math.cos(a + da * 2), py * 0.72 + 0.9 * math.sin(a + da * 2), 4.2), 0.05, n=5)
  for k in range(48):
    a = math.radians(k * 7.5)
    B.tube(TIMBER if k % 2 else TIMBER_D, fc.pt(1.0 * math.cos(a), 1.0 * math.sin(a), 4.55), fc.pt((R + 0.5) * math.cos(a), (R + 0.5) * math.sin(a), 4.15), 0.045, n=4)
  B.sector(TIMBER_D, R + 0.38, R + 0.56, 0, 360, 4.08, 4.22, seg_deg=7.5, frame=fc)
  B.sector(glow, R + 0.30, R + 0.38, 0, 360, 4.06, 4.10, seg_deg=7.5, frame=fc)
  B.sector(TIMBER_D, 0.9, 1.08, 0, 360, 4.5, 4.62, seg_deg=15, frame=fc)
  # market stands in an arc on the outer half, open toward the Loop
  for k, a_deg in enumerate((18, 54, 90, 126, 162)):
    a = math.radians(a_deg)
    fs = fc.sub(3.35 * math.cos(a), 3.35 * math.sin(a), a - math.pi / 2)
    market_stand(B, fs)
  # hero plinth for the rotating "today's harvest" display
  B.cyl(CONCRETE, fc.pt(0, 0, 0.02), 0.95, 0.5, n=28)
  B.cyl(acc, fc.pt(0, 0, 0.52), 1.0, 0.04, n=28)
  # big sign ring facing the Loop
  fsn = fc.sub(0, -R - 0.42)
  B.box(SIGN_BG, (0, 0, 3.72), (5.4, 0.10, 0.62), frame=fsn)
  B.text(SIGN_TXT, "TODAY'S HARVEST", fsn.sub(0, -0.055), 0.40, z=3.56)
  # arrivals deck where the Harvest Express conveyor ends
  ex, ey = L.express_point(L.EXPRESS_LEN + 0.75)
  fa = Frame(ex, ey, math.radians(L.EXPRESS_DIR_DEG) - math.pi / 2)        # +v = conveyor travel direction
  B.box(TIMBER, (0, 0.0, 0.36), (1.5, 1.5, 0.72), frame=fa)
  B.box(acc, (0, 0.0, 0.735), (1.56, 1.56, 0.03), frame=fa)
  B.box(SIGN_BG, (0, 0.9, 1.75), (1.9, 0.06, 0.46), frame=fa)
  for sg in (-1, 1):
    B.box(DARK, (sg * 0.9, 0.9, 0.98), (0.05, 0.05, 1.96), frame=fa)
  B.text(SIGN_TXT, "ARRIVALS", fa.sub(0, 0.865), 0.24, z=1.65)
  B.text(glow, "FRESH FROM THE COLD DOCK", fa.sub(0, 0.865), 0.07, z=1.54)


# ----------------------------------------------------------------------------
# i ENTRANCE: portal + relief map of the Loop + mission control deck
# ----------------------------------------------------------------------------
def build_zone_entrance(B: Builder) -> None:
  B.group = "zone_entrance"
  zn = L.ZONE_BY_KEY["entrance"]; fz = zframe(zn)
  # relief map table: the whole campus at 1:16, so visitors see the Loop before they walk it
  fm = fz.sub(-1.5, -2.2)
  s = 1.0 / 16.0
  B.cyl(CONCRETE, fm.pt(0, 0, 0), 1.2, 0.86, n=32)
  B.cyl(DARK, fm.pt(0, 0, 0.86), 1.62, 0.05, n=40)
  f0 = Frame(fm.x, fm.y, 0.0, 0.91)
  B.sector(mat("map_base", (0.86, 0.86, 0.83, 1)), 0, L.DOME_BASE_R * s, 0, 360, 0, 0.004, seg_deg=6, frame=f0)
  B.sector(SIGN_TXT, L.LOOP_R_IN * s, L.LOOP_R_OUT * s, 0, 360, 0, 0.012, seg_deg=6, frame=f0)
  B.box(mat("core_line", (0.10, 0.45, 0.32, 1)), (0, 0, 0.012), (2 * L.CORE_HALF_X * s, 2 * L.CORE_HALF_Y * s, 0.016), frame=f0)
  for z in L.ZONES:
    B.sector(zone_mat(z), L.ZONE_R_IN * s, L.ZONE_R_OUT * s, z.theta - z.span / 2, z.theta + z.span / 2, 0, 0.02, seg_deg=4, frame=f0)
    x, y = L.polar(L.ZONE_R_MID * s, z.theta)
    B.text(DARK, z.number, Frame(fm.x + x, fm.y + y - 0.05, 0.0, 0.91), 0.16, upright=False, depth=0.006, z=0.02)
  hx, hy = L.polar(L.ZONE_R_MID * s, 180.0)
  ball(B, mat("you_are_here", (0.95, 0.15, 0.15, 1), emission=0.7), (fm.x + hx, fm.y + hy, 0.99), 0.035)
  # welcome wall
  fw = fz.sub(1.9, -2.6)
  B.box(SIGN_BG, (0, 0, 1.5), (2.6, 0.16, 3.0), frame=fw)
  B.box(zone_mat(L.ZONE_BY_KEY["grow"], "glow"), (0, -0.085, 2.2), (2.2, 0.01, 0.02), frame=fw)
  B.text(SIGN_TXT, "ROBOFARM ONE", fw.sub(0, -0.081), 0.26, z=2.40)
  B.text(SIGN_TXT, "THE INDOOR FARM OF THE FUTURE", fw.sub(0, -0.081), 0.095, z=2.02)
  for i, line in enumerate(("SEED TO SHELF UNDER ONE DOME", "FOLLOW THE LOOP CLOCKWISE", "1 SEED  2 PROPAGATE  3 GROW  4 CARE", "5 HARVEST  6 PACK  7 STORE  8 HARVEST HALL")):
    B.text(SIGN_TXT if i < 2 else zone_mat(L.ZONE_BY_KEY["grow"], "glow"), line, fw.sub(0, -0.081), 0.075, z=1.74 - i * 0.2)
  # mission control deck (consoles are SimReady props placed in MuJoCo)
  fmc = fz.sub(0.0, 2.6)
  B.cyl(DARK, fmc.pt(0, 0, 0), 2.3, 0.30, n=32)
  B.cyl(zone_mat(L.ZONE_BY_KEY["care"], "glow"), fmc.pt(0, 0, 0.30), 2.34, 0.02, n=32)
  B.sector(GREY, 2.2, 2.26, 200, 340, 0.3, 1.25, seg_deg=10, frame=Frame(fmc.x, fmc.y, fmc.yaw + 0, 0))
  B.box(SIGN_BG, (0, 2.0, 2.3), (3.8, 0.1, 1.5), frame=fmc)
  for sg in (-1, 1):
    B.box(DARK, (sg * 1.8, 2.0, 0.9), (0.1, 0.1, 1.8), frame=fmc)
  scr = mat("screen_glow", (0.20, 0.75, 0.85, 1), emission=0.8)
  for k in range(3):
    B.box(scr, (-1.2 + k * 1.2, 1.94, 2.3), (1.05, 0.01, 1.2), frame=fmc)
  B.text(SIGN_TXT, "MISSION CONTROL", fmc.sub(0, 1.93), 0.2, z=3.15)


STEPS = [("zone_grow", build_zone_grow), ("zone_care", build_zone_care), ("zone_seed", build_zone_seed),
         ("zone_propagate", build_zone_propagate), ("zone_reset", build_zone_reset), ("zone_harvest", build_zone_harvest),
         ("zone_pack", build_zone_pack), ("zone_store", build_zone_store), ("zone_hall", build_zone_hall),
         ("zone_entrance", build_zone_entrance)]
