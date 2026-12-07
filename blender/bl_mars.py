"""The Martian exterior of RoboFarm One (Blender side).

The dome now stands on Mars: rust-red regolith with dune fields, impact craters, scattered basalt and a
ring of eroded hills; three solar farms with panel-cleaning robots feed a power yard; a pressurised
glass entry tunnel ends in an airlock; and the delivery truck is replaced by a six-wheeled pressurised
cargo rover docked to the dispatch portal through a bellows tunnel.

Called from bl_campus.build_landscape(). terrain_height() is the single source of the ground shape, so
everything placed outside sits on it.
"""
from __future__ import annotations

import math
import os

import numpy as np

import campus_layout as L
from bl_core import Builder, Frame, mat
from bl_campus import (DARK, GLASS, GREY, JOINT, LED_AMBER, LED_RED, LED_W, LED_WARM, P_WHITE, P_YELLOW, S_CONC,
                       S_DARK, S_GALV, S_STEEL, S_WHITE, SIGN_FACE, SIGN_TXT, TYRE, bbox, bolt, bprism, obox,
                       olathe, path_light, zone_mat, _ico)

REGOLITH = mat("mars_regolith", (1.0, 1.0, 1.0, 1), specular=0.03, shininess=0.04, roughness=0.92, tex="mars_regolith", tile=3.0)
SAND = mat("mars_sand", (1.0, 1.0, 1.0, 1), specular=0.03, shininess=0.04, roughness=0.95, tex="mars_sand", tile=2.2)
ROCK = mat("mars_rock", (1.0, 1.0, 1.0, 1), specular=0.08, shininess=0.1, roughness=0.85, tex="mars_scan_boulder", tile=1.5)
# real-terrain surfaces: scanned ground (Poly Haven, see tools/import_scans.py) pulled to Mars colours
DUNE = mat("mars_dune", (1.0, 1.0, 1.0, 1), specular=0.03, shininess=0.04, roughness=0.95, tex="mars_scan_sand", tile=5.0)
SCREE = mat("mars_scree", (1.0, 1.0, 1.0, 1), specular=0.04, shininess=0.05, roughness=0.92, tex="mars_scan_gravel", tile=4.0)
CLIFF = mat("mars_cliff", (1.0, 1.0, 1.0, 1), specular=0.06, shininess=0.08, roughness=0.88, tex="mars_scan_cliff",
            tile=1.0, uv="mesh")                           # layered bedrock: UVs from build_terrain keep the beds level
CLIFF_TILE, CLIFF_BED = 6.0, 3.0                           # metres of rock face per texture repeat: along the hillside, in height
PAD = mat("mars_pad", (1.0, 1.0, 1.0, 1), specular=0.06, shininess=0.08, roughness=0.85, tex="mars_scan_pad", tile=4.0)
TRACK = mat("mars_track", (1.0, 1.0, 1.0, 1), specular=0.03, shininess=0.04, roughness=0.9, tex="mars_scan_road",
            tile=1.0, uv="mesh")                           # tread marks follow the road: UVs from haul_road()
PV = mat("solar_pv", (1.0, 1.0, 1.0, 1), specular=0.85, shininess=0.9, roughness=0.12, tex="solar_cell", tile=1.0, uv="mesh")
PV_BACK = mat("solar_back", (0.86, 0.87, 0.88, 1), specular=0.2, shininess=0.3, roughness=0.6)
ALU = mat("mars_alu", (0.80, 0.82, 0.85, 1), specular=0.6, shininess=0.7, roughness=0.35, metallic=0.9, tex="steel_brushed", tile=0.8)
HULL = mat("rover_hull", (0.95, 0.95, 0.93, 1), specular=0.45, shininess=0.6, roughness=0.35, tex="plastic_grain", tile=1.5)
HULL_D = mat("rover_hull_dark", (0.20, 0.22, 0.25, 1), specular=0.4, shininess=0.55, roughness=0.4, tex="metal_painted", tile=1.2)
ORANGE = mat("rover_orange", (0.96, 0.42, 0.10, 1), specular=0.4, shininess=0.55, roughness=0.4, tex="plastic_grain", tile=1.5)
GOLD = mat("rover_mli_gold", (0.92, 0.70, 0.30, 1), specular=0.8, shininess=0.85, roughness=0.25, metallic=1.0, tex="steel_brushed", tile=0.6)
VISOR = mat("rover_visor", (0.10, 0.11, 0.14, 1), specular=0.95, shininess=0.95, roughness=0.05)
BELLOWS = mat("rover_bellows", (0.88, 0.88, 0.84, 1), specular=0.15, shininess=0.2, roughness=0.7, tex="plastic_grain", tile=0.8)
LED_GREEN = mat("mars_led_green", (0.25, 1.0, 0.45, 1), emission=1.0, specular=0.0)
LED_CYAN = mat("mars_led_cyan", (0.35, 0.90, 1.0, 1), emission=1.0, specular=0.0)

A = L.DOME_BASE_R
STORE = L.ZONE_BY_KEY["store"].theta
SUN_AZ = math.degrees(math.atan2(-0.58, 0.42))     # matches the sky's sun (blender/tex_shell.py) and sun_key light
R_OUT_DTM = 300.0                                  # inner terrain edge when a real HiRISE DTM is loaded
R_OUT = 62.0                                       # inner terrain edge; a coarse far skirt runs on to R_FAR
R_FAR_DTM = 590.0
R_FAR = 420.0                                      # (facility_spec pins stat.extent, so the skirt does not move the clip planes)
FAR = mat("mars_far", (1.0, 1.0, 1.0, 1), specular=0.02, shininess=0.03, roughness=0.95, tex="mars_regolith", tile=16.0)


# ----------------------------------------------------------------------------
# Ground shape
# ----------------------------------------------------------------------------
def _ss(e0: float, e1: float, x):
  t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
  return t * t * (3 - 2 * t)


def yard_frame() -> Frame:
  fx, fy = L.polar(A + 0.36, STORE)
  return Frame(fx, fy, math.radians(STORE) - math.pi / 2)        # +v outward from the dispatch portal


def entry_frame() -> Frame:
  ex, ey = L.polar(A + 0.36, 180.0)
  return Frame(ex, ey, math.pi / 2)                               # +v outward from the West entrance


# solar farms: (centre radius, centre angle, rows, modules per row)
SOLAR_FIELDS = ((38.0, 57.0, 5, 20), (38.5, -33.0, 5, 20), (40.0, 143.0, 4, 18))
ROW_PITCH = 5.6
MOD_W, MOD_H = 1.04, 1.72              # portrait module incl. frame; two modules up the slope
TILT = math.radians(28.0)


def solar_frame(r: float, ang: float) -> Frame:
  x, y = L.polar(r, ang)
  return Frame(x, y, math.radians(SUN_AZ) - math.pi / 2)         # +v points at the sun, rows run along u


# craters: (radius from centre, angle, crater radius)
CRATERS = ((47.0, 12.0, 6.5), (54.0, -78.0, 5.0), (31.5, 103.0, 2.6), (44.0, -150.0, 3.2), (57.0, 160.0, 4.0),
           (29.0, -62.0, 1.6), (49.0, 88.0, 2.2))


def _local(frame: Frame, x, y):
  dx = x - frame.x; dy = y - frame.y
  c, s = math.cos(frame.yaw), math.sin(frame.yaw)
  return c * dx + s * dy, -s * dx + c * dy


def _rect_dist(frame: Frame, x, y, cu, cv, hu, hv):
  u, v = _local(frame, x, y)
  du = np.maximum(np.abs(u - cu) - hu, 0.0); dv = np.maximum(np.abs(v - cv) - hv, 0.0)
  return np.hypot(du, dv)


def flat_mask(x, y):
  """1 where the ground is graded flat (pads, yard, road, solar fields, entrance), fading to 0 over ~5 m."""
  x = np.asarray(x, float); y = np.asarray(y, float)
  r = np.hypot(x, y)
  m = 1.0 - _ss(A + 4.0, A + 9.0, r)
  fr = yard_frame()
  m = np.maximum(m, 1.0 - _ss(1.0, 6.0, _rect_dist(fr, x, y, 0.0, 9.0, 6.5, 10.0)))
  m = np.maximum(m, 1.0 - _ss(1.0, 5.0, _rect_dist(fr, x, y, 25.0, 15.0, 34.0, 4.0)))
  fe = entry_frame()
  m = np.maximum(m, 1.0 - _ss(1.0, 6.0, _rect_dist(fe, x, y, 0.0, 7.5, 6.0, 8.0)))
  for rr, ang, rows, mods in SOLAR_FIELDS:
    f = solar_frame(rr, ang)
    m = np.maximum(m, 1.0 - _ss(1.0, 6.0, _rect_dist(f, x, y, 0.0, 0.0, mods * MOD_W / 2 + 2.5,
                                                    rows * ROW_PITCH / 2 + 1.5)))
  return np.clip(m, 0.0, 1.0)


_WAVES = None


def _noise(x, y):
  """Smooth rolling ground noise in about [-1, 1] (sum of random plane waves, octaves 40 m .. 5 m)."""
  global _WAVES
  if _WAVES is None:
    g = np.random.default_rng(1977)
    _WAVES = []
    for lam, amp in ((40.0, 1.0), (22.0, 0.55), (11.0, 0.28), (5.5, 0.12)):
      for _ in range(4):
        th = g.uniform(0, 2 * math.pi)
        _WAVES.append((math.cos(th) * 2 * math.pi / lam, math.sin(th) * 2 * math.pi / lam, g.uniform(0, 6.28), amp / 2))
  out = 0.0
  for kx, ky, ph, a in _WAVES:
    out = out + a * np.sin(kx * x + ky * y + ph)
  return out


def dune_mask(x, y):
  if dtm() is not None:
    return np.zeros_like(np.asarray(x, float))
  ang = np.degrees(np.arctan2(y, x)); r = np.hypot(x, y)
  def sector(a0, a1, r0, r1):
    da = ((ang - (a0 + a1) / 2 + 180) % 360) - 180
    return (1 - _ss((a1 - a0) / 2 - 6, (a1 - a0) / 2 + 4, np.abs(da))) * _ss(r0, r0 + 5, r) * (1 - _ss(r1 - 4, r1, r))
  return np.clip(sector(84, 132, 40, 61) + sector(-128, -86, 43, 61) + sector(-20, 8, 50, 62), 0, 1)


def _dunes(x, y):
  """Transverse dunes: steep slip face downwind, long gentle stoss slope, crest lines wobble."""
  wind = math.radians(SUN_AZ + 35.0)
  s = (x * math.cos(wind) + y * math.sin(wind)) / 7.5 + 0.35 * _noise(0.6 * y + 50, 0.6 * x - 20)
  ph = s - np.floor(s)
  prof = np.where(ph < 0.78, ph / 0.78, (1 - ph) / 0.22)
  return 1.6 * prof ** 1.4


def _craters(x, y):
  h = 0.0
  for rr, ang, R in CRATERS:
    cx, cy = L.polar(rr, ang)
    d = np.hypot(x - cx, y - cy) / R
    bowl = np.where(d < 1.0, -0.28 * R * (1 - d * d) + 0.10 * R, 0.0)
    rim = np.where(d >= 1.0, 0.10 * R * np.exp(-(d - 1.0) * 3.2), 0.0)
    h = h + bowl + rim
  return h


def _hills(x, y):
  r = np.hypot(x, y); ang = np.arctan2(y, x)
  # RoboFarm One sits on the floor of an old impact basin: its eroded rim closes the horizon all round
  bluff = 7.0 + 2.2 * np.sin(3 * ang + 0.7) + 1.4 * np.sin(7 * ang + 2.1) + 0.8 * np.sin(13 * ang + 0.3)
  bluff = bluff + 1.2 * _noise(0.5 * x, 0.5 * y)
  rim = np.clip(bluff, 3.0, None) * _ss(48.0, 60.5, r) * (1.0 - 0.8 * _ss(63.0, 92.0, r))
  # beyond the rim: rolling plains, then distant flat-topped highlands that close the horizon in the dust haze
  plains = (0.9 + 0.9 * _noise(0.25 * x + 300, 0.25 * y)) * _ss(62.0, 80.0, r)
  hl = 34.0 + 16.0 * np.sin(2 * ang + 1.0) + 9.0 * np.sin(5 * ang + 0.4) + 6.0 * _noise(0.08 * x, 0.08 * y)
  hl = np.minimum(hl, 46.0 + 4.0 * np.sin(9 * ang))               # mesa caps
  high = np.clip(hl, 6.0, None) * _ss(170.0, 260.0, r)
  mesa = rim + plains + high
  # the road leaves through a cut in the hills
  fr = yard_frame()
  cut = 1.0 - (1.0 - _ss(2.0, 9.0, _rect_dist(fr, x, y, 40.0, 15.0, 30.0, 3.5)))
  return mesa * (0.25 + 0.75 * cut)


# ----------------------------------------------------------------------------
# Real Martian ground: a NASA HiRISE DTM patch (tools/import_mars_dtm.py -> assets/terrain/mars_dtm.npz).
# When present it replaces the procedural basin (rocks, solar farms and the graded pads stay).
# ----------------------------------------------------------------------------
_DTM_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "terrain", "mars_dtm.npz")
_DTM = None


def dtm():
  """(heights, metres per pixel, lift, source) or None. Heights are detrended (the site is levelled) and shifted so
  the ground around the dome meets the pads."""
  global _DTM
  if _DTM is None:
    if not os.path.isfile(_DTM_PATH) or os.environ.get("ROBOFARM_MARS_DTM", "1") in ("0", "off"):
      _DTM = False
    else:
      z = np.load(_DTM_PATH)
      H = z["heights"].astype(np.float64)
      mpp = float(z["mpp"])
      n = H.shape[0]
      yy, xx = np.mgrid[0:n, 0:n]
      X = (xx - n / 2) * mpp; Y = (n / 2 - yy) * mpp
      w = np.exp(-(X ** 2 + Y ** 2) / (2 * 150.0 ** 2))          # level the site: remove the local plane
      A = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1) * np.sqrt(w.ravel())[:, None]
      coef = np.linalg.lstsq(A, H.ravel() * np.sqrt(w.ravel()), rcond=None)[0]
      H = H - (coef[0] * X + coef[1] * Y + coef[2])
      near = H[np.hypot(X, Y) < 140.0]
      # keep the real shapes but fit the relief around the site to the scene (<= ~14 m within 140 m)
      span = float(np.percentile(near, 97) - np.percentile(near, 3))
      k = 1.0                                                     # real relief, 1:1
      H = H * k
      near = near * k
      lift = -float(np.median(H[np.hypot(X, Y) < 45.0])) + 0.25   # the graded pads sit level with the real ground around them
      print(f"[mars] HiRISE DTM {z['source']}: relief x{k:.2f}, lift {lift:.2f} m")
      from scipy.ndimage import gaussian_filter
      gy, gx = np.gradient(gaussian_filter(H, 1.5), mpp)
      global _DTM_SLOPE
      _DTM_SLOPE = np.hypot(gx, gy)                               # rise over run of the real ground
      _DTM = (H, mpp, lift, str(z["source"]))
  return _DTM or None


_DTM_SLOPE = None


def dtm_slope(x, y):
  """Slope (rise/run) of the real ground at world x, y."""
  H, mpp, _, _ = dtm()
  n = H.shape[0]
  c = np.clip(np.rint(np.asarray(x, float) / mpp + n / 2 - 0.5).astype(int), 0, n - 1)
  r = np.clip(np.rint(n / 2 - np.asarray(y, float) / mpp - 0.5).astype(int), 0, n - 1)
  return _DTM_SLOPE[r, c]


def _dtm_sample(x, y):
  H, mpp, lift, _ = dtm()
  n = H.shape[0]
  c = np.clip(np.asarray(x, float) / mpp + n / 2 - 0.5, 0, n - 1.001)
  r = np.clip(n / 2 - np.asarray(y, float) / mpp - 0.5, 0, n - 1.001)
  c0 = np.floor(c).astype(int); r0 = np.floor(r).astype(int)
  fc = c - c0; fr = r - r0
  h = (H[r0, c0] * (1 - fc) + H[r0, c0 + 1] * fc) * (1 - fr) + (H[r0 + 1, c0] * (1 - fc) + H[r0 + 1, c0 + 1] * fc) * fr
  return h + lift


def terrain_height(x, y):
  x = np.asarray(x, float); y = np.asarray(y, float)
  r = np.hypot(x, y)
  if dtm() is not None:
    h = _dtm_sample(x, y)
    # soft floor only near the dome, where the (finite, 24.5 m) z = 0 floor plane is; further out real hollows stay
    soft = 0.5 * (h + 0.06 + np.sqrt((h - 0.06) ** 2 + 0.04))
    w = _ss(35.0, 42.0, r)
    h = soft * (1.0 - w) + h * w
    # NASA's grid is 1 m: add the sub-metre lumps and wind ripples it cannot see
    h = h + 0.07 * _noise(4.0 * x, 4.0 * y) + 0.025 * np.sin(1.9 * x + 0.8 * y + 2.0 * _noise(0.6 * x, 0.6 * y))
    return 0.004 + h * (1.0 - flat_mask(x, y))
  rough = 0.30 * (_noise(x, y) + 1.0) * _ss(A + 4, A + 16, r)
  h = rough + dune_mask(x, y) * _dunes(x, y) + _craters(x, y) + _hills(x, y)
  h = 0.5 * (h + 0.06 + np.sqrt((h - 0.06) ** 2 + 0.04))         # soft floor: sand-filled crater bottoms stay above z = 0
  free = 1.0 - flat_mask(x, y)
  return 0.004 + h * free


# ----------------------------------------------------------------------------
# Terrain, rocks
# ----------------------------------------------------------------------------
def haul_road(B: Builder, f: Frame, u0: float, u1: float, v0: float, v1: float, z: float = 0.016) -> None:
  """Packed-dirt rover road in the yard frame, textured so the tyre tracks run along it (4 m of road per repeat)."""
  vs = [f.pt(u0, v0, z), f.pt(u1, v0, z), f.pt(u1, v1, z), f.pt(u0, v1, z)]
  uv = [((v - v0) / 4.0, u / 4.0) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
  B.add(TRACK, vs, [(0, 1, 2, 3)], uvs=np.array(uv))


def build_terrain(B: Builder) -> None:
  r0 = A + 1.28
  rings = [r0]
  r_out = R_OUT_DTM if dtm() is not None else R_OUT            # real ground: crisp regolith runs further out
  while rings[-1] < r_out:
    rr = rings[-1]
    rings.append(min(r_out, rr + (0.55 if rr < 34 else 0.8 if rr < 48 else 1.1 if rr < 62 else 1.7 if rr < 150 else 2.6)))
  rings = np.array(rings)
  na = 600 if dtm() is not None else 400
  th = np.linspace(0, 2 * math.pi, na, endpoint=False)
  R, TH = np.meshgrid(rings, th, indexing="ij")
  X = R * np.cos(TH); Y = R * np.sin(TH)
  Z = terrain_height(X, Y)
  Z[0, :] = 0.006                                                # meets the pad ring flush
  D = dune_mask(X, Y)
  verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
  nr = len(rings)
  faces = {REGOLITH: [], SAND: [], DUNE: [], SCREE: []}
  cliff_x, cliff_y = [], []
  # real ground, rebuilt sharp: smooth sand on the flats, pebbly regolith on the slopes, bare bedrock on the cliffs
  real = dtm() is not None
  if real:
    S = dtm_slope(X, Y)
    DZ = 0.05 * _noise(2.5 * X + 40.0, 2.5 * Y - 17.0)             # breaks up the material edges
  for i in range(nr - 1):
    for j in range(na):
      j2 = (j + 1) % na
      q = ((i + 1) * na + j, (i + 1) * na + j2, i * na + j2, i * na + j)
      if real:
        sl = 0.25 * (S[i, j] + S[i + 1, j] + S[i, j2] + S[i + 1, j2]) + DZ[i, j]
        if sl > 0.45:
          # beds lie level: v follows height, u runs along the hillside (x or y, whichever the face is not facing)
          dx = abs(Z[i, j] + Z[i, j2] - Z[i + 1, j] - Z[i + 1, j2]) * abs(math.cos(th[j]))
          dy = abs(Z[i, j] + Z[i, j2] - Z[i + 1, j] - Z[i + 1, j2]) * abs(math.sin(th[j]))
          tx = abs(Z[i, j] + Z[i + 1, j] - Z[i, j2] - Z[i + 1, j2]) * abs(math.sin(th[j])) / max(rings[i] * (th[1] - th[0]), 1e-6) * (rings[i + 1] - rings[i])
          ty = abs(Z[i, j] + Z[i + 1, j] - Z[i, j2] - Z[i + 1, j2]) * abs(math.cos(th[j])) / max(rings[i] * (th[1] - th[0]), 1e-6) * (rings[i + 1] - rings[i])
          (cliff_x if dx + tx > dy + ty else cliff_y).append(q)
        else:
          faces[SCREE if sl > 0.27 else DUNE].append(q)
      else:
        sand = (D[i, j] + D[i + 1, j] + D[i, j2] + D[i + 1, j2]) > 1.4
        faces[SAND if sand else REGOLITH].append(q)
  for m, fs in faces.items():
    if fs:                                                        # a face-less mesh would render as its convex hull
      B.add(m, verts, fs, group="mars_terrain")
  for fs, ax in ((cliff_x, 1), (cliff_y, 0)):                     # faces looking along x take u from y, and the reverse
    if fs:
      used = sorted({k for f in fs for k in f})
      remap = {k: n for n, k in enumerate(used)}
      vv = verts[used]
      uv = np.stack([vv[:, ax] / CLIFF_TILE, vv[:, 2] / CLIFF_BED], 1)
      B.add(CLIFF, vv, [tuple(remap[k] for k in f) for f in fs], group="mars_terrain", uvs=uv)
  # far skirt (separate collection, coarse): rim back slope, plains, distant highlands
  fr_ = [r_out]
  r_far = min(R_FAR_DTM, 0.49 * dtm()[0].shape[0] * dtm()[1]) if real else R_FAR
  while fr_[-1] < r_far:
    fr_.append(min(r_far, fr_[-1] * (1.035 if real else 1.07) + 0.5))
  fr_ = np.array(fr_)
  Rf, THf = np.meshgrid(fr_, th, indexing="ij")
  Xf = Rf * np.cos(THf); Yf = Rf * np.sin(THf)
  Zf = terrain_height(Xf, Yf)
  vf = np.stack([Xf, Yf, Zf], -1).reshape(-1, 3)
  ff = []
  for i in range(len(fr_) - 1):
    for j in range(na):
      j2 = (j + 1) % na
      ff.append(((i + 1) * na + j, (i + 1) * na + j2, i * na + j2, i * na + j))
  tex_dir = os.path.join(os.path.dirname(_DTM_PATH), "..", "textures")
  if dtm() is not None and os.path.isfile(os.path.join(tex_dir, "mars_ortho_albedo.png")):
    # real HiRISE orthophoto draped over the real ground (mesh UVs span the whole DTM patch)
    H, mpp, _, _ = dtm()
    span = H.shape[0] * mpp
    ortho = mat("mars_ortho", (1.0, 1.0, 1.0, 1), specular=0.02, shininess=0.03, roughness=0.95, tex="mars_ortho",
                tile=1.0, uv="mesh")
    uv = np.stack([vf[:, 0] / span + 0.5, vf[:, 1] / span + 0.5], 1)
    B.add(ortho, vf, ff, group="mars_far", uvs=uv)
  else:
    B.add(FAR, vf, ff, group="mars_far")


def _rock_mesh(rng, size, sub=1):
  """A weathered boulder: a sphere pushed in and out by a few octaves of smooth lumps, with two or three broken
  faces, so it reads as fractured basalt rather than a faceted gem."""
  vs, fs = _ico(sub + 1)
  k = np.ones(len(vs))
  for freq, amp in ((1.6, 0.20), (3.3, 0.10), (6.5, 0.05), (12.0, 0.022)):
    for _ in range(3):
      d = rng.normal(size=3); d /= np.linalg.norm(d)
      k += amp / 1.7 * np.sin(freq * (vs @ d) + rng.uniform(0, 6.28))
  v = vs * k[:, None]
  for _ in range(int(rng.integers(2, 4))):                       # broken faces
    n = rng.normal(size=3); n /= np.linalg.norm(n)
    d = rng.uniform(0.62, 0.9)
    t = v @ n
    v = v - 0.85 * np.clip(t - d, 0, None)[:, None] * n[None, :]
  v = v * np.asarray(size, float)[None, :]
  return v, fs


def rock(B: Builder, x: float, y: float, s: float, rng, sub: int = 1, sink: float = 0.25, z: float | None = None) -> None:
  size = (s * rng.uniform(0.8, 1.3), s * rng.uniform(0.7, 1.1), s * rng.uniform(0.45, 0.8))
  v, fs = _rock_mesh(rng, size, sub)
  yaw = rng.uniform(0, 2 * math.pi)
  c, sn = math.cos(yaw), math.sin(yaw)
  v = np.stack([c * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + c * v[:, 1], v[:, 2]], 1)
  if z is None:
    rr_ = 0.6 * max(size[0], size[1])
    z = float(np.min(terrain_height(np.array([x, x + rr_, x - rr_, x, x]), np.array([y, y, y, y + rr_, y - rr_]))))
  B.add(ROCK, v + np.array([x, y, z - sink * size[2]]), fs, group="mars_rocks")


def build_rocks(B: Builder, rng) -> None:
  placed = 0
  tries = 0
  real = dtm() is not None
  while placed < (1100 if real else 520) and tries < 20000:
    tries += 1
    r = math.sqrt(rng.uniform((A + 3) ** 2, ((118.0 if real else R_OUT) - 1) ** 2))
    ang = rng.uniform(-180, 180)
    x, y = L.polar(r, ang)
    if flat_mask(x, y) > 0.15 or dune_mask(x, y) > 0.5:
      continue
    near_crater = any(abs(math.hypot(x - L.polar(cr, ca)[0], y - L.polar(cr, ca)[1]) - R) < 0.9 * R
                      for cr, ca, R in CRATERS)
    if real:                                                     # scree gathers on and under the real slopes
      sl = float(dtm_slope(x, y))
      if rng.random() > 0.10 + 2.2 * min(sl, 0.4):
        continue
    elif not near_crater and rng.random() < 0.35:
      continue
    s = 0.12 + 0.9 * rng.pareto(2.6) * 0.35
    s = min(s, 1.8)
    rock(B, x, y, s, rng, sub=2 if s > 0.6 else 1)
    placed += 1
    if s > 0.5:                                                  # a few fragments around big boulders
      for _ in range(int(rng.integers(2, 6))):
        a = rng.uniform(0, 2 * math.pi); d = s * rng.uniform(1.2, 2.6)
        rock(B, x + d * math.cos(a), y + d * math.sin(a), s * rng.uniform(0.12, 0.3), rng)
  # big weathered outcrops on the hills
  for k in range(26):
    ang = k * 360 / 26 + rng.uniform(-5, 5)
    x, y = L.polar(rng.uniform(55.0, 60.5), ang)
    if flat_mask(x, y) > 0.1 or (real and float(dtm_slope(x, y)) < 0.15):
      continue
    rock(B, x, y, rng.uniform(1.6, 3.2), rng, sub=2, sink=0.35)


# ----------------------------------------------------------------------------
# Solar farms + power yard
# ----------------------------------------------------------------------------
def slab(B: Builder, material, c, a, b, n, group=None) -> None:
  """Closed box from a centre and three half-axis vectors, every face wound outward."""
  c = np.asarray(c, float)
  vs = [c + sa * a + sb * b + sn * n for sn in (-1, 1) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
  fs = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
  out = []
  for f_ in fs:
    p = [vs[i] for i in f_]
    nn = np.cross(p[1] - p[0], p[2] - p[0])
    out.append(f_ if nn.dot(np.mean(p, 0) - c) > 0 else tuple(reversed(f_)))
  B.add(material, vs, out, None, group)


def _pv_row(B: Builder, f: Frame, v0: float, mods: int, rng) -> None:
  L_ = mods * MOD_W
  u0, u1 = -L_ / 2, L_ / 2
  S = 2 * MOD_H
  dv = S * math.cos(TILT); dz = S * math.sin(TILT)
  vb, zb = v0 + dv / 2, 0.62                                      # low edge faces the sun (+v)
  vt, zt = v0 - dv / 2, 0.62 + dz
  # glass faces + UVs (one module per UV unit)
  vs = [(u0, vb, zb), (u0, vt, zt), (u1, vt, zt), (u1, vb, zb)]
  uvs = [(0, 0), (0, 2), (mods, 2), (mods, 0)]
  B.add(PV, vs, [(0, 1, 2, 3)], frame=f, uvs=uvs, group="mars_solar")
  n = np.array([0.0, math.sin(TILT), math.cos(TILT)])
  m = f.matrix()
  zm = 0.5 * (zb + zt)

  def W(u, v, z, lift=0.0):
    p = np.array([u, v, z]) + n * lift
    return m[:3, :3] @ p + m[:3, 3]

  up = m[:3, :3] @ n
  c = W(0.0, v0, zm, -0.035)
  ax_u = m[:3, :3] @ np.array([1.0, 0, 0]); ax_s = np.cross(up, ax_u)
  slab(B, PV_BACK, c, ax_u * L_ / 2, ax_s * S / 2, up * 0.02, group="mars_solar")          # backsheet
  for k in range(mods + 1):                                       # module frames across the slope
    u = u0 + k * MOD_W
    obox(B, ALU, W(u, vb, zb, 0.012), W(u, vt, zt, 0.012), up, 0.035, 0.03, group="mars_solar")
  for t in (0.0, 0.5, 1.0):                                       # long rails
    v = vb + (vt - vb) * t; z = zb + (zt - zb) * t
    obox(B, ALU, W(u0, v, z, 0.012), W(u1, v, z, 0.012), up, 0.04, 0.03, group="mars_solar")
  # substructure: purlins, rafters, posts on printed footings
  for t in (0.2, 0.8):
    v = vb + (vt - vb) * t; z = zb + (zt - zb) * t - 0.10
    obox(B, S_GALV, W(u0 + 0.1, v, z), W(u1 - 0.1, v, z), (0, 0, 1), 0.08, 0.12, group="mars_solar")
  nposts = max(2, int(L_ / 3.2) + 1)
  for k in range(nposts):
    u = u0 + 0.4 + (L_ - 0.8) * k / (nposts - 1)
    vf, vr = vb - 0.25 * dv, vt + 0.25 * dv
    zf, zr = zb + 0.25 * dz - 0.16, zt - 0.25 * dz - 0.16
    obox(B, S_GALV, W(u, vb - 0.05, zb - 0.1), W(u, vt + 0.05, zt - 0.1), (0, 0, 1), 0.07, 0.1, group="mars_solar")
    for vv, zz in ((vf, zf), (vr, zr)):
      B.tube(S_GALV, (u, vv, 0.0), (u, vv, zz), 0.05, n=8, frame=f, group="mars_solar")
      bbox(B, PAD, (u, vv, 0.06), (0.36, 0.36, 0.16), 0.02, frame=f, segs=1, group="mars_solar")
    B.tube(S_GALV, (u, vf, 0.15), (u, vr, zr - 0.1), 0.03, n=6, frame=f, group="mars_solar")
  # dust-cleaning robot parked on the row (brush bar spanning the slope, rides the top rail)
  uc = rng.uniform(u0 + 1.5, u1 - 1.5)
  cb = mat("solar_bot", (0.96, 0.96, 0.94, 1), specular=0.4, shininess=0.6, roughness=0.4, tex="plastic_grain", tile=1.0)
  obox(B, cb, W(uc - 0.18, vb + 0.05, zb, 0.09), W(uc - 0.18, vt - 0.05, zt, 0.09), up, 0.30, 0.10, caps=True, group="mars_solar")
  obox(B, DARK, W(uc + 0.04, vb, zb, 0.05), W(uc + 0.04, vt, zt, 0.05), up, 0.12, 0.08, caps=True, group="mars_solar")
  obox(B, PV, W(uc - 0.18, vb + 0.1, zb, 0.142), W(uc - 0.18, vt - 0.1, zt, 0.142), up, 0.26, 0.006, caps=True,
       group="mars_solar")
  B.box(LED_CYAN, (uc - 0.18, vt - 0.05, zt + 0.22), (0.06, 0.04, 0.04), frame=f, group="mars_solar")
  # combiner box + cable tray at the row end
  bbox(B, S_WHITE, (u1 + 0.6, v0, 0.75), (0.32, 0.5, 0.6), 0.02, frame=f, group="mars_solar")
  B.tube(S_GALV, (u1 + 0.6, v0, 0.0), (u1 + 0.6, v0, 0.45), 0.04, n=6, frame=f, group="mars_solar")
  B.box(LED_GREEN, (u1 + 0.77, v0 + 0.12, 0.92), (0.01, 0.04, 0.04), frame=f, group="mars_solar")


def build_solar(B: Builder, rng) -> None:
  for fi, (rr, ang, rows, mods) in enumerate(SOLAR_FIELDS):
    f = solar_frame(rr, ang)
    v_first = -(rows - 1) * ROW_PITCH / 2
    for k in range(rows):
      _pv_row(B, f, v_first + k * ROW_PITCH, mods, rng)
    # cable trench along the row ends, then to the dome ring
    ue = mods * MOD_W / 2 + 0.6
    B.box(S_CONC, (ue, 0.0, 0.03), (0.5, rows * ROW_PITCH, 0.06), frame=f, group="mars_solar")
    B.box(S_DARK, (ue, 0.0, 0.065), (0.32, rows * ROW_PITCH, 0.012), frame=f, group="mars_solar")
    # power station: battery + inverter modules with radiator fins, beside the field
    pf = f.sub(ue + 3.6, 0.0, 0.0)
    for k, vv in enumerate((-2.0, 2.0)):
      bbox(B, PAD, (0, vv, 0.15), (2.8, 3.2, 0.3), 0.03, frame=pf, group="mars_solar")
      bbox(B, S_WHITE, (0, vv, 1.45), (2.4, 2.8, 2.3), 0.05, frame=pf, group="mars_solar")
      B.box(ORANGE, (0, vv, 2.45), (2.42, 2.82, 0.12), frame=pf, group="mars_solar")
      for j in range(9):                                            # radiator fins
        B.box(ALU, (-1.24, vv - 1.2 + j * 0.3, 1.5), (0.06, 0.03, 1.6), frame=pf, group="mars_solar")
      B.box(LED_GREEN, (1.205, vv - 0.9, 2.0), (0.01, 0.12, 0.05), frame=pf, group="mars_solar")
      B.text(DARK, "POWER %d%s" % (fi + 1, "AB"[k]), pf.sub(1.21, vv + 0.2, math.pi / 2), 0.20, z=1.6, group="mars_solar")
    # conduit run back to the dome on low sleepers
    px, py, _ = pf.pt(0.0, 0.0)
    ang_p = math.degrees(math.atan2(py, px)); rp = math.hypot(px, py)
    pts = []
    for t in np.linspace(0, 1, 12):
      rr_ = rp + (A + 1.6 - rp) * t
      x, y = L.polar(rr_, ang_p)
      pts.append((x, y, 0.22))
    B.path_tube(S_DARK, pts, 0.07, n=8, group="mars_solar")
    for x, y, _ in pts[1:-1]:
      B.box(PAD, (x, y, 0.08), (0.35, 0.35, 0.16), group="mars_solar")


def build_mast(B: Builder) -> None:
  """Comms mast: lattice tower with a high-gain dish pointed at the sky and an obstruction beacon."""
  x, y = L.polar(31.0, -78.0)
  f = Frame(x, y, 0.3)
  bbox(B, PAD, (0, 0, 0.2), (3.0, 3.0, 0.4), 0.04, frame=f, group="mars_mast")
  H = 15.0
  legs = [(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)]
  top = [(u * 0.35, v * 0.35) for u, v in legs]
  for (u0, v0), (u1, v1) in zip(legs, top):
    B.tube(S_GALV, (u0, v0, 0.4), (u1, v1, H), 0.06, n=6, frame=f, group="mars_mast")
  for k in range(10):
    z0 = 0.4 + (H - 0.4) * k / 10; z1 = 0.4 + (H - 0.4) * (k + 1) / 10
    s0 = 1 - 0.65 * k / 10; s1 = 1 - 0.65 * (k + 1) / 10
    for i in range(4):
      a0 = legs[i]; a1 = legs[(i + 1) % 4]
      B.tube(S_GALV, (a0[0] * s0, a0[1] * s0, z0), (a1[0] * s1, a1[1] * s1, z1), 0.025, n=4, frame=f, group="mars_mast")
  bbox(B, S_WHITE, (0, 0, H + 0.2), (0.7, 0.7, 0.4), 0.03, frame=f, group="mars_mast")
  # dish
  c = np.array([0.0, 0.9, H + 1.0])
  ax = np.array([0.4, 0.6, 0.7]); ax /= np.linalg.norm(ax)
  olathe(B, S_WHITE, (0, 0.9, H + 1.0), ax, [(0.0, 0.0), (0.5, 0.06), (0.9, 0.22), (1.1, 0.36), (1.06, 0.38), (0.0, 0.03)],
         n=20, frame=f, group="mars_mast")
  B.tube(S_GALV, tuple(c), tuple(c + ax * 1.1), 0.03, n=6, frame=f, group="mars_mast")
  B.tube(S_GALV, (0, 0, H + 0.4), tuple(c), 0.06, n=6, frame=f, group="mars_mast")
  B.tube(S_STEEL, (0, 0, H + 0.4), (0, 0, H + 3.2), 0.025, n=6, frame=f, group="mars_mast")
  B.cyl(LED_RED, (0, 0, H + 3.2), 0.09, 0.14, n=10, frame=f, group="mars_mast")


# ----------------------------------------------------------------------------
# Cargo rover + docking tunnel
# ----------------------------------------------------------------------------
def _rover_wheel(B: Builder, f: Frame, u: float, v: float, side: int, r: float = 0.78) -> None:
  ax = (side, 0, 0)
  c = (u, v, r)
  w = 0.30
  olathe(B, HULL_D, c, ax, [(0.40, -w), (0.70, -w), (r - 0.02, -w + 0.04), (r, -w + 0.1), (r, w - 0.1), (r - 0.02, w - 0.04),
                            (0.70, w), (0.40, w)], n=24, frame=f)
  olathe(B, S_STEEL, c, ax, [(0.42, w - 0.02), (0.30, w + 0.02), (0.16, w + 0.05), (0.0, w + 0.06)], n=12, frame=f)
  m = f.matrix()
  for i in range(18):                                             # chevron grousers on the open-mesh tyre
    t = 2 * math.pi * i / 18
    for s in (-1, 1):
      p0 = np.array([u + s * 0.04, v + r * math.cos(t), r + r * math.sin(t)])
      p1 = np.array([u + s * (w - 0.02), v + r * math.cos(t + 0.10), r + r * math.sin(t + 0.10)])
      nrm = np.array([0, math.cos(t), math.sin(t)])
      obox(B, S_GALV, m[:3, :3] @ p0 + m[:3, 3], m[:3, :3] @ p1 + m[:3, 3], m[:3, :3] @ nrm, 0.05, 0.05, off=0.02)
  for i in range(6):
    t = i * math.pi / 3
    bolt(B, (u + side * (w + 0.06), v + 0.2 * math.cos(t), r + 0.2 * math.sin(t)), ax, 0.025, 0.03, S_STEEL, frame=f)


ROVER_WHEEL_R = 0.80
ROVER_WHEELS_V = (1.15, 4.15, 7.15)
ROVER_WHEEL_U = 1.86
ROVER_HATCH_Z = 2.22           # centre of the rear docking hatch (the bellows tunnel clears the portal lintel)


def _hull_profile():
  """Side profile (v, z) of the rover's pressure hull: blunt docking end at v = 0, wraparound cockpit at the nose."""
  return [(0.05, 1.42), (8.35, 1.42), (8.75, 1.72), (8.80, 2.05), (8.35, 2.78), (7.45, 3.42), (6.55, 3.62),
          (1.0, 3.62), (0.35, 3.48), (0.05, 3.12)]


def rover(B: Builder, f: Frame, wheels: bool = True, tag: str = "RF1-03") -> None:
  """Six-wheeled pressurised cargo rover (after NASA's Space Exploration Vehicle: pressurised cabin, wraparound
  cockpit glazing, suitports, docking hatch, active suspension; here stretched with a refrigerated harvest bay).
  Rear docking hatch faces local -v (the dispatch portal)."""
  B.group = "mars_rover"
  m = f.matrix()

  def W(u, v, z):
    return m[:3, :3] @ np.array([u, v, z]) + m[:3, 3]

  r_w = ROVER_WHEEL_R
  wheels_v = ROVER_WHEELS_V
  hw = 1.22                                                       # hull half-width
  # --- running gear: in-hub motors, double wishbones, coil-over dampers, chassis spine ---------------
  bbox(B, HULL_D, (0, 4.2, 1.18), (1.7, 8.2, 0.42), 0.05, frame=f)
  bbox(B, DARK, (0, 4.2, 0.93), (1.3, 7.6, 0.10), 0.03, frame=f, segs=1)
  for su in (-1, 1):
    for v in wheels_v:
      if wheels:
        _rover_wheel(B, f, su * 1.86, v, su, r_w)
      hub = (su * 1.62, v, r_w)
      for dz, dv in ((0.22, 0.30), (-0.16, 0.26)):               # wishbones
        for sv in (-1, 1):
          B.tube(HULL_D, (su * 0.82, v + sv * dv, 1.08 + dz), (hub[0], v, r_w + dz), 0.045, n=6, frame=f)
      B.tube(S_STEEL, (su * 0.95, v, 1.62), (su * 1.45, v, r_w + 0.25), 0.05, n=8, frame=f)      # damper body
      B.tube(ORANGE, (su * 1.05, v, 1.52), (su * 1.35, v, r_w + 0.38), 0.075, n=10, frame=f)    # coil spring
      bbox(B, HULL_D, (su * 1.60, v, r_w), (0.22, 0.42, 0.42), 0.05, frame=f)                     # hub motor
      # wheel arch fairing over each wheel
      bprism(B, HULL, [(v - 1.0, 1.78), (v + 1.0, 1.78), (v + 0.78, 2.02), (v - 0.78, 2.02)], su * hw - (0.0 if su > 0 else 0.86),
             su * hw + (0.86 if su > 0 else 0.0), 0.04, frame=f)
      B.box(LED_AMBER, (su * (hw + 0.865), v + 0.7, 1.86), (0.02, 0.18, 0.05), frame=f)
  # --- pressure hull: one bevelled faceted shell --------------------------------------------------
  bprism(B, HULL, _hull_profile(), -hw, hw, 0.10, frame=f)
  # roof chamfers (narrower raised spine) and graphite belly band
  bprism(B, HULL, [(0.9, 3.60), (6.4, 3.60), (6.2, 3.80), (1.1, 3.80)], -0.80, 0.80, 0.05, frame=f)
  for su in (-1, 1):
    uu = su * (hw + 0.004)
    B.add(HULL_D, [(uu, 0.15, 1.45), (uu, 8.3, 1.45), (uu, 8.3, 1.82), (uu, 0.15, 1.82)], [(0, 1, 2, 3)] if su > 0 else [(3, 2, 1, 0)], frame=f)
    B.add(ORANGE, [(uu, 0.15, 1.82), (uu, 8.4, 1.82), (uu, 8.4, 1.90), (uu, 0.15, 1.90)], [(0, 1, 2, 3)] if su > 0 else [(3, 2, 1, 0)], frame=f)
    for v in (1.25, 2.5, 3.75, 5.0):                              # panel seams
      B.box(JOINT, (su * (hw + 0.003), v, 2.7), (0.006, 0.014, 1.7), frame=f)
    # harvest bay windows: lit interior with crates on racks
    for v0 in (0.7, 2.0, 3.3):
      B.add(VISOR, [(uu, v0, 2.55), (uu, v0 + 1.05, 2.55), (uu, v0 + 1.05, 3.05), (uu, v0, 3.05)],
            [(0, 1, 2, 3)] if su > 0 else [(3, 2, 1, 0)], frame=f)
      B.box(LED_WARM, (su * (hw - 0.03), v0 + 0.525, 3.0), (0.01, 1.0, 0.03), frame=f)
      for k in range(3):
        bbox(B, zone_mat(L.ZONE_BY_KEY["harvest"]), (su * (hw - 0.18), v0 + 0.2 + k * 0.33, 2.68), (0.3, 0.28, 0.2), 0.01,
             frame=f, segs=1)
    fs = f.sub(su * (hw + 0.006), 2.9, su * math.pi / 2)
    B.text(ORANGE, "ROBOFARM ONE", fs, 0.26, z=3.18)
    B.text(DARK, "HARVEST RUN  /  ARES ROUTE 7", fs, 0.10, z=2.22)
    B.text(DARK, "PRESSURISED  -  2 C  -  DO NOT VENT", fs, 0.06, z=2.08)
    # suitport hatch on the cockpit flank
    olathe(B, S_STEEL, (su * (hw + 0.01), 5.9, 2.55), (su, 0, 0), [(0.0, 0.03), (0.38, 0.03), (0.42, 0.0), (0.46, -0.02)], n=20, frame=f)
    B.box(LED_GREEN, (su * (hw + 0.02), 5.9, 3.05), (0.01, 0.10, 0.04), frame=f)
  # --- cockpit glazing: wraparound windscreen + side lights (on the hull facets, slightly proud) -----
  def facet(p0, p1, lift=0.012):
    (v0, z0), (v1, z1) = p0, p1
    d = np.array([v1 - v0, z1 - z0]); n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
    return (v0 + n[0] * lift, z0 + n[1] * lift), (v1 + n[0] * lift, z1 + n[1] * lift)

  for (pa, pb), inset in (((((8.35, 2.78)), (7.45, 3.42)), 0.16), (((8.80, 2.05), (8.35, 2.78)), 0.22)):
    (va, za), (vb, zb) = facet(pa, pb)
    t0, t1 = 0.08, 0.92
    va_, za_ = va + (vb - va) * t0, za + (zb - za) * t0
    vb_, zb_ = va + (vb - va) * t1, za + (zb - za) * t1
    B.add(VISOR, [(-hw + inset, va_, za_), (hw - inset, va_, za_), (hw - inset, vb_, zb_), (-hw + inset, vb_, zb_)],
          [(3, 2, 1, 0)], frame=f, double=True)
  for su in (-1, 1):
    uu = su * (hw + 0.006)
    B.add(VISOR, [(uu, 6.7, 2.30), (uu, 8.2, 2.30), (uu, 8.25, 2.72), (uu, 7.42, 3.30), (uu, 6.7, 3.42)],
          [(0, 1, 2, 3, 4)] if su > 0 else [(4, 3, 2, 1, 0)], frame=f)
  # nose: light bar, headlamp clusters, tow eye, ID
  for su in (-1, 1):
    bbox(B, LED_W, (su * 0.72, 8.74, 1.86), (0.62, 0.05, 0.07), 0.015, frame=f, segs=1)
    for k in range(3):
      B.cyl(LED_W, (su * (0.35 + 0.17 * k), 8.62, 1.60), 0.055, 0.02, n=10, frame=f)
    B.box(LED_AMBER, (su * 1.12, 8.70, 1.86), (0.14, 0.04, 0.06), frame=f)
  bbox(B, HULL_D, (0, 8.78, 1.40), (2.1, 0.22, 0.24), 0.04, frame=f)
  B.text(DARK, tag, f.sub(0, 8.90, math.pi), 0.11, z=1.36)
  # --- roof: solar wing, radiator, comms, lidar mast, beacons --------------------------------------
  for v in (1.2, 3.0, 4.8):
    for su in (-1, 1):
      B.tube(S_STEEL, (su * 0.6, v, 3.80), (su * 0.9, v, 4.05), 0.03, n=6, frame=f)
  B.add(PV, [(-1.25, 0.8, 4.08), (1.25, 0.8, 4.08), (1.25, 5.3, 4.08), (-1.25, 5.3, 4.08)], [(0, 1, 2, 3)], frame=f,
        uvs=[(0, 0), (2.4, 0), (2.4, 2.6), (0, 2.6)])
  bbox(B, ALU, (0, 3.05, 4.05), (2.56, 4.56, 0.05), 0.01, frame=f, segs=1)
  for k in range(7):
    B.box(ALU, (0, 5.75 + k * 0.08, 3.86), (1.2, 0.02, 0.10), frame=f)                         # radiator fins
  B.tube(S_STEEL, (0, 6.35, 3.62), (0, 6.35, 4.45), 0.05, n=8, frame=f)
  bbox(B, GOLD, (0, 6.35, 4.55), (0.55, 0.22, 0.24), 0.03, frame=f)
  B.cyl(DARK, (0, 6.35, 4.67), 0.10, 0.16, n=14, frame=f)
  B.cyl(LED_CYAN, (0, 6.35, 4.70), 0.102, 0.02, n=14, frame=f)
  for su in (-1, 1):
    B.cyl(VISOR, (su * 0.17, 6.465, 4.55), 0.045, 0.01, n=8, frame=f)
  ax = np.array([0.25, 0.55, 0.8]); ax /= np.linalg.norm(ax)
  olathe(B, S_WHITE, (0.75, 0.45, 4.25), ax, [(0.0, 0.0), (0.22, 0.03), (0.38, 0.1), (0.42, 0.14), (0.0, 0.02)], n=16, frame=f)
  B.tube(S_STEEL, (0.75, 0.45, 3.62), (0.75, 0.45, 4.25), 0.03, n=6, frame=f)
  B.tube(S_STEEL, (-0.9, 0.5, 3.62), (-0.9, 0.5, 5.0), 0.012, n=5, frame=f)
  B.cyl(LED_RED, (-0.9, 0.5, 5.0), 0.025, 0.04, n=6, frame=f)
  B.cyl(LED_AMBER, (0, 1.0, 3.80), 0.08, 0.10, n=10, frame=f)
  # --- rear: docking collar + hatch, tail lamps --------------------------------------------------------
  olathe(B, S_STEEL, (0, 0.05, ROVER_HATCH_Z), (0, -1, 0), [(0.92, -0.04), (0.96, 0.0), (0.96, 0.12), (0.80, 0.12), (0.80, 0.04)],
         n=24, frame=f)
  olathe(B, HULL_D, (0, 0.06, ROVER_HATCH_Z), (0, -1, 0), [(0.80, 0.0), (0.0, 0.04)], n=24, frame=f)
  for su in (-1, 1):
    B.box(LED_RED, (su * 1.05, 0.03, 3.0), (0.12, 0.03, 0.4), frame=f)


def docking_tunnel(B: Builder, fr: Frame, v0: float, v1: float, cz: float) -> None:
  """Pressurised bellows tunnel from the dispatch portal to the rover's rear hatch."""
  B.group = "mars_rover"
  n = int((v1 - v0) / 0.25)
  prof = []
  for k in range(n + 1):
    t = (k / n) * (v1 - v0)
    prof += [(0.76 if k % 2 == 0 else 0.84, t)]
  olathe(B, BELLOWS, (0, v0, cz), (0, 1, 0), prof, n=24, frame=fr)
  for v in (v0 + 0.05, v1 - 0.05):
    olathe(B, S_STEEL, (0, v, cz), (0, 1, 0), [(0.78, -0.08), (0.88, -0.06), (0.88, 0.06), (0.78, 0.08)], n=24, frame=fr)
  # support trestle
  vm = 0.5 * (v0 + v1)
  for su in (-1, 1):
    B.tube(S_GALV, (su * 0.7, vm, 0.0), (su * 0.7, vm, cz - 0.8), 0.06, n=8, frame=fr)
    bbox(B, PAD, (su * 0.7, vm, 0.05), (0.4, 0.4, 0.1), 0.02, frame=fr, segs=1)
  obox(B, S_GALV, fr.pt(-0.9, vm, cz - 0.85), fr.pt(0.9, vm, cz - 0.85), (0, 0, 1), 0.12, 0.12)
  B.box(LED_GREEN, (0.0, v1 - 0.1, cz + 0.9), (0.3, 0.04, 0.04), frame=fr)


def rover_yard_marks(B: Builder, fr: Frame) -> None:
  """Track marker posts along the haul road (reflective poles with lamp tips)."""
  B.group = "landscape"
  for k in range(14):
    u = 4.0 + k * 4.2
    for sv in (-1, 1):
      v = 15.0 + sv * 3.4
      x, y, _ = fr.pt(u, v)
      z = float(terrain_height(x, y))
      B.tube(S_WHITE, (u, v, z), (u, v, z + 1.2), 0.035, n=6, frame=fr)
      B.box(ORANGE, (u, v, z + 0.95), (0.08, 0.08, 0.14), frame=fr)
      B.cyl(LED_AMBER if sv < 0 else LED_W, (u, v, z + 1.2), 0.04, 0.05, n=6, frame=fr)


# ----------------------------------------------------------------------------
# Entry tunnel + airlock (West entrance)
# ----------------------------------------------------------------------------
def entry_tunnel(B: Builder, fe: Frame, v0: float = 0.7, v1: float = 10.4, R: float = 2.45) -> None:
  B.group = "mars_entry"
  m = fe.matrix()

  def W(u, v, z):
    return m[:3, :3] @ np.array([u, v, z]) + m[:3, 3]

  zb = 0.45
  # low printed-regolith side walls
  for su in (-1, 1):
    bbox(B, PAD, (su * (R + 0.1), 0.5 * (v0 + v1), zb / 2), (0.3, v1 - v0, zb), 0.03, frame=fe)
  # glass vault + white arch ribs
  na = 14
  ribs_v = np.arange(v0, v1 + 1e-6, 1.6)
  vs, fs = [], []
  for i, v in enumerate((v0, v1)):
    for k in range(na + 1):
      t = math.pi * k / na
      vs.append((R * math.cos(t), v, zb + R * math.sin(t)))
  for k in range(na):
    fs.append((k, k + 1, na + 2 + k, na + 1 + k))
  B.add(GLASS, vs, fs, frame=fe, group="dome_glass", double=True)
  for v in ribs_v:
    for k in range(na):
      t0 = math.pi * k / na; t1 = math.pi * (k + 1) / na
      p0 = W(R * math.cos(t0), v, zb + R * math.sin(t0)); p1 = W(R * math.cos(t1), v, zb + R * math.sin(t1))
      mid = 0.5 * (t0 + t1)
      obox(B, S_WHITE, p0, p1, m[:3, :3] @ np.array([math.cos(mid), 0, math.sin(mid)]), 0.10, 0.12, off=0.02)
  for k in (3, 7, 11):                                            # longitudinal purlins
    t = math.pi * k / na
    obox(B, S_WHITE, W(R * math.cos(t), v0, zb + R * math.sin(t)), W(R * math.cos(t), v1, zb + R * math.sin(t)),
         m[:3, :3] @ np.array([math.cos(t), 0, math.sin(t)]), 0.05, 0.06, off=0.03)
  for v in ribs_v[1:-1]:                                          # warm cove light along the springing line
    for su in (-1, 1):
      B.box(LED_WARM, (su * (R - 0.08), v, zb + 0.05), (0.04, 0.5, 0.03), frame=fe)
  # airlock module
  d0, d1 = v1, v1 + 3.2
  w = 2 * R + 0.9
  bbox(B, S_WHITE, (0, 0.5 * (d0 + d1), 1.75), (w, d1 - d0, 3.5), 0.08, frame=fe)
  B.box(ORANGE, (0, 0.5 * (d0 + d1), 3.42), (w + 0.02, d1 - d0 + 0.02, 0.12), frame=fe)
  bbox(B, HULL_D, (0, d1 + 0.04, 1.3), (2.0, 0.12, 2.5), 0.03, frame=fe)                       # outer door
  B.box(VISOR, (0, d1 + 0.11, 1.75), (0.9, 0.02, 0.9), frame=fe)
  for su in (-1, 1):
    B.box(S_STEEL, (su * 0.97, d1 + 0.11, 1.3), (0.06, 0.04, 2.4), frame=fe)
    B.box(LED_GREEN, (su * 1.3, d1 + 0.07, 2.3), (0.1, 0.04, 0.1), frame=fe)
  B.box(LED_W, (0, d1 + 0.1, 2.7), (1.8, 0.04, 0.05), frame=fe)
  B.box(SIGN_FACE, (0, d1 + 0.07, 3.05), (2.6, 0.02, 0.36), frame=fe)
  B.text(SIGN_TXT, "AIRLOCK A1  -  VISITORS", fe.sub(0, d1 + 0.085), 0.16, z=2.97)
  for su in (-1, 1):                                              # suit-port / life-support boxes
    bbox(B, S_DARK, (su * (w / 2 - 0.5), d1 + 0.12, 0.9), (0.6, 0.2, 0.9), 0.03, frame=fe)
    B.box(LED_CYAN, (su * (w / 2 - 0.5), d1 + 0.225, 1.2), (0.3, 0.01, 0.05), frame=fe)
  # landing apron in front of the airlock
  B.box(PAD, (0, d1 + 3.0, 0.008), (6.0, 5.6, 0.016), frame=fe)
  for su in (-1, 1):
    for v in (d1 + 1.2, d1 + 3.0, d1 + 4.8):
      path_light(B, (su * 3.2, v), frame=fe)
