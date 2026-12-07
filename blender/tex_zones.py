"""Texture sets for the lifecycle zones (blender/bl_zones.py). All 512 px, seamless.

  zones_leaf         leaf tissue: vein network + puckered cells (near-neutral, tint with rgba)
  zones_wood         sawn timber boards along u (warm, tint with rgba)
  zones_canvas       woven awning / tarp fabric (near-white, tint with rgba)
  zones_chalkboard   dusty slate with wiped chalk smears
  zones_substrate    fibrous rockwool / coir / peat (neutral, tint with rgba)
  zones_tread_plate  five-bar aluminium tread plate (neutral metal)
  zones_water        shallow water with caustic ripples (tint with rgba)
  zones_kraft        corrugated kraft cardboard (tint with rgba)
"""
import numpy as np

import texlib as T

N = 512


def _g(a):
  return np.repeat(a[..., None], 3, -1)


def build() -> list[str]:
  u, v = T.grid(N)

  # ---- leaf tissue -----------------------------------------------------------
  d1, d2, _ = T.voronoi(N, 10, 101)
  vein1 = T.blur(np.clip(1.0 - (d2 - d1) * 14.0, 0, 1) ** 2, 0.7)   # primary veins
  e1, e2, cid = T.voronoi(N, 30, 102)
  vein2 = T.blur(np.clip(1.0 - (e2 - e1) * 7.0, 0, 1) ** 2, 0.6)    # fine reticulation
  cell = T.per_id(cid, 103)
  mott = T.fbm(N, 104, 2.4)
  blotch = T.fbm(N, 108, 3.0)
  fine = T.fbm(N, 105, 1.0, lo=30, hi=120)
  lum = 0.84 + 0.14 * (mott - 0.5) + 0.04 * (cell - 0.5) + 0.04 * (fine - 0.5) + 0.09 * vein1 + 0.035 * vein2
  alb = np.stack([lum * (0.94 + 0.16 * (blotch - 0.5) + 0.06 * vein1), lum, lum * (0.90 - 0.10 * (blotch - 0.5) + 0.04 * vein1)], -1)
  h = 0.5 + 0.30 * np.clip(e1 * 1.2, 0, 1) - 0.40 * vein1 - 0.15 * vein2 + 0.2 * (mott - 0.5)
  T.save_set("zones_leaf", alb, T.blur(h, 0.8), 0.42 + 0.2 * mott - 0.10 * vein1, 2.0)

  # ---- timber boards (4 boards per tile, grain along u) -----------------------
  nb = 4
  row = np.floor(v * nb).astype(int)
  fv = v * nb - row
  tone = T.per_id(row, 111)
  shift = T.per_id(row, 112)
  grain = np.zeros((N, N))
  for k in range(nb):
    g = 0.6 * T.streaks(N, 113 + k, 0, 90.0) + 0.4 * T.streaks(N, 123 + k, 0, 30.0)
    grain = np.where(row == k, np.roll(g, int(shift[k * (N // nb) + 1, 0] * N), axis=1), grain)
  rings = 0.5 + 0.5 * np.sin(2 * np.pi * (grain * 7.0 + 0.35 * T.fbm(N, 114, 2.0)))
  kd, _, _ = T.voronoi(N, 3, 115)
  knot = np.clip(1.0 - kd * 9.0, 0, 1) ** 2 * (T.per_id(T.voronoi(N, 3, 115)[2], 116) > 0.55)
  gap = np.clip(np.minimum(fv, 1 - fv) / 0.035, 0, 1)
  t = np.clip(0.35 + 0.45 * grain + 0.18 * (rings - 0.5) + 0.25 * (tone - 0.5) - 0.25 * knot, 0, 1)
  alb = T.ramp(t, [(0, (0.50, 0.33, 0.20)), (0.45, (0.80, 0.60, 0.40)), (1, (0.97, 0.84, 0.64))])
  alb *= (0.55 + 0.45 * gap)[..., None]
  alb *= (1 - 0.10 * np.clip(T.fbm(N, 117, 2.4) - 0.5, 0, 1) * 2)[..., None]
  hh = 0.5 + 0.18 * (rings - 0.5) + 0.2 * (grain - 0.5) - 0.6 * (1 - gap) - 0.2 * knot
  T.save_set("zones_wood", alb, hh, 0.55 + 0.25 * grain + 0.1 * (1 - gap), 2.0)

  # ---- canvas weave ---------------------------------------------------------------
  wv = 0.5 + 0.25 * np.sin(2 * np.pi * 96 * u) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 48 * v))) \
       + 0.25 * np.sin(2 * np.pi * 96 * v) * (0.5 - 0.5 * np.sign(np.sin(2 * np.pi * 48 * u)))
  slub = T.streaks(N, 131, 0, 25.0) * 0.5 + T.streaks(N, 132, 1, 25.0) * 0.5
  dirt = T.fbm(N, 133, 2.4)
  crease = np.clip(T.streaks(N, 134, 1, 120.0) * 2.4 - 1.5, 0, 1)
  lum = 0.90 + 0.07 * (wv - 0.5) + 0.06 * (slub - 0.5) - 0.10 * np.clip(dirt - 0.5, 0, 1) - 0.05 * crease
  alb = np.stack([lum, lum * 0.992, lum * 0.975], -1)
  T.save_set("zones_canvas", alb, 0.5 + 0.4 * (wv - 0.5) + 0.3 * (slub - 0.5) - 0.3 * crease, 0.82 + 0.1 * dirt, 1.6)

  # ---- chalkboard ---------------------------------------------------------------------
  base = T.fbm(N, 141, 2.0)
  wipe = 0.6 * T.streaks(N, 142, 0, 45.0) + 0.4 * T.streaks(N, 143, 1, 18.0)
  dust = np.clip(wipe * 1.7 - 0.55, 0, 1) * (0.5 + 0.5 * T.fbm(N, 144, 1.6))
  speck = (T.fbm(N, 145, 0.2, lo=60, hi=160) > 0.83).astype(float)
  lum = 0.12 + 0.05 * base + 0.20 * dust + 0.08 * speck * dust
  alb = np.stack([lum * 0.96, lum * 1.03, lum * 1.0], -1)
  T.save_set("zones_chalkboard", alb, 0.5 + 0.2 * (base - 0.5) + 0.1 * speck, 0.78 + 0.15 * dust, 0.8)

  # ---- fibrous substrate ---------------------------------------------------------------
  f1 = T.streaks(N, 151, 0, 10.0); f2 = T.streaks(N, 152, 1, 10.0)
  f3 = T.fbm(N, 153, 0.6, lo=24, hi=140)
  clump = T.fbm(N, 154, 2.2)
  fib = 0.35 * f1 + 0.35 * f2 + 0.30 * f3
  lum = 0.62 + 0.42 * (fib - 0.5) + 0.22 * (clump - 0.5)
  pits = np.clip((T.fbm(N, 155, 0.5, lo=18, hi=60) - 0.72) * 6, 0, 1)
  lum = lum * (1 - 0.45 * pits)
  alb = np.stack([lum * 1.02, lum, lum * 0.94], -1)
  T.save_set("zones_substrate", alb, 0.5 + 0.9 * (fib - 0.5) - 0.5 * pits, 0.9, 2.6)

  # ---- five-bar tread plate ------------------------------------------------------------------
  nt = 8
  h = np.zeros((N, N))
  for (du, dv, ang) in ((0.0, 0.0, 0.0), (0.5, 0.5, np.pi / 2)):
    cu = ((u * nt + du) % 1.0) - 0.5
    cv = ((v * nt + dv) % 1.0) - 0.5
    a = cu * np.cos(ang) + cv * np.sin(ang)
    b = -cu * np.sin(ang) + cv * np.cos(ang)
    for off in (-0.18, -0.09, 0.0, 0.09, 0.18):
      h = np.maximum(h, np.clip(1.0 - ((a / 0.30) ** 2 + ((b - off) / 0.022) ** 2), 0, 1) ** 0.5)
  wear = T.fbm(N, 161, 2.2)
  br = T.streaks(N, 162, 0, 30.0)
  lum = 0.70 + 0.22 * h + 0.06 * (br - 0.5) - 0.14 * np.clip(wear - 0.5, 0, 1) * (1 - h)
  T.save_set("zones_tread_plate", _g(lum), h, 0.42 - 0.2 * h + 0.25 * wear, 2.4)

  # ---- shallow water with caustics -----------------------------------------------------------
  c1, c2, _ = T.voronoi(N, 6, 171, jitter=1.0)
  c3, c4, _ = T.voronoi(N, 11, 172, jitter=1.0)
  ca = np.clip(1.0 - (c2 - c1) * 3.2, 0, 1) ** 3 * 0.7 + np.clip(1.0 - (c4 - c3) * 3.2, 0, 1) ** 3 * 0.4
  ca = T.blur(ca, 1.0)
  deep = T.fbm(N, 173, 2.4)
  lum = 0.70 + 0.12 * (deep - 0.5)
  alb = np.stack([lum * 0.80 + 0.20 * ca, lum * 0.95 + 0.17 * ca, lum * 1.0 + 0.15 * ca], -1)
  rip = 0.6 * T.fbm(N, 174, 1.6, lo=4, hi=40) + 0.4 * (1 - np.clip(c1, 0, 1))
  T.save_set("zones_water", alb, rip, 0.08 + 0.06 * deep, 1.4)

  # ---- kraft cardboard -------------------------------------------------------------------------
  fl = 0.5 + 0.5 * np.sin(2 * np.pi * 40 * v)
  fibre = 0.6 * T.streaks(N, 181, 0, 14.0) + 0.4 * T.fbm(N, 182, 0.8, lo=20, hi=120)
  blot = T.fbm(N, 183, 2.4)
  lum = 0.88 + 0.05 * (fl - 0.5) + 0.14 * (fibre - 0.5) + 0.10 * (blot - 0.5)
  scuf = np.clip(T.streaks(N, 184, 0, 20.0) * 2.4 - 1.55, 0, 1) * (T.fbm(N, 185, 2.0) > 0.5)
  lum = lum + 0.10 * scuf
  alb = np.stack([lum, lum * 0.985, lum * 0.95], -1)
  T.save_set("zones_kraft", alb, 0.5 + 0.25 * (fl - 0.5) + 0.3 * (fibre - 0.5), 0.85, 1.2)

  potting_mix()
  vermiculite()
  return ["zones_leaf", "zones_wood", "zones_canvas", "zones_chalkboard", "zones_substrate", "zones_tread_plate",
          "zones_water", "zones_kraft", "zones_potting_mix", "zones_vermiculite"]


def potting_mix() -> None:
  """Fine seed-starting mix: light peat/coir crumbs with white perlite and a few dark bark flecks.
  Meant for a small tile (about 0.06 m), so each crumb reads as 1-2 mm."""
  crumb = T.fbm(N, 191, 0.25, lo=40, hi=N // 2)             # per-grain value noise
  d1, d2, cid = T.voronoi(N, 70, 192)                        # grain cells
  grain = T.per_id(cid, 193)
  edge = np.clip((d2 - d1) * 55.0, 0, 1)                     # dark gaps between crumbs
  clump = T.fbm(N, 194, 2.2)
  lum = 0.70 + 0.22 * (grain - 0.5) + 0.16 * (crumb - 0.5) + 0.10 * (clump - 0.5)
  lum = lum * (0.72 + 0.28 * edge)
  alb = np.stack([lum * 1.06, lum * 0.92, lum * 0.74], -1)   # light warm brown
  perl = T.spots(N, 420, 195, r=(0.004, 0.011), soft=0.35)   # perlite
  alb = alb * (1 - perl[..., None]) + np.array([0.93, 0.92, 0.88]) * perl[..., None]
  bark = T.spots(N, 260, 196, r=(0.004, 0.012), soft=0.3, squash=2.2)
  alb = alb * (1 - 0.75 * bark[..., None]) + np.array([0.16, 0.10, 0.06]) * 0.75 * bark[..., None]
  T.save_set("zones_potting_mix", alb, 0.5 + 0.5 * (grain - 0.5) * edge + 0.4 * perl - 0.2 * bark, 0.95, 3.0)


def vermiculite() -> None:
  """Fine vermiculite top-dressing: pale gold flakes with bright mica glints and a few darker flakes."""
  d1, d2, cid = T.voronoi(N, 60, 201)
  flake = T.per_id(cid, 202)
  edge = np.clip((d2 - d1) * 50.0, 0, 1)
  fine = T.fbm(N, 203, 0.25, lo=40, hi=N // 2)
  lum = 0.80 + 0.20 * (flake - 0.5) + 0.10 * (fine - 0.5)
  lum = lum * (0.80 + 0.20 * edge)
  alb = np.stack([lum * 1.04, lum * 0.93, lum * 0.70], -1)
  glint = T.spots(N, 300, 204, r=(0.003, 0.008), soft=0.3)
  alb = alb * (1 - 0.8 * glint[..., None]) + np.array([1.0, 0.98, 0.90]) * 0.8 * glint[..., None]
  dark = T.spots(N, 160, 205, r=(0.004, 0.010), soft=0.3)
  alb = alb * (1 - 0.55 * dark[..., None]) + np.array([0.45, 0.36, 0.22]) * 0.55 * dark[..., None]
  T.save_set("zones_vermiculite", alb, 0.5 + 0.5 * (flake - 0.5) * edge + 0.3 * glint, 0.8, 2.5)
