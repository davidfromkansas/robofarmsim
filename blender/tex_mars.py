"""Texture sets of the Martian exterior.  python blender/build_textures.py tex_mars

mars_regolith  rusty iron-oxide ground: fines, pebbles, dark basalt grit, wind-blown dust drifts
mars_sand      dune sand with wind ripples (darker basaltic sand under bright dust)
mars_dune      open sand plain of the real-terrain valley floor (big 12 m tile)
mars_rock      vesicular basalt with a red dust coat settled in the pits
mars_pad       sintered-regolith landing / yard pavers (hex tiles printed from local soil)
mars_track     graded rover track: compacted fines with tread prints
solar_cell     monocrystalline cell grid (6 x 10 cells per tile; tile = one module, used with mesh UVs)
"""
import numpy as np

import texlib as T

N = 512

RUST_STOPS = [(0.0, (0.30, 0.14, 0.08)), (0.35, (0.55, 0.27, 0.14)), (0.65, (0.72, 0.40, 0.22)),
              (0.88, (0.82, 0.55, 0.34)), (1.0, (0.90, 0.68, 0.48))]


def _pebbles(seed: int, cells: int, frac: float):
  d1, d2, cid = T.voronoi(N, cells, seed, jitter=1.0)
  keep = T.per_id(cid, seed + 1) < frac
  size = 0.18 + 0.22 * T.per_id(cid, seed + 2)
  dome = np.clip(1.0 - d1 / size, 0, 1) * keep
  return dome, T.per_id(cid, seed + 3)


def _regolith() -> None:
  base = 0.55 * T.fbm(N, 401, 2.4) + 0.30 * T.fbm(N, 402, 1.6, lo=6) + 0.15 * T.fbm(N, 403, 0.6, lo=40)
  drift = np.clip(T.warp(T.streaks(N, 404, 0, 26.0), 405, 0.03) * 2.4 - 1.1, 0, 1)
  p1, t1 = _pebbles(406, 40, 0.22)
  p2, t2 = _pebbles(407, 90, 0.30)
  grit = (T.fbm(N, 408, 0.2, lo=90) > 0.68).astype(float)
  t = np.clip(0.30 + 0.55 * (base - 0.5) + 0.42 + 0.18 * drift - 0.10 * grit, 0, 1)
  alb = T.ramp(t, RUST_STOPS)
  peb = np.clip(p1 + 0.7 * p2, 0, 1)
  rock_col = T.ramp(np.clip(0.15 + 0.5 * (t1 * 0.6 + t2 * 0.4), 0, 1), [(0, (0.16, 0.11, 0.09)), (0.5, (0.36, 0.22, 0.15)),
                                                                        (1, (0.58, 0.40, 0.28))])
  lit = np.clip(np.gradient(peb, axis=0) * -6.0, -0.3, 0.3)[..., None]
  alb = alb * (1 - (peb > 0.02)[..., None] * 0.9) + rock_col * (peb > 0.02)[..., None] * 0.9 + lit * 0.25
  h = 0.35 * base + 0.6 * np.sqrt(peb) + 0.05 * grit
  T.save_set("mars_regolith", alb, T.blur(h, 0.6), 0.88 - 0.1 * peb, 2.6)


def _sand() -> None:
  u, v = T.grid(N)
  wob = T.fbm(N, 411, 2.6)
  ripple = 0.5 + 0.5 * np.sin(2 * np.pi * (v * 22 + 1.4 * wob + 0.4 * T.fbm(N, 412, 1.8, lo=3)))
  ripple = ripple ** 1.6
  base = T.fbm(N, 413, 2.2)
  dark = np.clip(T.fbm(N, 414, 2.0, lo=2) * 2.2 - 1.15, 0, 1)        # basaltic sand showing through
  t = np.clip(0.52 + 0.30 * (base - 0.5) + 0.16 * ripple - 0.35 * dark, 0, 1)
  alb = T.ramp(t, RUST_STOPS) * (1 - 0.35 * dark[..., None]) + np.array([0.20, 0.14, 0.12]) * 0.35 * dark[..., None]
  T.save_set("mars_sand", alb, 0.7 * ripple + 0.3 * base, 0.92, 1.8)


def _dune() -> None:
  """Open sand plain (tile ~12 m, 2048 px): the warm orange floor of the valley. Fine wind ripples, soft light /
  dark drifts and a thin scatter of dark pebbles, so it stays sharp underfoot and does not visibly repeat."""
  n = 2048
  u, v = T.grid(n)
  wob = T.fbm(n, 431, 2.8)
  drift = T.fbm(n, 432, 3.0)
  rip = 0.5 + 0.5 * np.sin(2 * np.pi * (v * 110 + 5.0 * wob + 0.8 * T.fbm(n, 433, 2.0, lo=4)))
  rip = rip ** 1.5 * np.clip(0.35 + 1.3 * T.fbm(n, 434, 2.6), 0, 1)        # ripples fade in and out
  grain = T.fbm(n, 435, 0.4, lo=200)
  d1, d2, cid = T.voronoi(n, 150, 436, jitter=1.0)
  peb = np.clip(1.0 - d1 / (0.10 + 0.16 * T.per_id(cid, 437)), 0, 1) * (T.per_id(cid, 438) < 0.10)
  t = np.clip(0.60 + 0.13 * (drift - 0.5) + 0.10 * rip + 0.10 * (grain - 0.5), 0, 1)
  alb = T.ramp(t, [(0.0, (0.46, 0.22, 0.11)), (0.4, (0.70, 0.38, 0.19)), (0.7, (0.84, 0.50, 0.27)), (1.0, (0.95, 0.68, 0.42))])
  pc = T.ramp(T.per_id(cid, 439), [(0, (0.20, 0.13, 0.10)), (1, (0.50, 0.31, 0.21))])
  m = (peb > 0.05)[..., None]
  alb = alb * (1 - m) + pc * m * (0.75 + 0.5 * peb[..., None])
  T.save_set("mars_dune", alb, 0.45 * rip + 0.25 * drift + 0.7 * np.sqrt(peb) + 0.05 * grain, 0.93, 2.2)


def _rock() -> None:
  base = 0.6 * T.fbm(N, 421, 2.2) + 0.4 * T.fbm(N, 422, 1.4, lo=8)
  ves = T.spots(N, 260, 423, r=(0.004, 0.016), soft=0.4)
  layer = 0.5 + 0.5 * np.sin(2 * np.pi * (T.grid(N)[1] * 7 + 0.8 * T.fbm(N, 424, 2.4)))
  cracks_d1, cracks_d2, _ = T.voronoi(N, 6, 425)
  crack = np.clip(1.0 - (cracks_d2 - cracks_d1) * 30.0, 0, 1)
  dust = np.clip(T.fbm(N, 426, 2.0) * 1.8 - 0.55, 0, 1)
  t = np.clip(0.22 + 0.35 * (base - 0.5) + 0.10 * layer - 0.25 * crack, 0, 1)
  rockc = T.ramp(t, [(0, (0.22, 0.15, 0.12)), (0.4, (0.42, 0.29, 0.22)), (1, (0.62, 0.45, 0.34))])
  dustc = T.ramp(np.clip(0.55 + 0.3 * (base - 0.5), 0, 1), RUST_STOPS)
  m = np.clip(0.25 + 0.5 * dust + 0.6 * ves, 0, 1)[..., None]                   # dust settles in the vesicles
  alb = rockc * (1 - m) + dustc * m
  T.save_set("mars_rock", alb, 0.6 * base + 0.2 * layer - 0.5 * ves - 0.4 * crack, 0.8 - 0.15 * (1 - dust), 3.2)


def _pad() -> None:
  """Sintered-regolith pavers printed from local soil by the habitat's construction bots (4 x 4 per tile)."""
  mask, tid = T.tiles(N, 4, 4, gap=0.03, stagger=0.5)
  tone = T.per_id(tid, 431)
  grain = 0.6 * T.fbm(N, 432, 2.0) + 0.4 * T.fbm(N, 433, 0.5, lo=40)
  layers = 0.5 + 0.5 * np.sin(2 * np.pi * T.grid(N)[1] * 64)            # print-layer lines
  dust = np.clip(T.fbm(N, 434, 2.4) * 1.9 - 0.7, 0, 1)
  t = np.clip(0.46 + 0.12 * (tone - 0.5) + 0.12 * (grain - 0.5) + 0.03 * layers + 0.14 * dust, 0, 1)
  alb = T.ramp(t, RUST_STOPS) * 0.9 + 0.05
  alb = alb * (0.40 + 0.60 * mask[..., None])
  T.save_set("mars_pad", alb, 0.7 * mask + 0.2 * grain + 0.1 * layers, 0.8 + 0.1 * (1 - mask), 2.2)


def _track() -> None:
  u, v = T.grid(N)
  base = 0.6 * T.fbm(N, 441, 2.2) + 0.4 * T.fbm(N, 442, 0.6, lo=30)
  lane = np.exp(-((((u * 2) % 1.0) - 0.5) / 0.16) ** 2)                 # two wheel ruts per tile across u
  tread = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * (v * 24 + 6 * np.abs(((u * 2) % 1.0) - 0.5))))
  prints = lane * tread
  t = np.clip(0.50 + 0.25 * (base - 0.5) - 0.12 * lane + 0.06 * prints, 0, 1)
  alb = T.ramp(t, RUST_STOPS)
  T.save_set("mars_track", alb, 0.5 * base - 0.4 * lane + 0.2 * prints, 0.9, 2.0)


def _solar() -> None:
  """One PV module per tile: 6 x 10 mono cells with chamfered corners, busbars, white backsheet gaps."""
  u, v = T.grid(N)
  cu = (u * 6) % 1.0; cv = (v * 10) % 1.0
  gap = (np.minimum(cu, 1 - cu) < 0.025) | (np.minimum(cv, 1 - cv) < 0.04)
  cham = (np.minimum(cu, 1 - cu) + np.minimum(cv, 1 - cv) * 0.6) < 0.06
  bus = np.zeros_like(u, dtype=bool)
  for b in (0.2, 0.4, 0.6, 0.8):
    bus |= np.abs(cu - b) < 0.006
  finger = (np.abs(((cv * 40) % 1.0) - 0.5) < 0.04)
  sheen = 0.5 + 0.5 * T.fbm(N, 451, 2.6)
  cell = np.array([0.05, 0.07, 0.16]) + 0.05 * sheen[..., None] * np.array([0.4, 0.6, 1.0])
  alb = np.where((gap | cham)[..., None], np.array([0.82, 0.83, 0.86]), cell)
  alb = np.where((bus & ~gap)[..., None], np.array([0.62, 0.63, 0.66]), alb)
  alb = np.where((finger & ~gap & ~bus)[..., None], alb * 1.25 + 0.02, alb)
  dust = np.clip(T.fbm(N, 452, 2.0) * 1.6 - 0.85, 0, 1)[..., None] * 0.35   # light Martian dust film
  alb = alb * (1 - dust) + np.array([0.70, 0.46, 0.30]) * dust
  T.save_set("solar_cell", alb, 0.5 - 0.3 * gap, np.where(gap, 0.6, 0.12) + 0.3 * dust[..., 0], 1.0)


def build() -> list[str]:
  _regolith(); _sand(); _dune(); _rock(); _pad(); _track(); _solar()
  return ["mars_regolith", "mars_sand", "mars_dune", "mars_rock", "mars_pad", "mars_track", "solar_cell"]
