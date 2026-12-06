"""Texture sets for the zone fleet machines (fleet.py / build_fleet_pack.py). All 512 px, seamless.

  fleet_carbon  2x2 twill carbon fibre (drone arms, guards, sensor masts)
  fleet_hazard  worn yellow / black safety chevrons (bumpers, end stops, guards)
  fleet_roller  zinc-plated conveyor roller tube with handling scuffs (isotropic: it is box-projected on a cylinder)
  fleet_maple   oiled maple butcher block (Harvest Hall arrivals deck, display tiers)
  fleet_perf    perforated steel sheet (vents, trays, drip pans)
  fleet_tread   aluminium five-bar tread plate (cart decks, shuttle bogies)
  fleet_paint   clean two-pack machine enamel: faint orange peel, light handling scuffs (tint with rgba)
"""
import numpy as np

import texlib as T

N = 512


def build() -> list[str]:
  u, v = T.grid(N)

  # ---- carbon fibre, 2x2 twill ------------------------------------------------
  tows = 32
  fu, fv = u * tows, v * tows
  i, j = np.floor(fu).astype(int), np.floor(fv).astype(int)
  over = ((i + j) % 4) < 2                       # warp tow on top
  cu = 0.5 - 0.5 * np.cos(2 * np.pi * (fu - i))  # crown across a warp tow
  cv = 0.5 - 0.5 * np.cos(2 * np.pi * (fv - j))
  fib_w = 0.5 + 0.5 * np.cos(2 * np.pi * u * tows * 7)   # individual fibres
  fib_f = 0.5 + 0.5 * np.cos(2 * np.pi * v * tows * 7)
  h = np.where(over, cu ** 0.5, cv ** 0.5)
  sheen = np.where(over, 0.55 + 0.45 * fib_w, 0.25 + 0.3 * fib_f) * (0.35 + 0.65 * h)
  dust = T.fbm(N, 701, 2.2)
  g = 0.10 + 0.34 * sheen + 0.05 * (dust - 0.5)
  alb = np.stack([g * 0.96, g * 0.98, g * 1.04], -1)
  T.save_set("fleet_carbon", alb, 0.6 * h + 0.1 * np.where(over, fib_w, fib_f), 0.22 + 0.25 * (1 - h) + 0.1 * dust, 1.4)

  # ---- hazard chevrons -----------------------------------------------------------
  s = (u + v) * 4.0
  fs = s - np.floor(s)
  band = np.clip((np.abs(fs - 0.5) - 0.25) * 60.0 + 0.5, 0, 1)        # 1 = yellow, 0 = black (anti-aliased)
  grime = T.fbm(N, 711, 2.4)
  scr = np.clip(T.streaks(N, 712, 0, 18.0) * 2.4 - 1.5, 0, 1) * (T.fbm(N, 713, 2.0) > 0.5)
  chip = (T.fbm(N, 714, 1.6, lo=6) > 0.73).astype(float)
  yel = np.array([0.98, 0.76, 0.08]); blk = np.array([0.07, 0.07, 0.08])
  alb = band[..., None] * yel + (1 - band[..., None]) * blk
  alb = alb * (1 - 0.22 * np.clip(grime - 0.4, 0, 1)[..., None] * 2)
  alb = alb * (1 - 0.5 * chip[..., None]) + 0.5 * chip[..., None] * np.array([0.55, 0.57, 0.6])
  alb = alb * (1 - 0.35 * scr[..., None]) + 0.35 * scr[..., None] * 0.6
  T.save_set("fleet_hazard", alb, 0.5 + 0.08 * band - 0.35 * chip - 0.25 * scr, 0.42 + 0.3 * grime + 0.2 * chip, 1.2)

  # ---- conveyor roller tube ---------------------------------------------------------
  base = 0.6 * T.fbm(N, 721, 2.2) + 0.4 * T.fbm(N, 722, 1.2, lo=10)
  d1, d2, cid = T.voronoi(N, 9, 723)
  patch = np.clip(1.0 - d1 * 2.4, 0, 1) * (T.per_id(cid, 724) > 0.45)
  patch = T.blur(patch, 0.03) * 2.0 * T.fbm(N, 726, 2.0)
  speck = (T.fbm(N, 725, 0.6, lo=30, hi=120) > 0.70).astype(float)
  g = 0.90 + 0.10 * (base - 0.5) - 0.07 * patch - 0.02 * speck
  alb = np.stack([g * 0.98, g, g * 1.03], -1)
  T.save_set("fleet_roller", alb, 0.5 + 0.2 * (base - 0.5) - 0.15 * patch, 0.25 + 0.2 * base + 0.4 * patch, 0.8)

  # ---- maple butcher block --------------------------------------------------------------
  mask, tid = T.tiles(N, 2, 8, gap=0.02, stagger=0.5)
  tone = T.per_id(tid, 731)
  grain = T.streaks(N, 732, 0, 70.0)
  fine = T.streaks(N, 733, 0, 25.0)
  fig = T.fbm(N, 734, 2.6)
  t = np.clip(0.25 + 0.45 * tone + 0.35 * (grain - 0.5) + 0.2 * (fine - 0.5) + 0.2 * (fig - 0.5), 0, 1)
  alb = T.ramp(t, [(0, (0.66, 0.46, 0.27)), (0.5, (0.83, 0.64, 0.42)), (1, (0.94, 0.80, 0.58))])
  alb = alb * (0.80 + 0.20 * mask[..., None])
  T.save_set("fleet_maple", alb, 0.5 * mask + 0.25 * grain + 0.1 * fine, 0.42 + 0.2 * grain + 0.2 * (1 - mask), 1.3)

  # ---- perforated sheet -------------------------------------------------------------------
  nx, ny = 16, 16
  row = np.floor(v * ny)
  uu = u * nx + 0.5 * (row % 2)
  du = uu - np.floor(uu) - 0.5
  dv = v * ny - row - 0.5
  r = np.hypot(du, dv)
  hole = np.clip((0.31 - r) * 22.0, 0, 1)
  wear = T.fbm(N, 741, 2.2)
  g = (0.90 + 0.08 * (wear - 0.5)) * (1 - 0.90 * hole) * (1 - 0.10 * np.clip((0.40 - r) * 10, 0, 1))
  alb = np.repeat(g[..., None], 3, -1)
  T.save_set("fleet_perf", alb, 0.6 - 0.6 * hole, 0.35 + 0.2 * wear + 0.4 * hole, 2.0)

  # ---- five-bar aluminium tread plate ----------------------------------------------------------
  cells = 8
  cu_, cv_ = u * cells, v * cells
  ci, cj = np.floor(cu_).astype(int), np.floor(cv_).astype(int)
  lu, lv = cu_ - ci - 0.5, cv_ - cj - 0.5
  horiz = ((ci + cj) % 2) == 0
  a = np.where(horiz, lu, lv); b = np.where(horiz, lv, lu)       # a = along bars, b = across bars
  bars = np.zeros((N, N))
  for off in (-0.32, -0.16, 0.0, 0.16, 0.32):
    bars = np.maximum(bars, np.clip(1.0 - np.abs(b - off) / 0.045, 0, 1) * np.clip((0.36 - np.abs(a)) / 0.08, 0, 1))
  bars = np.clip(bars * 1.6, 0, 1)
  wear = T.fbm(N, 751, 2.3)
  brush = T.streaks(N, 752, 0, 40.0)
  g = 0.80 + 0.06 * (brush - 0.5) + 0.14 * bars - 0.12 * np.clip(wear - 0.5, 0, 1) * (1 - bars)
  alb = np.stack([g * 0.99, g, g * 1.02], -1)
  T.save_set("fleet_tread", alb, bars, 0.42 - 0.2 * bars + 0.25 * wear, 2.2)
  # ---- machine enamel (neutral, near white) ----------------------------------------------------
  peel = T.fbm(N, 761, 1.0, lo=28, hi=110)
  cloud = T.fbm(N, 762, 2.8)
  scuff = np.clip(T.streaks(N, 763, 0, 10.0) * 2.6 - 1.75, 0, 1) * (T.fbm(N, 764, 2.2) > 0.6)
  dustm = np.clip(T.fbm(N, 765, 2.0, lo=3) - 0.62, 0, 1) * 2.0
  g = 0.975 - 0.030 * (cloud - 0.5) - 0.05 * scuff - 0.035 * dustm
  alb = np.stack([g, g, g * 0.995], -1)
  T.save_set("fleet_paint", alb, 0.5 + 0.22 * (peel - 0.5) - 0.2 * scuff, 0.30 + 0.12 * cloud + 0.3 * scuff + 0.2 * dustm, 0.9)
  return ["fleet_paint", "fleet_carbon", "fleet_hazard", "fleet_roller", "fleet_maple", "fleet_perf", "fleet_tread"]
