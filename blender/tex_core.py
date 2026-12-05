"""Texture sets for the robotics-core furniture (benches, conveyors, pedestals, enclosures).

All five sets are neutral (r == g == b) and near-white so a material's rgba tints them; the
station vision masks in vision.py key on hue, so nothing here may carry colour.
"""
import numpy as np

import texlib as T

N = 512


def _grey(a):
  return np.repeat(np.clip(a, 0, 1)[..., None], 3, -1)


def build() -> list[str]:
  u, v = T.grid(N)

  # -- brushed stainless (lab benches, trim, pedestal plates): long grain, wipe marks, hairline scratches
  grain = 0.6 * T.streaks(N, 701, 0, 90.0) + 0.4 * T.streaks(N, 702, 0, 22.0)
  wipe = T.fbm(N, 703, 2.8)                                  # broad cleaning smears
  scr = np.clip(T.streaks(N, 704, 1, 30.0) * 3.0 - 2.3, 0, 1) * (T.fbm(N, 705, 2.0) > 0.5)
  scr += np.clip(T.streaks(N, 706, 0, 50.0) * 3.2 - 2.5, 0, 1)
  spots = np.clip(T.fbm(N, 707, 1.2, lo=10, hi=50) * 2.6 - 1.75, 0, 1)   # dried water spots
  alb = 0.84 + 0.13 * grain + 0.05 * (wipe - 0.5) + 0.07 * scr - 0.05 * spots
  T.save_set("core_stainless", _grey(alb), grain * 0.7 + 0.3 * scr, 0.26 + 0.22 * grain + 0.18 * wipe + 0.2 * spots, 1.2)

  # -- powder coat (enclosures, pedestal columns): orange peel, vertical grime runs, sparse chips to primer
  peel = T.fbm(N, 711, 0.8, lo=28, hi=110)
  runs = T.streaks(N, 712, 1, 26.0)                           # streaks run along v (down the panel)
  grime = np.clip(runs * 1.6 - 0.75, 0, 1) * T.fbm(N, 713, 2.4)
  d1, _, cid = T.voronoi(N, 26, 714)
  chips = (d1 < 0.05 + 0.10 * T.per_id(cid, 718)) * (T.per_id(cid, 715) > 0.985) * (T.fbm(N, 719, 1.0, lo=20) > 0.45)
  chips = np.clip(T.blur(chips.astype(float), 0.0014) * 1.6, 0, 1)
  scuff = np.clip(T.streaks(N, 716, 0, 16.0) * 2.4 - 1.7, 0, 1) * (T.fbm(N, 717, 2.0) > 0.6)
  alb = 0.965 - 0.13 * grime - 0.16 * chips - 0.08 * scuff + 0.02 * (peel - 0.5)
  T.save_set("core_powdercoat", _grey(alb), 0.5 + 0.3 * (peel - 0.5) - 0.4 * chips - 0.2 * scuff,
             0.42 + 0.2 * grime + 0.3 * chips + 0.2 * scuff, 1.4)

  # -- anodised aluminium extrusion (conveyor rails, LED housings): die lines, matte bloom, handling rubs
  die = 0.7 * T.streaks(N, 721, 0, 160.0) + 0.3 * T.streaks(N, 722, 0, 60.0)
  bloom = T.fbm(N, 723, 2.6)
  rub = np.clip(T.fbm(N, 724, 2.2, lo=3) * 2.4 - 1.5, 0, 1) * T.streaks(N, 725, 0, 12.0)
  alb = 0.86 + 0.09 * die + 0.06 * (bloom - 0.5) + 0.10 * rub
  T.save_set("core_alu", _grey(alb), die, 0.48 + 0.14 * bloom - 0.2 * rub, 0.9)

  # -- phenolic / epoxy resin worktop: fine dense speckle, faint wipe haze and hairline scratches
  # (kept within a few percent of white so tinted bench tops keep their brightness for the cameras)
  speck = T.fbm(N, 731, 0.2, lo=60, hi=220)
  haze = T.fbm(N, 732, 2.6)
  hair = np.clip(T.streaks(N, 733, 0, 36.0) * 3.0 - 2.35, 0, 1) + np.clip(T.streaks(N, 734, 1, 36.0) * 3.0 - 2.4, 0, 1)
  alb = 0.988 + 0.022 * (speck - 0.5) + 0.012 * (haze - 0.5) - 0.02 * hair
  T.save_set("core_phenolic", _grey(alb), 0.5 + 0.15 * (speck - 0.5) - 0.3 * hair, 0.34 + 0.12 * haze + 0.25 * hair, 0.6)

  # -- perforated sheet (under-shelves, cable trays, guards): staggered round holes, 16 x 16 per tile
  k = 16
  row = np.floor(v * k)
  fu = (u * k + 0.5 * (row % 2)) % 1.0 - 0.5
  fv = (v * k) % 1.0 - 0.5
  d = np.hypot(fu, fv)
  hole = np.clip((0.30 - d) / 0.05, 0, 1)
  wear = T.fbm(N, 741, 2.4)
  sp = T.streaks(N, 742, 0, 40.0)
  alb = (0.90 + 0.06 * sp + 0.05 * (wear - 0.5)) * (1 - 0.86 * hole)
  T.save_set("core_perf", _grey(alb), 0.6 * (1 - hole) + 0.1 * sp, 0.4 + 0.2 * wear + 0.4 * hole, 2.0)
  return ["core_stainless", "core_powdercoat", "core_alu", "core_phenolic", "core_perf"]
