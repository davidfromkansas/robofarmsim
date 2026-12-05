"""Shared neutral texture sets. They are near-white so a material's rgba tints them to any colour."""
import numpy as np

import texlib as T

N = 512


def build() -> list[str]:
  # polished, lightly worn concrete (tint with rgba for coloured zone floors)
  h = 0.55 * T.fbm(N, 11, 2.4) + 0.3 * T.fbm(N, 12, 1.2, lo=12) + 0.15 * T.fbm(N, 13, 0.2, lo=60)
  d1, d2, _ = T.voronoi(N, 5, 14)
  cracks = np.clip(1.0 - (d2 - d1) * 28.0, 0, 1) * (T.fbm(N, 15, 2.0) > 0.62)
  alb = T.ramp(h, [(0, (0.80, 0.80, 0.79)), (0.5, (0.90, 0.90, 0.89)), (1, (0.98, 0.98, 0.97))]) * (1 - 0.35 * cracks[..., None])
  T.save_set("concrete", alb, h - 0.5 * cracks, 0.45 + 0.35 * h, 1.6)

  # brushed stainless / aluminium
  s = T.streaks(N, 21, 0, 60.0)
  f = T.fbm(N, 22, 2.0)
  alb = np.repeat((0.86 + 0.12 * s + 0.04 * (f - 0.5))[..., None], 3, -1)
  T.save_set("steel_brushed", alb, s, 0.28 + 0.2 * s + 0.1 * f, 1.0)

  # powder-coated / painted metal: orange peel, faint scuffs and edge grime
  peel = T.fbm(N, 31, 1.0, lo=24, hi=90)
  grime = T.fbm(N, 32, 2.6)
  scuff = np.clip(T.streaks(N, 33, 0, 14.0) * 2.2 - 1.45, 0, 1) * (T.fbm(N, 34, 2.0) > 0.55)
  alb = np.repeat((0.97 - 0.10 * np.clip(grime - 0.45, 0, 1) * 2 - 0.12 * scuff)[..., None], 3, -1)
  T.save_set("metal_painted", alb, 0.5 + 0.25 * (peel - 0.5) - 0.3 * scuff, 0.38 + 0.25 * grime + 0.3 * scuff, 1.2)

  # galvanised steel spangle
  d1, d2, cid = T.voronoi(N, 14, 41)
  sp = T.per_id(cid, 42)
  alb = np.repeat((0.80 + 0.16 * sp + 0.04 * T.fbm(N, 43, 1.0, lo=30))[..., None], 3, -1)
  T.save_set("galvanized", alb, sp, 0.35 + 0.25 * sp, 0.5)

  # moulded plastic: fine pebble grain
  g = T.fbm(N, 51, 0.4, lo=40, hi=140)
  w = T.fbm(N, 52, 2.4)
  alb = np.repeat((0.95 + 0.04 * (w - 0.5))[..., None], 3, -1)
  T.save_set("plastic_grain", alb, g, 0.5 + 0.15 * w, 1.4)

  # rubber / conveyor belting: fine diamond tread
  u, v = T.grid(N)
  tread = 0.5 + 0.5 * np.cos(2 * np.pi * 32 * (u + v)) * np.cos(2 * np.pi * 32 * (u - v))
  dust = T.fbm(N, 61, 2.2)
  alb = np.repeat((0.80 + 0.10 * tread + 0.12 * (dust - 0.5))[..., None], 3, -1)
  T.save_set("rubber_tread", alb, tread, 0.75 + 0.15 * dust, 1.5)
  return ["concrete", "steel_brushed", "metal_painted", "galvanized", "plastic_grain", "rubber_tread"]
