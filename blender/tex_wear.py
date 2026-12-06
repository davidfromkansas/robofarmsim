"""Wear, dirt and age for the main material families (real surfaces are never factory-new).

Every set stays near-white so a material's rgba still tints it. bl_core.mat() swaps the clean shared
sets for these (see bl_core.TEX_WEAR), so one module ages the whole campus:
  concrete -> wear_concrete     shell_resin   -> wear_resin      metal_painted -> wear_paint
  steel_brushed -> wear_stainless   plastic_grain -> wear_plastic   rubber_tread -> wear_rubber
plus wear_glass (dome glazing) and wear_crate (crates and trays), which materials name directly.
Roughness carries most of the story: polished traffic paths, dull dust, wet-looking spots.
"""
import numpy as np

import texlib as T

N = 512


def _g(a):
  return np.repeat(a[..., None], 3, -1)


def _tint(base, mask, colour, k=1.0):
  """Multiplies base (HxWx3) toward `colour` where mask is 1."""
  m = np.clip(mask * k, 0, 1)[..., None]
  return base * (1 - m) + base * np.asarray(colour, float) * m


def build() -> list[str]:
  # ---- floor concrete: traffic polish, tyre scuffs, stains with dried edges, dust, pitting, cracks ----------
  macro = T.fbm(N, 101, 2.8)
  h = 0.5 * T.fbm(N, 102, 2.3) + 0.3 * T.fbm(N, 103, 1.2, lo=12) + 0.2 * T.fbm(N, 104, 0.2, lo=60)
  d1, d2, _ = T.voronoi(N, 4, 105)
  cracks = np.clip(1.0 - (d2 - d1) * 30.0, 0, 1) * (T.fbm(N, 106, 2.0) > 0.60)
  pits = (T.fbm(N, 107, 0.0, lo=50) > 0.86).astype(float) * (T.fbm(N, 108, 2.0) > 0.45)
  tyres = T.blur(T.scratches(N, 7, 109, (0.4, 0.9), (6, 12), curve=0.5), 3.0) * (0.3 + 0.7 * T.fbm(N, 110, 1.4, lo=6))
  scuff = T.scratches(N, 70, 111, (0.02, 0.10), (1, 2))
  stain = T.warp(T.spots(N, 9, 112, (0.05, 0.14), 0.45, ring=0.22), 113, 0.03)
  oil = T.warp(T.spots(N, 5, 114, (0.02, 0.05), 0.7), 115, 0.02)
  dust = np.clip(T.fbm(N, 116, 2.6) * 1.6 - 0.55, 0, 1)
  alb = T.ramp(h, [(0, (0.76, 0.76, 0.75)), (0.5, (0.88, 0.88, 0.87)), (1, (0.97, 0.97, 0.96))])
  alb *= (0.90 + 0.14 * macro)[..., None]
  alb = _tint(alb, tyres, (0.55, 0.55, 0.56), 0.45)
  alb = _tint(alb, stain, (0.78, 0.74, 0.68))
  alb = _tint(alb, oil, (0.45, 0.43, 0.40))
  alb = _tint(alb, cracks, (0.5, 0.5, 0.5))
  alb = _tint(alb, pits, (0.6, 0.6, 0.6))
  alb = alb * (1 - 0.10 * scuff[..., None]) + 0.06 * dust[..., None]
  rough = 0.34 + 0.22 * h + 0.30 * dust + 0.18 * tyres - 0.22 * oil + 0.12 * stain + 0.3 * pits
  T.save_set("wear_concrete", alb, h - 0.5 * cracks - 0.6 * pits, rough, 1.6)

  # ---- resin zone floors: glossy with scuffs, dull worn lanes, tyre arcs, drip stains ------------------------
  macro = T.fbm(N, 121, 3.0)
  fine = T.fbm(N, 122, 0.6, lo=30, hi=120)
  lanes = np.clip(T.streaks(N, 123, 0, 30.0) * 1.8 - 0.75, 0, 1) * (0.4 + 0.6 * T.fbm(N, 124, 2.2))
  tyres = T.blur(T.scratches(N, 5, 125, (0.4, 0.9), (6, 11), curve=0.6), 3.0) * (0.3 + 0.7 * T.fbm(N, 120, 1.4, lo=6))
  scr = T.scratches(N, 140, 126, (0.01, 0.07), (1, 1.5))
  drips = T.warp(T.spots(N, 14, 127, (0.008, 0.03), 0.5, ring=0.3), 128, 0.01)
  dull = np.clip(T.fbm(N, 129, 2.4) * 1.7 - 0.6, 0, 1)
  alb = _g(0.90 + 0.07 * macro + 0.02 * (fine - 0.5))
  alb = _tint(alb, tyres, (0.60, 0.60, 0.61), 0.4)
  alb = _tint(alb, lanes, (0.86, 0.86, 0.85))
  alb = _tint(alb, drips, (0.80, 0.78, 0.74))
  alb = np.clip(alb + 0.07 * scr[..., None] + 0.03 * dull[..., None], 0, 1)
  rough = 0.16 + 0.34 * dull + 0.28 * lanes + 0.25 * scr + 0.2 * tyres + 0.15 * drips
  T.save_set("wear_resin", alb, 0.5 + 0.1 * (fine - 0.5) - 0.3 * scr, rough, 0.9)

  # ---- painted / powder-coated metal: orange peel, chips to dark primer, scratches, hand grime, drips -------
  peel = T.fbm(N, 131, 1.0, lo=24, hi=90)
  grime = np.clip(T.fbm(N, 132, 2.7) * 1.8 - 0.6, 0, 1)
  chips = T.warp(T.spots(N, 46, 133, (0.004, 0.02), 0.12), 134, 0.012) * (T.fbm(N, 135, 2.0) > 0.42)
  rim = np.clip(T.blur(chips, 1.6) * 2.2 - chips * 2.2, 0, 1)
  scr = T.scratches(N, 60, 136, (0.03, 0.22), (1, 1.6))
  drip = np.clip(T.streaks(N, 137, 1, 26.0) * 2.4 - 1.5, 0, 1) * (T.fbm(N, 138, 2.2) > 0.5)
  alb = _g(0.95 - 0.02 * (peel - 0.5))
  alb = _tint(alb, grime, (0.80, 0.76, 0.70), 0.7)
  alb = _tint(alb, drip, (0.78, 0.72, 0.64), 0.6)
  alb = _tint(alb, chips, (0.36, 0.33, 0.31))
  alb = np.clip(alb + 0.05 * rim[..., None] - 0.16 * scr[..., None], 0, 1)
  rough = 0.34 + 0.3 * grime + 0.35 * chips + 0.3 * scr + 0.15 * drip
  T.save_set("wear_paint", alb, 0.55 + 0.2 * (peel - 0.5) - 0.5 * chips - 0.3 * scr, rough, 1.3)

  # ---- stainless: brushed grain, wipe arcs, water spots with dried rings, fine random scratches -------------
  s = T.streaks(N, 141, 0, 60.0)
  wipe = T.blur(T.scratches(N, 12, 142, (0.4, 0.9), (14, 30), curve=1.6), 6.0)
  spotsm = T.spots(N, 60, 143, (0.006, 0.022), 0.5, ring=0.35)
  scr = T.scratches(N, 90, 144, (0.02, 0.18), (1, 1.2))
  film = np.clip(T.fbm(N, 145, 2.6) * 1.5 - 0.5, 0, 1)
  alb = _g(0.84 + 0.11 * s + 0.04 * wipe - 0.05 * film)
  alb = _tint(alb, spotsm, (0.90, 0.90, 0.88), 0.8)
  alb = np.clip(alb + 0.08 * scr[..., None], 0, 1)
  rough = 0.22 + 0.16 * s + 0.22 * film + 0.3 * spotsm + 0.2 * scr - 0.08 * wipe
  T.save_set("wear_stainless", alb, s - 0.2 * scr, rough, 1.0)

  # ---- moulded plastic: grain, pale scuffs, UV fade, dirt collecting in the grain ---------------------------
  g = T.fbm(N, 151, 0.4, lo=40, hi=140)
  fade = T.fbm(N, 152, 2.8)
  scuff = T.blur(T.scratches(N, 55, 153, (0.03, 0.16), (1.5, 4)), 0.8)
  dirt = np.clip(T.fbm(N, 154, 2.2) * 1.9 - 0.75, 0, 1) * (0.5 + 0.5 * (g < 0.45))
  alb = _g(0.84 + 0.07 * fade)
  alb = _tint(alb, dirt, (0.74, 0.69, 0.62), 0.5)
  alb = np.clip(alb + 0.13 * scuff[..., None], 0, 1)
  rough = 0.46 + 0.14 * fade + 0.25 * scuff + 0.2 * dirt
  T.save_set("wear_plastic", alb, g - 0.3 * scuff, rough, 1.4)

  # ---- rubber / belting: tread, pale dust, shiny worn bands along the running direction ---------------------
  u, v = T.grid(N)
  tread = 0.5 + 0.5 * np.cos(2 * np.pi * 32 * (u + v)) * np.cos(2 * np.pi * 32 * (u - v))
  band = np.clip(T.streaks(N, 161, 0, 80.0) * 2.0 - 0.9, 0, 1)
  dust = np.clip(T.fbm(N, 162, 2.3) * 1.7 - 0.5, 0, 1)
  nick = T.spots(N, 30, 163, (0.004, 0.012), 0.3)
  alb = _g(0.66 + 0.10 * tread * (1 - 0.7 * band) - 0.10 * band)
  alb = np.clip(alb + (0.26 * dust * (0.6 + 0.4 * (1 - tread)))[..., None], 0, 1)
  alb = _tint(alb, nick, (0.5, 0.5, 0.5))
  rough = 0.78 + 0.15 * dust - 0.45 * band
  T.save_set("wear_rubber", alb, tread * (1 - 0.8 * band) - 0.4 * nick, rough, 1.5)

  # ---- glass: dust film, wiped arcs, finger smudges, water streaks running down (v is up on walls) ----------
  filmg = T.fbm(N, 171, 2.6)
  streak = np.clip(T.streaks(N, 172, 1, 40.0) * 2.2 - 1.05, 0, 1) * (0.4 + 0.6 * T.fbm(N, 173, 2.0))
  smudge = T.warp(T.spots(N, 22, 174, (0.02, 0.06), 0.9), 175, 0.02)
  speck = (T.fbm(N, 176, 0.0, lo=70) > 0.9).astype(float)
  wipe = T.blur(T.scratches(N, 8, 177, (0.5, 0.9), (20, 40), curve=1.8), 8.0)
  alb = np.ones((N, N, 3)) * (0.93 + 0.07 * wipe[..., None])
  alb = _tint(alb, np.clip(filmg * 1.3 - 0.3, 0, 1), (0.86, 0.85, 0.80), 0.7)
  alb = _tint(alb, streak, (0.80, 0.80, 0.77), 0.8)
  alb = _tint(alb, smudge, (0.88, 0.88, 0.86), 0.6)
  alb = _tint(alb, speck, (0.7, 0.68, 0.62), 0.6)
  rough = 0.04 + 0.25 * np.clip(filmg * 1.3 - 0.3, 0, 1) + 0.3 * streak + 0.25 * smudge + 0.3 * speck - 0.03 * wipe
  T.save_set("wear_glass", alb, 0.5 + 0.05 * speck, rough, 0.4)

  # ---- crates and trays: scuffed plastic, soil residue, torn label remnants, scraped rims --------------------
  g = T.fbm(N, 181, 0.4, lo=40, hi=140)
  soil = np.clip(T.fbm(N, 182, 1.6, lo=3) * 2.2 - 1.0, 0, 1) * (0.55 + 0.45 * T.fbm(N, 183, 0.3, lo=40))
  scrape = T.scratches(N, 80, 184, (0.05, 0.3), (1, 3), angle=0.0, spread=24.0)
  mask, tid = T.tiles(N, 3, 4, 0.5)
  lab = (mask > 0.55) * (T.per_id(tid, 185) > 0.72)
  torn = T.warp(lab.astype(float), 186, 0.015) * (T.fbm(N, 187, 1.2, lo=8) > 0.36)
  alb = _g(0.80 + 0.05 * T.fbm(N, 188, 2.6))
  alb = np.clip(alb + 0.14 * scrape[..., None], 0, 1)
  alb = alb * (1 - torn[..., None]) + torn[..., None] * T.ramp(T.fbm(N, 189, 1.0, lo=10), [(0, (0.90, 0.88, 0.80)), (1, (1.0, 0.99, 0.94))])
  alb = _tint(alb, soil, (0.52, 0.40, 0.28), 0.85)
  rough = 0.48 + 0.3 * soil + 0.25 * scrape + 0.25 * torn
  T.save_set("wear_crate", alb, g * 0.5 + 0.3 * soil + 0.2 * torn - 0.3 * scrape, rough, 1.4)
  return ["wear_concrete", "wear_resin", "wear_paint", "wear_stainless", "wear_plastic", "wear_rubber", "wear_glass",
          "wear_crate"]
