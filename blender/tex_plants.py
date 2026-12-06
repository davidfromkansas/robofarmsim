"""Leaf and fruit atlases for the living plants (blender/bl_plants.py).

Unlike the tileable sets, these are atlases addressed by authored mesh UVs (bl_core.mat(uv="mesh")):
each 512 px set holds 4 x 2 cells; a cell is one whole leaf (u across the blade, v from base to tip) or
one fruit skin (u around, v from blossom end to stem). A plant picks a random cell per leaf, so colour,
veining, yellowing and blemishes differ from leaf to leaf inside one draw call.
"""
import numpy as np

import texlib as T

N = 512
COLS, ROWS = 4, 2
CW, CH = N // COLS, N // ROWS            # 128 x 256 px per cell


def _noise(seed: int, beta: float = 2.0, lo: float = 1.0, hi=None) -> np.ndarray:
  return T.fbm(256, seed, beta, lo, hi)[:CH, :CW]


def _grid():
  x = (np.arange(CW) + 0.5) / CW * 2.0 - 1.0          # -1 .. 1 across the blade
  y = 1.0 - (np.arange(CH) + 0.5) / CH                # image row 0 = tip (v = 1), last row = base (v = 0)
  return np.meshgrid(x, y)


def _veins(x, y, n_side: float, slope: float, seed: int, palmate: bool = False):
  """Returns (midrib, side veins, fine net) masks in [0, 1]."""
  ax = np.abs(x)
  mid = np.exp(-(ax / (0.035 + 0.075 * (1 - y) ** 1.5)) ** 2)
  if palmate:        # veins fan out from the base (cucumber, strawberry-ish)
    ang = np.arctan2(ax, y + 0.06)
    q = ang / 1.45 * n_side
    r = np.hypot(ax, y)
    side = np.exp(-(np.abs(q - np.round(q)) / (0.07 + 0.10 * r)) ** 2) * (ax > 0.02)
  else:              # pinnate: side veins leave the midrib and sweep towards the tip
    wob = 0.04 * (_noise(seed + 7, 2.2) - 0.5)
    q = (y - slope * ax ** 0.85 + wob) * n_side
    side = np.exp(-(np.abs(q - np.round(q)) / (0.11 - 0.05 * ax)) ** 2) * np.clip(1.15 - ax, 0, 1)
  d1, d2, _ = T.voronoi(256, 22, seed + 3)
  net = np.clip(1.0 - (d2 - d1)[:CH, :CW] * 7.0, 0, 1) * 0.6
  return mid, side, net


def _leaf(seed: int, blade_lo, blade_hi, rib, *, n_side=7.0, slope=0.55, palmate=False, base_pale=0.0, edge=None,
          edge_w=0.25, yellow=0.0, burn=0.0, spots=0.0, blister=0.5, gloss=0.5, mottle=None):
  """One leaf cell. Returns (albedo HxWx3, height HxW, roughness HxW)."""
  x, y = _grid()
  ax = np.abs(x)
  mid, side, net = _veins(x, y, n_side, slope, seed, palmate)
  big = _noise(seed, 2.4)
  fine = _noise(seed + 1, 1.0, lo=10)
  # blade colour: darker between veins, lighter along them, variation patch to patch
  t = np.clip(0.55 * big + 0.3 * fine + 0.25 * y - 0.1, 0, 1)
  col = T.ramp(t, [(0.0, blade_lo), (1.0, blade_hi)])
  if mottle is not None:              # second pigment in patches (red lettuces, turning leaves)
    m = np.clip((_noise(seed + 2, 2.0) - 0.42) * 3.0 + 0.9 * ax + 0.5 * y - 0.45, 0, 1)[..., None]
    col = col * (1 - m) + np.asarray(mottle) * m * (0.8 + 0.4 * fine[..., None])
  if base_pale > 0:                   # pale, almost white leaf base and petiole
    pale = (np.clip(1.0 - y / 0.45, 0, 1) ** 1.3 * np.clip(1.2 - ax, 0, 1) * base_pale)[..., None]
    col = col * (1 - pale) + np.asarray(rib) * pale
  if edge is not None:                # margin colour (wine edge, lighter frill)
    e = (np.clip((ax - (1 - edge_w)) / edge_w, 0, 1) ** 1.5 * (0.6 + 0.8 * big))[..., None]
    col = col * (1 - np.clip(e, 0, 1)) + np.asarray(edge) * np.clip(e, 0, 1)
  v = np.clip(0.75 * mid + 0.5 * side * (1 - 0.5 * ax), 0, 1)[..., None]
  col = col * (1 - v) + np.asarray(rib) * v
  col = col * (1 - 0.12 * net[..., None])
  if yellow > 0:                      # chlorosis creeping in from the margin and between veins
    ym = np.clip((_noise(seed + 4, 2.2) - 0.5) * 3 + 1.2 * ax + 0.6 * y - 0.9 + yellow, 0, 1)[..., None] * (1 - 0.7 * v)
    col = col * (1 - 0.6 * ym) + np.array([0.80, 0.78, 0.30]) * 0.6 * ym
  if burn > 0:                        # tip burn: brown, dry margin near the tip
    bm = np.clip((ax - 0.72) * 5 + (y - 0.75) * 3 + (_noise(seed + 5, 1.6) - 0.5) * 2.5 - 1.0 + burn, 0, 1)[..., None]
    col = col * (1 - bm) + np.array([0.42, 0.28, 0.14]) * bm
  if spots > 0:                       # small necrotic / insect spots with a yellow halo
    d1, _, _ = T.voronoi(256, 9, seed + 6, 1.0)
    d1 = d1[:CH, :CW]
    keep = _noise(seed + 8, 1.5) > (1.0 - spots)
    s0 = np.clip(1 - d1 / 0.10, 0, 1)[..., None] * keep[..., None]
    halo = np.clip(1 - d1 / 0.22, 0, 1)[..., None] * keep[..., None]
    col = col * (1 - 0.6 * halo) + np.array([0.80, 0.74, 0.28]) * 0.6 * halo
    col = col * (1 - s0) + np.array([0.30, 0.20, 0.10]) * s0
  h = 0.5 + blister * 0.35 * (fine - 0.5) + 0.25 * blister * (big - 0.5) - 0.45 * mid - 0.3 * side - 0.1 * net
  rough = np.clip(0.62 - 0.3 * gloss + 0.25 * fine - 0.15 * v[..., 0], 0.15, 1.0)
  return np.clip(col, 0, 1), np.clip(h, 0, 1), rough


def _atlas(name: str, cells, normal_strength: float = 2.5) -> str:
  alb = np.zeros((N, N, 3)); hgt = np.full((N, N), 0.5); rgh = np.full((N, N), 0.6)
  for k, (a, h, r) in enumerate(cells):
    c, rr = k % COLS, k // COLS
    alb[rr * CH:(rr + 1) * CH, c * CW:(c + 1) * CW] = a
    hgt[rr * CH:(rr + 1) * CH, c * CW:(c + 1) * CW] = h
    rgh[rr * CH:(rr + 1) * CH, c * CW:(c + 1) * CW] = r
  T.save_set(name, alb, hgt, rgh, normal_strength)
  return name


# ----------------------------------------------------------------------------------------------------
# fruit skins: u around the fruit, v from the blossom end (0) to the stem (1)
# ----------------------------------------------------------------------------------------------------
def _fruit(seed: int, kind: str):
  x, y = _grid()
  u = (x + 1) / 2
  big = _noise(seed, 2.4); fine = _noise(seed + 1, 0.8, lo=14)
  h = 0.5 + 0.1 * (fine - 0.5)
  rough = np.full_like(y, 0.22) + 0.1 * fine
  if kind.startswith("tomato"):
    red = np.array([0.86, 0.09, 0.05]); org = np.array([0.95, 0.50, 0.10]); grn = np.array([0.50, 0.68, 0.20]); dgrn = np.array([0.26, 0.48, 0.14])
    lobes = 0.5 + 0.5 * np.cos(2 * np.pi * u * 5)                          # faint ribs under the calyx
    sh = np.clip((y - 0.62) * 3.2 + 0.25 * (big - 0.5) + 0.12 * lobes * (y > 0.6), 0, 1)[..., None]   # shoulders
    if kind == "tomato_ripe":
      col = red * (0.9 + 0.2 * big[..., None]) * (1 - 0.18 * sh) + np.array([0.9, 0.35, 0.1]) * 0.10 * sh
    elif kind == "tomato_turning":
      t = np.clip((y - 0.25) * 1.6 + 0.9 * (big - 0.5), 0, 1)[..., None]   # ripens from the blossom end up
      col = (red * (1 - t) + org * t) * (1 - sh) + (grn * 0.9) * sh
    else:
      col = grn * (0.9 + 0.25 * big[..., None]) * (1 - sh) + dgrn * sh
    scar = np.clip((y - 0.955) * 30, 0, 1)[..., None]                      # stem scar
    col = col * (1 - scar) + np.array([0.45, 0.40, 0.22]) * scar
    col = col * (1 - 0.05 * (fine[..., None] > 0.8))
    h = h - 0.08 * lobes * (y > 0.7)
  elif kind == "cucumber":
    stripes = 0.5 + 0.5 * np.cos(2 * np.pi * u * 6 + 3 * (big - 0.5))
    fade = np.clip(1.4 - 1.6 * y, 0, 1)                                    # pale stripes fade towards the stem
    d1, _, _ = T.voronoi(256, 26, seed + 3, 1.0)
    bumps = np.clip(1 - d1[:CH, :CW] / 0.22, 0, 1)
    base = T.ramp(0.6 * big + 0.4 * y, [(0, (0.24, 0.54, 0.18)), (1, (0.40, 0.72, 0.26))])
    pale = (np.clip(stripes - 0.72, 0, 1) * 3 * fade * 0.5)[..., None]
    col = base * (1 - pale) + np.array([0.62, 0.78, 0.36]) * pale
    col = col * (1 - 0.25 * bumps[..., None]) + np.array([0.75, 0.82, 0.55]) * 0.25 * bumps[..., None] ** 3
    tipc = np.clip((0.06 - y) * 14, 0, 1)[..., None]
    col = col * (1 - tipc) + np.array([0.70, 0.78, 0.30]) * tipc           # yellowish blossom end
    h = 0.45 + 0.4 * bumps
    rough = 0.35 + 0.2 * bumps
  elif kind.startswith("berry"):
    ripe = kind == "berry_ripe"
    red = np.array([0.84, 0.05, 0.09]); dark = np.array([0.56, 0.02, 0.06]); white = np.array([0.93, 0.92, 0.70]); pink = np.array([0.95, 0.52, 0.42])
    if ripe:
      col = T.ramp(np.clip(0.55 * big + 0.45 * (1 - y), 0, 1), [(0, dark), (1, red)])
      sh = np.clip((y - 0.86) * 5, 0, 1)[..., None]
      col = col * (1 - sh) + np.array([0.95, 0.60, 0.45]) * sh             # pale shoulder under the calyx
    else:
      t = np.clip((0.75 - y) * 1.3 + 0.9 * (big - 0.5), 0, 1)[..., None]  # blush starts at the tip
      col = white * (1 - t) + pink * t
    # achenes (seeds) on a staggered lattice, each in a little dimple
    row = np.floor(y * 13); fu = (u * 7 + 0.5 * (row % 2)) % 1.0 - 0.5; fv = (y * 13) % 1.0 - 0.5
    dd = np.hypot(fu * 1.0, fv * 0.8)
    seed_m = np.clip(1 - dd / 0.16, 0, 1)[..., None]
    dim = np.clip(1 - dd / 0.34, 0, 1)
    col = col * (1 - 0.25 * dim[..., None])
    col = col * (1 - seed_m) + (np.array([0.93, 0.82, 0.30]) if ripe else np.array([0.62, 0.72, 0.30])) * seed_m
    h = 0.6 - 0.35 * dim + 0.25 * seed_m[..., 0]
    rough = 0.3 + 0.2 * dim
  else:  # pepper: near-white so the three pepper materials can tint it
    lobes = 0.5 + 0.5 * np.cos(2 * np.pi * u * 3 + 0.6)
    crease = np.clip(1 - lobes * 2.2, 0, 1) * np.clip(0.4 + y, 0, 1)
    g = (0.97 - 0.30 * crease - 0.06 * (big - 0.5))[..., None]
    col = np.repeat(g, 3, -1)
    sh = np.clip((y - 0.9) * 9, 0, 1)[..., None]
    col = col * (1 - 0.4 * sh)
    h = 0.6 - 0.4 * crease
    rough = 0.16 + 0.1 * fine
  return np.clip(col, 0, 1), np.clip(h, 0, 1), rough


def build() -> list[str]:
  G = dict(n_side=7.5, slope=0.5, base_pale=0.85, blister=0.9, gloss=0.35)
  rib = (0.93, 0.96, 0.82)
  lettuce = [
      # row 0: outer leaves
      _leaf(101, (0.20, 0.50, 0.12), (0.46, 0.76, 0.24), rib, **G),
      _leaf(102, (0.24, 0.55, 0.14), (0.52, 0.80, 0.26), rib, burn=0.75, **G),                 # tip burn
      _leaf(103, (0.10, 0.36, 0.10), (0.26, 0.58, 0.16), (0.90, 0.95, 0.80), n_side=9, slope=0.35, base_pale=1.0, blister=0.6, gloss=0.5),   # romaine
      _leaf(104, (0.44, 0.74, 0.20), (0.70, 0.92, 0.36), rib, edge=(0.80, 0.96, 0.46), edge_w=0.35, **G),                                    # batavia frill
      # row 1: inner / heart leaves (paler, yellower)
      _leaf(105, (0.62, 0.84, 0.30), (0.88, 0.96, 0.52), (0.98, 0.99, 0.88), **G),
      _leaf(106, (0.70, 0.88, 0.36), (0.94, 0.97, 0.62), (0.99, 0.99, 0.90), **G),
      _leaf(107, (0.34, 0.66, 0.18), (0.60, 0.86, 0.30), rib, **G),
      _leaf(108, (0.32, 0.62, 0.16), (0.58, 0.82, 0.28), rib, yellow=0.25, **G),               # an older, yellowing leaf
  ]
  wine = (0.40, 0.07, 0.16); ruby = (0.62, 0.12, 0.22)
  red = [
      _leaf(201, (0.22, 0.44, 0.12), (0.44, 0.66, 0.22), rib, mottle=wine, edge=wine, edge_w=0.45, **G),      # lollo rosso
      _leaf(202, (0.24, 0.46, 0.12), (0.46, 0.68, 0.22), rib, mottle=ruby, edge=(0.30, 0.05, 0.12), edge_w=0.5, **G),
      _leaf(203, (0.30, 0.10, 0.14), (0.56, 0.16, 0.22), (0.86, 0.78, 0.66), n_side=8, slope=0.4, base_pale=0.7, blister=0.6, gloss=0.5),   # red oak
      _leaf(204, (0.26, 0.42, 0.12), (0.50, 0.62, 0.22), rib, mottle=wine, edge=wine, edge_w=0.4, burn=0.6, **G),
      _leaf(205, (0.46, 0.70, 0.24), (0.74, 0.90, 0.40), (0.97, 0.98, 0.86), mottle=(0.70, 0.30, 0.34), **G),  # inner: green, red blush
      _leaf(206, (0.52, 0.74, 0.26), (0.80, 0.92, 0.46), (0.97, 0.98, 0.86), edge=ruby, edge_w=0.3, **G),
      _leaf(207, (0.34, 0.52, 0.16), (0.58, 0.72, 0.28), rib, mottle=ruby, edge=wine, edge_w=0.4, **G),
      _leaf(208, (0.36, 0.20, 0.14), (0.60, 0.30, 0.24), (0.88, 0.80, 0.66), mottle=wine, **G),
  ]
  V = dict(base_pale=0.0, blister=0.5)
  vrib = (0.56, 0.74, 0.34)
  vine = [
      # row 0: tomato leaflets (matt, deeply veined) and cucumber (broad, palmate)
      _leaf(301, (0.14, 0.49, 0.15), (0.34, 0.81, 0.25), vrib, n_side=8, slope=0.6, gloss=0.2, **V),
      _leaf(302, (0.19, 0.56, 0.17), (0.40, 0.87, 0.26), vrib, n_side=8, slope=0.6, gloss=0.2, yellow=0.2, **V),
      _leaf(303, (0.19, 0.59, 0.19), (0.43, 0.93, 0.28), (0.62, 0.80, 0.40), n_side=7, palmate=True, gloss=0.25, **V),
      _leaf(304, (0.22, 0.62, 0.19), (0.49, 0.95, 0.31), (0.62, 0.80, 0.40), n_side=7, palmate=True, gloss=0.25, spots=0.3, **V),
      # row 1: pepper / basil (glossy, smooth) and strawberry leaflets (pleated, toothed margin)
      _leaf(305, (0.12, 0.53, 0.15), (0.31, 0.87, 0.25), vrib, n_side=6, slope=0.7, gloss=0.9, blister=0.25, base_pale=0.0),
      _leaf(306, (0.28, 0.74, 0.19), (0.59, 0.95, 0.31), (0.66, 0.86, 0.40), n_side=6, slope=0.7, gloss=0.8, blister=0.9, base_pale=0.0),
      _leaf(307, (0.15, 0.56, 0.17), (0.37, 0.90, 0.25), (0.50, 0.72, 0.30), n_side=11, slope=0.8, gloss=0.3, blister=0.8, base_pale=0.0,
            edge=(0.05, 0.24, 0.07), edge_w=0.12),
      _leaf(308, (0.22, 0.62, 0.19), (0.46, 0.93, 0.28), (0.52, 0.72, 0.30), n_side=11, slope=0.8, gloss=0.3, blister=0.8, base_pale=0.0,
            edge=(0.50, 0.14, 0.10), edge_w=0.14, spots=0.2),                                  # autumn-red margin
  ]
  fruit = [_fruit(401, "tomato_ripe"), _fruit(402, "tomato_turning"), _fruit(403, "tomato_green"), _fruit(404, "cucumber"),
           _fruit(405, "berry_ripe"), _fruit(406, "berry_unripe"), _fruit(407, "pepper"), _fruit(408, "tomato_ripe")]
  return [_atlas("plants_lettuce", lettuce), _atlas("plants_lettuce_red", red), _atlas("plants_vine", vine),
          _atlas("plants_fruit", fruit, 1.5)]
