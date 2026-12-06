"""Procedural living plants for RoboFarm One.

Every leaf is its own curved, cupped, ruffled surface with authored UVs into a leaf atlas
(blender/tex_plants.py), so veins follow the blade and each leaf can pick its own colour variant,
yellowing or blemish. Plants are grown leaf by leaf from botanical rules (phyllotaxis, internodes,
compound leaves, trusses) with a seeded generator: no two instances are the same.

All functions add geometry to an accumulator with  add(material, verts, faces, two=False, uvs=None)
(bl_zones.Acc or PAcc below) in the caller's local frame, z up, metres.
"""
from __future__ import annotations

import math

import numpy as np

from bl_core import PALETTE, mat

GOLDEN = math.pi * (3.0 - math.sqrt(5.0))      # 137.5 deg divergence angle

# ----------------------------------------------------------------------------
# Materials: white-tinted atlases (colour lives in the texture), authored UVs
# ----------------------------------------------------------------------------
_LEAFKW = dict(specular=0.16, shininess=0.3, roughness=0.55, uv="mesh")
M_LETTUCE = mat("pl_lettuce", (1, 1, 1, 1), tex="plants_lettuce", **_LEAFKW)
M_LETTUCE_RED = mat("pl_lettuce_red", (1, 1, 1, 1), tex="plants_lettuce_red", **_LEAFKW)
M_VINE = mat("pl_vine_leaf", (1, 1, 1, 1), tex="plants_vine", **_LEAFKW)
_FRUITKW = dict(specular=0.75, shininess=0.9, roughness=0.25, tex="plants_fruit", uv="mesh")
M_FRUIT = mat("pl_fruit", (1, 1, 1, 1), **_FRUITKW)
M_PEPPER_Y = mat("pl_pepper_yellow", (0.99, 0.76, 0.08, 1), **_FRUITKW)
M_PEPPER_R = mat("pl_pepper_red", (0.86, 0.09, 0.07, 1), **_FRUITKW)
M_PEPPER_G = mat("pl_pepper_green", (0.22, 0.52, 0.14, 1), **_FRUITKW)
M_STEM = mat("pl_stem", (0.40, 0.58, 0.22, 1), specular=0.1, shininess=0.2)
M_STEM_PALE = mat("pl_stem_pale", (0.80, 0.88, 0.62, 1), specular=0.1, shininess=0.2)
M_CALYX = mat("pl_calyx", (0.16, 0.44, 0.16, 1), specular=0.1, shininess=0.2)
M_FLOWER_Y = mat("pl_flower_yellow", (0.99, 0.88, 0.14, 1), emission=0.3, specular=0.0)
M_FLOWER_W = mat("pl_flower_white", (0.99, 0.99, 0.97, 1), emission=0.3, specular=0.0)

for _m in (M_LETTUCE, M_LETTUCE_RED, M_VINE, M_FRUIT, M_PEPPER_Y, M_PEPPER_R, M_PEPPER_G, M_STEM, M_STEM_PALE):
  PALETTE[_m]["smooth"] = True          # exporter writes smooth vertex normals (no edge split)
for _m in (M_LETTUCE, M_LETTUCE_RED, M_VINE):
  PALETTE[_m]["twosided"] = True        # blades are modelled one-sided; the exporter adds the lit underside

COLS, ROWS = 4, 2
# fruit atlas cells
TOMATO_RIPE, TOMATO_TURNING, TOMATO_GREEN, CUCUMBER, BERRY_RIPE, BERRY_UNRIPE, PEPPER = 0, 1, 2, 3, 4, 5, 6

# level of detail: 0 = far / dense plantings, 1 = normal, 2 = hero (next to The Loop and cameras)
LOD = 1


def cell_uv(cell: int, u, v):
  """Maps (u across 0..1, v base->tip 0..1) into atlas cell `cell` (row 0 = top row of the image)."""
  c, r = cell % COLS, cell // COLS
  pad = 0.035
  uu = (c + pad + (1 - 2 * pad) * np.asarray(u, float)) / COLS
  vv = 1.0 - (r + 1 - pad - (1 - 2 * pad) * np.asarray(v, float)) / ROWS
  return np.stack([uu, vv], -1)


class PAcc:
  """Stand-alone accumulator (same interface as bl_zones.Acc) for callers that only have a Builder."""

  def __init__(self) -> None:
    self.d: dict[str, list] = {}
    self.uv: dict[str, list] = {}

  def add(self, material: str, verts, faces, two: bool = False, uvs=None) -> None:
    b = self.d.setdefault(material, [[], [], 0])
    v = np.asarray(verts, float).reshape(-1, 3)
    uv = None if uvs is None else np.asarray(uvs, float).reshape(-1, 2)
    for rev in ((False, True) if two else (False,)):
      off = b[2]
      b[0].append(v)
      b[1].extend(tuple(i + off for i in (reversed(f) if rev else f)) for f in faces)
      b[2] += len(v)
      if uv is not None:
        self.uv.setdefault(material, []).append((off, uv))

  def flush(self, B, frame=None, group=None) -> None:
    for m, (vl, fl, n) in self.d.items():
      uvs = None
      if m in self.uv:
        uvs = np.zeros((n, 2))
        for off, a in self.uv[m]:
          uvs[off:off + len(a)] = a
      B.add(m, np.vstack(vl), fl, frame, group, uvs=uvs)
    self.d.clear()
    self.uv.clear()


# ----------------------------------------------------------------------------
# Leaf blade
# ----------------------------------------------------------------------------
_SHAPES = {
    # (position along the midrib, half-width fraction)
    "obovate": ((0, .18), (.22, .55), (.50, .94), (.75, 1.0), (.92, .84), (1, .52)),     # lettuce: broad rounded tip
    "spatulate": ((0, .16), (.25, .42), (.50, .86), (.78, 1.0), (.93, .88), (1, .58)),   # butterhead outer leaf
    "romaine": ((0, .16), (.30, .62), (.60, .96), (.85, .92), (1, .42)),                 # long, upright, blunt tip
    "lanceolate": ((0, .10), (.28, .78), (.50, 1.0), (.78, .66), (1, .05)),              # romaine, pepper, basil
    "ovate": ((0, .08), (.22, .88), (.42, 1.0), (.72, .68), (1, .04)),                   # tomato / strawberry leaflet
    "round": ((0, .30), (.18, .92), (.48, 1.0), (.80, .82), (1, .18)),                   # cucumber
    "cotyledon": ((0, .14), (.45, .95), (.75, 1.0), (1, .55)),
    "strap": ((0, .30), (.3, .8), (.7, 1.0), (1, .10)),                                  # reeds / grasses
}


def _width(shape: str, s):
  pts = _SHAPES[shape]
  return np.interp(s, [p[0] for p in pts], [p[1] for p in pts])


def leaf(acc, material: str, cell: int, base, az: float, length: float, width: float, e0: float, e1: float, *,
         shape: str = "obovate", na: int | None = None, nc: int = 3, cup: float = 0.3, ruffle: float = 0.0,
         rfreq: float = 2.5, roll: float = 0.0, twist: float = 0.0, lobes: int = 0, rng=None) -> None:
  """A leaf blade: (na+1) x nc grid surface, double-sided, UV-mapped to one atlas cell.

  az = heading (rad), e0 / e1 = elevation of the midrib at the base / tip (rad; the midrib arcs between them),
  cup = fold of the two halves about the midrib, ruffle = wave amplitude of the margin (fraction of width),
  roll = bank of the whole blade about its midrib, twist = extra bank accumulated towards the tip,
  lobes = number of lobes per side for palmate / toothed outlines.
  """
  if na is None:
    na = (3, 5, 7)[LOD]
  if LOD >= 1 and nc == 3:
    nc = 5
  b = np.asarray(base, float)
  s = np.linspace(0.0, 1.0, na + 1)
  # midrib: integrate a tangent whose elevation eases from e0 to e1
  el = e0 + (e1 - e0) * s ** 1.3
  ca, sa = math.cos(az), math.sin(az)
  tang = np.stack([np.cos(el) * ca, np.cos(el) * sa, np.sin(el)], -1)
  seg = np.diff(s)[:, None] * length
  mid = np.vstack([b, b + np.cumsum(0.5 * (tang[:-1] + tang[1:]) * seg, 0)])
  side0 = np.array([-sa, ca, 0.0])
  ph = rng.uniform(0, 6.28) if rng is not None else 0.0
  w = _width(shape, s) * 0.5 * width
  if lobes:
    w = w * (1.0 - 0.22 * (0.5 + 0.5 * np.cos(2 * math.pi * lobes * s + 0.6)) * (s > 0.08))
  t = np.linspace(-1.0, 1.0, nc)
  V = np.zeros((na + 1, nc, 3))
  for i in range(na + 1):
    bank = roll + twist * s[i]
    nrm = np.cross(tang[i], side0)
    sd = side0 * math.cos(bank) + nrm * math.sin(bank)
    nr = nrm * math.cos(bank) - side0 * math.sin(bank)
    for j in range(nc):
      a = abs(t[j])
      lift = cup * w[i] * a ** 1.6
      if ruffle > 0:
        lift += ruffle * width * a ** 1.5 * math.sin(2 * math.pi * rfreq * s[i] + ph + (1.3 if t[j] > 0 else 0.0)) * min(1.0, 3.0 * s[i])
      V[i, j] = mid[i] + sd * (t[j] * w[i]) + nr * lift - tang[i] * (0.12 * length * a * a * s[i] ** 5)   # rounded tip
  faces = [(i * nc + j, (i + 1) * nc + j, (i + 1) * nc + j + 1, i * nc + j + 1) for i in range(na) for j in range(nc - 1)]
  uu, vv = np.meshgrid((t + 1) / 2, s)
  acc.add(material, V.reshape(-1, 3), faces, uvs=cell_uv(cell, uu.ravel(), vv.ravel()))    # exporter makes it two-sided


def stem(acc, material: str, pts, r0: float, r1: float | None = None, n: int = 3) -> None:
  """Thin n-sided tube through pts (petioles, rachis, runners)."""
  P = np.asarray(pts, float)
  m = len(P)
  r1 = r0 if r1 is None else r1
  vs = []
  for i in range(m):
    d = P[min(i + 1, m - 1)] - P[max(i - 1, 0)]
    d = d / (np.linalg.norm(d) + 1e-9)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    r = r0 + (r1 - r0) * i / max(m - 1, 1)
    for k in range(n):
      a = 2 * math.pi * k / n
      vs.append(P[i] + r * (math.cos(a) * e1 + math.sin(a) * e2))
  fs = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(m - 1) for k in range(n)]
  acc.add(material, vs, fs)


def star(acc, material: str, c, r: float, n: int = 5, droop: float = 0.3, ang0: float = 0.0, two: bool = True) -> None:
  """Calyx / simple flower: n pointed sepals around c."""
  if LOD == 0 and not two:
    return                      # far plantings: no calyx
  c = np.asarray(c, float)
  vs, fs = [c], []
  for k in range(n):
    a = ang0 + 2 * math.pi * k / n
    a2 = a + math.pi / n
    vs.append(c + np.array([r * math.cos(a), r * math.sin(a), -droop * r]))
    vs.append(c + np.array([0.42 * r * math.cos(a2), 0.42 * r * math.sin(a2), 0.0]))
  m = 2 * n
  for k in range(m):
    fs.append((0, 1 + k, 1 + (k + 1) % m))
  acc.add(material, vs, fs, two=two)


def flower(acc, c, r: float, rng, white: bool = False) -> None:
  """Five-petal flower with a contrasting centre, tilted at random."""
  c = np.asarray(c, float)
  star(acc, M_FLOWER_W if white else M_FLOWER_Y, c, r, 5, rng.uniform(-0.35, 0.1), rng.uniform(0, 1.2))
  star(acc, M_FLOWER_Y if white else M_CALYX, c + (0, 0, 0.004), 0.32 * r, 5, -0.4, rng.uniform(0, 1.2))


# ----------------------------------------------------------------------------
# Fruit
# ----------------------------------------------------------------------------
def fruit(acc, material: str, cell: int, c, r: float, scale=(1.0, 1.0, 1.0), profile=None, n: int | None = None,
          m: int | None = None, axis=None, spin: float = 0.0) -> None:
  """UV-mapped body of revolution. profile(v) -> radius factor for v from the blossom end (0) to the stem (1).

  axis = unit vector from blossom end to stem (default +z: fruit hangs from its stem).
  """
  n = n or (8, 10, 14)[LOD]
  m = m or (5, 7, 9)[LOD]
  c = np.asarray(c, float)
  v = np.linspace(0.0, 1.0, m + 1)
  th = np.linspace(0.0, 2 * math.pi, n + 1) + spin
  if profile is None:
    rad = np.sin(math.pi * v)
    zz = -np.cos(math.pi * v)
  else:
    rad = np.array([profile(x) for x in v])
    zz = 2 * v - 1
  P = np.zeros((m + 1, n + 1, 3))
  P[..., 0] = rad[:, None] * np.cos(th)[None, :] * r * scale[0]
  P[..., 1] = rad[:, None] * np.sin(th)[None, :] * r * scale[1]
  P[..., 2] = zz[:, None] * r * scale[2]
  P = P.reshape(-1, 3)
  if axis is not None:
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-9)
    ref = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(ref, a); x /= np.linalg.norm(x)
    y = np.cross(a, x)
    P = P[:, :1] * x + P[:, 1:2] * y + P[:, 2:3] * a
  faces = [(i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j) for i in range(m) for j in range(n)]
  uu, vv = np.meshgrid(np.linspace(0, 1, n + 1), v)
  acc.add(material, P + c, faces, uvs=cell_uv(cell, uu.ravel(), vv.ravel()))


def tomato(acc, c, r: float, ripeness: float, rng) -> None:
  """ripeness 0 (hard green) .. 1 (ripe). Slightly oblate, lobed shoulders, calyx on top."""
  cell = TOMATO_RIPE if ripeness > 0.75 else (TOMATO_TURNING if ripeness > 0.35 else TOMATO_GREEN)
  sq = rng.uniform(0.84, 0.94)
  fruit(acc, M_FRUIT, cell, c, r, (rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04), sq), spin=rng.uniform(0, 6.28))
  star(acc, M_CALYX, np.asarray(c, float) + (0, 0, r * sq * 0.97), r * rng.uniform(0.7, 0.95), 5, rng.uniform(0.1, 0.5), rng.uniform(0, 1.2), two=False)


def _berry_profile(v: float) -> float:
  return 0.0 if v <= 0 or v >= 1 else min(1.0, (0.16 + 1.35 * v) * (1.0 if v < 0.72 else math.sqrt(max(0.0, 1 - ((v - 0.72) / 0.28) ** 2))))


def strawberry(acc, c, r: float, ripe: bool, rng) -> None:
  """Conical berry hanging tip-down, with a reflexed calyx."""
  ln = rng.uniform(1.15, 1.45)
  fruit(acc, M_FRUIT, BERRY_RIPE if ripe else BERRY_UNRIPE, c, r, (1, rng.uniform(0.85, 1.0), ln), _berry_profile, spin=rng.uniform(0, 6.28))
  star(acc, M_CALYX, np.asarray(c, float) + (0, 0, r * ln * 0.96), r * 1.1, 6, -0.25, rng.uniform(0, 1.0), two=False)


def _cuke_profile(v: float) -> float:
  if v <= 0 or v >= 1:
    return 0.0
  return min(math.sqrt(min(1.0, v / 0.08)), math.sqrt(min(1.0, (1 - v) / 0.10))) * (0.85 + 0.15 * math.sin(math.pi * v))


def cucumber(acc, top, length: float, r: float, rng) -> None:
  """Hangs from `top`; slightly curved by leaning the axis."""
  top = np.asarray(top, float)
  ax = np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), 1.0])
  ax /= np.linalg.norm(ax)
  fruit(acc, M_FRUIT, CUCUMBER, top - ax * length * 0.5, 1.0, (r, r, length * 0.5), _cuke_profile, m=(6, 8, 10)[LOD], axis=ax, spin=rng.uniform(0, 6.28))


def _pepper_profile(v: float) -> float:
  if v <= 0 or v >= 1:
    return 0.0
  return min(1.0, 0.55 + 0.6 * v) * (math.sqrt(min(1.0, v / 0.12))) * (1.0 if v < 0.86 else math.sqrt(max(0.0, 1 - ((v - 0.86) / 0.14) ** 2)) * 0.8 + 0.2)


def pepper(acc, c, r: float, colour: int, rng) -> None:
  """Blocky bell pepper hanging tip-down. colour 0 green, 1 yellow, 2 red."""
  m = (M_PEPPER_G, M_PEPPER_Y, M_PEPPER_R)[colour % 3]
  ln = rng.uniform(1.2, 1.5)
  fruit(acc, m, PEPPER, c, r, (1, 0.92, ln), _pepper_profile, spin=rng.uniform(0, 6.28))
  c = np.asarray(c, float)
  star(acc, M_CALYX, c + (0, 0, r * ln * 0.97), r * 0.6, 5, 0.2, rng.uniform(0, 1.2), two=False)


# ----------------------------------------------------------------------------
# Lettuce
# ----------------------------------------------------------------------------
# kind -> (material, outer cells, inner cells, shape, height factor, ruffle, heart curl, leaf count factor)
LETTUCE = (
    (M_LETTUCE, (0, 0, 6, 1, 7), (4, 5, 5), "spatulate", 1.0, 0.035, 0.75, 1.0),      # butterhead
    (M_LETTUCE, (3, 3, 6, 1), (5, 4, 3), "obovate", 1.1, 0.085, 0.35, 1.0),           # batavia: light, frilly
    (M_LETTUCE_RED, (0, 1, 6, 3), (4, 5, 6), "obovate", 1.0, 0.10, 0.30, 1.1),       # lollo rosso
    (M_LETTUCE, (2, 2, 2, 7), (6, 4, 5), "romaine", 1.5, 0.025, 0.25, 0.9),           # romaine: tall, dark
    (M_LETTUCE_RED, (2, 7, 2, 3), (4, 5, 7), "lanceolate", 1.15, 0.05, 0.10, 0.9),   # red oak leaf
)
_STAGE_LEAVES = ((4, 5, 6), (6, 9, 11), (9, 14, 18), (12, 20, 26))      # [stage][lod]


def lettuce(acc, base, r: float, rng, kind: int = 0, stage: int = 3) -> None:
  """A lettuce head grown leaf by leaf on a 137.5 degree spiral.

  stage 0 (just transplanted) .. 3 (ready to harvest). Old leaves are outside: big, flat, sometimes tired;
  young leaves stand in the heart: small, pale and curled over it.
  """
  mat_, outer, inner, shape, hf, ruf, curl, nf = LETTUCE[kind % len(LETTUCE)]
  b = np.asarray(base, float)
  stage = int(np.clip(stage, 0, 3))
  n = max(3, int(round(_STAGE_LEAVES[stage][LOD] * nf + rng.integers(-1, 2))))
  a0 = rng.uniform(0, 6.28)
  lean = rng.uniform(-0.08, 0.08, 2)                         # the whole head leans a little
  upright = (0.55, 0.30, 0.12, 0.0)[stage]                   # young plants hold every leaf up
  for i in range(n):
    f = i / max(n - 1, 1)                                    # 0 = youngest (heart), 1 = oldest (outside)
    az = a0 + i * GOLDEN + rng.uniform(-0.18, 0.18)
    size = (0.56 + 0.52 * f ** 0.8) * rng.uniform(0.88, 1.12)
    ln = r * size * (1.0 + 0.55 * (hf - 1.0))
    wd = r * size * {"lanceolate": 0.5, "romaine": 0.62}.get(shape, 1.15) * rng.uniform(0.9, 1.1)
    e0 = 1.45 - (1.08 - upright) * f ** 1.25 + rng.uniform(-0.07, 0.07)
    if hf > 1.2:
      e0 = max(e0, 0.95)                                     # romaine never lies flat
    if f < 0.45:
      e1 = e0 + curl * (1.0 - f / 0.45) * 1.5                # heart leaves hook over the centre
    else:
      e1 = e0 - rng.uniform(0.1, 0.45) * (0.4 + f)           # outer leaves arch outwards and droop
    cells = inner if f < 0.38 else outer
    cell = cells[int(rng.integers(0, len(cells)))]
    p = b + np.array([0.02 * r * math.cos(az), 0.02 * r * math.sin(az), 0.012 * r * (1 - f)])
    leaf(acc, mat_, cell, p, az, ln, wd, e0 + lean[0] * math.cos(az) + lean[1] * math.sin(az), e1,
         shape=shape, cup=0.45 - 0.2 * f, ruffle=ruf * (0.6 + 0.6 * f), rfreq=rng.uniform(1.4, 2.1),
         roll=rng.uniform(-0.15, 0.15), twist=rng.uniform(-0.25, 0.25), rng=rng)


def seedling(acc, base, s: float, rng, n: int = 2, red: bool = False, tone: int = 1) -> None:
  """Plug plant: n true leaves on short pale petioles above the cotyledons. tone 0 pale .. 2 dark."""
  b = np.asarray(base, float)
  a0 = rng.uniform(0, 6.28)
  m = M_LETTUCE_RED if red else M_LETTUCE
  for k in range(n):
    a = a0 + k * GOLDEN + rng.uniform(-0.25, 0.25)
    cell = ((5, 4), (4, 6), (6, 0))[tone][int(rng.integers(0, 2))]
    leaf(acc, m, cell, b, a, s * rng.uniform(0.8, 1.25), s * rng.uniform(0.5, 0.7), 1.0 + rng.uniform(-0.25, 0.2),
         0.15 + rng.uniform(-0.35, 0.35), shape="obovate", na=(2, 3, 4)[LOD], nc=3, cup=0.3, roll=rng.uniform(-0.2, 0.2), rng=rng)


def sprout(acc, base, s: float, rng, pale: bool = False) -> None:
  """Cotyledon pair on a hypocotyl that leans towards the light."""
  b = np.asarray(base, float)
  a = rng.uniform(0, 6.28)
  top = b + (rng.uniform(-0.2, 0.2) * s, rng.uniform(-0.2, 0.2) * s, 0.7 * s * rng.uniform(0.8, 1.25))
  acc.add(M_STEM_PALE, [b + (0.0015, 0, 0), b - (0.0015, 0, 0), top], [(0, 1, 2)], two=True)
  for sg in (0.0, math.pi):
    leaf(acc, M_LETTUCE, 5 if pale else 4, top, a + sg + rng.uniform(-0.2, 0.2), s * rng.uniform(0.85, 1.15), 0.5 * s,
         rng.uniform(0.1, 0.5), rng.uniform(-0.2, 0.3), shape="cotyledon", na=(1, 2, 2)[LOD], nc=2, cup=0.0, rng=rng)


def microgreens(acc, c, su: float, sv: float, h: float, rng, density: float = 900.0) -> None:
  """A dense mat of sprouts over a su x sv tray (density = plants per m2)."""
  n = int(su * sv * density)
  for _ in range(n):
    sprout(acc, (c[0] + rng.uniform(-su / 2, su / 2), c[1] + rng.uniform(-sv / 2, sv / 2), c[2]), h * rng.uniform(0.7, 1.2), rng, pale=rng.random() < 0.3)


def herb(acc, base, h: float, rng, pairs: int = 4) -> None:
  """Basil-like bush: opposite, glossy leaf pairs up short branching stems, each pair turned 90 degrees."""
  b = np.asarray(base, float)
  for st in range(int(rng.integers(2, 5)) if LOD else 2):
    a = rng.uniform(0, 6.28)
    lean = rng.uniform(0.0, 0.35)
    top = b + (math.cos(a) * lean * h, math.sin(a) * lean * h, h * rng.uniform(0.7, 1.1))
    stem(acc, M_STEM, [b, 0.5 * (b + top) + (0, 0, 0.05 * h), top], 0.004, 0.002)
    a2 = rng.uniform(0, 3.14)
    for k in range(pairs):
      t = (k + 1) / pairs
      p = b + (top - b) * t
      sz = h * (0.5 - 0.22 * t) * rng.uniform(0.8, 1.2)
      for sg in (0.0, math.pi):
        leaf(acc, M_VINE, (4, 5, 5)[int(rng.integers(0, 3))], p, a2 + sg + k * math.pi / 2, sz, 0.6 * sz, rng.uniform(0.2, 0.6),
             rng.uniform(-0.5, 0.0), shape="lanceolate", na=(2, 3, 4)[LOD], cup=-0.25, rng=rng)


# ----------------------------------------------------------------------------
# Vine crops
# ----------------------------------------------------------------------------
def tomato_leaf(acc, node, az: float, s: float, rng) -> None:
  """Compound tomato leaf: a drooping rachis with a terminal leaflet and 2-3 pairs of side leaflets."""
  node = np.asarray(node, float)
  d = np.array([math.cos(az), math.sin(az), 0.0])
  sd = np.array([-d[1], d[0], 0.0])
  L = 0.40 * s
  droop = rng.uniform(0.25, 0.75)
  npair = (2, 3, 3)[LOD] + (1 if rng.random() < 0.3 else 0)
  ts = np.linspace(0.0, 1.0, 5)
  rach = [node + d * L * t + np.array([0, 0, 0.05 * L * math.sin(math.pi * t) * 2 - droop * L * t ** 1.8]) for t in ts]
  stem(acc, M_STEM, rach, 0.0045 * s, 0.002 * s)
  yel = rng.random() < 0.08
  tip_dir = math.atan2(-droop * 1.8, 1.0)
  leaf(acc, M_VINE, 1 if yel else 0, rach[-1], az, 0.21 * s, 0.13 * s, tip_dir + 0.2, tip_dir - 0.3, shape="ovate",
       cup=0.3, ruffle=0.05, lobes=3, rng=rng)
  for k in range(npair):
    t = 0.30 + 0.55 * k / max(npair - 1, 1)
    p = node + d * L * t + np.array([0, 0, 0.05 * L * math.sin(math.pi * t) * 2 - droop * L * t ** 1.8])
    sz = (0.19 - 0.035 * abs(k - 1)) * s * rng.uniform(0.85, 1.15)
    for sg in (-1, 1):
      leaf(acc, M_VINE, 1 if (yel or rng.random() < 0.05) else 0, p, az + sg * rng.uniform(1.0, 1.35), sz, 0.6 * sz,
           rng.uniform(-0.1, 0.3) - 0.4 * droop * t, rng.uniform(-0.8, -0.3), shape="ovate", cup=0.3, ruffle=0.05,
           lobes=3, roll=sg * rng.uniform(0.0, 0.3), rng=rng)


def cucumber_leaf(acc, node, az: float, s: float, rng) -> None:
  """Big five-lobed leaf held out flat on a long petiole."""
  node = np.asarray(node, float)
  d = np.array([math.cos(az), math.sin(az), 0.0])
  tip = node + d * 0.15 * s + (0, 0, 0.05 * s)
  stem(acc, M_STEM, [node, node + d * 0.07 * s + (0, 0, 0.045 * s), tip], 0.004, 0.003)
  leaf(acc, M_VINE, 3 if rng.random() < 0.15 else 2, tip, az, 0.36 * s, 0.38 * s, rng.uniform(-0.1, 0.35), rng.uniform(-0.8, -0.25),
       shape="round", nc=5, cup=0.25, ruffle=0.07, lobes=2, roll=rng.uniform(-0.25, 0.25), rng=rng)


def pepper_leaf(acc, node, az: float, s: float, rng) -> None:
  leaf(acc, M_VINE, (4, 4, 5)[int(rng.integers(0, 3))], node, az, 0.30 * s, 0.13 * s, rng.uniform(0.0, 0.5), rng.uniform(-0.7, -0.15),
       shape="lanceolate", cup=0.3, ruffle=0.04, roll=rng.uniform(-0.3, 0.3), rng=rng)


def tendril(acc, p, az: float, ln: float, rng) -> None:
  """Coiled cucumber tendril: a thin ribbon that spirals as it reaches out."""
  p = np.asarray(p, float)
  d = np.array([math.cos(az), math.sin(az), 0.0])
  sd = np.array([-d[1], d[0], 0.0])
  n = (6, 9, 14)[LOD]
  vs = []
  for i in range(n + 1):
    t = i / n
    coil = 0.012 * (t ** 2) * 3
    q = p + d * ln * t + sd * coil * math.sin(9 * t * t * 3.14) + np.array([0, 0, coil * math.cos(9 * t * t * 3.14) + 0.03 * t])
    vs += [q + (0, 0, 0.0016), q - (0, 0, 0.0016)]
  acc.add(M_STEM, vs, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n)], two=True)


def tomato_truss(acc, node, az: float, k_ripe: float, nf: int, rng) -> None:
  """Fruit truss: a kinked peduncle with fruit alternating left and right, ripening from the stem end out."""
  p = np.asarray(node, float)
  d = np.array([math.cos(az), math.sin(az), 0.0])
  sd = np.array([-d[1], d[0], 0.0])
  q = [p, p + d * 0.06 + (0, 0, -0.02), p + d * 0.10 + (0, 0, -0.09), p + d * 0.10 + (0, 0, -0.09 - 0.05 * nf)]
  stem(acc, M_STEM, q, 0.004, 0.0025)
  for j in range(nf):
    rr = 0.034 * rng.uniform(0.82, 1.1) * (1.0 - 0.06 * j)
    sgj = 1 if j % 2 else -1
    c = q[2] + (0, 0, -0.03 - 0.05 * j) + sd * sgj * rr * 0.95 + d * rr * (0.3 + 0.5 * (j % 3 == 1))
    tomato(acc, c, rr, float(np.clip(k_ripe - 0.22 * j + rng.uniform(-0.15, 0.15), 0, 1)), rng)


def flower_truss(acc, node, az: float, rng, n: int = 4, white: bool = False) -> None:
  p = np.asarray(node, float)
  d = np.array([math.cos(az), math.sin(az), 0.0])
  tip = p + d * 0.09 + (0, 0, 0.02)
  stem(acc, M_STEM, [p, p + d * 0.05 + (0, 0, 0.03), tip], 0.003, 0.002)
  for j in range(n):
    c = p + d * (0.04 + 0.05 * j / max(n - 1, 1)) + (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.02 + rng.uniform(-0.015, 0.02))
    flower(acc, c, rng.uniform(0.016, 0.024), rng, white)


def strawberry_crown(acc, base, rng, reach: float = 0.2, fruits: bool = True) -> None:
  """Strawberry plant: trifoliate leaves on arching petioles, flowers, and fruit trusses hanging over both sides."""
  b = np.asarray(base, float)
  a0 = rng.uniform(0, 6.28)
  nl = (4, 5, 7)[LOD] + int(rng.integers(-1, 2))
  for k in range(nl):
    a = a0 + k * GOLDEN + rng.uniform(-0.3, 0.3)
    d = np.array([math.cos(a), math.sin(a), 0.0])
    out = rng.uniform(0.05, 0.13)
    top = b + d * out + (0, 0, rng.uniform(0.09, 0.19))
    stem(acc, M_STEM, [b, b + d * out * 0.4 + (0, 0, 0.6 * (top[2] - b[2])), top], 0.003, 0.002)
    s = rng.uniform(0.8, 1.2)
    old = rng.random() < 0.12
    for da in (-1.15, 0.0, 1.15):
      leaf(acc, M_VINE, 7 if old else 6, top, a + da, 0.085 * s, 0.075 * s, rng.uniform(-0.1, 0.4), rng.uniform(-0.7, -0.1),
           shape="ovate", na=(2, 3, 4)[LOD], cup=0.35, ruffle=0.04, roll=rng.uniform(-0.2, 0.2), rng=rng)
  if fruits:
    for side in (-1, 1):
      n = int(rng.integers(0, 4))
      if n == 0:
        continue
      root = b + (side * 0.05, rng.uniform(-0.03, 0.03), 0.03)
      edge = np.array([b[0] + side * (reach - 0.03), root[1] + rng.uniform(-0.02, 0.02), b[2] - 0.005])
      stem(acc, M_STEM, [root, 0.5 * (root + edge) + (0, 0, 0.025), edge], 0.0028, 0.002)
      for j in range(n):
        ripe = rng.random() < 0.6
        r = (0.019 if ripe else 0.013) * rng.uniform(0.85, 1.15)
        c = edge + (side * (0.012 + 0.02 * j), rng.uniform(-0.07, 0.07), -0.05 - 0.035 * j - 0.03 * rng.random())
        acc.add(M_STEM, [edge, edge + (0, 0.003, 0), c + (0, 0, r * 1.2)], [(0, 1, 2)], two=True)
        strawberry(acc, c, r, ripe, rng)
  for _ in range(int(rng.integers(0, 3))):
    c = b + (rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09), rng.uniform(0.11, 0.18))
    stem(acc, M_STEM, [b + (0, 0, 0.02), c - (0, 0, 0.004)], 0.002, 0.0015)
    flower(acc, c, 0.02, rng, white=True)
