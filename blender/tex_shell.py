"""Texture sets of the campus shell (floors, grounds, planting, Martian sky).  python blender/build_textures.py tex_shell

Eight tileable 512 px PBR sets (shell_*) plus one hero sky cube map (shell_sky.png, six 512 px faces
stacked vertically in MuJoCo's order +X -X +Y -Y +Z -Z).
"""
import os

import numpy as np
from PIL import Image

import texlib as T

N = 512


def _resin() -> None:
  """Poured, tinted resin floor: near white so rgba tints it; flakes, trowel mottling, scuffs."""
  mott = 0.6 * T.fbm(N, 101, 2.6) + 0.4 * T.fbm(N, 102, 1.6, lo=6)
  d1, _, cid = T.voronoi(N, 46, 103)
  flake = (d1 < 0.20) * (T.per_id(cid, 104) > 0.45)
  ftone = T.per_id(cid, 105)
  scuff = np.clip(T.streaks(N, 106, 0, 20.0) * 2.4 - 1.55, 0, 1) * (T.fbm(N, 107, 2.2) > 0.5)
  scuff += np.clip(T.streaks(N, 108, 1, 16.0) * 2.4 - 1.6, 0, 1) * (T.fbm(N, 109, 2.2) > 0.55)
  pin = T.fbm(N, 110, 0.3, lo=50, hi=160)
  v = 0.90 + 0.09 * (mott - 0.5) + 0.02 * (pin - 0.5)
  v = np.where(flake, v + (ftone - 0.55) * 0.20, v) - 0.07 * scuff
  alb = np.stack([v * 1.0, v * 1.0, v * 0.99], -1)
  h = 0.5 + 0.10 * (mott - 0.5) + 0.05 * (pin - 0.5) - 0.12 * scuff
  T.save_set("shell_resin", alb, h, 0.22 + 0.18 * mott + 0.35 * scuff + 0.05 * flake, 0.7)


def _asphalt() -> None:
  d1, d2, cid = T.voronoi(N, 72, 121)
  stone = T.per_id(cid, 122)
  edge = np.clip((d2 - d1) * 5.0, 0, 1)
  patch = T.fbm(N, 123, 2.6)
  fine = T.fbm(N, 124, 0.4, lo=50)
  tracks = 0.5 + 0.5 * np.cos(2 * np.pi * (T.grid(N)[0] * 2.0))          # faint tyre polish bands
  crack_d1, crack_d2, _ = T.voronoi(N, 4, 125)
  cracks = np.clip(1.0 - (crack_d2 - crack_d1) * 34.0, 0, 1) * (T.fbm(N, 126, 2.0) > 0.58)
  v = 0.30 + 0.12 * stone * edge + 0.05 * (patch - 0.5) + 0.04 * (fine - 0.5) + 0.018 * tracks
  v = v * (1 - 0.55 * cracks)
  alb = np.stack([v * 1.0, v * 1.01, v * 1.04], -1)
  h = 0.5 * edge * (0.5 + 0.5 * stone) + 0.2 * fine - 0.5 * cracks
  T.save_set("shell_asphalt", alb, h, 0.86 - 0.12 * tracks * patch, 2.2)


def _grass() -> None:
  """Mown lawn with two mowing stripes per tile, clover patches and blade grain."""
  u, v = T.grid(N)
  blade = 0.5 * T.streaks(N, 131, 1, 5.0) + 0.5 * T.fbm(N, 132, 0.3, lo=40)
  patch = T.fbm(N, 133, 2.4)
  dry = np.clip(T.fbm(N, 134, 2.0, lo=3) * 2.2 - 1.25, 0, 1)
  stripe = 0.5 + 0.5 * np.tanh(6.0 * np.sin(2 * np.pi * 2 * v))
  t = np.clip(0.26 + 0.42 * blade + 0.22 * (patch - 0.5) + 0.12 * (stripe - 0.5), 0, 1)
  alb = T.ramp(t, [(0, (0.20, 0.36, 0.12)), (0.45, (0.36, 0.58, 0.20)), (0.8, (0.52, 0.72, 0.28)), (1, (0.66, 0.80, 0.36))])
  alb = alb * (1 - 0.5 * dry[..., None]) + np.array([0.56, 0.54, 0.30]) * 0.5 * dry[..., None]
  T.save_set("shell_grass", alb, blade, 0.82 + 0.1 * blade, 1.8)


def _bark() -> None:
  u, v = T.grid(N)
  ridg = T.streaks(N, 141, 1, 34.0)
  warp = T.fbm(N, 142, 2.2)
  ridges = np.abs(np.sin(2 * np.pi * (u * 9 + 1.6 * warp + 0.6 * ridg)))
  ridges = ridges ** 0.8
  fine = T.fbm(N, 143, 0.6, lo=30)
  knots = np.clip(1.0 - T.voronoi(N, 5, 144)[0] * 3.2, 0, 1) ** 2
  t = np.clip(0.15 + 0.62 * ridges + 0.25 * (fine - 0.5) - 0.10 * knots, 0, 1)
  alb = T.ramp(t, [(0, (0.20, 0.15, 0.11)), (0.4, (0.44, 0.35, 0.27)), (0.8, (0.62, 0.53, 0.42)), (1, (0.74, 0.67, 0.56))])
  moss = np.clip(T.fbm(N, 145, 2.4) * 2.4 - 1.5, 0, 1)[..., None]
  alb = alb * (1 - 0.5 * moss) + np.array([0.30, 0.37, 0.18]) * 0.5 * moss
  T.save_set("shell_bark", alb, 0.8 * ridges + 0.2 * fine, 0.85, 3.2)


def _foliage() -> None:
  """Dense leaf mass (tinted by rgba): a few thousand overlapping pointed leaves painted back to front."""
  r = T.rng(151)
  col = np.full((N, N), 0.13) + 0.06 * T.fbm(N, 157, 1.0, lo=20)
  hgt = np.zeros((N, N))
  gap = np.ones((N, N))
  n_leaf = 2600
  for i in range(n_leaf):
    depth = i / n_leaf                                   # later leaves sit on top and catch more light
    ln = r.uniform(15, 27); wd = ln * r.uniform(0.30, 0.46)
    ang = r.uniform(0, 2 * np.pi); cx, cy = r.uniform(0, N, 2)
    R = int(ln) + 2
    ys, xs = np.mgrid[-R:R + 1, -R:R + 1]
    lx = xs * np.cos(ang) + ys * np.sin(ang); ly = -xs * np.sin(ang) + ys * np.cos(ang)
    t = lx / ln                                          # -1 (stem) .. 1 (tip)
    half = wd * np.clip(1 - t * t, 0, 1) ** 0.8 * (1.0 - 0.25 * t)
    inside = (np.abs(t) < 1) & (np.abs(ly) < half)
    tone = (0.42 + 0.40 * depth) * r.uniform(0.80, 1.18)
    shade = tone * (0.86 + 0.14 * t) * (1.0 - 0.22 * (np.abs(ly) / np.maximum(half, 1e-3)) ** 2)
    shade = np.where(np.abs(ly) < 0.7, shade * 1.16, shade)       # midrib
    h = depth + 0.25 * (1 - (np.abs(ly) / np.maximum(half, 1e-3)) ** 2)
    yy = (ys + int(cy)) % N; xx = (xs + int(cx)) % N
    col[yy[inside], xx[inside]] = shade[inside]
    hgt[yy[inside], xx[inside]] = h[inside]
    gap[yy[inside], xx[inside]] = 0.0
  col += 0.05 * (T.fbm(N, 158, 2.2) - 0.5)
  alb = np.stack([col * 0.90, col * 1.0, col * 0.78], -1)
  T.save_set("shell_foliage", alb, T.blur(hgt, 0.8), 0.55 + 0.25 * gap, 2.2)


def _gravel() -> None:
  col = np.zeros((N, N)); hgt = np.zeros((N, N)); tint = np.zeros((N, N))
  for layer, (cells, seed) in enumerate(((26, 161), (34, 162))):
    d1, d2, cid = T.voronoi(N, cells, seed, jitter=1.0)
    tone = T.per_id(cid, seed + 10)
    dome = np.clip(1.0 - d1 * 1.9, 0, 1)
    show = d1 < 0.44
    col = np.where(show, 0.50 + 0.38 * tone + 0.16 * dome, col)
    tint = np.where(show, T.per_id(cid, seed + 20), tint)
    hgt = np.where(show, 0.4 * layer + 0.6 * np.sqrt(dome), hgt)
  col = np.where(col == 0, 0.20, col) + 0.05 * (T.fbm(N, 165, 2.4) - 0.5)
  warm = np.array([1.0, 0.95, 0.86]); cool = np.array([0.93, 0.96, 1.0])
  alb = col[..., None] * (warm * tint[..., None] + cool * (1 - tint[..., None]))
  T.save_set("shell_gravel", alb, T.blur(hgt, 0.7), 0.8, 3.0)


def _tactile() -> None:
  """Blister tactile paving, 8 x 8 truncated domes per tile (tile 0.4 m -> 50 mm pitch). Tint with rgba."""
  u, v = T.grid(N)
  fu = (u * 8) % 1.0 - 0.5; fv = (v * 8) % 1.0 - 0.5
  r = np.hypot(fu, fv)
  dome = np.clip((0.34 - r) / 0.10, 0, 1)
  shade = np.clip((fu - fv) * 2.4, -1, 1) * (dome > 0) * (dome < 1)        # painted-in light from the upper left
  ao = np.clip(1.0 - np.abs(r - 0.37) / 0.07, 0, 1)
  grime = T.fbm(N, 171, 2.4)
  val = 0.80 + 0.12 * dome - 0.16 * shade - 0.20 * ao + 0.08 * (grime - 0.5)
  val -= 0.05 * dome * (T.fbm(N, 172, 0.6, lo=20) > 0.6)
  alb = np.repeat(val[..., None], 3, -1)
  T.save_set("shell_tactile", alb, dome, 0.55 - 0.2 * dome + 0.15 * grime, 3.0)


def _paver() -> None:
  """Sawn stone pavers, half-bond, 4 x 8 per tile (tile 2.4 m -> 600 x 300 mm)."""
  mask, tid = T.tiles(N, 4, 8, gap=0.035, stagger=0.5)
  tone = T.per_id(tid, 181)
  hue = T.per_id(tid, 182)
  grain = 0.6 * T.fbm(N, 183, 2.0) + 0.4 * T.fbm(N, 184, 0.5, lo=40)
  stain = np.clip(T.fbm(N, 185, 2.6) * 2.0 - 1.1, 0, 1)
  val = 0.78 + 0.13 * (tone - 0.5) + 0.10 * (grain - 0.5) - 0.10 * stain
  warm = np.array([1.0, 0.97, 0.91]); cool = np.array([0.95, 0.97, 1.0])
  alb = val[..., None] * (warm * hue[..., None] + cool * (1 - hue[..., None]))
  alb = alb * (0.38 + 0.62 * mask[..., None])
  T.save_set("shell_paver", alb, 0.75 * mask + 0.25 * grain, 0.6 + 0.2 * (1 - mask) + 0.1 * grain, 2.0)


# ---------------------------------------------------------------------------------------------------
def _sample(tex: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
  """Bilinear wrap-around lookup of a tileable map at float pixel coordinates."""
  n = tex.shape[0]
  x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
  fx = x - x0; fy = y - y0
  a = tex[y0 % n, x0 % n]; b = tex[y0 % n, (x0 + 1) % n]
  c = tex[(y0 + 1) % n, x0 % n]; d = tex[(y0 + 1) % n, (x0 + 1) % n]
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


SUN_DIR = np.array([0.42, -0.58, 0.70]) / np.linalg.norm([0.42, -0.58, 0.70])


def sky_color(d: np.ndarray) -> np.ndarray:
  """Martian daytime sky radiance (sRGB 0..1) for unit view directions d[..., 3] (world frame, Z up).

  Suspended iron-oxide dust gives Mars its butterscotch sky: pale tan at the horizon, deeper rose-brown
  overhead, a small white sun (2/3 of Earth's) wrapped in a cool blue-grey halo from forward scattering,
  thin water-ice cirrus and a dusty horizon haze that the far terrain melts into.
  """
  z = d[..., 2]
  el = np.clip(z, 0, 1)
  zen = np.array([0.52, 0.36, 0.28]); mid = np.array([0.74, 0.55, 0.40]); hor = np.array([0.90, 0.74, 0.56])
  t = el ** 0.5
  sky = np.where(t[..., None] < 0.45, hor + (mid - hor) * (t[..., None] / 0.45),
                 mid + (zen - mid) * ((t[..., None] - 0.45) / 0.55))
  cs = np.clip((d * SUN_DIR).sum(-1), -1, 1)
  halo = np.clip(cs, 0, 1)
  blue = 0.55 * halo ** 60 + 0.25 * halo ** 14
  sky = sky * (1 - blue[..., None]) + np.array([0.78, 0.84, 0.90]) * blue[..., None]
  sky = sky + (0.45 * halo ** 900)[..., None] * np.array([1.0, 0.98, 0.94])
  sky = np.where((cs > 0.99975)[..., None], np.array([1.0, 1.0, 0.98]), sky)
  # thin water-ice cirrus and dust streamers on a virtual layer, fading towards the horizon
  n = 1024
  base = 0.70 * T.fbm(n, 191, 3.0) + 0.24 * T.fbm(n, 192, 2.4, lo=5) + 0.06 * T.fbm(n, 193, 1.8, lo=16)
  streak = T.streaks(n, 194, 0, 60.0)
  k = 1.0 / np.maximum(z + 0.10, 0.02)
  px = d[..., 0] * k * 95.0; py = d[..., 1] * k * 95.0
  dens = _sample(base, px, py)
  st = _sample(streak, px * 0.7 + 200.0, py * 0.7)
  cov = np.clip((dens - 0.58) * 3.0, 0, 1) ** 1.6 * 0.45 + 0.20 * np.clip((st - 0.6) * 3.0, 0, 1) * dens
  cov *= np.clip((z - 0.03) / 0.2, 0, 1)
  sky = sky * (1 - cov[..., None]) + np.array([0.93, 0.88, 0.84]) * cov[..., None]
  # dust haze band on the horizon, continuing below it so the far plane melts into the sky
  band = np.exp(-np.maximum(z, 0) / 0.05)[..., None] * 0.35
  sky = sky * (1 - band) + np.array([0.86, 0.66, 0.48]) * band
  below = np.clip(-z * 6.0, 0, 1)[..., None]
  sky = sky * (1 - below) + np.array([0.78, 0.54, 0.38]) * below
  return np.clip(sky, 0, 1)


def _sky(n: int = 512) -> None:
  a = (np.arange(n) + 0.5) / n * 2 - 1
  s, t = np.meshgrid(a, a)          # s: image column (left->right), t: image row (top->bottom)
  one = np.ones_like(s)
  # MuJoCo cube/skybox faces (stacked top to bottom): right +X, left -X, up +Y, down -Y, front +Z, back -Z,
  # in OpenGL cube-map convention.
  faces = [(one, -t, -s), (-one, -t, s), (s, one, t), (s, -one, -t), (s, -t, one), (-s, -t, -one)]
  strips = []
  for fx, fy, fz in faces:
    g = np.stack([fx, fy, fz], -1)
    g = g / np.linalg.norm(g, axis=-1, keepdims=True)
    # MuJoCo renders the skybox rotated so that the GL "up" face (+Y) is the world zenith (+Z):
    # world = (gx, -gz, gy)
    d = np.stack([g[..., 0], -g[..., 2], g[..., 1]], -1)
    strips.append(sky_color(d))
  img = (np.clip(np.vstack(strips), 0, 1) * 255 + 0.5).astype(np.uint8)
  Image.fromarray(img, "RGB").save(os.path.join(T.TEX_DIR, "shell_sky.png"), optimize=True)


def build() -> list[str]:
  _resin(); _asphalt(); _grass(); _bark(); _foliage(); _gravel(); _tactile(); _paver()
  _sky()
  return ["shell_resin", "shell_asphalt", "shell_grass", "shell_bark", "shell_foliage", "shell_gravel",
          "shell_tactile", "shell_paver"]
