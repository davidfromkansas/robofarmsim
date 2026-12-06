"""Procedural, seamlessly tileable PBR texture sets for RoboFarm One (numpy + Pillow, no bpy).

A texture set is three PNGs in assets/textures:  <name>_albedo.png (sRGB),
<name>_normal.png (tangent space, OpenGL +Y) and <name>_rough.png (linear).
Use it from Blender code with  bl_core.mat("floor", (1, 1, 1, 1), tex="<name>", tile=2.0).

Every generator here wraps at the edges, so textures tile without seams.
Keep sets at 512 px (1024 only for hero surfaces): every pixel ships in the model.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_DIR = os.path.join(ROOT, "assets", "textures")


def rng(seed: int) -> np.random.Generator:
  return np.random.default_rng(seed)


def grid(n: int):
  """(u, v) in [0,1) with u along x (columns) and v along y (rows)."""
  a = (np.arange(n) + 0.5) / n
  return np.meshgrid(a, a)


def fbm(n: int, seed: int, beta: float = 2.0, lo: float = 1.0, hi: float | None = None) -> np.ndarray:
  """Tileable fractal noise in [0,1]: white noise shaped by a 1/f^beta spectrum (band lo..hi cycles)."""
  r = rng(seed)
  f = np.fft.fft2(r.standard_normal((n, n)))
  fx = np.fft.fftfreq(n) * n
  k = np.hypot(*np.meshgrid(fx, fx))
  amp = np.where(k >= lo, 1.0 / np.maximum(k, 1e-6) ** (beta / 2.0), 0.0)
  if hi is not None:
    amp = np.where(k <= hi, amp, 0.0)
  out = np.real(np.fft.ifft2(f * amp))
  out -= out.min()
  return out / max(out.max(), 1e-9)


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
  """Wrapping gaussian blur (works on HxW or HxWxC)."""
  n = a.shape[0]
  fx = np.fft.fftfreq(n)
  g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx[None, :] ** 2 + fx[:, None] ** 2))
  if a.ndim == 3:
    g = g[..., None]
  return np.real(np.fft.ifft2(np.fft.fft2(a, axes=(0, 1)) * g, axes=(0, 1)))


def voronoi(n: int, cells: int, seed: int, jitter: float = 0.9):
  """Tileable Voronoi. Returns (d1, d2, cell_id): nearest / second-nearest distance (cell units) and id."""
  r = rng(seed)
  px = (np.arange(cells)[None, :] + 0.5 + (r.random((cells, cells)) - 0.5) * jitter)
  py = (np.arange(cells)[:, None] + 0.5 + (r.random((cells, cells)) - 0.5) * jitter)
  u, v = grid(n)
  u = u * cells; v = v * cells
  ci = np.floor(u).astype(int); cj = np.floor(v).astype(int)
  d1 = np.full((n, n), 9.0); d2 = np.full((n, n), 9.0); cid = np.zeros((n, n), int)
  for dj in (-1, 0, 1):
    for di in (-1, 0, 1):
      jj = (cj + dj) % cells; ii = (ci + di) % cells
      qx = px[jj, ii] + (ci + di - ii); qy = py[jj, ii] + (cj + dj - jj)
      d = np.hypot(u - qx, v - qy)
      closer = d < d1
      d2 = np.where(closer, d1, np.minimum(d2, d))
      cid = np.where(closer, jj * cells + ii, cid)
      d1 = np.where(closer, d, d1)
  return d1, d2, cid


def tiles(n: int, nx: int, ny: int, gap: float = 0.03, stagger: float = 0.0):
  """Tile / brick / panel layout. Returns (mask 1=tile 0=joint, tile_id). gap is a fraction of a tile."""
  u, v = grid(n)
  row = np.floor(v * ny)
  uu = u * nx + stagger * (row % 2)
  fu = uu - np.floor(uu); fv = v * ny - row
  edge = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv) * (nx / ny if ny else 1))
  mask = np.clip((edge - gap / 2) / max(gap / 2, 1e-6), 0, 1)
  tid = (row * nx + np.floor(uu) % nx).astype(int)
  return mask, tid


def per_id(ids: np.ndarray, seed: int) -> np.ndarray:
  """A random value in [0,1] per integer id (per tile, per Voronoi cell...)."""
  return rng(seed).random(int(ids.max()) + 1)[ids]


def streaks(n: int, seed: int, along: int = 0, length: float = 40.0) -> np.ndarray:
  """Brushed-metal / wood-grain style directional streaks in [0,1]. along=0 -> streaks run along u."""
  a = rng(seed).standard_normal((n, n))
  f = np.fft.fft2(a)
  fx = np.fft.fftfreq(n)
  kx, ky = np.meshgrid(fx, fx)
  k_long, k_cross = (kx, ky) if along == 0 else (ky, kx)
  g = np.exp(-2.0 * (np.pi * length) ** 2 * k_long ** 2) * np.exp(-2.0 * (np.pi * 0.6) ** 2 * k_cross ** 2)
  out = np.real(np.fft.ifft2(f * g))
  out -= out.min()
  return out / max(out.max(), 1e-9)


def scratches(n: int, count: int, seed: int, length=(0.05, 0.3), width=(1, 2), angle: float | None = None,
              spread: float = 180.0, curve: float = 0.0) -> np.ndarray:
  """Tileable mask in [0,1] of random scratches / scuff lines. Lengths are fractions of the tile,
  widths in pixels at 512 (scaled with n), angle/spread in degrees (None = any direction),
  curve > 0 bends them into arcs (tyre scuffs, wipe marks)."""
  from PIL import Image as _I, ImageDraw as _D
  r = rng(seed)
  ss = 2
  im = _I.new("L", (n * ss, n * ss), 0)
  dr = _D.Draw(im)
  for _ in range(count):
    x0, y0 = r.random(2) * n * ss
    L = r.uniform(*length) * n * ss
    a = np.radians((r.uniform(0, 180) if angle is None else angle + r.uniform(-spread, spread) * 0.5))
    w = max(1, int(round(r.uniform(*width) * ss * n / 512)))
    k = r.uniform(-curve, curve)
    pts = []
    for t in np.linspace(0, 1, 9 if curve else 2):
      aa = a + k * (t - 0.5)
      pts.append((x0 + np.cos(aa) * L * (t - 0.5), y0 + np.sin(aa) * L * (t - 0.5) + (k * L * (t - 0.5) ** 2 if curve else 0)))
    v = int(r.uniform(90, 255))
    for ox in (-n * ss, 0, n * ss):
      for oy in (-n * ss, 0, n * ss):
        dr.line([(px + ox, py + oy) for px, py in pts], fill=v, width=w)
  return np.asarray(im.resize((n, n), _I.LANCZOS), dtype=np.float64) / 255.0


def spots(n: int, count: int, seed: int, r=(0.01, 0.05), soft: float = 0.5, ring: float = 0.0,
          squash: float = 1.0) -> np.ndarray:
  """Tileable mask in [0,1] of random blobs (stains, chips, water spots, smudges). Radii are fractions
  of the tile, soft = edge softness 0..1, ring > 0 keeps only a dried-edge ring of that relative
  width, squash stretches blobs along v (drips)."""
  g = rng(seed)
  u, v = grid(n)
  out = np.zeros((n, n))
  for _ in range(count):
    cx, cy = g.random(2)
    rad = g.uniform(*r)
    du = np.abs(u - cx); du = np.minimum(du, 1 - du)
    dv = np.abs(v - cy); dv = np.minimum(dv, 1 - dv)
    d = np.hypot(du, dv / squash) / rad
    m = np.clip((1.0 - d) / max(soft, 1e-3), 0, 1)
    if ring > 0:
      m = m * np.clip((d - (1 - ring)) / ring * 2.0, 0, 1) + 0.25 * m
    out = np.maximum(out, m * g.uniform(0.5, 1.0))
  return np.clip(out, 0, 1)


def warp(a: np.ndarray, seed: int, amount: float = 0.02, scale: float = 2.2) -> np.ndarray:
  """Tileable domain warp: displaces a field by smooth noise so shapes look organic, not stamped."""
  n = a.shape[0]
  dx = (fbm(n, seed, scale) - 0.5) * 2 * amount * n
  dy = (fbm(n, seed + 1, scale) - 0.5) * 2 * amount * n
  yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
  return a[(yy + dy).astype(int) % n, (xx + dx).astype(int) % n]


def ramp(t: np.ndarray, stops) -> np.ndarray:
  """Colour ramp: t in [0,1] -> RGB via [(pos, (r,g,b)), ...]."""
  pos = np.array([s[0] for s in stops]); cols = np.array([s[1] for s in stops], float)
  return np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], axis=-1)


def normal_from_height(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
  """Tileable tangent-space normal map (RGB in [0,1]) from a height field in [0,1]."""
  n = h.shape[0]
  dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * n / 64.0
  dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * n / 64.0
  nx, ny, nz = -dx * strength, -dy * strength, np.ones_like(h)
  l = np.sqrt(nx * nx + ny * ny + nz * nz)
  return np.stack([nx / l, ny / l, nz / l], -1) * 0.5 + 0.5


def save_set(name: str, albedo: np.ndarray, height: np.ndarray | None = None, rough: np.ndarray | float = 0.6,
             normal_strength: float = 2.0) -> None:
  """Writes <name>_albedo/_normal/_rough.png. albedo HxWx3 in [0,1] (sRGB values), rough HxW or scalar."""
  os.makedirs(TEX_DIR, exist_ok=True)
  n = albedo.shape[0]

  def u8(a):
    return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)

  Image.fromarray(u8(albedo[..., :3]), "RGB").save(os.path.join(TEX_DIR, f"{name}_albedo.png"), optimize=True)
  if height is None:
    height = np.full((n, n), 0.5)
  # normal + roughness ship at half resolution: they carry soft detail and every pixel is in the model
  half = (max(n // 2, 128), max(n // 2, 128))
  Image.fromarray(u8(normal_from_height(height, normal_strength)), "RGB").resize(half, Image.LANCZOS).save(
      os.path.join(TEX_DIR, f"{name}_normal.png"), optimize=True)
  r = np.full((n, n), float(rough)) if np.isscalar(rough) else rough
  Image.fromarray(u8(np.stack([r, r, r], -1)), "RGB").resize(half, Image.LANCZOS).save(
      os.path.join(TEX_DIR, f"{name}_rough.png"), optimize=True)


def preview(names, path: str, size: int = 256) -> None:
  """Contact sheet (albedo over normal, each tiled 2x2) for a quick look at texture sets."""
  sheet = Image.new("RGB", (size * len(names), size * 2), (30, 30, 30))
  for i, nm in enumerate(names):
    for j, role in enumerate(("albedo", "normal")):
      im = Image.open(os.path.join(TEX_DIR, f"{nm}_{role}.png")).convert("RGB").resize((size // 2, size // 2))
      for a in range(2):
        for b in range(2):
          sheet.paste(im, (i * size + a * size // 2, j * size + b * size // 2))
  sheet.save(path)
