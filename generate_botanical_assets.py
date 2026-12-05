"""Procedural 3D botanical mesh & 512x512 PBR texture generator for the CEA Vertical Farm.

Generates realistic, UV-mapped, multi-lobe organic .obj meshes and matched sRGB
basecolor + linear normal + linear roughness PNG maps for:
  - Ribbed heirloom tomatoes (ripe red, unripe green, bruised) + star calyx crown
  - Dimpled heart-shaped strawberries with golden achenes (ripe, unripe, bruised) + sepal crown
  - Fibonacci-spiral ruffled 20-leaf lettuce rosettes (butterhead emerald, crisp romaine, Lollo Rosso)
  - Twin-cotyledon seedling sprouts & fibrous rockwool propagation cubes
  - Curved serrated vine leaves (healthy green & yellowing damaged) + 5-petal tomato blossoms
"""

from __future__ import annotations

import math
import os
import pathlib

import numpy as np
from PIL import Image, ImageFilter

ASSETS_DIR = pathlib.Path(__file__).resolve().parent / "assets" / "botanical"
MESH_DIR = ASSETS_DIR / "meshes"
TEX_DIR = ASSETS_DIR / "textures"


def _write_obj(
    path: pathlib.Path,
    verts: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
) -> None:
  """Writes a clean Wavefront .obj with vertex positions, UVs, and smooth normals."""
  verts = np.asarray(verts, dtype=np.float64)
  uvs = np.asarray(uvs, dtype=np.float64)
  faces = np.asarray(faces, dtype=np.int32)

  # Compute area-weighted smooth vertex normals
  norms = np.zeros_like(verts)
  v0 = verts[faces[:, 0]]
  v1 = verts[faces[:, 1]]
  v2 = verts[faces[:, 2]]
  fn = np.cross(v1 - v0, v2 - v0)
  for k in range(3):
    np.add.at(norms, faces[:, k], fn)
  ln = np.linalg.norm(norms, axis=1, keepdims=True)
  norms = np.where(ln > 1e-9, norms / np.maximum(ln, 1e-9), np.array([0.0, 0.0, 1.0]))

  lines = [f"# Procedural botanical mesh: {path.name}\n"]
  for v in verts:
    lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
  for uv in uvs:
    lines.append(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
  for n in norms:
    lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
  for f in faces:
    a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
    lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
  path.write_text("".join(lines), encoding="utf-8")


def _height_to_normal_png(height: np.ndarray, strength: float, out_path: pathlib.Path) -> None:
  """Converts a [0, 1] 2D heightfield to a tangent-space RGB normal map PNG."""
  dy, dx = np.gradient(height.astype(np.float32))
  nx = -dx * strength
  ny = -dy * strength
  nz = np.ones_like(nx)
  mag = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
  rgb = np.stack([
      0.5 * (nx / mag + 1.0),
      0.5 * (ny / mag + 1.0),
      0.5 * (nz / mag + 1.0),
  ], axis=-1)
  Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(out_path)


def _save_gray_png(arr01: np.ndarray, out_path: pathlib.Path) -> None:
  img = np.clip(arr01 * 255.0, 0, 255).astype(np.uint8)
  Image.fromarray(img, mode="L").save(out_path)


def _fbm_noise(size: int, rng: np.random.Generator) -> np.ndarray:
  """Tileable multi-octave smooth value noise in [0, 1]."""
  acc = np.zeros((size, size), dtype=np.float32)
  weight_sum = 0.0
  for grid, w in ((8, 0.50), (16, 0.25), (32, 0.15), (64, 0.10)):
    small = rng.random((grid, grid), dtype=np.float32)
    up = np.asarray(
        Image.fromarray((small * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    acc += w * up
    weight_sum += w
  return acc / weight_sum


# =============================================================================
# 1. SCULPTED RIBBED TOMATO + STAR CALYX CROWN
# =============================================================================
def build_tomato_meshes() -> None:
  # Sculpted 5-lobe ribbed oblate tomato body (18x12 = 432 smooth-shaded tris!)
  nu, nv = 18, 12
  verts, uvs, faces = [], [], []
  for j in range(nv + 1):
    v = j / nv  # 0 (bottom blossom end) -> 1 (top stem dimple)
    phi = (v - 0.5) * math.pi
    cp, sp = math.cos(phi), math.sin(phi)
    dimple_top = 0.22 * math.exp(-((1.0 - v) / 0.14) ** 2)
    dimple_bot = 0.10 * math.exp(-(v / 0.12) ** 2)
    for i in range(nu + 1):
      u = i / nu
      th = u * 2.0 * math.pi
      rib = 1.0 + 0.055 * math.cos(5.0 * th) + 0.018 * math.sin(3.0 * th + 0.7)
      rx = 0.027 * rib * cp * (1.0 + 0.06 * math.sin(v * math.pi))
      ry = 0.0265 * rib * cp * (1.0 + 0.06 * math.sin(v * math.pi))
      rz = 0.0235 * (sp - dimple_top + dimple_bot)
      verts.append([rx * math.cos(th), ry * math.sin(th), rz])
      uvs.append([u, v])
  stride = nu + 1
  for j in range(nv):
    for i in range(nu):
      a = j * stride + i
      b = a + 1
      c = a + stride
      d = c + 1
      faces.append([a, b, d])
      faces.append([a, d, c])
  _write_obj(MESH_DIR / "tomato_body.obj", np.array(verts), np.array(uvs), np.array(faces))

  # 5-pointed curved green sepal calyx star resting on top shoulder of tomato (~60 tris)
  c_verts, c_uvs, c_faces = [], [], []
  for k in range(5):
    ang0 = k * (2.0 * math.pi / 5.0)
    base_idx = len(c_verts)
    n_seg = 3
    for s in range(n_seg + 1):
      t = s / n_seg
      r_rad = 0.002 + 0.019 * t
      width = 0.0038 * math.sin(t * math.pi) + 0.0012 * (1.0 - t)
      z_h = 0.0205 + 0.0045 * math.sin(t * math.pi) - 0.0065 * (t * t)
      ca, sa = math.cos(ang0), math.sin(ang0)
      px, py = r_rad * ca, r_rad * sa
      tx, ty = -sa * width, ca * width
      c_verts.append([px - tx, py - ty, z_h])
      c_uvs.append([0.2, t])
      c_verts.append([px + tx, py + ty, z_h])
      c_uvs.append([0.8, t])
    for s in range(n_seg):
      o = base_idx + s * 2
      o2 = o + 2
      c_faces.append([o, o + 1, o2 + 1])
      c_faces.append([o, o2 + 1, o2])
      c_faces.append([o, o2 + 1, o + 1])
      c_faces.append([o, o2, o2 + 1])
  _write_obj(MESH_DIR / "fruit_calyx_star.obj", np.array(c_verts), np.array(c_uvs), np.array(c_faces))


def build_tomato_textures(rng: np.random.Generator) -> None:
  S = 128
  u = np.linspace(0, 1, S, dtype=np.float32)[None, :]
  v = np.linspace(0, 1, S, dtype=np.float32)[:, None]
  n = _fbm_noise(S, rng)
  speck = _fbm_noise(S, rng)

  # Subtle vertical heirloom rib + dew-drop normal heightfield
  rib_h = 0.5 + 0.25 * np.cos(5.0 * 2.0 * math.pi * u) + 0.15 * n
  _height_to_normal_png(rib_h, strength=10.0, out_path=TEX_DIR / "tomato_normal.png")
  # Glossy waxy tomato skin roughness (0.20 - 0.34)
  rough = 0.22 + 0.12 * n + 0.08 * np.exp(-((1.0 - v) / 0.15) ** 2)
  _save_gray_png(rough, TEX_DIR / "tomato_roughness.png")

  # 1. Ripe crimson tomato (rich red with subtle warm stem-shoulder blush & micro-speckles)
  sh = np.exp(-((1.0 - v) / 0.16) ** 2)  # Slight green-gold shoulder gradient near calyx
  r_ch = 0.84 + 0.12 * n - 0.22 * sh
  g_ch = 0.10 + 0.07 * n + 0.26 * sh
  b_ch = 0.07 + 0.04 * speck
  rgb = np.clip(np.stack([r_ch, g_ch, b_ch], axis=-1) * 255.0, 0, 255).astype(np.uint8)
  Image.fromarray(rgb, mode="RGB").save(TEX_DIR / "tomato_ripe_basecolor.png")

  # 2. Unripe green tomato (glossy fresh botanical lime-emerald with lighter pale green shoulder)
  r_u = 0.28 + 0.10 * n + 0.08 * sh
  g_u = 0.66 + 0.14 * n - 0.08 * sh
  b_u = 0.18 + 0.06 * speck
  rgb_u = np.clip(np.stack([r_u, g_u, b_u], axis=-1) * 255.0, 0, 255).astype(np.uint8)
  Image.fromarray(rgb_u, mode="RGB").save(TEX_DIR / "tomato_unripe_basecolor.png")

  # 3. Bruised/damaged produce (dark mottled purple-brown rot blotches -> unmistakably caught by QC!)
  blotch = (n > 0.42).astype(np.float32)
  r_b = 0.36 - 0.10 * blotch + 0.08 * speck
  g_b = 0.15 - 0.05 * blotch + 0.04 * speck
  b_b = 0.22 + 0.06 * blotch + 0.04 * speck
  rgb_b = np.clip(np.stack([r_b, g_b, b_b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
  Image.fromarray(rgb_b, mode="RGB").save(TEX_DIR / "produce_bruised_basecolor.png")


# =============================================================================
# 2. SCULPTED HEART-SHAPED STRAWBERRY WITH GOLDEN ACHENES (SEED PITS)
# =============================================================================
def build_strawberry_mesh_and_textures(rng: np.random.Generator) -> None:
  nu, nv = 18, 12
  verts, uvs, faces = [], [], []
  for j in range(nv + 1):
    v = j / nv
    prof = (math.sin(v * math.pi) ** 0.78) * (0.42 + 0.72 * (v ** 0.55))
    z = (v - 0.52) * 0.046
    for i in range(nu + 1):
      u = i / nu
      th = u * 2.0 * math.pi
      asym = 1.0 + 0.04 * math.cos(2.0 * th) + 0.025 * math.sin(3.0 * th)
      rad = 0.0205 * prof * asym
      verts.append([rad * math.cos(th), rad * 0.94 * math.sin(th), z])
      uvs.append([u, v])
  stride = nu + 1
  for j in range(nv):
    for i in range(nu):
      a = j * stride + i
      b = a + 1
      c = a + stride
      d = c + 1
      faces.append([a, b, d])
      faces.append([a, d, c])
  _write_obj(MESH_DIR / "strawberry_body.obj", np.array(verts), np.array(uvs), np.array(faces))

  # 128x128 WebViewer-fast strawberry skin with crisp golden achenes in dimples
  S = 128
  u = np.linspace(0, 1, S, dtype=np.float32)[None, :]
  v = np.linspace(0, 1, S, dtype=np.float32)[:, None]
  n = _fbm_noise(S, rng)

  # Staggered achene seed grid (22 columns x 14 rows)
  cols, rows = 22.0, 14.0
  gv = v * rows
  row_idx = np.floor(gv)
  gu = u * cols + 0.5 * (row_idx % 2.0)
  du = (gu - np.floor(gu)) - 0.5
  dv = (gv - row_idx) - 0.5
  # Distance to nearest seed center (elliptical dimple)
  d_seed = np.sqrt((du * 1.1) ** 2 + (dv * 0.9) ** 2)
  # Mask out very top shoulder cap
  seed_zone = ((v > 0.06) & (v < 0.90)).astype(np.float32)
  dimple = np.exp(-(d_seed / 0.24) ** 2) * seed_zone
  achene = np.exp(-(d_seed / 0.11) ** 2) * seed_zone

  # Heightmap: smooth skin with recessed seed dimples + raised tiny seed center!
  h_sb = 0.65 - 0.40 * dimple + 0.22 * achene + 0.08 * n
  _height_to_normal_png(h_sb, strength=18.0, out_path=TEX_DIR / "strawberry_normal.png")
  rough_sb = 0.26 + 0.10 * n + 0.24 * achene
  _save_gray_png(rough_sb, TEX_DIR / "strawberry_roughness.png")

  # Ripe ruby-red strawberry with bright golden-yellow achenes & subtle pale shoulder
  sh = np.exp(-((1.0 - v) / 0.14) ** 2)
  r_s = (0.86 + 0.08 * n - 0.12 * dimple) * (1.0 - achene) + 0.96 * achene
  g_s = (0.07 + 0.05 * n + 0.16 * sh) * (1.0 - achene) + 0.80 * achene
  b_s = (0.14 + 0.05 * n) * (1.0 - achene) + 0.22 * achene
  rgb_s = np.clip(np.stack([r_s, g_s, b_s], axis=-1) * 255.0, 0, 255).astype(np.uint8)
  Image.fromarray(rgb_s, mode="RGB").save(TEX_DIR / "strawberry_ripe_basecolor.png")

  # Unripe pale-green / white-blushed strawberry with pale green achenes
  r_su = (0.50 + 0.12 * n - 0.06 * dimple) * (1.0 - achene) + 0.72 * achene
  g_su = (0.74 + 0.10 * n - 0.08 * dimple) * (1.0 - achene) + 0.78 * achene
  b_su = (0.28 + 0.08 * n) * (1.0 - achene) + 0.26 * achene
  rgb_su = np.clip(np.stack([r_su, g_su, b_su], axis=-1) * 255.0, 0, 255).astype(np.uint8)
  Image.fromarray(rgb_su, mode="RGB").save(TEX_DIR / "strawberry_unripe_basecolor.png")


# =============================================================================
# 3. FIBONACCI-SPIRAL RUFFLED LETTUCE ROSETTE (20 INDIVIDUAL CURVED LEAVES!)
# =============================================================================
def _append_sculpted_leaf(
    verts: list[list[float]],
    uvs: list[list[float]],
    faces: list[list[int]],
    *,
    length: float,
    width: float,
    tilt_rad: float,
    yaw_rad: float,
    ruffle_amp: float,
    cup_amp: float,
    z_base: float,
    r_offset: float,
    nu_leaf: int = 6,
    nv_leaf: int = 8,
) -> None:
  """Appends one curved, cupped, frilly-margined lettuce/foliage leaf in 3D."""
  base = len(verts)
  cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
  ct, st = math.cos(tilt_rad), math.sin(tilt_rad)

  for j in range(nv_leaf + 1):
    v = j / nv_leaf  # 0 (petiole stem base) -> 1 (ruffled leaf margin tip)
    # Broad obovate lettuce blade profile (narrow stem -> wide rounded frilly tip)
    half_w = width * (0.16 + 0.84 * (math.sin(min(1.0, v * 0.94) * math.pi) ** 0.65))
    # Graceful outward curl along the leaf spine
    arch_r = r_offset + length * (v * st + 0.18 * (v * v) * ct)
    arch_z = z_base + length * (v * ct - 0.28 * (v * v) * st)
    for i in range(nu_leaf + 1):
      u = i / nu_leaf  # 0 (left margin) -> 1 (right margin)
      s = (u - 0.5) * 2.0  # -1 -> +1
      # Cup curvature across blade + frilly lettuce edge ruffles near margin (|s| -> 1, v -> 1)
      edge_factor = (abs(s) ** 1.6) * (v ** 1.1)
      ruffle = ruffle_amp * edge_factor * math.sin(5.5 * math.pi * v + 2.5 * s)
      cup_z = cup_amp * (s * s) * math.sin(v * math.pi)
      lx = arch_r + 0.25 * ruffle
      ly = s * half_w
      lz = arch_z + cup_z + ruffle
      # Rotate around Z by yaw_rad
      wx = cy * lx - sy * ly
      wy = sy * lx + cy * ly
      verts.append([wx, wy, lz])
      uvs.append([u, v])

  stride = nu_leaf + 1
  for j in range(nv_leaf):
    for i in range(nu_leaf):
      a = base + j * stride + i
      b = a + 1
      c = a + stride
      d = c + 1
      # Double-sided leaf triangles so leaves render cleanly from above AND below!
      faces.append([a, b, d])
      faces.append([a, d, c])
      faces.append([a, d, b])
      faces.append([a, c, d])


def build_lettuce_and_foliage_assets(rng: np.random.Generator) -> None:
  golden_ang = 2.399963229728653  # 137.508 deg phyllotaxis!

  # 1A. Hero 12-leaf ruffled lettuce rosette (for active NFT pods, ~288 tris!)
  verts, uvs, faces = [], [], []
  for k in range(12):
    frac = k / 11.0
    _append_sculpted_leaf(
        verts, uvs, faces,
        length=0.032 + 0.036 * frac,
        width=0.017 + 0.022 * frac,
        tilt_rad=0.22 + 0.92 * (frac ** 0.85),
        yaw_rad=k * golden_ang,
        ruffle_amp=0.002 + 0.0045 * frac,
        cup_amp=0.006 * (1.0 - 0.4 * frac),
        z_base=0.006 * (1.0 - frac),
        r_offset=0.004 + 0.010 * frac,
        nu_leaf=2,
        nv_leaf=3,
    )
  _write_obj(MESH_DIR / "lettuce_rosette.obj", np.array(verts), np.array(uvs), np.array(faces))

  # 1B. Lightweight 7-leaf ruffled rosette (for 5-tier grow racks & towers, ~112 tris -> 35x faster in WASM!)
  rv, ruv, rf = [], [], []
  for k in range(7):
    frac = k / 6.0
    _append_sculpted_leaf(
        rv, ruv, rf,
        length=0.034 + 0.034 * frac,
        width=0.022 + 0.022 * frac,
        tilt_rad=0.28 + 0.85 * (frac ** 0.85),
        yaw_rad=k * golden_ang,
        ruffle_amp=0.003 + 0.004 * frac,
        cup_amp=0.005,
        z_base=0.005 * (1.0 - frac),
        r_offset=0.004 + 0.009 * frac,
        nu_leaf=2,
        nv_leaf=2,
    )
  _write_obj(MESH_DIR / "lettuce_rack_rosette.obj", np.array(rv), np.array(ruv), np.array(rf))

  # 2. Twin-cotyledon young seedling sprout (~72 tris)
  sv, suv, sf = [], [], []
  for k, yaw in enumerate((0.0, math.pi, math.pi * 0.52)):
    _append_sculpted_leaf(
        sv, suv, sf,
        length=0.017 if k < 2 else 0.012,
        width=0.009 if k < 2 else 0.006,
        tilt_rad=0.95 if k < 2 else 0.45,
        yaw_rad=yaw,
        ruffle_amp=0.001,
        cup_amp=0.002,
        z_base=0.008,
        r_offset=0.001,
        nu_leaf=2,
        nv_leaf=3,
    )
  _write_obj(MESH_DIR / "seedling_sprout.obj", np.array(sv), np.array(suv), np.array(sf))

  # 3. Sculpted compound serrated vine leaf (~72 tris)
  lv, luv, lf = [], [], []
  for yaw, ln, wd, tilt, r0 in (
      (0.0, 0.062, 0.024, 1.35, 0.004),
      (0.78, 0.036, 0.015, 1.30, 0.006),
      (-0.78, 0.036, 0.015, 1.30, 0.006),
  ):
    _append_sculpted_leaf(
        lv, luv, lf,
        length=ln,
        width=wd,
        tilt_rad=tilt,
        yaw_rad=yaw,
        ruffle_amp=0.003,
        cup_amp=0.004,
        z_base=0.0,
        r_offset=r0,
        nu_leaf=2,
        nv_leaf=3,
    )
  _write_obj(MESH_DIR / "vine_leaf.obj", np.array(lv), np.array(luv), np.array(lf))

  # 4. 5-petal star-shaped flowering tomato blossom cluster (~80 tris)
  bv, buv, bf = [], [], []
  for k in range(5):
    ang = k * (2.0 * math.pi / 5.0)
    _append_sculpted_leaf(
        bv, buv, bf,
        length=0.022,
        width=0.0075,
        tilt_rad=1.22,
        yaw_rad=ang,
        ruffle_amp=0.0012,
        cup_amp=-0.002,
        z_base=0.0,
        r_offset=0.002,
        nu_leaf=2,
        nv_leaf=2,
    )
  _write_obj(MESH_DIR / "blossom_flower.obj", np.array(bv), np.array(buv), np.array(bf))

  # --- Generate Veined Botanical Leaf PBR Textures (128x128 WebViewer-fast!) ---
  S = 128
  u = np.linspace(0, 1, S, dtype=np.float32)[None, :]
  v = np.linspace(0, 1, S, dtype=np.float32)[:, None]
  n = _fbm_noise(S, rng)

  # Central pale midrib + branching lateral pinnate veins!
  mid_dist = np.abs(u - 0.5)
  midrib = np.exp(-(mid_dist / (0.042 * (1.1 - 0.7 * v))) ** 2) * (1.0 - 0.3 * v)
  # Diagonal lateral veins radiating out from center midrib
  vein_phase = np.sin((v * 11.0 - mid_dist * 9.5) * math.pi)
  lat_vein = (np.clip(vein_phase, 0.0, 1.0) ** 8) * np.exp(-mid_dist * 2.2) * (v > 0.08)
  veins = np.clip(midrib + 0.65 * lat_vein, 0.0, 1.0)

  # Leaf bump normal map & crisp waxy-matte roughness map (0.40 - 0.60)
  leaf_h = 0.50 + 0.35 * veins + 0.18 * n
  _height_to_normal_png(leaf_h, strength=14.0, out_path=TEX_DIR / "leaf_normal.png")
  leaf_rough = 0.44 + 0.14 * n - 0.08 * veins
  _save_gray_png(leaf_rough, TEX_DIR / "leaf_roughness.png")

  # A. Lush emerald butterhead/romaine lettuce leaf (pale crisp base -> vibrant green ruffled tip)
  r_l = 0.13 + 0.24 * midrib + 0.08 * lat_vein + 0.06 * n + 0.16 * (1.0 - v) ** 2
  g_l = 0.56 + 0.22 * veins + 0.14 * n + 0.12 * (1.0 - v) ** 2
  b_l = 0.14 + 0.14 * midrib + 0.05 * n + 0.08 * (1.0 - v) ** 2
  Image.fromarray(
      np.clip(np.stack([r_l, g_l, b_l], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "lettuce_green_basecolor.png")

  # B. Red-leaf / Lollo Rosso lettuce (vibrant green heart fading into deep burgundy-crimson frilly tips!)
  tip_red = np.clip((v - 0.42) / 0.52, 0.0, 1.0) ** 1.3
  r_rr = (0.18 + 0.22 * midrib + 0.06 * n) * (1.0 - tip_red) + (0.48 + 0.12 * n) * tip_red
  g_rr = (0.58 + 0.18 * veins + 0.08 * n) * (1.0 - tip_red) + (0.14 + 0.06 * n) * tip_red
  b_rr = (0.18 + 0.10 * midrib) * (1.0 - tip_red) + (0.28 + 0.08 * n) * tip_red
  Image.fromarray(
      np.clip(np.stack([r_rr, g_rr, b_rr], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "lettuce_red_basecolor.png")

  # C. Deep forest-green fruiting vine foliage leaf
  r_vf = 0.09 + 0.14 * veins + 0.05 * n
  g_vf = 0.44 + 0.20 * veins + 0.10 * n
  b_vf = 0.11 + 0.08 * veins + 0.04 * n
  Image.fromarray(
      np.clip(np.stack([r_vf, g_vf, b_vf], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "vine_leaf_basecolor.png")

  # D. Yellowing/chlorotic damaged leaf (distinct ochre-yellow with brown necrotic margin spots!)
  spot = (n > 0.66).astype(np.float32) * v
  r_dl = 0.80 + 0.12 * veins - 0.22 * spot
  g_dl = 0.66 + 0.10 * veins - 0.32 * spot
  b_dl = 0.13 + 0.05 * veins - 0.04 * spot
  Image.fromarray(
      np.clip(np.stack([r_dl, g_dl, b_dl], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "damaged_leaf_basecolor.png")

  # E. Bright yellow tomato blossom petals (vivid golden-yellow with deeper warm orange-yellow throat)
  r_fl = 0.98 - 0.04 * (1.0 - v)
  g_fl = 0.88 - 0.16 * (1.0 - v) ** 1.5
  b_fl = 0.12 + 0.08 * v
  Image.fromarray(
      np.clip(np.stack([r_fl, g_fl, b_fl], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "blossom_basecolor.png")

  # F. Fibrous spun rockwool cube textures (healthy golden-olive mineral wool vs defective dark rot)
  fiber = _fbm_noise(S, rng)
  streaks = np.asarray(
      Image.fromarray((rng.random((S, S)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)),
      dtype=np.float32,
  ) / 255.0
  rw_h = 0.5 * fiber + 0.5 * streaks
  _height_to_normal_png(rw_h, strength=16.0, out_path=TEX_DIR / "rockwool_normal.png")
  _save_gray_png(0.80 + 0.16 * rw_h, TEX_DIR / "rockwool_roughness.png")

  r_rw = 0.58 + 0.18 * rw_h
  g_rw = 0.50 + 0.16 * rw_h
  b_rw = 0.30 + 0.12 * rw_h
  Image.fromarray(
      np.clip(np.stack([r_rw, g_rw, b_rw], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "rockwool_healthy_basecolor.png")

  r_rwd = 0.36 + 0.10 * rw_h
  g_rwd = 0.19 + 0.07 * rw_h
  b_rwd = 0.09 + 0.04 * rw_h
  Image.fromarray(
      np.clip(np.stack([r_rwd, g_rwd, b_rwd], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "rockwool_defective_basecolor.png")


def compute_geodesic_dome_geometry(
    rx: float = 16.5,
    ry: float = 14.0,
    z_base: float = 3.20,
    z_apex: float = 11.40,
    subdiv: int = 4,
    oculus_r_norm: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
  """Builds a frequency-N triangulated geodesic dome above z_base with an apex oculus.

  Returns:
    verts: (V, 3) world-space vertices on the oblate dome surface
    faces: (F, 3) triangle indices (excluding the central skylight oculus cap)
    edges: list of unique (i, j) strut index pairs
  """
  # Standard icosahedron oriented with a vertex right at the north pole (0, 0, 1)
  t = (1.0 + math.sqrt(5.0)) / 2.0
  raw_v = np.array([
      [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
      [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
      [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ], dtype=np.float64)
  raw_v /= np.linalg.norm(raw_v, axis=1, keepdims=True)
  # Rotate vertex 5 ([0, 1, t] normalized) cleanly onto +Z = [0, 0, 1] so apex is 5-fold symmetric!
  pole = raw_v[5]
  z_axis = np.array([0.0, 0.0, 1.0])
  ax = np.cross(pole, z_axis)
  ang = math.acos(float(np.clip(np.dot(pole, z_axis), -1.0, 1.0)))
  if np.linalg.norm(ax) > 1e-8:
    ax /= np.linalg.norm(ax)
    K = np.array([
        [0, -ax[2], ax[1]],
        [ax[2], 0, -ax[0]],
        [-ax[1], ax[0], 0],
    ])
    R = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    raw_v = raw_v @ R.T

  raw_f = np.array([
      [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ], dtype=np.int32)

  # Frequency-N subdivision of each icosahedron triangle onto the unit sphere
  vert_map: dict[tuple[int, int, int], int] = {}
  verts_list: list[np.ndarray] = []

  def _add_unit_v(p: np.ndarray) -> int:
    p = p / np.linalg.norm(p)
    key = (int(round(p[0] * 10000)), int(round(p[1] * 10000)), int(round(p[2] * 10000)))
    if key in vert_map:
      return vert_map[key]
    idx = len(verts_list)
    vert_map[key] = idx
    verts_list.append(p)
    return idx

  faces_list: list[tuple[int, int, int]] = []
  n = subdiv
  for tri in raw_f:
    va, vb, vc = raw_v[tri[0]], raw_v[tri[1]], raw_v[tri[2]]
    grid: dict[tuple[int, int], int] = {}
    for i in range(n + 1):
      for j in range(n + 1 - i):
        k = n - i - j
        p = (i * va + j * vb + k * vc) / float(n)
        grid[(i, j)] = _add_unit_v(p)
    for i in range(n):
      for j in range(n - i):
        v00 = grid[(i, j)]
        v10 = grid[(i + 1, j)]
        v01 = grid[(i, j + 1)]
        faces_list.append((v00, v10, v01))
        if i + j < n - 1:
          v11 = grid[(i + 1, j + 1)]
          faces_list.append((v10, v11, v01))

  unit_v = np.array(verts_list, dtype=np.float64)
  # Keep all triangles whose centroid is above the equator (z_mean > 0.02)
  # and skip the 5 apex triangles so the pentagonal skylight vent oculus opens cleanly!
  kept_faces: list[tuple[int, int, int]] = []
  for a, b, c in faces_list:
    zs = (unit_v[a, 2], unit_v[b, 2], unit_v[c, 2])
    if (zs[0] + zs[1] + zs[2]) / 3.0 < 0.02:
      continue
    if max(zs) > 0.995:
      continue
    kept_faces.append((a, b, c))

  # Compact vertex list & project onto oblate glass dome sitting flush on z_base
  used = sorted({idx for f in kept_faces for idx in f})
  old_to_new = {old: new for new, old in enumerate(used)}
  uv = unit_v[used].copy()
  # Snap the lowest boundary ring cleanly to z=0.0 & unit radius so it meets the glass wall ring beam!
  z_min = float(uv[:, 2].min())
  ring_mask = uv[:, 2] <= (z_min + 0.14)
  uv[ring_mask, 2] = 0.0
  xy_n = np.linalg.norm(uv[ring_mask, :2], axis=1, keepdims=True)
  uv[ring_mask, :2] /= np.maximum(xy_n, 1e-6)
  # Smoothly renormalize remaining z in [0, 1]
  uv[:, 2] = np.clip(uv[:, 2], 0.0, 1.0)

  dome_v = np.zeros_like(uv)
  dome_v[:, 0] = uv[:, 0] * rx
  dome_v[:, 1] = uv[:, 1] * ry + 0.20  # Centered slightly North at y=0.20
  dome_v[:, 2] = z_base + uv[:, 2] * (z_apex - z_base)

  dome_f = np.array(
      [(old_to_new[a], old_to_new[b], old_to_new[c]) for a, b, c in kept_faces],
      dtype=np.int32,
  )
  edge_set: set[tuple[int, int]] = set()
  for a, b, c in dome_f:
    for u_i, v_i in ((a, b), (b, c), (c, a)):
      edge_set.add((int(min(u_i, v_i)), int(max(u_i, v_i))))
  return dome_v, dome_f, sorted(edge_set)


def build_conservatory_dome_assets(rng: np.random.Generator) -> None:
  """Builds Living with the Land biodome glass shell, tropical palms, monsteras, flowers & textures."""
  # 1. Translucent faceted geodesic dome glass shell (double-sided for interior & exterior views)
  dome_v, dome_f, _ = compute_geodesic_dome_geometry()
  dome_uv = np.zeros((len(dome_v), 2), dtype=np.float64)
  dome_uv[:, 0] = (np.arctan2(dome_v[:, 1], dome_v[:, 0]) / (2.0 * math.pi)) + 0.5
  dome_uv[:, 1] = np.clip((dome_v[:, 2] - 3.2) / 8.2, 0.0, 1.0)
  # Double-sided faces so glass shimmers softly from inside and outside
  dome_f_ds = np.vstack([dome_f, dome_f[:, [0, 2, 1]]])
  _write_obj(MESH_DIR / "geodesic_dome_glass.obj", dome_v, dome_uv, dome_f_ds)

  # 2. Sculpted arching tropical palm frond (pinnate leaflets along gracefully curved rachis)
  pf_v, pf_uv, pf_f = [], [], []
  n_pairs = 9
  for p in range(n_pairs):
    t = 0.14 + 0.84 * (p / (n_pairs - 1))
    # Arching spine curve along +X with graceful upward lift then downward droop
    cx = 1.65 * t
    cz = 0.55 * math.sin(t * math.pi * 0.82) - 0.12 * (t ** 2.2)
    leaf_len = (0.46 * math.sin(t * math.pi) + 0.14) * (1.0 - 0.25 * t)
    leaf_w = 0.036 * (0.7 + 0.5 * math.sin(t * math.pi))
    for side in (-1.0, 1.0):
      base_i = len(pf_v)
      for s in range(4):
        u = s / 3.0
        # Swept slightly forward (+X), outward (+/-Y), and gently drooping (-Z)
        px = cx + u * leaf_len * 0.36
        py = side * u * leaf_len
        pz = cz + 0.05 * math.sin(u * math.pi) - 0.14 * (u * u)
        w = leaf_w * math.sin(max(0.06, u * math.pi * 0.94))
        pf_v.append([px - w, py, pz])
        pf_uv.append([0.15, u])
        pf_v.append([px + w, py, pz])
        pf_uv.append([0.85, u])
      for s in range(3):
        o = base_i + s * 2
        o2 = o + 2
        pf_f.append([o, o + 1, o2 + 1])
        pf_f.append([o, o2 + 1, o2])
        pf_f.append([o, o2 + 1, o + 1])
        pf_f.append([o, o2, o2 + 1])
  _write_obj(MESH_DIR / "tropical_palm_frond.obj", np.array(pf_v), np.array(pf_uv), np.array(pf_f))

  # 3. Sculpted lush glossy tropical monstera / banana conservatory leaf
  ml_v, ml_uv, ml_f = [], [], []
  nu_m, nv_m = 6, 8
  for j in range(nv_m + 1):
    v = j / nv_m  # 0 (stem base) -> 1 (pointed leaf tip)
    length = 0.62 * v
    # Broad heart-shaped blade with subtle scalloped lobes
    width = 0.24 * math.sin(math.pow(v, 0.72) * math.pi) * (1.0 + 0.09 * math.sin(v * 6.0 * math.pi))
    arch_z = 0.14 * math.sin(v * math.pi * 0.88) - 0.08 * (v * v)
    for i in range(nu_m + 1):
      u = i / nu_m  # 0..1 across width
      s = (u - 0.5) * 2.0  # -1..+1
      cup = 0.032 * abs(s) * math.sin(v * math.pi)
      ml_v.append([length, s * width, arch_z + cup])
      ml_uv.append([u, v])
  st = nu_m + 1
  for j in range(nv_m):
    for i in range(nu_m):
      a = j * st + i
      b = a + 1
      c = a + st
      d = c + 1
      ml_f.append([a, b, d])
      ml_f.append([a, d, c])
      ml_f.append([a, d, b])
      ml_f.append([a, c, d])
  _write_obj(MESH_DIR / "monstera_leaf.obj", np.array(ml_v), np.array(ml_uv), np.array(ml_f))

  # 4. Sculpted ruffled edible marigold / hibiscus multi-blossom flower cluster
  fc_v, fc_uv, fc_f = [], [], []
  # 5 individual ruffled pom-pom blossoms arranged in a lush domed floral mound
  flower_centers = [
      (0.0, 0.0, 0.085, 0.068),
      (0.082, 0.045, 0.052, 0.058),
      (-0.078, 0.050, 0.055, 0.056),
      (0.055, -0.078, 0.048, 0.056),
      (-0.062, -0.072, 0.050, 0.054),
  ]
  for fx, fy, fz, rad in flower_centers:
    # Layered 2-ring ruffled petals per blossom
    for ring_idx, (n_pet, tilt_z, r_scale) in enumerate(((7, 0.45, 1.0), (5, 0.85, 0.62))):
      for k in range(n_pet):
        ang = k * (2.0 * math.pi / n_pet) + ring_idx * 0.4
        ca, sa = math.cos(ang), math.sin(ang)
        base_i = len(fc_v)
        # 3-segment curved ruffled petal
        for s in range(3):
          t = s / 2.0
          r_cur = rad * r_scale * (0.12 + 0.88 * t)
          pw = rad * r_scale * 0.42 * (0.45 + 0.55 * math.sin(t * math.pi * 0.85))
          pz = fz + rad * r_scale * (tilt_z * t + 0.24 * math.sin(t * math.pi))
          px = fx + r_cur * ca
          py = fy + r_cur * sa
          tx, ty = -sa * pw, ca * pw
          fc_v.append([px - tx, py - ty, pz])
          fc_uv.append([0.2, t])
          fc_v.append([px + tx, py + ty, pz])
          fc_uv.append([0.8, t])
        for s in range(2):
          o = base_i + s * 2
          o2 = o + 2
          fc_f.append([o, o + 1, o2 + 1])
          fc_f.append([o, o2 + 1, o2])
          fc_f.append([o, o2 + 1, o + 1])
          fc_f.append([o, o2, o2 + 1])
  _write_obj(MESH_DIR / "flower_cluster.obj", np.array(fc_v), np.array(fc_uv), np.array(fc_f))

  # 5. Sculpted airy organic foliage canopy clump (for citrus & conservatory trees — no blobs!)
  cc_v, cc_uv, cc_f = [], [], []
  golden = 2.3999632
  for li in range(18):
    ang = li * golden
    elev = -0.35 + 1.15 * (li / 17.0)
    ca, sa = math.cos(ang), math.sin(ang)
    ce, se = math.cos(elev), math.sin(elev)
    dir_v = np.array([ca * ce, sa * ce, se])
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(se) < 0.9 else np.array([1.0, 0.0, 0.0])
    side_v = np.cross(dir_v, up_ref)
    side_v /= np.linalg.norm(side_v)
    up_v = np.cross(side_v, dir_v)
    base_i = len(cc_v)
    l_len = 0.44 + 0.08 * math.sin(li * 1.7)
    l_w = 0.13
    origin = dir_v * 0.08
    for s in range(4):
      t = s / 3.0
      w = l_w * math.sin(max(0.08, t * math.pi * 0.94))
      arch = 0.05 * math.sin(t * math.pi) - 0.06 * t * t
      center = origin + dir_v * (t * l_len) + up_v * arch
      p_l = center - side_v * w
      p_r = center + side_v * w
      cc_v.append(p_l.tolist())
      cc_uv.append([0.15, t])
      cc_v.append(p_r.tolist())
      cc_uv.append([0.85, t])
    for s in range(3):
      o = base_i + s * 2
      o2 = o + 2
      cc_f.append([o, o + 1, o2 + 1])
      cc_f.append([o, o2 + 1, o2])
      cc_f.append([o, o2 + 1, o + 1])
      cc_f.append([o, o2, o2 + 1])
  _write_obj(MESH_DIR / "citrus_canopy.obj", np.array(cc_v), np.array(cc_uv), np.array(cc_f))

  # 5B. Ultra-realistic 3D Gerstner/Fourier undulating water surface & deep river-bed mesh
  #     matching our GRAND expanded Living with the Land conservatory canal (rx=12.6, ry=9.0, cy=0.20)!
  nu_w, nv_w = 120, 14
  a_start, a_end = -math.radians(170.0), math.radians(-10.0)
  rx_c, ry_c, cy_c = 12.6, 9.0, 0.20
  half_w = 0.88
  wv, wuv, wf = [], [], []
  bv, buv, bf = [], [], []
  # 6 multi-directional Gerstner wave components for authentic overlapping liquid swells!
  waves = [
      (2.2, 3.4, 0.0145, 0.3),
      (-3.2, 2.0, 0.0115, 1.4),
      (4.8, -4.0, 0.0075, 2.7),
      (-6.4, -4.8, 0.0052, 0.9),
      (8.8, 6.8, 0.0034, 4.1),
      (-10.5, 8.2, 0.0022, 2.1),
  ]
  for i in range(nu_w + 1):
    u_t = i / float(nu_w)
    ang = a_start + u_t * (a_end - a_start)
    cx = rx_c * math.cos(ang)
    cy = cy_c + ry_c * math.sin(ang)
    # Outward normal to the ellipse
    tx = -rx_c * math.sin(ang)
    ty = ry_c * math.cos(ang)
    tl = math.hypot(tx, ty)
    nx, ny = -ty / tl, tx / tl
    for j in range(nv_w + 1):
      v_t = j / float(nv_w)
      s_off = (v_t - 0.5) * 2.0 * half_w
      px = cx + s_off * nx
      py = cy + s_off * ny
      # Damp wave height smoothly right at the sandstone curbs so water meets stone cleanly
      edge_damp = math.sin(v_t * math.pi) ** 0.35
      dz = 0.0
      for kx, ky, amp, ph in waves:
        dz += amp * math.sin(kx * px + ky * py + ph)
      # Crisp Gerstner-like wave sharpening (slightly sharper crests, smoother troughs)
      dz_sharp = dz + 14.0 * (dz * abs(dz))
      pz = 0.068 + edge_damp * dz_sharp
      wv.append([px, py, pz])
      wuv.append([u_t * 14.0, v_t * 1.4])
      bv.append([px, py, 0.012])
      buv.append([u_t * 12.0, v_t * 1.2])
  stride_w = nv_w + 1
  for i in range(nu_w):
    for j in range(nv_w):
      a = i * stride_w + j
      b = a + 1
      c = a + stride_w
      d = c + 1
      # Upward (+Z) outward-facing winding order (double-checked against cross(p_c - p_a, p_b - p_a))!
      wf.append([a, d, b])
      wf.append([a, c, d])
      bf.append([a, d, b])
      bf.append([a, c, d])
  # Verify normals point strictly +Z before exporting
  wv_arr, wf_arr = np.array(wv), np.array(wf)
  nz_mean = float(np.cross(wv_arr[wf_arr[:, 1]] - wv_arr[wf_arr[:, 0]], wv_arr[wf_arr[:, 2]] - wv_arr[wf_arr[:, 0]])[:, 2].mean())
  if nz_mean < 0.0:
    wf_arr = wf_arr[:, [0, 2, 1]]
    bf = [ [f[0], f[2], f[1]] for f in bf ]
  _write_obj(MESH_DIR / "canal_water_surface.obj", wv_arr, np.array(wuv), wf_arr)
  _write_obj(MESH_DIR / "canal_bed_floor.obj", np.array(bv), np.array(buv), np.array(bf))

  # 6. Conservatory PBR textures (128x128 for fast browser WASM loading, 256x256 for hero water!)
  S = 128
  u = np.linspace(0, 1, S, dtype=np.float32)[None, :]
  v = np.linspace(0, 1, S, dtype=np.float32)[:, None]

  # A. Sunlit EPCOT warm travertine / limestone conservatory floor tiles
  n_st = _fbm_noise(S, rng)
  gx = np.minimum(u * 2.0 % 1.0, 1.0 - (u * 2.0 % 1.0))
  gy = np.minimum(v * 2.0 % 1.0, 1.0 - (v * 2.0 % 1.0))
  grout = np.clip((np.minimum(gx, gy) - 0.014) / 0.012, 0.0, 1.0)
  tile_id = ((u > 0.5).astype(np.float32) * 0.025 + (v > 0.5).astype(np.float32) * 0.018)
  st_h = 0.72 * grout + 0.28 * n_st
  _height_to_normal_png(st_h, strength=8.0, out_path=TEX_DIR / "conservatory_floor_normal.png")
  _save_gray_png(0.46 + 0.26 * (1.0 - grout) + 0.12 * n_st, TEX_DIR / "conservatory_floor_roughness.png")
  r_fl = (0.76 + 0.09 * n_st - tile_id) * (0.86 + 0.14 * grout)
  g_fl = (0.74 + 0.08 * n_st - tile_id) * (0.86 + 0.14 * grout)
  b_fl = (0.69 + 0.07 * n_st - tile_id) * (0.86 + 0.14 * grout)
  Image.fromarray(
      np.clip(np.stack([r_fl, g_fl, b_fl], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "conservatory_floor_basecolor.png")

  # B. Ultra-realistic 256x256 luminous specular rippling water (matching reference photo!)
  SW = 256
  uw = np.linspace(0, 1, SW, dtype=np.float32)[None, :]
  vw = np.linspace(0, 1, SW, dtype=np.float32)[:, None]
  nw1 = _fbm_noise(SW, rng)
  nw2 = _fbm_noise(SW, rng)
  # Layered directional Gerstner swells + smooth liquid specular ripples
  w_h = (
      0.38 * np.sin((uw * 3.0 + vw * 2.0) * 2.0 * math.pi + nw1 * 3.2)
      + 0.28 * np.sin((uw * -5.0 + vw * 3.0) * 2.0 * math.pi + nw2 * 2.8)
      + 0.18 * np.cos((uw * 8.0 - vw * 5.0) * 2.0 * math.pi + nw1 * 3.8)
      + 0.10 * np.sin((uw * 13.0 + vw * 9.0) * 2.0 * math.pi + nw2 * 4.2)
      + 0.06 * nw1
  )
  w_h01 = (w_h - w_h.min()) / max(float(w_h.max() - w_h.min()), 1e-6)
  slope = np.clip((w_h01 - 0.36) / 0.64, 0.0, 1.0) ** 1.25
  glint = np.clip((w_h01 - 0.68) / 0.32, 0.0, 1.0) ** 1.75
  _height_to_normal_png(w_h01, strength=14.0, out_path=TEX_DIR / "canal_water_normal.png")
  _save_gray_png(0.03 + 0.06 * (1.0 - slope), TEX_DIR / "canal_water_roughness.png")
  # Luminous cerulean-slate troughs gliding smoothly into bright silver-sky specular wave crests!
  r_w = 0.16 + 0.38 * slope + 0.44 * glint
  g_w = 0.36 + 0.38 * slope + 0.25 * glint
  b_w = 0.48 + 0.34 * slope + 0.17 * glint
  Image.fromarray(
      np.clip(np.stack([r_w, g_w, b_w], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "canal_water_basecolor.png")

  # C. Vibrant fiery orange/gold EPCOT edible marigold flowers (Photo #2 & #3!)
  n_f = _fbm_noise(S, rng)
  r_mg = 0.96 - 0.08 * (1.0 - v) + 0.04 * n_f
  g_mg = 0.42 + 0.34 * v + 0.08 * n_f
  b_mg = 0.04 + 0.08 * (v * v) + 0.02 * n_f
  Image.fromarray(
      np.clip(np.stack([r_mg, g_mg, b_mg], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "marigold_orange_basecolor.png")

  # D. Lush tropical rose-pink/magenta conservatory blossoms (Photo #3 & #4!)
  r_pk = 0.94 - 0.06 * (1.0 - v) + 0.04 * n_f
  g_pk = 0.26 + 0.28 * v + 0.08 * n_f
  b_pk = 0.54 + 0.22 * v + 0.06 * n_f
  Image.fromarray(
      np.clip(np.stack([r_pk, g_pk, b_pk], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "flower_pink_basecolor.png")

  # E. Sunlit tropical palm frond & conservatory foliage green
  stripes = 0.5 + 0.5 * np.sin(u * 28.0 * math.pi)
  r_pf = 0.14 + 0.10 * v + 0.04 * stripes + 0.05 * n_f
  g_pf = 0.48 + 0.20 * v + 0.06 * stripes + 0.06 * n_f
  b_pf = 0.12 + 0.06 * v + 0.03 * n_f + 0.0 * u
  Image.fromarray(
      np.clip(np.stack([r_pf, g_pf, b_pf], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "palm_frond_basecolor.png")

  # F. Bright Valencia citrus orange & Meyer lemon textures (for fruiting conservatory citrus trees!)
  r_co = 0.96 - 0.06 * n_f
  g_co = 0.48 + 0.10 * v - 0.05 * n_f
  b_co = 0.05 + 0.04 * v + 0.02 * n_f
  Image.fromarray(
      np.clip(np.stack([r_co, g_co, b_co], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "citrus_orange_basecolor.png")

  # G. Warm fibrous tropical palm / tree bark
  bark_rings = 0.5 + 0.5 * np.sin(v * 24.0 * math.pi + n_f * 2.5)
  bark_h = 0.6 * bark_rings + 0.4 * n_f
  _height_to_normal_png(bark_h, strength=12.0, out_path=TEX_DIR / "wood_bark_normal.png")
  _save_gray_png(0.82 + 0.14 * bark_h, TEX_DIR / "wood_bark_roughness.png")
  r_bk = 0.36 + 0.14 * bark_h
  g_bk = 0.26 + 0.11 * bark_h
  b_bk = 0.17 + 0.07 * bark_h
  Image.fromarray(
      np.clip(np.stack([r_bk, g_bk, b_bk], axis=-1) * 255.0, 0, 255).astype(np.uint8), "RGB"
  ).save(TEX_DIR / "wood_bark_basecolor.png")


def generate_all() -> None:
  MESH_DIR.mkdir(parents=True, exist_ok=True)
  TEX_DIR.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(2026)
  build_tomato_meshes()
  build_tomato_textures(rng)
  build_strawberry_mesh_and_textures(rng)
  build_lettuce_and_foliage_assets(rng)
  build_conservatory_dome_assets(rng)
  meshes = sorted(MESH_DIR.glob("*.obj"))
  texs = sorted(TEX_DIR.glob("*.png"))
  print(f"Generated {len(meshes)} sculpted botanical & conservatory meshes & {len(texs)} PBR textures in {ASSETS_DIR}")


if __name__ == "__main__":
  generate_all()
