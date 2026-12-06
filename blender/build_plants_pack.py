"""Builds assets/packs/plants: local-coordinate meshes for the plants that MOVE in the simulation.

  python blender/build_plants_pack.py

  lp_spray<k>   leafy side shoots that sway on spring-damped joints (base at the origin, reaching along +x)
  lp_leaf<k>    single lettuce leaves for the time-lapse heads (base at the origin, blade along +x, lying flat)
  lp_heart<k>   the tight young heart of a head
  lp_bed        the Growth Lab bench the time-lapse heads grow out of (origin at floor level, long axis x)

living_plants.py hangs these on jointed bodies; see there for how they bend and grow.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import bpy  # noqa: F401  (must precede bmesh)
import numpy as np

import bl_core as C
import bl_plants as P
from bl_core import mat

OUT = os.path.join(ROOT, "assets", "packs", "plants")
N_SPRAY, N_LEAF, N_HEART = 4, 6, 2
BED_LEN, BED_DEPTH, BED_TOP = 1.9, 0.52, 0.80
POD_X = (-0.68, -0.34, 0.0, 0.34, 0.68)

WHITE = mat("lp_powder_white", (0.94, 0.95, 0.96, 1), specular=0.45, shininess=0.6, roughness=0.45, tex="metal_painted", tile=1.2)
ALU = mat("lp_alu", (0.84, 0.86, 0.88, 1), specular=0.7, shininess=0.8, roughness=0.35, metallic=1.0, tex="steel_brushed", tile=0.5)
DARK = mat("lp_dark", (0.10, 0.11, 0.12, 1), specular=0.2, shininess=0.3, roughness=0.6, tex="plastic_grain", tile=0.6)
GLOW = mat("lp_glow", (0.35, 1.0, 0.55, 1), emission=1.0, specular=0.0)
SIGN = mat("lp_sign", (0.05, 0.07, 0.08, 1), specular=0.3, shininess=0.5)
TXT = mat("lp_sign_text", (0.96, 0.98, 0.97, 1), emission=0.6, specular=0.0)


def build(B: C.Builder) -> None:
  P.LOD = 2
  rng = np.random.default_rng(77)
  # --- swaying side shoots: a short stem with two or three compound leaves and a growing tip
  for k in range(N_SPRAY):
    acc = P.PAcc()
    ln = rng.uniform(0.34, 0.46)
    pts = [np.array([ln * t, 0.02 * math.sin(3 * t + k), 0.05 * ln * math.sin(math.pi * t) - 0.10 * ln * t * t]) for t in np.linspace(0, 1, 5)]
    P.stem(acc, P.M_STEM, pts, 0.006, 0.003, n=5)
    for j, t in enumerate((0.35, 0.65, 1.0)):
      p = pts[0] + (pts[-1] - pts[0]) * t + (0, 0, 0.05 * ln * math.sin(math.pi * t) - 0.10 * ln * t * t)
      P.tomato_leaf(acc, p, (1 if j % 2 else -1) * rng.uniform(0.5, 1.0) if t < 1 else rng.uniform(-0.2, 0.2), rng.uniform(0.6, 0.85), rng)
    if k % 2 == 0:
      P.flower_truss(acc, pts[2], rng.uniform(-1.2, 1.2), rng, n=3, white=True)
    acc.flush(B, group=f"lp_spray{k}")
  # --- lettuce leaves for the time-lapse heads (0-3 green butterhead, 4-5 red)
  for k in range(N_LEAF):
    acc = P.PAcc()
    red = k >= 4
    cell = (0, 6, 0, 4, 0, 6)[k]
    P.leaf(acc, P.M_LETTUCE_RED if red else P.M_LETTUCE, cell, (0, 0, 0), 0.0, 1.0, 1.1, 0.0, -0.25 + 0.1 * (k % 3),
           shape="spatulate" if not red else "obovate", na=8, nc=7, cup=0.45, ruffle=0.03 if not red else 0.08,
           rfreq=1.6, twist=rng.uniform(-0.15, 0.15), rng=rng)
    acc.flush(B, group=f"lp_leaf{k}")
  for k in range(N_HEART):
    acc = P.PAcc()
    P.lettuce(acc, (0, 0, 0), 1.0, rng, 2 if k else 0, 1)
    acc.flush(B, group=f"lp_heart{k}")
  # --- Growth Lab bench: the heads grow up out of net pots in a deep channel
  B.group = "lp_bed"
  L_, D_, Z = BED_LEN, BED_DEPTH, BED_TOP
  for sx in (-1, 1):
    for sy in (-1, 1):
      B.box(ALU, (sx * (L_ / 2 - 0.05), sy * (D_ / 2 - 0.05), (Z - 0.24) / 2), (0.045, 0.045, Z - 0.24))
      B.cyl(DARK, (sx * (L_ / 2 - 0.05), sy * (D_ / 2 - 0.05), 0.0), 0.035, 0.02, 10)
  B.box(ALU, (0, 0, 0.16), (L_ - 0.1, 0.03, 0.03))
  B.box(WHITE, (0, 0, Z - 0.12), (L_, D_, 0.24))                 # deep nutrient channel hides the unborn leaves
  B.box(DARK, (0, 0, Z + 0.003), (L_ - 0.04, D_ - 0.04, 0.006))   # light-tight lid
  for sy in (-1, 1):
    B.box(ALU, (0, sy * (D_ / 2 + 0.006), Z - 0.01), (L_ + 0.02, 0.012, 0.04))
  B.box(GLOW, (0, -D_ / 2 - 0.013, Z - 0.06), (L_ - 0.2, 0.004, 0.012))
  for i, x in enumerate(POD_X):
    B.lathe(WHITE, (x, 0, Z + 0.006), [(0.0, 0.0), (0.062, 0.0), (0.066, 0.012), (0.050, 0.014), (0.046, 0.004), (0.0, 0.004)], n=18)
    B.box(SIGN, (x, -D_ / 2 - 0.014, Z - 0.16), (0.16, 0.004, 0.05))
    B.text(TXT, f"DAY {i * 7:02d}", C.Frame(x, -D_ / 2 - 0.0165, 0.0, Z - 0.16), 0.026, depth=0.0)
  # back sign
  for sx in (-1, 1):
    B.box(ALU, (sx * (L_ / 2 - 0.12), D_ / 2 - 0.03, Z + 0.33), (0.02, 0.02, 0.66))
  B.box(SIGN, (0, D_ / 2 - 0.03, Z + 0.62), (L_ - 0.1, 0.02, 0.2))
  B.box(GLOW, (0, D_ / 2 - 0.042, Z + 0.515), (L_ - 0.1, 0.004, 0.01))
  B.text(TXT, "GROWTH LAB", C.Frame(0, D_ / 2 - 0.042, 0.0, Z + 0.645), 0.075, depth=0.0)
  B.text(TXT, "five weeks of growth, replayed while you watch", C.Frame(0, D_ / 2 - 0.042, 0.0, Z + 0.565), 0.028, depth=0.0)


def main() -> None:
  C.reset_scene()
  B = C.Builder()
  build(B)
  B.realize()
  mesh_dir = os.path.join(OUT, "meshes")
  os.makedirs(mesh_dir, exist_ok=True)
  for f in os.listdir(mesh_dir):
    if f.endswith(".obj"):
      os.remove(os.path.join(mesh_dir, f))
  man = C.export_scene(mesh_dir, manifest_name=os.path.join("..", "manifest.json"))
  print(f"plants pack: {len(man['meshes'])} meshes, {sum(m['verts'] for m in man['meshes'])} verts")


if __name__ == "__main__":
  main()
