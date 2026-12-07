"""Builds the `mars` mesh pack: the driving cargo rover of the Martian exterior (mars_fleet.py).

    python blender/build_mars_pack.py            # -> assets/packs/mars/{manifest.json, meshes/*.obj}

Groups are modelled in the local frame of the MuJoCo body they ride on:
  rover_body      the planar base (origin on the ground under the middle axle, +x forward, +z up)
  rover_wheel_l   one wheel, origin at its hub, axle along +y, hub cap facing +y (left side)
  rover_wheel_r   the same, hub cap facing -y (right side)
The parked rover at the dispatch dock is part of the static campus (bl_mars.rover); this is the same
vehicle with free-spinning wheels.
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import bpy  # noqa: F401  (must precede bmesh)

import bl_core as C
from bl_core import Builder, Frame
import bl_mars as M

PACK_DIR = os.path.join(ROOT, "assets", "packs", "mars")
BODY_V0 = M.ROVER_WHEELS_V[1]          # body origin sits under the middle axle


def build() -> dict:
  C.reset_scene()
  B = Builder()
  # rover modelled along +v; the body frame drives along +x: rotate -90 deg about z, shift the middle axle to 0
  M.rover(B, Frame(-BODY_V0, 0.0, -math.pi / 2), wheels=False, tag="RF1-04")
  for g in list(B.buckets):
    if g[0] != "rover_body":
      B.buckets[("rover_body", g[1])] = B.buckets.pop(g)
  for side, name in ((1, "rover_wheel_l"), (-1, "rover_wheel_r")):
    B.group = name
    # _rover_wheel puts the hub at (u, v, r) with the axle along u; u -> -y after the -90 deg turn
    M._rover_wheel(B, Frame(0.0, 0.0, -math.pi / 2, z=-M.ROVER_WHEEL_R), 0.0, 0.0, -side, M.ROVER_WHEEL_R)
    for g in list(B.buckets):
      if g[0] == "mars_rover":
        B.buckets[(name, g[1])] = B.buckets.pop(g)
  B.realize()
  man = C.export_scene(os.path.join(PACK_DIR, "meshes"), manifest_name=os.path.join("..", "manifest.json"))
  used = {m["material"] for m in man["meshes"]}
  man["materials"] = {k: v for k, v in C.PALETTE.items() if k in used}
  with open(os.path.join(PACK_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(man, fh, indent=1)
  return man


if __name__ == "__main__":
  import glob
  for f in glob.glob(os.path.join(PACK_DIR, "meshes", "*.obj")):
    os.remove(f)
  man = build()
  print("mars pack:", len(man["meshes"]), "meshes,", sum(m["verts"] for m in man["meshes"]), "verts ->", PACK_DIR)
