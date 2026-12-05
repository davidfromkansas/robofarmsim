"""Builds the RoboFarm One campus in Blender and exports it for MuJoCo.

  python blender/build_campus.py                # procedural build -> .blend + OBJ export
  python blender/build_campus.py --from-blend   # re-export a hand-edited blender/robofarm_one.blend
  python blender/build_campus.py --only dome,floor   # (debug) build a subset

Outputs:
  blender/robofarm_one.blend              editable Blender scene (one collection per zone)
  assets/campus/meshes/*.obj              one mesh per (collection, material)
  assets/campus/campus_manifest.json      mesh + material table read by campus.py
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import bpy

import bl_campus
import bl_core

try:
  import bl_zones
except ImportError:  # zones are optional during bring-up
  bl_zones = None

BLEND_PATH = os.path.join(HERE, "robofarm_one.blend")
OUT_DIR = os.path.join(ROOT, "assets", "campus", "meshes")


def main() -> None:
  t0 = time.time()
  args = sys.argv[1:]
  only = None
  if "--only" in args:
    only = set(args[args.index("--only") + 1].split(","))
  if "--from-blend" in args:
    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
  else:
    bl_core.reset_scene()
    B = bl_core.Builder()
    steps = [("dome", bl_campus.build_dome), ("halo", bl_campus.build_halo), ("floor", bl_campus.build_floors),
             ("signage", bl_campus.build_wayfinding), ("landscape", bl_campus.build_landscape)]
    if bl_zones is not None:
      steps += bl_zones.STEPS
    try:
      import bl_wear
      steps += bl_wear.STEPS
    except ImportError:
      pass
    for name, fn in steps:
      if only is None or name in only:
        fn(B)
    B.realize()
    if only is None:
      bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH, compress=True)
  if only is None:
    for f in os.listdir(OUT_DIR) if os.path.isdir(OUT_DIR) else []:
      if f.endswith(".obj"):
        os.remove(os.path.join(OUT_DIR, f))
  man = bl_core.export_scene(OUT_DIR, manifest_name=os.path.join("..", "campus_manifest.json"))
  nv = sum(m["verts"] for m in man["meshes"]); nf = sum(m["faces"] for m in man["meshes"])
  print(f"campus: {len(man['meshes'])} meshes, {len(man['materials'])} materials, {nv} verts, {nf} tris, {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
