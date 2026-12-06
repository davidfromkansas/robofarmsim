"""Generates every procedural texture set:  python blender/build_textures.py [module ...]

Each blender/tex_*.py module exposes build() -> list of texture-set names written to assets/textures.
"""
import glob
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import texlib

if __name__ == "__main__":
  mods = sys.argv[1:] or sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(HERE, "tex_*.py")))
  names = []
  for m in mods:
    names += importlib.import_module(m).build()
    print(m, "ok")
  texlib.preview(names, os.path.join(HERE, "textures_preview.png"))
  print(len(names), "texture sets ->", texlib.TEX_DIR)
