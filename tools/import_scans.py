"""Turns scanned ground textures (Poly Haven, CC0) into the Martian terrain texture sets.

  python -I tools/import_scans.py <dir with red_dirt_mud_01/ rocks_ground_01/ rock_face/ unzipped>

Writes assets/textures/mars_scan_{sand,gravel,cliff}_{albedo,normal,rough}.png (2048 px). The scans keep every real
grain, pebble and crack; only the colour is pulled to Mars (iron-oxide orange) and the broad light / dark patches are
flattened so the tile does not visibly repeat across the plain.
"""
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "blender"))
Image.MAX_IMAGE_PIXELS = None
N = 2048

# scan folder, output set, Mars colour (mean), how far the hue is pulled to it, normal strength, roughness
SCANS = [
    ("red_dirt_mud_01", "mars_scan_sand", (0.77, 0.49, 0.30), 0.70, 1.6, 0.94),
    ("rocks_ground_01", "mars_scan_gravel", (0.71, 0.45, 0.28), 0.85, 2.0, 0.90),
    ("rock_face", "mars_scan_cliff", (0.55, 0.35, 0.23), 0.70, 2.6, 0.86),
]


def _blur_wrap(a: np.ndarray, sigma: float) -> np.ndarray:
  from scipy.ndimage import gaussian_filter
  return gaussian_filter(a, sigma, mode="wrap")


def main() -> None:
  import texlib as T
  src = sys.argv[1]
  for folder, name, target, pull, nstr, rough in SCANS:
    d = os.path.join(src, folder, "textures")
    diff = np.asarray(Image.open(os.path.join(d, f"{folder}_diff_4k.jpg")).convert("RGB").resize((N, N), Image.BOX), dtype=np.float64) / 255.0
    disp = np.asarray(Image.open(os.path.join(d, f"{folder}_disp_4k.png")).resize((N, N), Image.BOX), dtype=np.float64)
    if disp.ndim == 3:
      disp = disp[..., 0]
    disp = disp - _blur_wrap(disp, N / 40.0)                         # same for the relief: no tile-sized humps
    disp = (disp - disp.min()) / max(disp.max() - disp.min(), 1e-9)
    lum = diff.mean(-1)
    low = _blur_wrap(lum, N / 40.0)
    flat = (lum / np.maximum(low, 1e-3)) * low.mean()                 # no broad blotches -> no visible repeat
    flat2 = flat.mean() + 0.8 * (flat - flat.mean())
    flat2 = np.minimum(flat2, flat.mean() * 1.45)                     # bright quartz pebbles would read as litter on Mars
    diff = diff * (flat2 / np.maximum(lum, 1e-3))[..., None]
    flat = flat2
    target = np.array(target)
    own = diff * (target / diff.reshape(-1, 3).mean(0))               # scan's own hues, re-centred on Mars
    mono = (flat / flat.mean())[..., None] * target                   # pure iron-oxide tint
    alb = own * (1 - pull) + mono * pull
    T.save_set(name, alb, disp, rough, nstr)
    # save_set halves the normal map with a filter that does not wrap, which draws a faint line at every repeat
    nrm = (np.clip(T.normal_from_height(disp, nstr), 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(nrm, "RGB").resize((N // 2, N // 2), Image.BOX).save(os.path.join(T.TEX_DIR, f"{name}_normal.png"), optimize=True)
    print(name, (alb.reshape(-1, 3).mean(0)).round(2))


if __name__ == "__main__":
  sys.exit(main())
