"""Turns scanned ground textures (Poly Haven, CC0) into the Martian terrain texture sets.

  python -I tools/import_scans.py <dir with rocks_ground_01/ rock_face/ unzipped>

Writes assets/textures/mars_scan_{gravel,cliff} from the scans and mars_scan_sand from
assets/terrain/sources/martian_ground_4k_seamless.jpeg: _{albedo,normal,rough}.png (2048 px). The scans keep every real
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


# David's generated Martian textures (assets/terrain/sources): file, output set, roughness, normal strength,
# dark-pebble relief (sand: grey pebbles stand proud of the dust), how much tile-sized blotches are evened out
GENERATED = [
    ("martian_ground_4k_seamless.jpeg", "mars_scan_sand", 0.94, 1.5, True, 0.6),
    ("martian_gravel_slope.png", "mars_scan_gravel", 0.90, 2.2, False, 0.8),
    ("martian_cliff_rock.png", "mars_scan_cliff", 0.86, 2.6, False, 0.5),
    ("martian_rover_road.png", "mars_scan_road", 0.92, 1.8, True, 0.2),             # tread marks run top to bottom
    ("martian_pad_paving.png", "mars_scan_pad", 0.85, 2.4, False, 0.15),            # 4 x 4 pavers, about 4 m: keeps its own tone
    ("martian_boulder_surface.png", "mars_scan_boulder", 0.84, 2.8, False, 0.5),   # loose rocks: keeps its own dark tone
]


def _seamless(a: np.ndarray, band: float = 0.08) -> np.ndarray:
  """Cross-fades the outer band into the half-shifted image, so the edges wrap exactly even if the generator's
  seam is a little off."""
  n = a.shape[0]
  t = (np.arange(n) + 0.5) / n
  w1 = np.clip(np.minimum(t, 1 - t) / band, 0, 1); w1 = w1 * w1 * (3 - 2 * w1)
  w = (w1[:, None] * w1[None, :])[..., None]
  return a * w + np.roll(a, (n // 2, n // 2), (0, 1)) * (1 - w)


def generated() -> None:
  """Colours are kept as generated; tile-sized light / dark patches are evened out, the edges are made to wrap,
  and the relief is read off the picture for the normal map."""
  import texlib as T
  for fname, name, rough, nstr, pebbles, even in GENERATED:
    im = Image.open(os.path.join(ROOT, "assets", "terrain", "sources", fname)).convert("RGB")
    a = np.asarray(im.resize((N, N), Image.BOX) if im.size[0] != N else im, dtype=np.float64) / 255.0
    a = _seamless(a)
    lum = a.mean(-1)
    low = _blur_wrap(lum, N / 14.0)
    a = a * (1.0 + even * (low.mean() / np.maximum(low, 1e-3) - 1.0))[..., None]
    src = a
    a = np.clip(a, 0, 1) ** 0.62           # the sim's renderer darkens and reddens textures; lift so it lands on the source look
    lum = src.mean(-1)
    if pebbles:
      sat = src.max(-1) - src.min(-1)
      peb = np.clip((0.20 - sat) / 0.10, 0, 1) * np.clip((0.45 - lum) / 0.12, 0, 1)   # grey + dark = basalt pebble
      h = 0.55 * _blur_wrap(lum, 2.0) + 0.9 * _blur_wrap(peb, 1.5)
    else:
      h = _blur_wrap(lum, 1.5) - 0.7 * _blur_wrap(lum, 24.0)       # lit stone tops high, dusty gaps low
      h = (h - h.min()) / max(h.max() - h.min(), 1e-9)
    if name == "mars_scan_sand":
      sand_mean = a.reshape(-1, 3).mean(0)
    elif "boulder" not in name and "pad" not in name:
      # terrain materials meet along hard face edges: keep the overall tone next to the sand's so the joins do not show
      a = a * ((0.86 if "cliff" in name else 0.93) * sand_mean / a.reshape(-1, 3).mean(0))
    if "pad" in name:
      a = a * 0.86                           # pale pavers glare next to the sand at full strength
    T.save_set(name, a, h, rough, nstr)
    nrm = (np.clip(T.normal_from_height(h, nstr), 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(nrm, "RGB").resize((N // 2, N // 2), Image.BOX).save(os.path.join(T.TEX_DIR, f"{name}_normal.png"), optimize=True)
    print(name, a.reshape(-1, 3).mean(0).round(2))


if __name__ == "__main__":
  generated()
  if len(sys.argv) < 2:
    sys.exit(0)

  sys.exit(main())
