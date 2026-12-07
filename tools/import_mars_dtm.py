"""Cuts a patch of real Martian terrain out of a NASA HiRISE DTM (+ optional orthophoto) for the exterior.

    python -I tools/import_mars_dtm.py <DTEEC_...IMG> [--ortho <..._ORTHO.JP2>] [--size 900] [--center auto|ROW,COL]
                                       [--out assets/terrain]

Writes  assets/terrain/mars_dtm.npz   heights (float32, metres, relative to the site), metres per pixel
        assets/textures/mars_ortho_*.png  orthophoto of the same patch in Mars colour (if --ortho)

The DTM is a PDS3 .IMG (attached label, 32-bit IEEE float, MISSING_CONSTANT for no-data). With
--center auto the patch is centred on the flattest fully covered spot (a sensible pad for the dome).
blender/bl_mars.py picks the patch up automatically on the next `python blender/build_campus.py`.
Only numpy + Pillow are needed, so this runs anywhere (e.g. next to an 800 MB download).
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_label(path: str) -> dict:
  with open(path, "rb") as fh:
    head = fh.read(65536).decode("latin-1")
  lab = {}
  for key in ("RECORD_BYTES", "LINES", "LINE_SAMPLES", "SAMPLE_BITS", "SAMPLE_TYPE", "MISSING_CONSTANT",
              "MAP_SCALE", "VALID_MINIMUM", "VALID_MAXIMUM"):
    m = re.search(rf"^\s*{key}\s*=\s*([^\r\n]+)", head, re.M)
    if m:
      lab[key] = m.group(1).strip().strip('"')
  m = re.search(r"^\s*\^IMAGE\s*=\s*(\d+)(\s*<BYTES>)?", head, re.M)
  rec = int(lab["RECORD_BYTES"])
  lab["offset"] = (int(m.group(1)) - 1) if (m and m.group(2)) else (int(m.group(1)) - 1) * rec
  return lab


def load_dtm(path: str) -> tuple[np.ndarray, float, float]:
  lab = read_label(path)
  lines, samples = int(lab["LINES"]), int(lab["LINE_SAMPLES"])
  st = lab.get("SAMPLE_TYPE", "PC_REAL")
  dt = "<f4" if st.startswith("PC") or "LSB" in st else ">f4"
  a = np.memmap(path, dtype=dt, mode="r", offset=lab["offset"], shape=(lines, samples))
  scale = float(re.match(r"[\d.Ee+-]+", lab.get("MAP_SCALE", "1.0")).group(0))
  miss = lab.get("MISSING_CONSTANT", "")
  try:
    missing = float(miss)
  except ValueError:
    missing = -3.4028226550889045e38      # PDS IEEE "N/A" value used by HiRISE DTMs
  return a, scale, missing


def pick_center(a: np.ndarray, size: int, missing: float) -> tuple[int, int]:
  """Flattest fully valid spot (coarse search on a 1/8 grid)."""
  step = 8
  sub = np.asarray(a[::step, ::step], dtype=np.float64)
  valid = (sub > -1e30) & (sub != missing)
  half = size // 2 // step + 1
  best, best_rc = 1e18, None
  for r in range(half, sub.shape[0] - half, 4):
    for c in range(half, sub.shape[1] - half, 4):
      if not valid[r - half:r + half, c - half:c + half].all():
        continue
      pad = sub[r - 6:r + 7, c - 6:c + 7]                          # ~100 m around the dome
      rough = float(np.std(pad))
      relief = float(np.ptp(sub[r - half:r + half, c - half:c + half]))
      score = rough - 0.02 * min(relief, 120.0)                   # flat pad, but lively surroundings
      if score < best:
        best, best_rc = score, (r * step, c * step)
  if best_rc is None:
    raise SystemExit("no fully covered window of that size in this DTM; try a smaller --size")
  return best_rc


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("dtm", help="HiRISE DTEEC .IMG, or 'bake' to only rebuild the textures from assets/terrain")
  ap.add_argument("--ortho")
  ap.add_argument("--size", type=int, default=900, help="patch size in DTM pixels (about metres)")
  ap.add_argument("--center", default="auto")
  ap.add_argument("--out", default=os.path.join(ROOT, "assets", "terrain"))
  a = ap.parse_args()
  if a.dtm == "bake":
    z = np.load(os.path.join(a.out, "mars_dtm.npz"))
    return bake(a.out, z["heights"].shape[0] * float(z["mpp"]))
  dtm, scale, missing = load_dtm(a.dtm)
  print(f"DTM {dtm.shape[1]} x {dtm.shape[0]} px at {scale:.2f} m/px")
  if a.center == "auto":
    r, c = pick_center(dtm, a.size, missing)
  else:
    r, c = (int(v) for v in a.center.split(","))
  h = a.size // 2
  patch = np.asarray(dtm[r - h:r + h, c - h:c + h], dtype=np.float64)
  bad = (patch < -1e30) | (patch == missing)
  if bad.any():
    patch[bad] = np.nanmedian(np.where(bad, np.nan, patch))
  centre = patch[h - 15:h + 15, h - 15:h + 15].mean()
  patch -= centre
  os.makedirs(a.out, exist_ok=True)
  np.savez_compressed(os.path.join(a.out, "mars_dtm.npz"), heights=patch.astype(np.float32), mpp=np.float32(scale),
                      source=os.path.basename(a.dtm), row=r, col=c)
  print(f"patch centre row {r} col {c}; relief {patch.min():.1f} .. {patch.max():.1f} m -> {a.out}/mars_dtm.npz")
  if a.ortho:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(a.ortho)
    W, H = im.size
    # the ortho covers the DTM footprint; map the patch window by relative position
    fx, fy = W / dtm.shape[1], H / dtm.shape[0]
    box = (int((c - h) * fx), int((r - h) * fy), int((c + h) * fx), int((r + h) * fy))
    crop = im.crop(box).convert("L")
    crop.save(os.path.join(a.out, "mars_ortho_gray.png"), optimize=True)   # raw photo of the patch, native resolution
    print("ortho ->", os.path.join(a.out, "mars_ortho_gray.png"))
    bake(a.out, a.size * scale)


def bake(terrain_dir: str, span: float) -> None:
  """Paints the far ground (texture set mars_ortho, draped over the whole patch) as a replica, not a photo:
  sand on the flats, pebbly slopes and banded bedrock cliffs from the real heights, tinted by the real photo's
  light and dark patches, with the sun's shading baked in so distant ridges read crisply."""
  from PIL import Image
  from scipy.ndimage import gaussian_filter, zoom
  tex = os.path.join(ROOT, "assets", "textures")
  os.makedirs(tex, exist_ok=True)
  z = np.load(os.path.join(terrain_dir, "mars_dtm.npz"))
  H = z["heights"].astype(np.float64); mpp = float(z["mpp"])
  px = 4096
  f = px / H.shape[0]
  Hs = zoom(gaussian_filter(H, 0.8), f, order=3)[:px, :px]
  rng = np.random.default_rng(7)
  fine = gaussian_filter(rng.normal(size=(px, px)), 1.2); fine /= fine.std()
  mid = gaussian_filter(rng.normal(size=(px, px)), 6.0); mid /= mid.std()
  Hd = Hs + 0.10 * mid + 0.03 * fine                                # sub-metre texture the 1 m grid cannot see
  gy, gx = np.gradient(Hd, mpp / f)                                 # rows run north -> south
  slope = np.hypot(gx, gy)
  nrm = np.stack([-gx, gy, np.ones_like(gx)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
  sun = np.array([0.42, -0.58, 0.62]); sun /= np.linalg.norm(sun)
  shade = np.clip(nrm @ sun, 0, 1) / sun[2]
  def mean(name, fallback):
    q = os.path.join(tex, name + "_albedo.png")
    return np.asarray(Image.open(q).convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(0) / 255.0 if os.path.isfile(q) else np.array(fallback)
  sand, reg, rock = mean("mars_scan_sand", (0.76, 0.43, 0.23)), mean("mars_scan_gravel", (0.60, 0.35, 0.21)), mean("mars_scan_cliff", (0.50, 0.29, 0.18))
  ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
  w_reg = ss(0.22, 0.32, slope)[..., None]; w_rock = ss(0.40, 0.50, slope)[..., None]
  strata = 0.86 + 0.14 * np.sin(1.7 * Hd + 0.6 * mid)               # layered beds across the cliffs
  rgb = sand * (1 - w_reg) + reg * w_reg
  rgb = rgb * (1 - w_rock) + 1.25 * rock * strata[..., None] * w_rock
  gp = os.path.join(terrain_dir, "mars_ortho_gray.png")
  if os.path.isfile(gp):                                            # the photo only steers broad light / dark patches
    g = np.asarray(Image.open(gp).convert("L").resize((px, px), Image.BICUBIC), dtype=np.float64) / 255.0
    g = gaussian_filter(g, 3.0)
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    rgb = rgb * (0.90 + 0.20 * np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1))[..., None]
  rgb = rgb * (0.95 + 0.05 * fine)[..., None] * (0.80 + 0.22 * np.clip(shade, 0, 1.5))[..., None]
  Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(tex, "mars_ortho_albedo.png"), optimize=True)
  Image.new("RGB", (64, 64), (128, 128, 255)).save(os.path.join(tex, "mars_ortho_normal.png"))
  Image.new("RGB", (64, 64), (235, 235, 235)).save(os.path.join(tex, "mars_ortho_rough.png"))
  print("texture -> mars_ortho", px)


if __name__ == "__main__":
  sys.exit(main())
