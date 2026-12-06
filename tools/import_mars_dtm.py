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
  ap.add_argument("dtm")
  ap.add_argument("--ortho")
  ap.add_argument("--size", type=int, default=900, help="patch size in DTM pixels (about metres)")
  ap.add_argument("--center", default="auto")
  ap.add_argument("--out", default=os.path.join(ROOT, "assets", "terrain"))
  a = ap.parse_args()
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
    crop = im.crop(box).convert("RGB").resize((2048, 2048), Image.LANCZOS)
    g = np.asarray(crop, dtype=np.float64).mean(-1) / 255.0           # luminance (IRB/RED are not true colour)
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    t = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
    stops = [(0.0, (0.24, 0.13, 0.08)), (0.35, (0.50, 0.29, 0.17)), (0.7, (0.72, 0.47, 0.30)), (1.0, (0.90, 0.72, 0.55))]
    pos = np.array([s[0] for s in stops]); cols = np.array([s[1] for s in stops])
    rgb = np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], -1)
    # saved as a texture set (bl_core.mat(tex="mars_ortho")): albedo + flat normal + constant roughness
    tex = os.path.join(ROOT, "assets", "textures")
    os.makedirs(tex, exist_ok=True)
    ref = os.path.join(tex, "mars_regolith_albedo.png")              # match the near-ground texture so the seam hides
    if os.path.isfile(ref):
      target = np.asarray(Image.open(ref).convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(0) / 255.0
      rgb = np.clip(rgb * (target / rgb.reshape(-1, 3).mean(0)), 0, 1)
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(os.path.join(tex, "mars_ortho_albedo.png"), optimize=True)
    Image.new("RGB", (64, 64), (128, 128, 255)).save(os.path.join(tex, "mars_ortho_normal.png"))
    Image.new("RGB", (64, 64), (235, 235, 235)).save(os.path.join(tex, "mars_ortho_rough.png"))
    print("ortho ->", os.path.join(tex, "mars_ortho_albedo.png"))


if __name__ == "__main__":
  sys.exit(main())
