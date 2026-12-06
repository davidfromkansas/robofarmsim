"""Films one tray going through the seeding line, start to finish (about 45 s, 1080p30, H.264).

  python tools/film_seeding.py stills            # one frame per step -> contact sheet (fast framing check)
  python tools/film_seeding.py render            # the full video

Options: --out DIR (default /tmp/seedvideo), --name NAME, --size 1920x1080

Nothing is faked: the farm is simulated live with the real fleet controller; the edit is only camera
moves, captions and steady speed-ups of the slow parts (the speed is shown on screen).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import campus_layout as L
import seedline as S
from film_demo import FONT_BOLD, FONT_MED, FPS, Post, _encoder, _font

FX, SX, NXF, PKX = (S.zone_center(z) for z in ("fill", "seed", "finish", "pickup"))

# (sim t0, sim t1, speed, title, subtitle, camera start (pos, target), camera end (pos, target), fovy) in the line frame
SEGMENTS = [
    (0.3, 9.3, 2.0, "PICK A TRAY", "The gantry lifts an empty tray off the stack",
     ((-1.05, -1.25, 0.80), (-1.62, 0.0, 0.14)), ((-0.80, -1.15, 0.70), (-1.35, 0.0, 0.10)), 46),
    (9.3, 16.2, 1.5, "FILL", "Rollers carry it under the filler for growing mix",
     ((FX + 0.75, 0.80, 0.55), (FX - 0.15, 0.0, 0.08)), ((FX + 0.50, 0.72, 0.48), (FX, 0.0, 0.08)), 44),
    (16.2, 25.0, 1.5, "DIBBLE", "Pins press a dimple into every cell",
     ((SX + 0.85, 0.70, 0.34), (SX + 0.05, 0.0, 0.12)), ((SX + 0.62, 0.52, 0.24), (SX, 0.0, 0.10)), 42),
    (25.0, 46.5, 2.5, "SOW", "Vacuum needles lift seeds and drop one in each cell",
     ((SX + 0.40, 0.80, 0.36), (SX - 0.02, 0.16, 0.10)), ((SX - 0.34, 0.78, 0.34), (SX + 0.02, 0.14, 0.10)), 36),
    (46.5, 53.5, 1.5, "CHECK", "A camera finds the empty cell and the robot reseeds it",
     ((SX + 0.02, -0.55, 0.72), (SX, 0.02, 0.08)), ((SX - 0.05, -0.85, 0.36), (SX, 0.0, 0.10)), 40),
    (53.5, 61.7, 1.5, "COVER + MIST", "A light layer of vermiculite, then water",
     ((NXF + 0.60, 0.85, 0.52), (NXF - 0.05, 0.0, 0.10)), ((NXF + 0.42, 0.78, 0.46), (NXF + 0.04, 0.0, 0.10)), 44),
    (61.7, 71.3, 2.0, "LABEL", "The tray gets its label",
     ((PKX - 0.55, 0.62, 0.30), (PKX - 0.05, 0.33, 0.10)), ((PKX - 0.62, 0.45, 0.30), (PKX - 0.27, 0.05, 0.08)), 40),
    (71.3, 80.6, 2.0, "STACK", "Seeded tray goes on the cart for the germination room",
     ((1.25, -1.20, 0.75), (1.55, 0.0, 0.14)), ((0.60, -2.30, 1.25), (0.60, 0.0, 0.25)), 48),
]
T_END = SEGMENTS[-1][1]


def to_world(p) -> np.ndarray:
  su, sv, _, _, sz = L.SEED_LINE
  ox, oy = L.zone_point("seed", su, sv)
  yaw = L.zone_yaw("seed")
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array([ox + c * p[0] - s * p[1], oy + s * p[0] + c * p[1], sz + p[2]])


def ease(u: float) -> float:
  return u * u * (3.0 - 2.0 * u)


def set_cam(cam: mujoco.MjvCamera, model, seg, u: float) -> None:
  (p0, t0), (p1, t1), fov = seg[5], seg[6], seg[7]
  e = ease(u)
  pos = to_world(np.asarray(p0) * (1 - e) + np.asarray(p1) * e)
  tgt = to_world(np.asarray(t0) * (1 - e) + np.asarray(t1) * e)
  d = tgt - pos
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = tgt
  cam.distance = float(np.linalg.norm(d))
  cam.azimuth = math.degrees(math.atan2(d[1], d[0]))
  cam.elevation = math.degrees(math.asin(d[2] / cam.distance))
  model.vis.global_.fovy = fov


def inset(im: np.ndarray, ctl, a: float) -> np.ndarray:
  """Top-right inset: what the check camera saw, with the empty cell boxed."""
  img = getattr(ctl, "last_image", None)
  if img is None or a <= 0:
    return im
  h, w = im.shape[:2]
  s = h / 1080.0
  iw = int(560 * s); ih = int(iw * img.shape[0] / img.shape[1])
  pic = Image.fromarray(img).resize((iw, ih), Image.LANCZOS)
  dr = ImageDraw.Draw(pic)
  k = iw / img.shape[1]
  f = 0.5 * img.shape[0] / math.tan(math.radians(20.0))
  depth = 0.75 - (S.ROLL_TOP + S.CAP_TOP - S.DIMPLE)
  for (i, j) in ctl.missing:
    cx, cy = S.cell_xy(i, j)
    u = (img.shape[1] / 2 + f * cx / depth) * k; v = (img.shape[0] / 2 - f * cy / depth) * k
    r = f * 0.04 / depth * k
    dr.rectangle([u - r, v - r, u + r, v + r], outline=(255, 70, 60), width=max(2, int(5 * s)))
  layer = Image.fromarray(im).convert("RGBA")
  x0, y0 = w - iw - int(70 * s), int(70 * s)
  box = Image.new("RGBA", (iw + int(16 * s), ih + int(70 * s)), (10, 14, 12, int(215 * a)))
  layer.alpha_composite(box, (x0 - int(8 * s), y0 - int(8 * s)))
  pic.putalpha(int(255 * a))
  layer.alpha_composite(pic, (x0, y0))
  d2 = ImageDraw.Draw(layer)
  txt = "CAMERA CHECK:  1 EMPTY CELL" if ctl.missing else "CAMERA CHECK:  ALL CELLS SEEDED"
  d2.text((x0, y0 + ih + int(10 * s)), txt, font=_font(FONT_MED, int(32 * s)), fill=(255, 110, 100, int(255 * a)) if ctl.missing else (120, 255, 170, int(255 * a)))
  return np.asarray(layer.convert("RGB"))


def speed_tag(im: np.ndarray, speed: float) -> np.ndarray:
  h, w = im.shape[:2]
  s = h / 1080.0
  pic = Image.fromarray(im)
  dr = ImageDraw.Draw(pic)
  txt = f"{speed:g}x speed"
  ft = _font(FONT_MED, int(30 * s))
  dr.text((w - int(70 * s) - dr.textlength(txt, font=ft), h - int(120 * s)), txt, font=ft, fill=(235, 240, 238), stroke_width=max(1, int(2 * s)), stroke_fill=(0, 0, 0))
  return np.asarray(pic)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("mode", choices=("stills", "render"))
  ap.add_argument("--out", default="/tmp/seedvideo")
  ap.add_argument("--name", default="robofarm_seeding")
  ap.add_argument("--size", default="1920x1080")
  ap.add_argument("--at", default="0.5", help="stills: fractions of each step, comma separated")
  a = ap.parse_args()
  W, H = (int(v) for v in a.size.split("x"))
  os.makedirs(a.out, exist_ok=True)

  import fleet
  from facility_spec import build_farm_spec
  spec, _meta = build_farm_spec()
  spec.visual.global_.offwidth = max(W, 1920); spec.visual.global_.offheight = max(H, 1080)
  model = spec.compile()
  data = mujoco.MjData(model)
  ctl = fleet.FleetController(model)
  ctl.initialize_pose(data)
  mujoco.mj_forward(model, data)
  ren = mujoco.Renderer(model, H, W)
  cam = mujoco.MjvCamera()
  post = Post(W, H)
  print("built", flush=True)

  # frame list: (sim time, segment index, u within the segment)
  frames = []
  if a.mode == "stills":
    for si, seg in enumerate(SEGMENTS):
      for u in (float(x) for x in a.at.split(",")):
        frames.append((seg[0] + u * (seg[1] - seg[0]), si, u))
  else:
    for si, seg in enumerate(SEGMENTS):
      n = int(round((seg[1] - seg[0]) / seg[2] * FPS))
      for k in range(n):
        frames.append((seg[0] + (k / n) * (seg[1] - seg[0]), si, k / n))
    frames += [(T_END, len(SEGMENTS) - 1, 1.0)] * int(1.2 * FPS)      # short hold on the last frame
  frames.sort(key=lambda f: f[0])

  enc = _encoder(os.path.join(a.out, a.name + ".mp4"), (W, H)) if a.mode == "render" else None
  shots = []
  for fi, (t, si, u) in enumerate(frames):
    while data.time < t:
      ctl.pre_step(data)
      mujoco.mj_step(model, data)
    seg = SEGMENTS[si]
    set_cam(cam, model, seg, u)
    ren.update_scene(data, camera=cam)
    im = post.grade(ren.render())
    dur = (seg[1] - seg[0]) / seg[2]
    fade = min(1.0, u * dur / 0.35, (1 - u) * dur / 0.25) if a.mode == "render" and si < len(SEGMENTS) - 1 else min(1.0, u * dur / 0.35 + (a.mode != "render"))
    im = post.caption(im, str(si + 1), seg[3], seg[4], max(0.0, fade), step=si + 1, nsteps=len(SEGMENTS))
    if seg[3] == "CHECK":
      im = inset(im, ctl.seedline, min(1.0, max(0.0, (t - 47.0) / 0.3)))
    if seg[2] != 1.0:
      im = speed_tag(im, seg[2])
    if enc:
      enc.stdin.write(np.ascontiguousarray(im).tobytes())
      if fi % 60 == 0:
        print(f"frame {fi}/{len(frames)} sim {t:.1f}s stage {ctl.seedline.stage}", flush=True)
    else:
      shots.append(Image.fromarray(im).resize((640, 360), Image.LANCZOS))
  if enc:
    enc.stdin.close(); enc.wait()
    print("wrote", os.path.join(a.out, a.name + ".mp4"), flush=True)
  else:
    cols = 4
    rows = (len(shots) + cols - 1) // cols
    sheet = Image.new("RGB", (640 * cols, 360 * rows))
    for i, s_ in enumerate(shots):
      sheet.paste(s_, ((i % cols) * 640, (i // cols) * 360))
    sheet.save(os.path.join(a.out, "sheet.jpg"), quality=88)
    print("wrote", os.path.join(a.out, "sheet.jpg"), "missing", ctl.seedline.missing, flush=True)


if __name__ == "__main__":
  main()
