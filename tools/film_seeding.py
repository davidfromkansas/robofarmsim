"""Films one tray going through the seeding line, start to finish (about 40 s, 1080p30, H.264).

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

FX, NXF = S.FILL_X, S.COVER_X
SX, PKX = S.zone_center("seed"), S.zone_center("pickup")

CART_VIEW = ((3.25, -1.75, 0.80), (2.45, 0.0, -0.10))     # clip 1 ends here and clip 2 starts here: the cart at the end of the line

# (sim t0, sim t1, speed, title, subtitle, camera start (pos, target), camera end (pos, target), fovy) in the line frame
SEGMENTS = [
    (0.3, 9.4, 2.0, "PICK A TRAY", "The gantry lifts an empty tray off the stack",
     ((-1.05, -1.25, 0.80), (-1.62, 0.0, 0.14)), ((-0.80, -1.15, 0.70), (-1.35, 0.0, 0.10)), 46),
    (9.4, 18.6, 1.5, "FILL", "The tray rolls through the filler and a brush levels the mix",
     ((FX + 0.55, -0.80, 0.58), (FX + 0.02, 0.0, 0.12)), ((FX + 0.75, -0.72, 0.50), (FX + 0.25, 0.0, 0.10)), 45),
    (18.6, 25.6, 1.5, "DIBBLE", "Pins press a dimple into every cell",
     ((SX + 0.85, 0.70, 0.34), (SX + 0.05, 0.0, 0.12)), ((SX + 0.62, 0.52, 0.24), (SX, 0.0, 0.10)), 42),
    (25.6, 47.9, 2.5, "SOW", "Vacuum needles lift seeds and drop one in each cell",
     ((SX + 0.40, 0.80, 0.36), (SX - 0.02, 0.16, 0.10)), ((SX - 0.34, 0.78, 0.34), (SX + 0.02, 0.14, 0.10)), 36),
    (47.9, 59.3, 1.5, "COVER", "Vermiculite goes on as the tray rolls through, granules sprinkle on top",
     ((NXF + 0.62, -0.75, 0.52), (NXF + 0.10, 0.0, 0.12)), ((NXF + 0.85, -0.68, 0.46), (NXF + 0.40, 0.0, 0.10)), 45),
    (59.3, 70.4, 2.0, "STACK", "Seeded tray goes on the cart for the nursery",
     ((1.55, -1.30, 0.75), (1.75, 0.0, 0.14)), CART_VIEW, 46),
]
T_END = SEGMENTS[-1][1]
NSTEPS = 9          # steps across both clips (progress bar)
STEP0 = 0           # caption number of the first segment minus one
WORLD = False       # camera points already in world coordinates


def _pz(u, v, z):
  x, y = L.zone_point("propagate", u, v)
  return (x, y, z)


def handoff_segments():
  """Clip 2: the cart run to the nursery, the trays set out on the bench, then a pan along the bench under the mist."""
  import handoff as H
  c0 = tuple(to_world(CART_VIEW[0])), tuple(to_world(CART_VIEW[1]))
  nx, ny, _ = H.nursery_park()
  close0 = (_pz(-3.95, -2.39, 1.55), _pz(-2.8, -2.39, 0.9))
  close1 = (_pz(-3.5, -2.6, 1.25), _pz(-2.8, -2.39, 0.9))
  return [   # last element: caption step number
      (221.3, 238.8, 11.7, "TO THE NURSERY", "A self-driving robot carries the cart of seeded trays",
       c0, (_pz(-5.9, -4.9, 1.9), (nx, ny, 0.8)), 48, 7),      # stays near the line end and watches the cart drive off to the benches
      (241.0, 278.5, 14.4, "SET OUT", "The loader lays the trays on the bench",
       (_pz(-4.25, -2.2, 1.80), _pz(-2.8, -2.75, 0.95)), (_pz(-4.2, -2.1, 1.72), _pz(-2.8, -2.45, 0.93)), 50, 8),
      (279.0, 290.3, 4.52, "MIST + SPROUT", "The boom mists the new trays and the seeds sprout (time-lapse)",
       close0, close1, 40, 9),
      (290.3, 295.0, 2.35, "GROW ON", "Older seedlings further along the bench are ready for the towers",
       close1, (_pz(-4.05, 1.1, 1.62), _pz(-2.4, 2.1, 1.0)), 46, 9),
  ]


def _gz(u, v, z):
  x, y = L.zone_point("grow", u, v)
  return (x, y, z)


def grow_segments():
  """Clip 3: the nursery arm loads a tray of grown seedlings, three cart robots drive to the grow zone, shuttle 0
  shelves the tray, the tower planter plugs seedlings into a rotating tower, and the tray grows (time-lapse) while the
  camera rises up the rack. Opens on the last view of clip 2. Segments must not overlap in time."""
  end2 = (_pz(-4.05, 1.1, 1.62), _pz(-2.4, 2.1, 1.0))
  cart = (_pz(-4.5, -4.7, 1.75), _pz(-2.8, -3.5, 0.95))
  convoy0 = (_pz(2.6, -4.35, 1.15), _pz(-0.5, -3.7, 0.75))       # head-on: the carts drive toward the camera in a row
  convoy1 = (_pz(3.0, -4.4, 1.3), _pz(-1.0, -3.7, 0.7))
  close = (_gz(-3.5, -3.4, 1.5), _gz(-3.6, -1.9, 1.05))
  shelf = (_gz(-2.55, -1.75, 2.05), _gz(-4.0, -0.43, 1.78))
  shelf_in = (_gz(-2.75, -1.45, 1.98), _gz(-4.0, -0.43, 1.76))
  plant0 = (_gz(-4.9, -3.9, 2.2), _gz(-2.9, -3.0, 1.1))         # side view: tray on cart 2, the planter column and the tower all in frame
  plant1 = (_gz(-4.8, -3.85, 2.15), _gz(-2.85, -3.0, 1.15))
  rise = (_gz(-2.6, -1.9, 3.2), _gz(-4.0, -0.43, 2.5))
  scout0 = (_gz(-1.0, -2.9, 2.6), _gz(0.0, 0.0, 0.8))         # M20 walks up the middle aisle, scan fans sweeping
  scout1 = (_gz(-0.9, -1.8, 2.3), _gz(0.0, 1.8, 0.8))
  sh2_0 = (_gz(2.95, -2.6, 1.9), _gz(3.6, 0.9, 2.1))          # shuttle 1 pulls a tray from rack D and runs it toward the camera
  sh2_1 = (_gz(2.7, -2.4, 1.7), _gz(2.2, -0.4, 1.2))
  return [
      (297.0, 312.5, 15.5 / 2.6, "PICK UP", "The nursery arm loads a tray of grown seedlings on the cart", end2, cart, 48, 10),
      (318.0, 338.0, 20.0 / 2.8, "CONVOY", "Three cart robots bring trays to the grow zone", convoy0, convoy1, 30, 11),
      (343.4, 362.0, 18.6 / 3.0, "SHELVE", "The shuttle lifts the tray off the cart and onto a shelf", close, shelf, 42, 12),
      (366.9, 374.0, 7.1 / 2.4, "GROW", "Under the lights the seedlings grow into heads (time-lapse)", shelf_in, rise, 50, 13),
      (374.0, 384.0, 10.0 / 5.0, "PLANT TOWERS", "An arm picks a seedling and plugs it into a rotating tower", plant0, plant1, 36, 14),
      (386.5, 399.0, 12.5 / 2.3, "SHUTTLE 2", "A second shuttle moves another tray between racks", sh2_0, sh2_1, 40, 15),
      (400.0, 406.0, 6.0 / 1.9, "SCOUT", "A walking robot scans every shelf for problems", scout0, scout1, 50, 16),
  ]


def to_world(p) -> np.ndarray:
  if WORLD:
    return np.asarray(p, float)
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
  ap.add_argument("--total", type=float, default=0.0, help="render: squeeze the whole video into this many seconds (titles only)")
  ap.add_argument("--stack-extra", type=float, default=0.0, help="with --total: extra seconds given to the last (stack) step, on top of --total")
  ap.add_argument("--shots", choices=("seeding", "handoff", "grow"), default="seeding", help="seeding: clip 1 (the line); handoff: clip 2 (cart run to the nursery); grow: clip 3 (nursery to the grow racks)")
  a = ap.parse_args()
  global WORLD, STEP0, T_END, NSTEPS
  if a.shots == "grow":
    SEGMENTS[:] = grow_segments()
    WORLD, STEP0, T_END, NSTEPS = True, 9, SEGMENTS[-1][1], 16
  if a.shots == "handoff":
    SEGMENTS[:] = handoff_segments()
    WORLD, STEP0, T_END = True, 6, SEGMENTS[-1][1]
  if a.total > 0:
    k = sum((g[1] - g[0]) / g[2] for g in SEGMENTS) / a.total
    SEGMENTS[:] = [(g[0], g[1], g[2] * k, g[3], "", *g[5:]) for g in SEGMENTS]
    if a.stack_extra > 0:
      g = SEGMENTS[-1]
      SEGMENTS[-1] = (g[0], g[1], (g[1] - g[0]) / ((g[1] - g[0]) / g[2] + a.stack_extra), *g[3:])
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
    frames += [(T_END, len(SEGMENTS) - 1, 1.0)] * (0 if a.total > 0 else int(1.2 * FPS))      # short hold on the last frame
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
    fade = (1.0 if a.total > 0 else min(1.0, u * dur / 0.35, (1 - u) * dur / 0.25)) if a.mode == "render" and si < len(SEGMENTS) - 1 else min(1.0, u * dur / 0.35 + (a.mode != "render"))
    num = seg[8] if len(seg) > 8 else STEP0 + si + 1
    im = post.caption(im, str(num), seg[3], seg[4], max(0.0, fade), step=num, nsteps=NSTEPS)
    if seg[2] != 1.0:
      im = speed_tag(im, round(seg[2], 1))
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
    print("wrote", os.path.join(a.out, "sheet.jpg"), flush=True)


if __name__ == "__main__":
  main()
