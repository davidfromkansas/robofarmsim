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
      (386.5, 399.0, 12.5 / 4.2, "SHUTTLE 2", "A second shuttle moves another tray between racks", sh2_0, sh2_1, 40, 15),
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


_TRACK = {}


def set_cam(cam: mujoco.MjvCamera, model, seg, u: float, data=None, t: float = 0.0) -> None:
  (p0, t0), (p1, t1), fov = seg[5], seg[6], seg[7]
  e = ease(u)
  pos = to_world(np.asarray(p0) * (1 - e) + np.asarray(p1) * e)
  tgt = to_world(np.asarray(t0) * (1 - e) + np.asarray(t1) * e)
  tr = seg[9] if len(seg) > 9 else None
  if tr and data is not None:
    # follow a body: smoothed (causal) look-at point, camera at a fixed offset in the zone frame; ease in from the start view
    b = model.body(tr["track"]).id
    key = (id(seg), tr["track"])
    p = np.array(data.xpos[b])
    prev = _TRACK.get(key)
    if prev is None:
      sm = p
    else:
      a = 1.0 - math.exp(-max(0.0, t - prev[1]) / 0.8)
      sm = prev[0] + (p - prev[0]) * a
    _TRACK[key] = (sm, t)
    yaw = L.zone_yaw(tr["zone"])
    du, dv, dz = tr["off"]
    c_, s_ = math.cos(yaw), math.sin(yaw)
    cp = sm + np.array([c_ * du - s_ * dv, s_ * du + c_ * dv, dz])
    w = ease(min(1.0, u / tr.get("blend", 0.15)))
    pos = pos * (1 - w) + cp * w
    tgt = tgt * (1 - w) + sm * w
    fov = tr.get("fov0", fov) * (1 - w) + fov * w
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


STAGE_SHOTS = {}     # name -> function returning that clip's segments (filled in below the main clips)


def _fit(segs, total: float, extra: float = 0.0):
  """Squeeze a clip into `total` seconds (titles only, no subtitles); `extra` seconds more for its last step."""
  if total <= 0:
    return segs
  k = sum((g[1] - g[0]) / g[2] for g in segs) / total
  segs = [(g[0], g[1], g[2] * k, g[3], "", *g[5:]) for g in segs]
  if extra > 0:
    g = segs[-1]
    segs[-1] = (g[0], g[1], (g[1] - g[0]) / ((g[1] - g[0]) / g[2] + extra), *g[3:])
  return segs


STAGE_NSTEPS = 25    # steps across all seven clips (progress bar of clips 4-7)


def _zp(zone, u, v, z):
  x, y = L.zone_point(zone, u, v)
  return (x, y, z)


def care_segments():
  """Clip 4: cart 4 brings two young tomato plants from the nursery into Care, the transplanter sets them on Row 1,
  then the Care robots at work (drones picking ripe trusses, the vine-care arm pruning)."""
  c = lambda u, v, z: _zp("care", u, v, z)
  return [
      (362.0, 374.5, 1.0, "TO CARE", "A cart robot brings young tomato plants from the nursery",
       (c(-1.6, -2.0, 2.0), c(-5.2, -3.9, 0.8)), (c(-1.9, -2.4, 1.8), c(-4.3, -3.3, 0.9)), 50, 16),
      (377.0, 400.5, 1.0, "TRANSPLANT", "An arm sets each young plant on the growing slab",
       (c(-2.2, -3.9, 1.5), c(-3.4, -2.6, 0.95)), (c(-2.4, -3.6, 1.45), c(-3.4, -2.5, 0.9)), 45, 17),
      (401.0, 405.0, 1.0, "PRUNE + PICK", "Drones pick ripe tomatoes while the arm prunes",
       (c(0.0, -4.9, 2.4), c(0.0, -1.5, 1.3)), (c(0.0, -4.5, 2.25), c(0.0, -1.2, 1.3)), 55, 18),
      # then zoom in behind the vine-care arm and follow its gripper from leaf to leaf
      (405.0, 434.0, 1.0, "PRUNE + PICK", "Drones pick ripe tomatoes while the arm prunes",
       (c(0.0, -4.5, 2.25), c(0.0, -1.2, 1.3)), (c(0.0, -4.5, 2.25), c(0.0, -1.2, 1.3)), 42, 18,
       dict(track="care_rg2_base_link", zone="care", off=(-0.05, -1.25, 0.55), blend=0.18, fov0=55)),
  ]


def harvest_segments():
  """Clip 5: the crate robot drives up behind the grown tray at rack A and the harvest cell cuts the heads into it."""
  g = lambda u, v, z: _zp("grow", u, v, z)
  return [
      (418.0, 431.6, 1.0, "TO HARVEST", "A crate robot drives up behind the tray of grown heads",
       (g(-4.0, -4.3, 2.4), g(-4.0, -2.0, 0.8)), (g(-4.0, -4.0, 2.2), g(-4.0, -2.1, 0.8)), 48, 19),
      (431.6, 440.4, 1.0, "HARVEST", "The cutter cuts 15 heads straight into the crate",
       (g(-5.9, -3.3, 2.2), g(-4.0, -2.2, 0.9)), (g(-5.6, -3.0, 2.0), g(-4.0, -2.3, 0.85)), 45, 20),
  ]


def pack_segments():
  """Clip 6: the crate rides the Loop to the Pack house and the press puts a lid on it."""
  p = lambda u, v, z: _zp("pack", u, v, z)
  return [
      (466.0, 477.4, 1.0, "TO PACK", "The crate robot rides the Loop to the Pack house",
       (p(-1.2, -6.9, 1.6), p(1.0, -4.6, 0.6)), (p(-0.9, -6.6, 1.55), p(1.0, -4.5, 0.65)), 55, 21),
      (477.4, 483.5, 1.0, "LID", "A press snaps a lid on the crate",
       (p(0.0, -6.2, 1.5), p(1.0, -4.4, 0.7)), (p(0.3, -5.8, 1.35), p(1.0, -4.4, 0.65)), 45, 22),
  ]


def ship_segments():
  """Clip 7: the palletiser stacks the crate on the forklift's pallet, the forklift takes it to the dock airlock,
  and the cargo rover hauls the stock away across Mars."""
  s = lambda u, v, z: _zp("store", u, v, z)
  return [
      (502.0, 516.6, 1.0, "PALLETISE", "A gantry stacks the crate on the forklift's pallet",
       (s(1.3, -6.6, 2.4), s(1.6, -2.6, 1.2)), (s(1.4, -6.0, 2.2), s(1.6, -2.4, 1.1)), 55, 23),
      (666.6, 687.2, 1.0, "TO THE DOCK", "The forklift drives the pallet to the dock airlock",
       (s(3.8, -4.5, 2.6), s(1.5, 0.5, 1.0)), (s(3.6, 0.5, 2.6), s(1.5, 5.5, 0.9)), 55, 24),
      ROVER_SEG,
  ]


ROVER_SEG = (1104.0, 1126.0, 1.0, "SHIP", "The cargo rover hauls the crates away across Mars",       # world coordinates (outside the dome)
             ((-18.0, -38.0, 4.0), (-25.0, -29.0, 1.5)), ((-20.0, -36.0, 4.5), (-48.0, -21.0, 1.5)), 55, 25)


STAGE_SHOTS.update(care=care_segments, harvest=harvest_segments, pack=pack_segments, ship=ship_segments)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("mode", choices=("stills", "render"))
  ap.add_argument("--out", default="/tmp/seedvideo")
  ap.add_argument("--name", default="robofarm_seeding", help="output name; with several --shots, a comma list (one per clip)")
  ap.add_argument("--size", default="1920x1080")
  ap.add_argument("--at", default="0.5", help="stills: fractions of each step, comma separated")
  ap.add_argument("--total", type=float, default=0.0, help="render: squeeze each clip into this many seconds (titles only)")
  ap.add_argument("--stack-extra", type=float, default=0.0, help="with --total: extra seconds given to the last (stack) step, on top of --total")
  ap.add_argument("--shots", default="seeding",
                  help="seeding: clip 1 (the line); handoff: clip 2 (cart run to the nursery); grow: clip 3 (nursery to the grow racks); "
                       "care, harvest, pack, ship: clips 4-7. A comma list films several clips in one sim pass.")
  ap.add_argument("--mjb", default="", help="use this compiled model instead of building the farm (must match the code)")
  a = ap.parse_args()
  global WORLD, STEP0, T_END, NSTEPS
  names = a.shots.split(",")
  outs = a.name.split(",") if "," in a.name else ([a.name] if len(names) == 1 else [f"{a.name}_{n}" for n in names])
  assert len(outs) == len(names), "--name needs one name per clip"
  clips = []
  for n in names:
    if n == "seeding":
      segs = list(SEGMENTS)
    elif n == "grow":
      segs = grow_segments(); WORLD, STEP0, NSTEPS = True, 9, 15
    elif n == "handoff":
      segs = handoff_segments(); WORLD, STEP0 = True, 6
    else:
      segs = STAGE_SHOTS[n](); WORLD, NSTEPS = True, STAGE_NSTEPS
    clips.append(_fit(segs, a.total, a.stack_extra))
  W, H = (int(v) for v in a.size.split("x"))
  os.makedirs(a.out, exist_ok=True)

  import fleet
  if a.mjb:
    model = mujoco.MjModel.from_binary_path(a.mjb)
    model.vis.global_.offwidth = max(W, model.vis.global_.offwidth); model.vis.global_.offheight = max(H, model.vis.global_.offheight)
  else:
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

  # frame list: (sim time, clip index, segment index, u within the segment)
  frames = []
  for ci, segs in enumerate(clips):
    if a.mode == "stills":
      for si, seg in enumerate(segs):
        for u in (float(x) for x in a.at.split(",")):
          frames.append((seg[0] + u * (seg[1] - seg[0]), ci, si, u))
    else:
      for si, seg in enumerate(segs):
        n = int(round((seg[1] - seg[0]) / seg[2] * FPS))
        for k in range(n):
          frames.append((seg[0] + (k / n) * (seg[1] - seg[0]), ci, si, k / n))
      frames += [(segs[-1][1], ci, len(segs) - 1, 1.0)] * (0 if a.total > 0 else int(1.2 * FPS))      # short hold on the last frame
  frames.sort(key=lambda f: (f[0], f[1]))
  last_frame = {ci: max(i for i, f in enumerate(frames) if f[1] == ci) for ci in range(len(clips))}

  encs = {ci: _encoder(os.path.join(a.out, outs[ci] + ".mp4"), (W, H)) for ci in range(len(clips))} if a.mode == "render" else {}
  shots = {ci: [] for ci in range(len(clips))}
  for fi, (t, ci, si, u) in enumerate(frames):
    while data.time < t:
      ctl.pre_step(data)
      mujoco.mj_step(model, data)
    segs = clips[ci]
    seg = segs[si]
    set_cam(cam, model, seg, u, data, t)
    ren.update_scene(data, camera=cam)
    im = post.grade(ren.render())
    dur = (seg[1] - seg[0]) / seg[2]
    fade = (1.0 if a.total > 0 else min(1.0, u * dur / 0.35, (1 - u) * dur / 0.25)) if a.mode == "render" and si < len(segs) - 1 else min(1.0, u * dur / 0.35 + (a.mode != "render"))
    if si > 0 and segs[si - 1][3] == seg[3]:
      fade = 1.0                 # same step continues in a new shot: keep the caption up
    num = seg[8] if len(seg) > 8 else STEP0 + si + 1
    im = post.caption(im, str(num), seg[3], seg[4], max(0.0, fade), step=num, nsteps=NSTEPS)
    if seg[2] != 1.0:
      im = speed_tag(im, round(seg[2], 1))
    if encs:
      encs[ci].stdin.write(np.ascontiguousarray(im).tobytes())
      if fi % 60 == 0:
        print(f"frame {fi}/{len(frames)} sim {t:.1f}s clip {names[ci]}", flush=True)
      if fi == last_frame[ci]:
        encs[ci].stdin.close(); encs[ci].wait()
        print("wrote", os.path.join(a.out, outs[ci] + ".mp4"), flush=True)
    else:
      shots[ci].append(Image.fromarray(im).resize((640, 360), Image.LANCZOS))
  if not encs:
    for ci, ims in shots.items():
      cols = 4
      rows = (len(ims) + cols - 1) // cols
      sheet = Image.new("RGB", (640 * cols, 360 * rows))
      for i, s_ in enumerate(ims):
        sheet.paste(s_, ((i % cols) * 640, (i // cols) * 360))
      fn = os.path.join(a.out, ("sheet.jpg" if len(clips) == 1 else f"sheet_{names[ci]}.jpg"))
      sheet.save(fn, quality=88)
      print("wrote", fn, flush=True)

if __name__ == "__main__":
  main()
