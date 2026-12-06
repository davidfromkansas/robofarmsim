"""Films the RoboFarm One demo reel (about 56 s, 1080p30, H.264) from a real simulated episode.

The reel follows the produce in lifecycle order, seed to Harvest Hall, one robot task per scene.

  python tools/film_demo.py record --duration 64   # simulate seed 42 with the real controller + vision, cache the state
  python tools/film_demo.py events     # print when things happen in the cached episode (for editing the shot list)
  python tools/film_demo.py render     # render every shot from the cache and encode
  python tools/film_demo.py stills     # a few frames per shot -> contact sheet only (fast framing check)
  python tools/film_demo.py            # record (if no cache) + render

Options: --out DIR (default /tmp/video), --name NAME, --seed N, --duration S, --size 1920x1080, --shots a,b,c

Nothing is faked: the episode runs exactly like verify_stations.run_episode (same controller, vision
and perturbations). The cache only stores the simulated state so shots can be re-framed without
re-simulating. Editing = time remapping (speed ramps) and camera moves over that recorded physics.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 30
REC_EVERY = 4  # sim steps per cached state (0.016 s)


# ----------------------------------------------------------------------------------------------
# 1. Record
# ----------------------------------------------------------------------------------------------
def record(out: str, seed: int, duration: float) -> None:
  from facility_spec import FarmBuildConfig, build_farm_spec
  from farm_controller import FarmController
  t0 = time.time()
  cfg = FarmBuildConfig(seed=seed, plug_defect_rate=0.35, ripe_ratio=0.65, conveyor_speed=0.18)
  spec, meta = build_farm_spec(cfg)
  model = spec.compile()
  data = mujoco.MjData(model)
  ctrl = FarmController(model, data, meta, enable_vision=True, conveyor_speed=0.18)
  print(f"built in {time.time() - t0:.0f}s", flush=True)
  n = int(duration / model.opt.timestep)
  T, Q, MP, MQ, C = [], [], [], [], []
  t0 = time.time()
  for step in range(n):
    if step % REC_EVERY == 0:
      T.append(data.time); Q.append(data.qpos.copy())
      MP.append(data.mocap_pos.copy()); MQ.append(data.mocap_quat.copy()); C.append(data.ctrl.astype(np.float32))
    ctrl.pre_step(data)
    mujoco.mj_step(model, data)
    ctrl.post_step(data)
    if step == int(8.0 / model.opt.timestep):
      ctrl.inject_perturbation("jolt_vines", data)
    elif step == int(14.0 / model.opt.timestep):
      ctrl.inject_perturbation("spawn_bruised_batch", data)
    if step % 1250 == 0:
      print(f"  sim t={data.time:5.1f}s  wall {time.time() - t0:5.0f}s", flush=True)
  os.makedirs(out, exist_ok=True)
  mujoco.mj_saveModel(model, os.path.join(out, "episode.mjb"))
  np.savez_compressed(os.path.join(out, "episode.npz"), t=np.array(T), qpos=np.array(Q, np.float32).astype(np.float64),
                      mocap_pos=np.array(MP), mocap_quat=np.array(MQ), ctrl=np.array(C), nan=bool(np.isnan(data.qpos).any()))
  print(f"recorded {len(T)} states, {duration:.0f}s sim in {time.time() - t0:.0f}s wall, nan={bool(np.isnan(data.qpos).any())}")



# ----------------------------------------------------------------------------------------------
# 2. Episode playback
# ----------------------------------------------------------------------------------------------
class Episode:
  def __init__(self, out: str, size=(1920, 1080), shadows: bool = True) -> None:
    self.model = m = mujoco.MjModel.from_binary_path(os.path.join(out, "episode.mjb"))
    z = np.load(os.path.join(out, "episode.npz"))
    self.t, self.qpos, self.mp, self.mq = z["t"], z["qpos"], z["mocap_pos"], z["mocap_quat"]
    self.data = mujoco.MjData(m)
    self.w, self.h = size
    m.vis.global_.offwidth, m.vis.global_.offheight = self.w, self.h
    m.vis.quality.offsamples = 8
    m.vis.quality.shadowsize = 8192
    # Shadow-map texels are spread over the model extent (~175 m with the park), which gives blocky
    # shadows. Per frame we shrink the extent the renderer uses to fit the shot and slide the sun's
    # shadow frustum over the subject (a directional light's position only moves its shadow map),
    # keeping the clip planes fixed in metres.
    self._near_m, self._far_m = m.vis.map.znear * m.stat.extent, m.vis.map.zfar * m.stat.extent
    self._sun = next((i for i in range(m.nlight) if m.light(i).name == "sun_key"), None)
    # film look: the key light casts shadows (the sim keeps them off for the station cameras)
    if shadows:
      for i in range(m.nlight):
        if m.light(i).name == "sun_key":
          m.light_castshadow[i] = 1
    # the translucent dome glass would cast an opaque shadow: park it in group 4 so it can be
    # drawn (exteriors) or skipped (interiors, where only the struts should shade the floor)
    self.glass = [g for g in range(m.ngeom) if "dome_glass" in m.geom(g).name]
    for g in self.glass:
      m.geom_group[g] = 4
    # the shadow frustum size is fixed when a render context is created, so keep two contexts:
    # a tight one for close-ups (crisp contact shadows) and a wide one for zone / establishing shots
    self.renderers = {}
    for key, ext in (("close", 11.0), ("wide", 46.0)):
      m.stat.extent = ext
      self.renderers[key] = mujoco.Renderer(m, self.h, self.w)
    self.opt = mujoco.MjvOption()
    self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self._dq = np.zeros(m.nv)
    self._bid = {}

  def set_time(self, t: float) -> None:
    m, d = self.model, self.data
    t = float(np.clip(t, self.t[0], self.t[-1]))
    i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
    a = (t - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-9)
    mujoco.mj_differentiatePos(m, self._dq, 1.0, self.qpos[i], self.qpos[i + 1])
    d.qpos[:] = self.qpos[i]
    mujoco.mj_integratePos(m, d.qpos, self._dq, a)
    if m.nmocap:
      d.mocap_pos[:] = self.mp[i]; d.mocap_quat[:] = self.mq[i]
    d.time = t
    mujoco.mj_forward(m, d) if False else mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)

  def body(self, name: str) -> np.ndarray:
    if name not in self._bid:
      self._bid[name] = self.model.body(name).id
    return self.data.xpos[self._bid[name]].copy()

  def render(self, pos, target, fovy: float, glass: bool = False, extent: str | None = None) -> np.ndarray:
    pos = np.asarray(pos, float); target = np.asarray(target, float)
    m = self.model
    dist = float(np.linalg.norm(target - pos))
    key = extent if isinstance(extent, str) else ("close" if dist < 4.2 else "wide")
    ext = 11.0 if key == "close" else 46.0
    m.stat.extent = ext
    m.vis.map.znear, m.vis.map.zfar = min(self._near_m, 0.08) / ext, self._far_m / ext
    if self._sun is not None:
      d = m.light_dir[self._sun] / np.linalg.norm(m.light_dir[self._sun])
      m.light_pos[self._sun] = target - d * 30.0
      mujoco.mj_camlight(m, self.data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    v = target - pos
    dist = float(np.linalg.norm(v))
    cam.lookat[:] = target
    cam.distance = dist
    cam.azimuth = math.degrees(math.atan2(v[1], v[0]))
    cam.elevation = math.degrees(math.asin(np.clip(v[2] / max(dist, 1e-9), -1, 1)))
    self.model.vis.global_.fovy = fovy
    self.opt.geomgroup[4] = 1 if glass else 0
    r = self.renderers[key]
    r.update_scene(self.data, cam, self.opt)
    return r.render()


# ----------------------------------------------------------------------------------------------
# 3. Post: grade, bloom, vignette, captions
# ----------------------------------------------------------------------------------------------
FONT_BOLD = "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf"
FONT_MED = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"


def _font(path: str, size: int):
  try:
    return ImageFont.truetype(path, size)
  except OSError:
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)


class Post:
  def __init__(self, w: int, h: int) -> None:
    self.w, self.h = w, h
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2))
    self.vig = (1.0 - 0.34 * np.clip(r - 0.35, 0, 1.2) ** 2)[..., None].astype(np.float32)

  def grade(self, im: np.ndarray, bloom: float = 0.35) -> np.ndarray:
    f = im.astype(np.float32) / 255.0
    if bloom > 0:
      lum = f.max(axis=-1, keepdims=True)
      hot = f * np.clip((lum - 0.80) / 0.20, 0, 1)
      small = Image.fromarray((hot * 255).astype(np.uint8)).resize((self.w // 8, self.h // 8), Image.BILINEAR)
      glow = np.asarray(small.filter(ImageFilter.GaussianBlur(6)).resize((self.w, self.h), Image.BILINEAR), np.float32) / 255.0
      f = 1.0 - (1.0 - f) * (1.0 - bloom * glow)
    # filmic-ish S curve + saturation + slightly warm highlights / cool shadows
    f = np.clip(f, 0, 1)
    f = f * f * (3.0 - 2.0 * f) * 0.55 + f * 0.45
    g = f.mean(axis=-1, keepdims=True)
    f = g + (f - g) * 1.22
    f[..., 0] *= 1.0 + 0.03 * g[..., 0]
    f[..., 2] *= 1.0 + 0.04 * (1.0 - g[..., 0])
    f *= self.vig
    return (np.clip(f, 0, 1) * 255.0 + 0.5).astype(np.uint8)

  def caption(self, im: np.ndarray, num: str, title: str, sub: str, a: float, step: int = 0, nsteps: int = 8) -> np.ndarray:
    """Lower-left step caption; a in [0,1] is the fade/slide amount."""
    if a <= 0:
      return im
    s = self.h / 1080.0
    layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    x0 = int((70 - 40 * (1 - a)) * s); y0 = int(self.h - 285 * s)
    al = int(255 * a)
    # soft corner gradient (fades up and to the right) so text reads on any shot
    gh, gw = int(430 * s), int(self.w)
    gy = (np.arange(gh) / gh)[:, None] ** 1.4
    gx = np.clip(1.15 - np.arange(gw) / gw, 0, 1)[None, :] ** 0.8
    shade = np.zeros((gh, gw, 4), np.uint8)
    shade[..., 3] = (200 * a * gy * gx).astype(np.uint8)
    layer.paste(Image.fromarray(shade, "RGBA"), (0, self.h - gh))
    fn, ft, fs = _font(FONT_BOLD, int(150 * s)), _font(FONT_BOLD, int(84 * s)), _font(FONT_MED, int(50 * s))
    dr.text((x0, y0 - int(20 * s)), num, font=fn, fill=(120, 255, 170, al))
    nx = x0 + int(dr.textlength(num, font=fn) + 26 * s)
    dr.rectangle([nx, y0 + int(18 * s), nx + int(6 * s), y0 + int(140 * s)], fill=(255, 255, 255, al))
    dr.text((nx + int(28 * s), y0 + int(6 * s)), title, font=ft, fill=(255, 255, 255, al))
    dr.text((nx + int(30 * s), y0 + int(104 * s)), sub, font=fs, fill=(240, 246, 242, al), stroke_width=max(1, int(2 * s)), stroke_fill=(0, 0, 0, int(al * 0.6)))
    if step:
      # lifecycle progress bar: 8 segments, the current step lit
      bx0, bx1, by = int(70 * s), int(self.w - 70 * s), int(self.h - 62 * s)
      seg = (bx1 - bx0) / nsteps
      for i in range(nsteps):
        col = (120, 255, 170, al) if i + 1 == step else ((235, 240, 238, int(al * 0.75)) if i + 1 < step else (255, 255, 255, int(al * 0.25)))
        dr.rounded_rectangle([bx0 + i * seg + 5 * s, by, bx0 + (i + 1) * seg - 5 * s, by + int((14 if i + 1 == step else 8) * s)],
                             radius=int(4 * s), fill=col)
    return np.asarray(Image.alpha_composite(Image.fromarray(im).convert("RGBA"), layer).convert("RGB"))

  def card(self, im: np.ndarray, big: str, small: str, a: float, dim: float = 0.45, tag: str = "") -> np.ndarray:
    """Centred title / end card over the frame."""
    if a <= 0:
      return im
    s = self.h / 1080.0
    base = Image.fromarray((im.astype(np.float32) * (1 - dim * a)).astype(np.uint8)).convert("RGBA")
    layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    al = int(255 * a)
    fb, fs, ft = _font(FONT_BOLD, int(150 * s)), _font(FONT_MED, int(50 * s)), _font(FONT_MED, int(30 * s))
    lines = big.split("\n")
    y = self.h / 2 - (len(lines) * 160 * s + 80 * s) / 2
    for ln in lines:
      wln = dr.textlength(ln, font=fb)
      dr.text(((self.w - wln) / 2, y), ln, font=fb, fill=(255, 255, 255, al))
      y += 160 * s
    wsm = dr.textlength(small, font=fs)
    dr.rectangle([(self.w - 120 * s) / 2, y + 18 * s, (self.w + 120 * s) / 2, y + 24 * s], fill=(120, 255, 170, al))
    dr.text(((self.w - wsm) / 2, y + 44 * s), small, font=fs, fill=(120, 255, 170, al))
    if tag:
      wt = dr.textlength(tag, font=ft)
      dr.text(((self.w - wt) / 2, self.h - 90 * s), tag, font=ft, fill=(230, 230, 230, int(al * 0.85)))
    return np.asarray(Image.alpha_composite(base, layer).convert("RGB"))


# ----------------------------------------------------------------------------------------------
# 4. Camera + timing helpers
# ----------------------------------------------------------------------------------------------
def ease(u: float) -> float:
  u = min(max(u, 0.0), 1.0)
  return u * u * (3.0 - 2.0 * u)


def ease_out(u: float) -> float:
  u = min(max(u, 0.0), 1.0)
  return 1.0 - (1.0 - u) ** 3


def lerp(a, b, u):
  return np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u


def polar(center, r: float, az_deg: float, z: float):
  a = math.radians(az_deg)
  return np.array([center[0] + r * math.cos(a), center[1] + r * math.sin(a), z])


def remap(keys, u: float) -> float:
  """Time remap: keys = [(u, sim_t), ...] piecewise-linear in video fraction u (speed ramps)."""
  us = [k[0] for k in keys]; ts = [k[1] for k in keys]
  return float(np.interp(u, us, ts))



# ----------------------------------------------------------------------------------------------
# 5. Events: when does each thing move? (used to pick the sim time of every shot)
# ----------------------------------------------------------------------------------------------
EVENT_PREFIXES = ("seed_plug_supply_", "qc_plug_", "prop_tray_", "lettuce_", "nft_harvest_tray", "damaged_leaf_",
                  "vine_tomato_", "vine_strawberry_", "belt_", "perturb_bruised_", "clamshell_", "shipping_crate_",
                  "wash_plug_", "wash_tray_active", "spent_", "g1_dispatch_pelvis", "g1_turnaround_pelvis",
                  "express_crate", "seeder_head", "shuttle0_fork", "care_cart", "drone0", "forklift", "g2_base",
                  "m20_base", "scout_base", "boom", "uvc_base", "tug_base")


def events(out: str) -> None:
  ep = Episode(out, size=(320, 180), shadows=False)
  m = ep.model
  ids = [(m.body(b).name, b) for b in range(m.nbody) if m.body(b).name.startswith(EVENT_PREFIXES)
         and not m.body(b).name.endswith(("_link", "_prop0", "_prop1", "_prop2", "_prop3"))]
  ts = np.arange(0.0, ep.t[-1], 0.25)
  X = np.zeros((len(ts), len(ids), 3))
  for k, t in enumerate(ts):
    ep.set_time(t)
    X[k] = ep.data.xpos[[b for _, b in ids]]
  print(f"{'body':28s} {'start':>22s} {'end':>22s}  moves(t: dist from start) ")
  for j, (name, _) in enumerate(ids):
    d = np.linalg.norm(X[:, j] - X[0, j], axis=1)
    sp = np.linalg.norm(np.diff(X[:, j], axis=0), axis=1) / 0.25
    mv = np.where(sp > 0.04)[0]
    seg = ""
    if len(mv):
      # contiguous moving intervals
      cuts = np.where(np.diff(mv) > 2)[0]
      starts = [mv[0]] + [mv[c + 1] for c in cuts]; ends = [mv[c] for c in cuts] + [mv[-1]]
      seg = " ".join(f"[{ts[a]:.1f}-{ts[b] + 0.25:.1f}s]" for a, b in zip(starts, ends))[:110]
    print(f"{name:28s} {np.round(X[0, j], 2)!s:>22s} {np.round(X[-1, j], 2)!s:>22s}  d={d[-1]:.2f} {seg}")
  for j in range(m.njnt):
    n = m.joint(j).name
    if "lid" in n:
      q = []
      for t in ts[::4]:
        ep.set_time(t); q.append(ep.data.qpos[m.jnt_qposadr[j]])
      print("joint", n, np.round(q, 2))



# ----------------------------------------------------------------------------------------------
# 6. The shot list
#    Each shot: name, seconds of video, time keys [(u, sim_t)], caption step (or None), and a
#    camera function cam(ep, u) -> (position, target, fovy_deg, draw_dome_glass).
#    ep is already posed at the shot's sim time, so cameras can track bodies with ep.body(name).
# ----------------------------------------------------------------------------------------------
STEPS = {
    1: ("01", "SEED", "A gantry robot plants seeds, tray by tray"),
    2: ("02", "PROPAGATE", "Robot arms sort seedlings and send the tray on"),
    3: ("03", "GROW", "Young plants move into the hydroponic channels"),
    4: ("04", "CARE", "Robots prune bad leaves and pollinate flowers"),
    5: ("05", "HARVEST", "A robot picks the ripe tomato off the vine"),
    6: ("06", "GRADE + PACK", "Fruit rides the line and the pack is sealed"),
    7: ("07", "STORE + SHIP", "A humanoid carries the crate to cold storage"),
    8: ("08", "HARVEST HALL", "Fresh crates roll in, ready to eat"),
}
# optional per-shot caption line (overrides the step's line)
SHOT_LINES = {
    "growzone": "Towers and racks grow them under LED light",
    "drone": "A drone finds a blossom and hovers to pollinate it",
    "express": "Crates ride the Harvest Express conveyor",
}


def _zone(name: str, u: float, v: float, z: float):
  import campus_layout as L
  x, y = L.zone_point(name, u, v)
  return np.array([x, y, z])


def shot_open(ep, u):
  e = ease_out(u)
  pos = lerp([-66.0, -40.0, 30.0], [-17.5, -2.0, 6.4], e)
  tgt = lerp([0.0, 0.0, 6.0], [0.0, 0.0, 1.0], e)
  return pos, tgt, lerp(36, 64, e), True, "wide"


def shot_seed(ep, u):
  h = ep.body("seeder_head")
  c = np.array([-11.2, 5.1, 1.2])          # middle of the seeding table
  tgt = lerp(c, h, 0.9) + [0, 0, -0.3]
  e = ease(u)
  pos = tgt + polar([0, 0, 0], lerp(2.0, 1.75, e), lerp(-28, -16, e), lerp(0.62, 0.55, e))
  return pos, tgt, 50, False


def shot_s1(ep, u):
  c = np.array([-3.8, 1.70, 0.86])
  e = ease(u)
  pos = polar(c, lerp(1.55, 1.3, e), lerp(-82, -62, e), lerp(1.6, 1.48, e))
  return pos, c, 52, False


def shot_s2(ep, u):
  c = np.array([-1.35, 1.70, 0.86])
  e = ease(u)
  pos = polar(c, lerp(1.45, 1.2, e), lerp(14, 40, e), lerp(1.55, 1.4, e))
  return pos, c, 52, False


def shot_growzone(ep, u):
  c = ep.body("carousel0")
  e = ease(u)
  pos = polar(c, lerp(6.0, 4.6, e), lerp(36, 60, e), lerp(1.5, 2.4, e))
  return pos, c + [0, 0, lerp(1.6, 1.15, e)], 60, False


def shot_s3(ep, u):
  c = np.array([0.78, 1.86, 1.08])
  e = ease(u)
  pos = np.array([lerp(1.6, 0.55, e), lerp(0.55, 0.7, e), lerp(1.25, 1.38, e)])
  return pos, c, 48, False


def shot_drone(ep, u):
  d = ep.body("drone0")
  b = ep.body("care_flower0_1")            # the blossom truss this drone visit ends at
  e = ease(u)
  pos = b + lerp([-0.95, -1.0, -0.35], [-0.6, -0.7, -0.28], e)
  return pos, lerp(b + [0, 0, 0.12], d, 0.4), 56, False


def shot_s4(ep, u):
  f = ep.body("vine_tomato_2")
  c = np.array([2.96, -1.83, 1.12])
  tgt = lerp(c, f, 0.6)
  e = ease(u)
  pos = np.array([lerp(3.7, 2.7, e), lerp(-0.75, -0.9, e), lerp(1.22, 1.32, e)])
  return pos, tgt, 42, False


def shot_s5(ep, u):
  c = ep.body("clamshell_0") + [0, 0.12, 0.06]
  e = ease(u)
  pos = polar(c, lerp(1.35, 1.0, e), lerp(58, 96, e), lerp(1.34, 1.2, e))
  return pos, c, 50, False


def shot_s6(ep, u):
  p = ep.body("g1_dispatch_pelvis")
  cr = ep.body("shipping_crate_0")
  e = ease(u)
  pos = lerp([-2.9, 1.2, 1.45], [-3.1, 1.05, 1.5], e)
  return pos, lerp(p + [0.0, -0.3, 0.1], cr, 0.4), lerp(50, 44, e), False


def shot_s6b(ep, u):
  p = ep.body("g1_dispatch_pelvis")
  cr = ep.body("shipping_crate_0")
  e = ease(u)
  pos = lerp([-2.3, -3.5, 1.55], [-2.75, -3.3, 1.45], e)
  return pos, lerp(p + [0.0, -0.3, 0.1], cr, 0.5), lerp(46, 40, e), False


def shot_express(ep, u):
  c = ep.body("express_crate1")
  deck = np.array([-11.35, -4.62, 0.78])
  e = ease(u)
  pos = deck + lerp([0.9, -1.7, 1.0], [0.3, -1.5, 0.9], e)
  return pos, lerp(c, deck + [0.5, 0.2, 0.0], 0.6) + [0, 0, -0.2], 56, False


def shot_hall(ep, u):
  c = ep.body("hall_turntable")
  e = ease(u)
  pos = polar(c, lerp(4.0, 3.2, e), lerp(346, 380, e), lerp(1.6, 2.0, e))
  return pos, c + [0, 0, 0.45], 56, False


def shot_close(ep, u):
  e = ease(u)
  pos = lerp([-9.5, -14.5, 7.4], [-46.0, -29.0, 26.0], e ** 1.5)
  tgt = lerp([-5.0, -3.0, 1.0], [0.0, 0.0, 5.0], e)
  return pos, tgt, lerp(60, 40, e), True, "wide"


SHOTS = [
    # name        sec   time keys (u, sim_t)                               step  camera
    ("open",      3.0, [(0, 0.0), (1, 4.0)],                               None, shot_open),
    ("seed",      4.2, [(0, 2.4), (1, 7.4)],                               1,    shot_seed),
    ("s1",        4.6, [(0, 3.3), (1, 6.7)],                               2,    shot_s1),
    ("s2",        4.0, [(0, 0.8), (1, 3.5)],                               3,    shot_s2),
    ("growzone",  3.4, [(0, 12.0), (1, 18.0)],                             3,    shot_growzone),
    ("s3",        4.4, [(0, 3.9), (1, 7.0)],                               4,    shot_s3),
    ("drone",     4.0, [(0, 6.9), (1, 11.6)],                              4,    shot_drone),
    ("s4",        5.2, [(0, 4.6), (0.3, 6.0), (0.6, 7.0), (1, 9.4)],       5,    shot_s4),
    ("s5",        5.2, [(0, 12.4), (0.55, 15.9), (0.8, 16.5), (1, 17.6)],  6,    shot_s5),
    ("s6",        3.4, [(0, 22.8), (1, 28.6)],                             7,    shot_s6),
    ("s6b",       3.4, [(0, 28.6), (0.8, 33.4), (1, 34.0)],                7,    shot_s6b),
    ("express",   3.8, [(0, 42.0), (1, 47.6)],                             7,    shot_express),
    ("hall",      3.2, [(0, 48.0), (1, 53.0)],                             8,    shot_hall),
    ("close",     4.2, [(0, 53.0), (1, 60.0)],                             None, shot_close),
]
TITLE = ("ROBOFARM ONE", "from seed to harvest, run by robots")
END = ("EVERY ROBOT IS\nREAL PHYSICS", "simulated in MuJoCo", "RoboFarmSim · open source")


# ----------------------------------------------------------------------------------------------
# 7. Render + encode
# ----------------------------------------------------------------------------------------------
def frame_plan(only=None):
  """Yields (global_frame, shot_index, u, local_frame, n_frames) for every video frame."""
  g = 0
  for si, sh in enumerate(SHOTS):
    n = int(round(sh[1] * FPS))
    for k in range(n):
      if only is None or sh[0] in only:
        yield g, si, (k / max(n - 1, 1)), k, n
      g += 1


def draw_frame(ep: Episode, post: Post, si: int, u: float, k: int, n: int, overlays: bool = True) -> np.ndarray:
  name, sec, keys, step, cam = SHOTS[si]
  ep.set_time(remap(keys, u))
  c = cam(ep, u)
  pos, tgt, fovy, glass = c[:4]
  im = post.grade(ep.render(pos, tgt, float(fovy), bool(glass), c[4] if len(c) > 4 else None))
  if not overlays:
    return im
  if step is not None:
    first = si == 0 or SHOTS[si - 1][3] != step
    a = ease(k / 7.0) if first else 1.0
    last = si == len(SHOTS) - 1 or SHOTS[si + 1][3] != step
    if last:
      a = min(a, ease((n - 1 - k) / 4.0 + 0.4))
    num, title, sub = STEPS[step]
    im = post.caption(im, num, title, SHOT_LINES.get(name, sub), a, step)
  if name == "open":
    im = post.card(im, TITLE[0], TITLE[1], min(ease(k / 5.0 + 0.3), ease((n - 1 - k) / 12.0)), dim=0.25)
  if name == "close":
    im = post.card(im, END[0], END[1], ease((k - n * 0.42) / 14.0), dim=0.55, tag=END[2])
  # 2-frame dip at hard cuts keeps fast cuts from strobing
  if k == 0 and si > 0:
    im = (im.astype(np.float32) * 0.55).astype(np.uint8)
  return im


def stills(out: str, size, only=None, at=(0.5,)) -> None:
  ep = Episode(out, size); post = Post(*size)
  ims = []
  for si, sh in enumerate(SHOTS):
    if only and sh[0] not in only:
      continue
    n = int(round(sh[1] * FPS))
    for uu in at:
      im = draw_frame(ep, post, si, uu, int(uu * (n - 1)), n)
      Image.fromarray(im).save(os.path.join(out, f"still_{sh[0]}_{int(uu * 100):03d}.png"))
      ims.append(Image.fromarray(im).resize((480, 270), Image.LANCZOS))
  cols = len(at) if len(at) > 1 else 4
  rows = (len(ims) + cols - 1) // cols
  sheet = Image.new("RGB", (cols * 480, rows * 270), (10, 10, 10))
  for i, im in enumerate(ims):
    sheet.paste(im, ((i % cols) * 480, (i // cols) * 270))
  sheet.save(os.path.join(out, "contact.png"))
  print("contact sheet ->", os.path.join(out, "contact.png"))


def _encoder(path: str, size) -> subprocess.Popen:
  return subprocess.Popen(
      ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
       "-profile:v", "high", "-r", str(FPS), path], stdin=subprocess.PIPE)


def render(out: str, size, name: str, only=None) -> str:
  """Renders each shot to its own segment (out/shots/<shot>.mp4), then joins them without re-encoding.

  With --shots only those segments are re-rendered; the others are reused, so re-framing one shot is quick.
  """
  seg_dir = os.path.join(out, "shots")
  os.makedirs(seg_dir, exist_ok=True)
  todo = [sh[0] for sh in SHOTS if (only and sh[0] in only) or not os.path.isfile(os.path.join(seg_dir, sh[0] + ".mp4"))]
  if only is None:
    todo = [sh[0] for sh in SHOTS]
  if todo:
    ep = Episode(out, size); post = Post(*size)
    t0 = time.time(); nfr = 0
    for si, sh in enumerate(SHOTS):
      if sh[0] not in todo:
        continue
      n = int(round(sh[1] * FPS))
      ff = _encoder(os.path.join(seg_dir, sh[0] + ".mp4"), size)
      for k in range(n):
        ff.stdin.write(draw_frame(ep, post, si, k / max(n - 1, 1), k, n).tobytes())
        nfr += 1
      ff.stdin.close(); ff.wait()
      print(f"  shot {sh[0]:9s} {n:3d} frames   {(time.time() - t0) / nfr:.2f} s/frame so far", flush=True)
  lst = os.path.join(seg_dir, "list.txt")
  with open(lst, "w") as fh:
    for sh in SHOTS:
      fh.write(f"file '{os.path.join(seg_dir, sh[0] + '.mp4')}'\n")
  mp4 = os.path.join(out, name)
  subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                  "-movflags", "+faststart", mp4], check=True)
  total = sum(int(round(sh[1] * FPS)) for sh in SHOTS) / FPS
  print(f"{len(todo)} shots rendered, {total:.1f} s -> {mp4}")
  return mp4


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("cmd", nargs="?", default="all", choices=["all", "record", "events", "render", "stills"])
  ap.add_argument("--out", default=os.environ.get("ROBOFARM_FILM_DIR", "/tmp/video"))
  ap.add_argument("--name", default="robofarm_demo.mp4")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--duration", type=float, default=64.0)
  ap.add_argument("--size", default="1920x1080")
  ap.add_argument("--shots", default="")
  ap.add_argument("--at", default="0.5")
  a = ap.parse_args()
  size = tuple(int(v) for v in a.size.split("x"))
  only = set(a.shots.split(",")) if a.shots else None
  have = os.path.isfile(os.path.join(a.out, "episode.npz"))
  if a.cmd == "record" or (a.cmd == "all" and not have):
    record(a.out, a.seed, a.duration)
  if a.cmd == "events":
    events(a.out)
  if a.cmd == "stills":
    stills(a.out, size, only, tuple(float(v) for v in a.at.split(",")))
  if a.cmd in ("all", "render"):
    render(a.out, size, a.name, only)
    stills(a.out, size, None)
