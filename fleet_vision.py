"""Camera-guided behaviours for the zone fleet (no ground truth).

Three machines act on what their own rendered cameras see:

* Pollinator drones   side camera finds yellow blossom trusses on the vine row, the drone flies to each and hovers.
* Vine-care FANUC     cart mast cameras find magenta pruning tags, the cart parks abeam and the arm reaches the tag
                      with the RG2 gripper (numerical IK on the robot's own kinematic model) and snips.
* Scout quadruped     forward depth camera; it stops when something stands in its lane and walks on when it is gone.

Like `vision.py`, targets are localised from pixels: colour threshold -> blob centroid -> camera ray -> intersection
with a known plane (the truss / tag line beside each vine row). Robot state comes from joint encoders only.

Rendering the whole farm is the expensive part, so cameras are event driven ("stop and look" at waypoints) and the
scout's depth check runs at a low fixed rate. `FleetController` falls back to its scripted routines when vision is
off or no renderer can be created.
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
from scipy import ndimage

import campus_layout as L

W, H = 128, 96
SCOUT_PERIOD = 1.6          # s between scout depth checks
SCOUT_STOP_DIST = 1.9       # m
DRONE_WPS = (-1.7, -0.2, 1.3, 2.8)
DRONE_LOOK_Z = 2.0
DRONE_REACH = 0.80          # sideways slide from the aisle centre to the truss line
DRONE_WAND = 0.15           # the pollination wand hangs this far below the drone origin
CART_WPS = (-1.6, -0.2, 1.2, 2.6)
ARM_TUCK = (0.0, 0.15, 0.35, 0.0, -0.5, 0.0)
ARM_RATE = 1.3              # rad/s joint target slew


def flower_mask(rgb: np.ndarray) -> np.ndarray:
  """Bright, saturated blossom yellow (ripening tomatoes are more orange, leaves and unripe fruit less red)."""
  r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
  return (r > 205) & (g > 172) & (b < 125) & (r - g < 70) & (g - b > 70)


def tag_mask(rgb: np.ndarray) -> np.ndarray:
  r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
  return (r > 150) & (b > 125) & (g < 115) & (r - g > 70) & (b - g > 50)


def blobs(mask: np.ndarray, min_px: int) -> list[tuple[float, float, int]]:
  lab, n = ndimage.label(mask)
  out = []
  for i in range(1, n + 1):
    ys, xs = np.nonzero(lab == i)
    if len(xs) >= min_px:
      out.append((float(xs.mean()), float(ys.mean()), int(len(xs))))
  return out


class FleetVision:
  def __init__(self, model: mujoco.MjModel, fc) -> None:
    self.m = model
    self.fc = fc
    self.r = mujoco.Renderer(model, H, W)
    self.events: list[dict[str, Any]] = []
    self.renders = 0
    self._t_prev: float | None = None
    cx, cy = L.zone_point("care", 0.0, 0.0)
    yaw = L.zone_yaw("care")
    self.o = np.array([cx, cy, 0.0])
    self.eu = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    self.ev = np.array([-math.sin(yaw), math.cos(yaw), 0.0])

    def cam(name: str) -> int:
      return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)

    def qadr(joint: str) -> int:
      j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
      return int(model.jnt_qposadr[j]) if j >= 0 else -1

    self._qadr = qadr
    # --- drones -------------------------------------------------------------
    self.drones = []
    for d, ua in enumerate(L.CARE_DRONE_AISLES):
      c = cam(f"drone{d}_cam")
      if c < 0 or not fc.has(f"drone{d}_v"):
        continue
      row_u = L.VINE_ROWS_U[0] if ua < 0 else L.VINE_ROWS_U[-1]
      side = 1.0 if row_u > ua else -1.0
      from fleet import FLOWER_OFFSET
      self.drones.append(dict(d=d, cam=c, ua=ua, side=side, plane_u=row_u - side * FLOWER_OFFSET, phase="goto_wp", wp=d % 2,
                              dir=1, queue=[], visited=[], t0=0.0, tgt=None,
                              q=[qadr(f"drone{d}_v"), qadr(f"drone{d}_z"), qadr(f"drone{d}_u")]))
    # --- vine-care cart + arm -------------------------------------------------
    self.care = None
    cams = [cam("care_cam0"), cam("care_cam1")]
    self.tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "care_tcp")
    if min(cams) >= 0 and self.tcp >= 0 and fc.has("care_cart_slide") and fc.has("care_J1"):
      from fleet import TAG_OFFSET
      jn = [f"care_J{i}" for i in range(1, 7)]
      jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jn]
      self.care = dict(cams=cams, phase="goto_wp", wp=0, dir=1, queue=[], visited=[], t0=0.0, tgt=None, plan=None,
                       qcart=qadr("care_cart_slide"), jn=jn, qa=[int(model.jnt_qposadr[j]) for j in jid],
                       da=[int(model.jnt_dofadr[j]) for j in jid], cmd=np.array(ARM_TUCK, dtype=float), grip=0.0,
                       tag_off=TAG_OFFSET, lo=np.array([model.jnt_range[j, 0] for j in jid]),
                       hi=np.array([model.jnt_range[j, 1] for j in jid]))
      self.kd = mujoco.MjData(model)     # scratch state for the arm's kinematic model (IK only)
    # --- scout ----------------------------------------------------------------
    self.scout = None
    c = cam("scout_cam")
    if c >= 0 and fc.has("scout_base_x"):
      self.scout = dict(cam=c, next=0.0, blocked=False, clear=99.0)

  # ---- sensing -----------------------------------------------------------------
  def _rgb(self, data: mujoco.MjData, cam: int) -> np.ndarray:
    self.r.update_scene(data, camera=cam)
    self.renders += 1
    return self.r.render()

  def _depth(self, data: mujoco.MjData, cam: int) -> np.ndarray:
    self.r.enable_depth_rendering()
    self.r.update_scene(data, camera=cam)
    out = self.r.render().copy()
    self.r.disable_depth_rendering()
    self.renders += 1
    return out

  def _focal(self, cam: int) -> float:
    return 0.5 * H / math.tan(math.radians(float(self.m.cam_fovy[cam])) / 2.0)

  def _ray_to_care_plane(self, data: mujoco.MjData, cam: int, px: float, py: float, plane_u: float):
    """Pixel -> (v, z) on the vertical plane u = plane_u of the Care zone. None if the ray misses."""
    f = self._focal(cam)
    dc = np.array([(px - (W - 1) / 2.0) / f, -(py - (H - 1) / 2.0) / f, -1.0])
    R = data.cam_xmat[cam].reshape(3, 3)
    dw = R @ dc
    p0 = data.cam_xpos[cam]
    den = float(dw @ self.eu)
    if abs(den) < 1e-6:
      return None
    s = (plane_u - float((p0 - self.o) @ self.eu)) / den
    if s <= 0:
      return None
    hit = p0 + s * dw
    return float((hit - self.o) @ self.ev), float(hit[2])

  def _world(self, u: float, v: float, z: float) -> np.ndarray:
    return self.o + u * self.eu + v * self.ev + np.array([0.0, 0.0, z])

  # ---- main entry ----------------------------------------------------------------
  def step(self, ctrl, data: mujoco.MjData) -> None:
    t = float(data.time)
    dt = 0.0 if self._t_prev is None else max(0.0, t - self._t_prev)
    self._t_prev = t
    for dr in self.drones:
      self._drone(dr, ctrl, data, t)
    if self.care is not None:
      self._care(ctrl, data, t, dt)
    if self.scout is not None:
      self._scout(ctrl, data, t, dt)

  # ---- pollinator drone -------------------------------------------------------------
  def _drone(self, s: dict, ctrl, data, t: float) -> None:
    S, d = self.fc._set, s["d"]
    qv, qz = float(data.qpos[s["q"][0]]), float(data.qpos[s["q"][1]])
    if s["phase"] == "goto_wp":
      tv, tz, tu = DRONE_WPS[s["wp"]], DRONE_LOOK_Z, 0.0
      if abs(qv - tv) < 0.04 and abs(qz - tz) < 0.04:
        if s["t0"] == 0.0:
          s["t0"] = t
        elif t - s["t0"] > 0.5:                      # settled: take one picture
          s["t0"] = 0.0
          rgb = self._rgb(data, s["cam"])
          found = []
          for px, py, n_px in blobs(flower_mask(rgb), 6):
            if n_px > 90:                              # a truss is small at this range; crates and signs are not
              continue
            hit = self._ray_to_care_plane(data, s["cam"], px, py, s["plane_u"])
            if hit and 1.1 < hit[1] < 2.9 and all(math.hypot(hit[0] - a, hit[1] - b) > 0.25 for a, b in s["visited"] + found):
              found.append(hit)
          s["queue"] = sorted(found)
          self.events.append(dict(t=t, who=f"drone{d}", kind="look", seen=len(found)))
          if s["queue"]:
            s["phase"], s["tgt"] = "goto_flower", s["queue"].pop(0)
          else:
            self._drone_next_wp(s)
      else:
        s["t0"] = 0.0
    elif s["phase"] == "goto_flower":
      fv, fz = s["tgt"]
      tv, tz = fv, fz + DRONE_WAND
      near = abs(qv - tv) < 0.25 and abs(qz - tz) < 0.25
      tu = s["side"] * DRONE_REACH if near else 0.0   # slide in towards the truss once lined up
      qu = float(data.qpos[s["q"][2]])
      if abs(qv - tv) < 0.03 and abs(qz - tz) < 0.03 and abs(qu - tu) < 0.04:
        s["phase"], s["t0"] = "hover", t
        self.events.append(dict(t=t, who=f"drone{d}", kind="pollinate", v=fv, z=fz))
    else:  # hover: brush the truss
      fv, fz = s["tgt"]
      w = t - s["t0"]
      tv, tz, tu = fv + 0.03 * math.sin(7.0 * w), fz + DRONE_WAND + 0.02 * math.sin(11.0 * w), s["side"] * DRONE_REACH
      if w > 3.0:
        s["visited"].append(s["tgt"])
        if s["queue"]:
          s["phase"], s["tgt"] = "goto_flower", s["queue"].pop(0)
        else:
          s["phase"] = "goto_wp"
          self._drone_next_wp(s)
        tu = 0.0
    S(ctrl, f"drone{d}_v", tv)
    S(ctrl, f"drone{d}_z", tz)
    S(ctrl, f"drone{d}_u", tu)

  def _drone_next_wp(self, s: dict) -> None:
    n = len(DRONE_WPS)
    if not 0 <= s["wp"] + s["dir"] < n:
      s["dir"] = -s["dir"]
      s["visited"] = []                               # new pass: blossoms are ready again
    s["wp"] += s["dir"]

  # ---- vine-care cart + arm ---------------------------------------------------------
  def _arm_seeds(self, side: float) -> list[np.ndarray]:
    return [np.array([j1, j2, j3, 0.0, j5, 0.0]) for j1 in (side * math.pi / 2, -side * math.pi / 2, 0.0, math.pi)
            for j2, j3, j5 in ((0.6, -0.3, -0.3), (-0.6, -0.9, -0.5), (0.3, -1.2, 0.9))]

  def _ik(self, data, cart_v: float, target: np.ndarray, axis: np.ndarray, seed: np.ndarray):
    """Damped least squares on the arm's own kinematic model: tcp -> target, tool x-axis -> axis.
    Returns (error, joint angles) for the branch the seed leads to."""
    c, m, kd = self.care, self.m, self.kd
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    q = np.array(seed, dtype=float)
    kd.qpos[:] = data.qpos
    kd.qpos[c["qcart"]] = cart_v
    err = 9.0
    for _ in range(120):
      kd.qpos[c["qa"]] = q
      mujoco.mj_kinematics(m, kd)
      mujoco.mj_comPos(m, kd)
      p = kd.site_xpos[self.tcp]
      x = kd.site_xmat[self.tcp].reshape(3, 3)[:, 0]
      e = np.concatenate([target - p, 0.5 * np.cross(x, axis)])
      err = float(np.linalg.norm(e[:3])) + float(np.linalg.norm(e[3:])) + (1.0 if float(x @ axis) < 0 else 0.0)
      if err < 2e-3:
        break
      mujoco.mj_jacSite(m, kd, jp, jr, self.tcp)
      J = np.vstack([jp[:, c["da"]], 0.5 * jr[:, c["da"]]])
      dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
      q = np.clip(q + np.clip(dq, -0.25, 0.25), c["lo"], c["hi"])
    return err, q

  def _care(self, ctrl, data, t: float, dt: float) -> None:
    c, S = self.care, self.fc._set
    qcart = float(data.qpos[c["qcart"]])
    qarm = data.qpos[c["qa"]]
    goal = np.array(ARM_TUCK, dtype=float)
    cart_t = CART_WPS[c["wp"]]
    grip = 0.0
    ph = c["phase"]
    if ph == "goto_wp":
      if abs(qcart - cart_t) < 0.02 and np.abs(qarm - goal).max() < 0.06:
        if c["t0"] == 0.0:
          c["t0"] = t
        elif t - c["t0"] > 0.6:
          c["t0"] = 0.0
          found = []
          for si, cam in enumerate(c["cams"]):
            side = -1.0 if si == 0 else 1.0
            rgb = self._rgb(data, cam)
            for px, py, _n in blobs(tag_mask(rgb), 8):
              hit = self._ray_to_care_plane(data, cam, px, py, L.CARE_CART_U + side * c["tag_off"])
              if hit and 0.6 < hit[1] < 2.0 and all(not (sd == side and math.hypot(hit[0] - a, hit[1] - b) < 0.2)
                                                    for sd, a, b in c["visited"] + found):
                found.append((side, hit[0], hit[1]))
          c["queue"] = sorted(found, key=lambda f: abs(f[1] - qcart))
          self.events.append(dict(t=t, who="care", kind="look", seen=len(found)))
          if c["queue"]:
            self._care_plan(data, c["queue"].pop(0))
          else:
            self._care_next_wp(c)
      else:
        c["t0"] = 0.0
    else:
      side, tv, tz = c["tgt"]
      cart_t = float(np.clip(tv, -2.4, 3.4))
      pre, reach = c["plan"]
      parked = abs(qcart - cart_t) < 0.02
      if ph == "park":
        if parked and np.abs(qarm - goal).max() < 0.08:
          c["phase"] = "pre"
      elif ph == "pre":
        goal = pre
        if np.abs(qarm - pre).max() < 0.05:
          c["phase"] = "reach"
      elif ph == "reach":
        goal = reach
        if np.abs(qarm - reach).max() < 0.03:
          c["phase"], c["t0"] = "snip", t
          self.events.append(dict(t=t, who="care", kind="snip", side=side, v=tv, z=tz))
      elif ph == "snip":
        goal = reach
        w = t - c["t0"]
        grip = 1.0 if 0.3 < w < 1.5 else 0.0
        if w > 1.9:
          c["phase"] = "retreat"
      elif ph == "retreat":
        goal = pre
        if np.abs(qarm - pre).max() < 0.06:
          c["visited"].append(c["tgt"])
          if c["queue"]:
            self._care_plan(data, c["queue"].pop(0))
          else:
            c["phase"] = "goto_wp"
            self._care_next_wp(c)
    # slew the joint targets so the arm moves smoothly between poses
    step = ARM_RATE * dt
    c["cmd"] += np.clip(goal - c["cmd"], -step, step)
    S(ctrl, "care_cart_slide", cart_t)
    for n, v in zip(c["jn"], c["cmd"]):
      S(ctrl, n, float(v))
    self.fc.set_rg2(ctrl, grip)

  def _care_plan(self, data, tgt) -> None:
    c = self.care
    side, tv, tz = tgt
    axis = side * self.eu
    p = self._world(L.CARE_CART_U + side * c["tag_off"], tv, tz)
    cart_v = float(np.clip(tv, -2.4, 3.4))
    pre = reach = None
    for seed in self._arm_seeds(side):                 # first start pose whose pre-reach AND reach both converge
      e1, q1 = self._ik(data, cart_v, p - 0.22 * axis, axis, seed)
      if e1 > 5e-3:
        continue
      e2, q2 = self._ik(data, cart_v, p - 0.03 * axis, axis, q1)
      if e2 <= 5e-3:
        pre, reach = q1, q2
        break
    if pre is None:                                    # out of reach: skip it, remember it
      c["visited"].append(tgt)
      self.events.append(dict(t=float(data.time), who="care", kind="unreachable", v=tv, z=tz))
      if c["queue"]:
        self._care_plan(data, c["queue"].pop(0))
      else:
        c["phase"] = "goto_wp"
        self._care_next_wp(c)
      return
    c["tgt"], c["plan"], c["phase"] = tgt, (pre, reach), "park"

  def _care_next_wp(self, c: dict) -> None:
    n = len(CART_WPS)
    if not 0 <= c["wp"] + c["dir"] < n:
      c["dir"] = -c["dir"]
      c["visited"] = []
    c["wp"] += c["dir"]

  # ---- scout ------------------------------------------------------------------------
  def _scout(self, ctrl, data, t: float, dt: float) -> None:
    s = self.scout
    if t >= s["next"]:
      s["next"] = t + SCOUT_PERIOD
      dep = self._depth(data, s["cam"])
      f = self._focal(s["cam"])
      cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
      half = int(f * math.tan(math.radians(9.0)))
      cam_h = float(data.cam_xpos[s["cam"]][2])
      below = int(f * cam_h / (SCOUT_STOP_DIST + 0.3)) - 2      # stay above where the floor enters the range
      # the lane curves (the Loop is a circle walked clockwise): look where the lane will be, not straight ahead
      lane_r = float(np.hypot(*data.cam_xpos[s["cam"]][:2]))
      cx += f * math.tan(0.5 * SCOUT_STOP_DIST / max(lane_r, 2.0))
      roi = dep[int(cy) - int(0.22 * f): int(cy) + max(1, below), int(cx) - half: int(cx) + half + 1]
      close = roi < SCOUT_STOP_DIST
      s["clear"] = float(roi.min())
      was = s["blocked"]
      s["blocked"] = int(close.sum()) >= 10
      if s["blocked"] != was:
        self.events.append(dict(t=t, who="scout", kind="stop" if s["blocked"] else "go", dist=s["clear"]))
    if s["blocked"]:
      self.fc.hold("scout", dt)
