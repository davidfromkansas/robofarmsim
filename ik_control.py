"""Damped-least-squares IK, gentle force-limited grasping, and safety monitors.

Supports all 5 Menagerie robot platforms in the CEA vertical farm:
  - LeRobot SO-101 (5-DOF + jaw gripper)
  - Trossen WXAI (6-DOF + parallel-jaw gripper)
  - Franka FR3 Duo + Robotiq 2F-85 (2x 7-DOF + 2x 2F-85 grippers)
  - I2RT YAM Pro (6-DOF + linear_4310 gripper)
  - Unitree G1 (planar locomotion base + synchronized walking gait + 2x 7-DOF arms)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import mujoco
import numpy as np


def _rotation_error_axis(
    cur_axis: np.ndarray, des_axis: np.ndarray
) -> np.ndarray:
  """3D angular velocity vector rotating unit vector cur_axis -> des_axis."""
  c = np.cross(cur_axis, des_axis)
  dot = float(np.clip(np.dot(cur_axis, des_axis), -1.0, 1.0))
  norm_c = float(np.linalg.norm(c))
  if norm_c < 1e-7:
    if dot > 0.0:
      return np.zeros(3, dtype=np.float64)
    # 180-deg flip: pick an arbitrary orthogonal axis
    ortho = np.array([1.0, 0.0, 0.0]) if abs(cur_axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    ax = np.cross(cur_axis, ortho)
    ax /= np.linalg.norm(ax)
    return ax * math.pi
  angle = math.atan2(norm_c, dot)
  return (c / norm_c) * angle


@dataclasses.dataclass
class ArmHandle:
  """Lightweight handle for IK, smooth joint stepping, and gripper control."""

  name: str
  site_id: int
  approach_axis_local: np.ndarray  # Unit axis in site frame (+X or +Z)
  qpos_idx: np.ndarray
  dof_idx: np.ndarray
  act_idx: np.ndarray
  q_min: np.ndarray
  q_max: np.ndarray
  q_home: np.ndarray
  grip_act_id: int
  grip_open_val: float
  grip_closed_val: float
  max_joint_vel: float = 2.6  # rad/s

  def current_q(self, data: mujoco.MjData) -> np.ndarray:
    return data.qpos[self.qpos_idx].copy()

  def site_pos(self, data: mujoco.MjData) -> np.ndarray:
    return data.site_xpos[self.site_id].copy()

  def set_gripper(self, data: mujoco.MjData, closed_frac: float) -> None:
    """closed_frac in [0.0 (fully open), 1.0 (fully closed)]."""
    f = float(np.clip(closed_frac, 0.0, 1.0))
    val = self.grip_open_val + f * (self.grip_closed_val - self.grip_open_val)
    data.ctrl[self.grip_act_id] = val

  def step_toward_q(
      self, data: mujoco.MjData, q_target: np.ndarray, dt: float, speed_scale: float = 1.0
  ) -> float:
    """Smoothly advances actuator targets toward q_target; returns max err (rad)."""
    cur_cmd = data.ctrl[self.act_idx].copy()
    tgt = np.clip(q_target, self.q_min, self.q_max)
    diff = tgt - cur_cmd
    max_step = self.max_joint_vel * speed_scale * dt
    norm_inf = float(np.max(np.abs(diff)))
    if norm_inf > max_step and norm_inf > 1e-9:
      cur_cmd = cur_cmd + diff * (max_step / norm_inf)
    else:
      cur_cmd = tgt
    data.ctrl[self.act_idx] = cur_cmd
    actual_err = float(np.max(np.abs(tgt - data.qpos[self.qpos_idx])))
    return actual_err


class MultiRobotIKSolver:
  """Shared fast DLS IK solver with dedicated scratch MjData (thread-safe)."""

  def __init__(self, model: mujoco.MjModel) -> None:
    self.model = model
    self._scratch = mujoco.MjData(model)
    self._jacp = np.zeros((3, model.nv), dtype=np.float64)
    self._jacr = np.zeros((3, model.nv), dtype=np.float64)

  def _jaw_slide_joint(self, arm: ArmHandle) -> tuple[int, int]:
    """(body id, joint id) of a sliding gripper finger mounted on the arm's tool body, or (-1, -1).

    Looked up from the kinematic tree (not by name), so it works whatever the arm handle is called.
    """
    cache = self.__dict__.setdefault("_jaw_cache", {})
    if arm.name not in cache:
      m = self.model
      found = (-1, -1)
      tool = int(m.site_bodyid[arm.site_id])
      roots = {tool, int(m.body_parentid[tool])}
      for b in range(m.nbody):
        ja = int(m.body_jntadr[b])
        if ja >= 0 and m.jnt_type[ja] == mujoco.mjtJoint.mjJNT_SLIDE and int(m.body_parentid[b]) in roots:
          found = (b, ja)
          break
      cache[arm.name] = found
    return cache[arm.name]

  def solve(
      self,
      arm: ArmHandle,
      live_data: mujoco.MjData,
      target_pos: np.ndarray,
      approach_dir_world: np.ndarray | None = (0.0, 0.0, -1.0),
      q_seed: np.ndarray | None = None,
      max_iters: int = 55,
      pos_tol: float = 0.005,
      ori_weight: float = 0.12,
      damping: float = 0.018,
      posture_weight: float = 0.0004,
      finger_dir_world: np.ndarray | None = None,
  ) -> tuple[np.ndarray, float]:
    """Solves arm IK using live_data context without mutating live_data."""
    sd = self._scratch
    sd.qpos[:] = live_data.qpos
    q = (
        arm.current_q(live_data)
        if q_seed is None
        else np.asarray(q_seed, dtype=np.float64).copy()
    )
    q = np.clip(q, arm.q_min, arm.q_max)
    p_des = np.asarray(target_pos, dtype=np.float64)[:3]
    a_des = None
    if approach_dir_world is not None:
      a_des = np.asarray(approach_dir_world, dtype=np.float64)[:3]
      nrm = float(np.linalg.norm(a_des))
      if nrm > 1e-6:
        a_des = a_des / nrm

    # Optional second constraint: line the jaw-opening axis up with a world direction (sign-free),
    # e.g. so both fingertips of a parallel gripper push squarely on a tray wall.
    b_des = None
    fingers = None
    finger_body, finger_jnt = -1, -1
    if finger_dir_world is not None and a_des is not None:
      finger_body, finger_jnt = self._jaw_slide_joint(arm)
      if finger_jnt >= 0:
        fingers = (finger_body,)
        b_des = np.asarray(finger_dir_world, dtype=np.float64)[:3]
        b_des = b_des / max(float(np.linalg.norm(b_des)), 1e-9)

    def _finger_axis() -> np.ndarray:
      # Jaw-opening axis from a finger's slide joint, so it is defined even with the jaw closed.
      v = sd.xmat[finger_body].reshape(3, 3) @ self.model.jnt_axis[finger_jnt]
      v = v / max(float(np.linalg.norm(v)), 1e-9)
      return v if float(np.dot(v, b_des)) >= 0.0 else -v

    n = len(arm.dof_idx)
    eye_n = np.eye(n, dtype=np.float64)
    best_q = q.copy()
    best_err = 1e9
    best_cost = 1e9
    best_jaw_ok = fingers is None

    # Try current seed first; if stuck in local minimum, retry from arm.q_home
    seeds = [q, arm.q_home.copy()]
    if fingers is not None:
      # A jaw-axis request can need a quarter turn of the wrist, which the damped steps may not find
      # from the current pose: also start with the last joint turned either way.
      for dq7 in (0.5 * np.pi, -0.5 * np.pi):
        s7 = q.copy()
        s7[-1] += dq7
        seeds.append(s7)
    for attempt_seed in seeds:
      qc = np.clip(attempt_seed, arm.q_min, arm.q_max)
      for _ in range(max_iters):
        sd.qpos[arm.qpos_idx] = qc
        mujoco.mj_kinematics(self.model, sd)
        mujoco.mj_comPos(self.model, sd)
        p_cur = sd.site_xpos[arm.site_id]
        ep = p_des - p_cur
        pos_err = float(np.linalg.norm(ep))
        # Rank candidates by position first; among those within tolerance prefer the one that
        # also meets the requested jaw axis (otherwise a square push silently becomes a point push).
        jaw_miss = 0.0 if fingers is None else 1.0 - float(np.dot(_finger_axis(), b_des))
        cost = max(pos_err, pos_tol * 2.5) + 0.05 * jaw_miss
        if cost < best_cost:
          best_cost = cost
          best_err = pos_err
          best_q = qc.copy()
          best_jaw_ok = jaw_miss < 0.015
        if pos_err <= pos_tol:
          if a_des is None:
            return qc, pos_err
          a_cur = sd.site_xmat[arm.site_id].reshape(3, 3) @ arm.approach_axis_local
          if float(np.dot(a_cur, a_des)) > 0.96 and (
              fingers is None or float(np.dot(_finger_axis(), b_des)) > 0.985
          ):
            return qc, pos_err

        self._jacp[:] = 0.0
        self._jacr[:] = 0.0
        mujoco.mj_jacSite(
            self.model, sd, self._jacp, self._jacr, arm.site_id
        )
        Jp = self._jacp[:, arm.dof_idx]
        if a_des is not None:
          Jr = self._jacr[:, arm.dof_idx]
          a_cur = sd.site_xmat[arm.site_id].reshape(3, 3) @ arm.approach_axis_local
          er = _rotation_error_axis(a_cur, a_des)
          if fingers is not None:
            er = er + _rotation_error_axis(_finger_axis(), b_des)
          J = np.vstack([Jp, ori_weight * Jr])
          err = np.concatenate([ep, ori_weight * er])
        else:
          J = Jp
          err = ep

        # Damped least-squares step + mild posture pull toward q_home
        H = J.T @ J + (damping * damping) * eye_n
        g_vec = J.T @ err + posture_weight * (arm.q_home - qc)
        dq = np.linalg.solve(H, g_vec)
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.35:
          dq *= 0.35 / step_norm
        qc = np.clip(qc + dq, arm.q_min, arm.q_max)
      if best_err <= pos_tol * 2.5 and best_jaw_ok:
        break
    return best_q, best_err


def make_arm_handle(
    model: mujoco.MjModel,
    name: str,
    prefix: str,
    joint_suffixes: list[str],
    act_suffixes: list[str],
    site_suffix: str,
    grip_act_suffix: str,
    approach_axis_local: tuple[float, float, float],
    q_home: list[float],
    grip_open_val: float,
    grip_closed_val: float,
    max_joint_vel: float = 2.6,
) -> ArmHandle:
  """Constructs a verified ArmHandle from MuJoCo model IDs."""
  qpos_idx = []
  dof_idx = []
  q_min = []
  q_max = []
  for js in joint_suffixes:
    jid = model.joint(prefix + js).id
    qpos_idx.append(int(model.jnt_qposadr[jid]))
    dof_idx.append(int(model.jnt_dofadr[jid]))
    rng = model.jnt_range[jid]
    pad = 0.03
    q_min.append(float(rng[0] + pad))
    q_max.append(float(rng[1] - pad))
  act_idx = [int(model.actuator(prefix + a).id) for a in act_suffixes]
  site_id = int(model.site(prefix + site_suffix).id)
  grip_act_id = int(model.actuator(prefix + grip_act_suffix).id)
  ax = np.asarray(approach_axis_local, dtype=np.float64)
  ax /= np.linalg.norm(ax)
  return ArmHandle(
      name=name,
      site_id=site_id,
      approach_axis_local=ax,
      qpos_idx=np.array(qpos_idx, dtype=np.int32),
      dof_idx=np.array(dof_idx, dtype=np.int32),
      act_idx=np.array(act_idx, dtype=np.int32),
      q_min=np.array(q_min, dtype=np.float64),
      q_max=np.array(q_max, dtype=np.float64),
      q_home=np.array(q_home, dtype=np.float64),
      grip_act_id=grip_act_id,
      grip_open_val=grip_open_val,
      grip_closed_val=grip_closed_val,
      max_joint_vel=max_joint_vel,
  )


class G1HumanoidHandle:
  """Controls a Unitree G1 humanoid: walking gait + bimanual crate/tray carry."""

  def __init__(self, model: mujoco.MjModel, prefix: str, name: str) -> None:
    self.model = model
    self.prefix = prefix
    self.name = name
    self.pelvis_bid = int(model.body(prefix + "pelvis").id)
    self.act_x = int(model.actuator(prefix + "base_x").id)
    self.act_y = int(model.actuator(prefix + "base_y").id)
    self.act_yaw = int(model.actuator(prefix + "base_yaw").id)
    self.jnt_x = int(model.jnt_qposadr[model.joint(prefix + "base_x").id])
    self.jnt_y = int(model.jnt_qposadr[model.joint(prefix + "base_y").id])
    self.jnt_yaw = int(model.jnt_qposadr[model.joint(prefix + "base_yaw").id])

    # Leg joints for synchronized bipedal walking stride
    leg_names = [
        "left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint",
        "right_hip_pitch_joint", "right_knee_joint", "right_ankle_pitch_joint",
    ]
    self.leg_acts = {ln: int(model.actuator(prefix + ln).id) for ln in leg_names}

    # Left & right 7-DOF arms + palm sites
    arm_suf = [
        "shoulder_pitch_joint",
        "shoulder_roll_joint",
        "shoulder_yaw_joint",
        "elbow_joint",
        "wrist_roll_joint",
        "wrist_pitch_joint",
        "wrist_yaw_joint",
    ]
    self.left_arm_acts = np.array(
        [int(model.actuator(prefix + "left_" + s).id) for s in arm_suf],
        dtype=np.int32,
    )
    self.right_arm_acts = np.array(
        [int(model.actuator(prefix + "right_" + s).id) for s in arm_suf],
        dtype=np.int32,
    )
    self.waist_pitch_act = int(model.actuator(prefix + "waist_pitch_joint").id)
    self.left_palm_sid = int(model.site(prefix + "left_palm_site").id)
    self.right_palm_sid = int(model.site(prefix + "right_palm_site").id)
    self.gait_phase = 0.0

    # Initial world frame offset and smoothed internal locomotion command
    self._init_world_xy: np.ndarray | None = None
    self._init_yaw: float = 0.0
    self._cmd_xy: np.ndarray | None = None
    self._cmd_yaw: float = 0.0

  def bind_initial_frame(self, data: mujoco.MjData, init_xy: tuple[float, float], init_yaw: float) -> None:
    self._init_world_xy = np.array(init_xy, dtype=np.float64)
    self._init_yaw = float(init_yaw)
    self._cmd_xy = np.array(init_xy, dtype=np.float64)
    self._cmd_yaw = float(init_yaw)

  def world_xy(self, data: mujoco.MjData) -> np.ndarray:
    return data.xpos[self.pelvis_bid, :2].copy()

  def world_yaw(self, data: mujoco.MjData) -> float:
    R = data.xmat[self.pelvis_bid].reshape(3, 3)
    return float(math.atan2(R[1, 0], R[0, 0]))

  def _world_to_local_base(self, wx: float, wy: float, wyaw: float) -> tuple[float, float, float]:
    assert self._init_world_xy is not None
    dx = wx - self._init_world_xy[0]
    dy = wy - self._init_world_xy[1]
    c = math.cos(-self._init_yaw)
    s = math.sin(-self._init_yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    lyaw = math.atan2(math.sin(wyaw - self._init_yaw), math.cos(wyaw - self._init_yaw))
    return lx, ly, lyaw

  def step_walk_toward(
      self,
      data: mujoco.MjData,
      goal_xy: tuple[float, float],
      goal_yaw: float,
      dt: float,
      other_pos_xy: np.ndarray | None = None,
      max_lin_vel: float = 0.72,
      max_yaw_vel: float = 1.6,
  ) -> tuple[float, float, bool]:
    """Steps G1 toward (goal_xy, goal_yaw) with reciprocal collision avoidance.

    Returns (pos_err_m, yaw_err_rad, avoidance_active).
    """
    cur_xy = self.world_xy(data)
    cur_yaw = self.world_yaw(data)
    if self._cmd_xy is None:
      self._cmd_xy = cur_xy.copy()
      self._cmd_yaw = cur_yaw
    goal = np.array(goal_xy, dtype=np.float64)
    delta = goal - self._cmd_xy
    dist = float(np.linalg.norm(delta))

    avoiding = False
    vel = np.zeros(2, dtype=np.float64)
    if dist > 0.008:
      vel = (delta / dist) * min(max_lin_vel, dist * 4.0)

    # Reciprocal collision avoidance with the other aisle humanoid
    if other_pos_xy is not None:
      sep = cur_xy - other_pos_xy
      d_sep = float(np.linalg.norm(sep))
      if d_sep < 0.95 and d_sep > 1e-4:
        avoiding = True
        push = (sep / d_sep) * (0.95 - d_sep) * 1.1
        vel = vel * 0.45 + push
        vn = float(np.linalg.norm(vel))
        if vn > max_lin_vel:
          vel *= max_lin_vel / vn

    self._cmd_xy = self._cmd_xy + vel * dt
    # Yaw wrapping
    yaw_err_cmd = math.atan2(math.sin(goal_yaw - self._cmd_yaw), math.cos(goal_yaw - self._cmd_yaw))
    dyaw = float(np.clip(yaw_err_cmd, -max_yaw_vel * dt, max_yaw_vel * dt))
    self._cmd_yaw = self._cmd_yaw + dyaw

    lx, ly, lyaw = self._world_to_local_base(self._cmd_xy[0], self._cmd_xy[1], self._cmd_yaw)
    data.ctrl[self.act_x] = lx
    data.ctrl[self.act_y] = ly
    data.ctrl[self.act_yaw] = lyaw

    # Synchronized bipedal leg stepping gait proportional to walking speed
    speed = float(np.linalg.norm(vel))
    if speed > 0.05:
      self.gait_phase += dt * (4.5 + 3.5 * speed)
      amp = min(0.32, 0.42 * speed)
    else:
      amp = 0.0
    s_l = math.sin(self.gait_phase)
    s_r = math.sin(self.gait_phase + math.pi)
    data.ctrl[self.leg_acts["left_hip_pitch_joint"]] = -0.15 + amp * s_l
    data.ctrl[self.leg_acts["left_knee_joint"]] = 0.30 + max(0.0, amp * 1.2 * s_l)
    data.ctrl[self.leg_acts["left_ankle_pitch_joint"]] = -0.15 - 0.5 * max(0.0, amp * s_l)
    data.ctrl[self.leg_acts["right_hip_pitch_joint"]] = -0.15 + amp * s_r
    data.ctrl[self.leg_acts["right_knee_joint"]] = 0.30 + max(0.0, amp * 1.2 * s_r)
    data.ctrl[self.leg_acts["right_ankle_pitch_joint"]] = -0.15 - 0.5 * max(0.0, amp * s_r)

    real_dist = float(np.linalg.norm(goal - cur_xy))
    real_yaw_err = abs(math.atan2(math.sin(goal_yaw - cur_yaw), math.cos(goal_yaw - cur_yaw)))
    return real_dist, real_yaw_err, avoiding

  def set_arms_pose(
      self,
      data: mujoco.MjData,
      mode: str,
      dt: float,
      speed: float = 2.8,
  ) -> float:
    """Commands bimanual arm poses for physical crate/tray clamping & carrying.

    Modes:
      - "idle": relaxed carry-ready stance
      - "reach_open": arms extended forward, palms wide apart to straddle crate/tray
      - "clamp_crate": palms squeeze inward around 0.34m crate walls via friction
      - "lift_crate": elbows lift clamped crate 16 cm above bench height
      - "clamp_tray": palms squeeze closer around 0.22m tray / clamshell
      - "lift_tray": elbows lift clamped tray 16 cm above bench height
    """
    # [sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw]
    poses = {
        "idle": (
            np.array([0.15, 0.22, 0.0, 0.85, 0.0, 0.0, 0.0]),
            np.array([0.15, -0.22, 0.0, 0.85, 0.0, 0.0, 0.0]),
            0.0,
        ),
        "reach_open": (
            np.array([-0.50, 0.58, -0.06, 0.62, 0.0, 0.0, 0.0]),
            np.array([-0.50, -0.58, 0.06, 0.62, 0.0, 0.0, 0.0]),
            0.06,
        ),
        "clamp_crate": (
            np.array([-0.48, 0.24, -0.10, 0.60, 0.0, 0.0, -0.08]),
            np.array([-0.48, -0.24, 0.10, 0.60, 0.0, 0.0, 0.08]),
            0.06,
        ),
        "lift_crate": (
            np.array([-0.74, 0.23, -0.10, 0.42, 0.0, 0.0, -0.08]),
            np.array([-0.74, -0.23, 0.10, 0.42, 0.0, 0.0, 0.08]),
            -0.02,
        ),
        "clamp_tray": (
            np.array([-0.50, 0.03, -0.18, 0.64, 0.0, 0.0, -0.14]),
            np.array([-0.50, -0.03, 0.18, 0.64, 0.0, 0.0, 0.14]),
            0.06,
        ),
        "lift_tray": (
            np.array([-0.76, 0.02, -0.18, 0.44, 0.0, 0.0, -0.14]),
            np.array([-0.76, -0.02, 0.18, 0.44, 0.0, 0.0, 0.14]),
            -0.02,
        ),
    }
    l_tgt, r_tgt, wp = poses[mode]
    max_step = speed * dt
    errs = []
    for acts, tgt in ((self.left_arm_acts, l_tgt), (self.right_arm_acts, r_tgt)):
      cur = data.ctrl[acts].copy()
      diff = tgt - cur
      inf = float(np.max(np.abs(diff)))
      if inf > max_step and inf > 1e-9:
        cur = cur + diff * (max_step / inf)
      else:
        cur = tgt
      data.ctrl[acts] = cur
      errs.append(inf)
    cur_wp = float(data.ctrl[self.waist_pitch_act])
    dwp = wp - cur_wp
    data.ctrl[self.waist_pitch_act] = cur_wp + float(np.clip(dwp, -max_step, max_step))
    return max(errs)


class BruiseMonitor:
  """Tracks live MuJoCo contact forces on all produce bodies to enforce bruise limits."""

  def __init__(
      self,
      model: mujoco.MjModel,
      produce_specs: list[dict[str, Any]],
      global_bruise_scale: float = 1.0,
  ) -> None:
    self.model = model
    self.global_bruise_scale = global_bruise_scale
    self.geom_to_item: dict[int, str] = {}
    self.item_limit: dict[str, float] = {}
    self.item_peak_force: dict[str, float] = {}
    self.item_live_force: dict[str, float] = {}
    self.bruised_items: set[str] = set()
    self._cf_buf = np.zeros(6, dtype=np.float64)

    for info in produce_specs:
      bname = info["name"]
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
      if bid < 0:
        continue
      lim = float(info.get("bruise_limit_n", 10.0))
      self.item_limit[bname] = lim
      self.item_peak_force[bname] = 0.0
      self.item_live_force[bname] = 0.0
      for gid in range(model.ngeom):
        if model.geom_bodyid[gid] == bid and model.geom_contype[gid] != 0:
          self.geom_to_item[gid] = bname

  def update(self, data: mujoco.MjData, threshold_override: float | None = None) -> None:
    """Computes real contact forces via mj_contactForce on tracked produce."""
    for k in self.item_live_force:
      self.item_live_force[k] = 0.0
    for ci in range(data.ncon):
      con = data.contact[ci]
      g1, g2 = int(con.geom1), int(con.geom2)
      it1 = self.geom_to_item.get(g1)
      it2 = self.geom_to_item.get(g2)
      if it1 is None and it2 is None:
        continue
      mujoco.mj_contactForce(self.model, data, ci, self._cf_buf)
      # Compressive normal contact force (N) — physical bruising driver
      fn = float(abs(self._cf_buf[0]))
      for it in (it1, it2):
        if it is None:
          continue
        if fn > self.item_live_force[it]:
          self.item_live_force[it] = fn
        if fn > self.item_peak_force[it]:
          self.item_peak_force[it] = fn
        lim = (
            min(self.item_limit[it], threshold_override)
            if threshold_override is not None
            else self.item_limit[it]
        )
        # Ignore tiny initial settling impulse in first 0.25s
        if data.time > 0.35 and fn > lim:
          self.bruised_items.add(it)

  def max_force(self) -> float:
    return max(self.item_peak_force.values(), default=0.0)

  def live_force_for(self, item_name: str) -> float:
    return self.item_live_force.get(item_name, 0.0)
