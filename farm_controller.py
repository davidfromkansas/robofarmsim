"""Closed-loop 12-robot orchestrator for the CEA Vertical Farm simulation.

Drives all 6 workstations (3x SO-101, 2x WXAI, 2x FR3 Duo / 4x FR3+2F85,
3x YAM Pro, 2x Unitree G1) plus 3 motorized roller conveyors strictly through
physical contact, camera-driven perception, bruise-force-limited grasping, and
inter-arm / inter-humanoid collision avoidance.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from typing import Any

import mujoco
import numpy as np

from facility_spec import BELT_Y, BENCH_Z, FarmMetadata, TRANSFER_Y
from ik_control import (
    ArmHandle,
    BruiseMonitor,
    G1HumanoidHandle,
    MultiRobotIKSolver,
    make_arm_handle,
)
from vision import DetectedBlob, FarmVisionSystem


@dataclasses.dataclass
class WaypointStep:
  """Single atomic robot arm command inside a multi-step manipulation skill."""

  kind: str  # "ik" | "q" | "grip" | "dwell" | "pollinate"
  target: np.ndarray | None = None
  approach: tuple[float, float, float] | None = (0.0, 0.0, -1.0)
  grip_frac: float | None = None
  duration_s: float = 0.0
  speed_scale: float = 1.0
  force_limit_n: float | None = None  # Stop closing gripper at this force (N)
  tracked_item: str | None = None
  finger_dir: tuple[float, float, float] | None = None  # world axis for the jaw-opening direction
  tol: float = 0.045  # joint-space arrival tolerance (rad); tighten where height matters
  tag: str = ""


class ArmSequencer:
  """Executes a queue of physical WaypointSteps on one ArmHandle."""

  def __init__(self, arm: ArmHandle, ik: MultiRobotIKSolver) -> None:
    self.arm = arm
    self.ik = ik
    self.queue: collections.deque[WaypointStep] = collections.deque()
    self.active: WaypointStep | None = None
    self._q_goal: np.ndarray | None = None
    self._elapsed: float = 0.0
    self._grip_cur: float = 0.0
    self.status: str = "IDLE"

  def is_idle(self) -> bool:
    return self.active is None and not self.queue

  def clear(self) -> None:
    self.queue.clear()
    self.active = None
    self._q_goal = None
    self._elapsed = 0.0

  def enqueue(self, steps: list[WaypointStep], status: str = "BUSY") -> None:
    for s in steps:
      self.queue.append(s)
    self.status = status

  def step(
      self,
      data: mujoco.MjData,
      dt: float,
      bruise_mon: BruiseMonitor | None = None,
      hold_pause: bool = False,
  ) -> bool:
    """Advances active step. Returns True on the tick a full sequence completes."""
    if hold_pause:
      return False
    if self.active is None:
      if not self.queue:
        return False
      self.active = self.queue.popleft()
      self._elapsed = 0.0
      self._q_goal = None
      if self.active.tag:
        self.status = self.active.tag
      if self.active.kind == "ik" and self.active.target is not None:
        self._q_goal, _ = self.ik.solve(
            self.arm,
            data,
            self.active.target,
            approach_dir_world=self.active.approach,
            finger_dir_world=self.active.finger_dir,
        )
      elif self.active.kind == "q" and self.active.target is not None:
        self._q_goal = np.asarray(self.active.target, dtype=np.float64).copy()

    st = self.active
    self._elapsed += dt
    done = False

    if st.kind in ("ik", "q"):
      assert self._q_goal is not None
      err = self.arm.step_toward_q(
          data, self._q_goal, dt, speed_scale=st.speed_scale
      )
      if st.grip_frac is not None:
        self._grip_cur = st.grip_frac
        self.arm.set_gripper(data, self._grip_cur)
      timeout = st.duration_s if st.duration_s > 0 else 2.2
      if err < st.tol or self._elapsed >= timeout:
        done = True

    elif st.kind == "grip":
      target_g = 0.0 if st.grip_frac is None else st.grip_frac
      dur = max(0.18, st.duration_s)
      alpha = min(1.0, self._elapsed / dur)
      # Bruise-force-limited gentle closing: halt squeeze once target force reached!
      if (
          bruise_mon is not None
          and st.force_limit_n is not None
          and target_g > self._grip_cur
      ):
        live_f = (
            bruise_mon.live_force_for(st.tracked_item)
            if st.tracked_item
            else max(bruise_mon.item_live_force.values(), default=0.0)
        )
        if live_f >= st.force_limit_n:
          done = True
      if not done:
        g_cmd = self._grip_cur + alpha * (target_g - self._grip_cur)
        self.arm.set_gripper(data, g_cmd)
        if self._elapsed >= dur:
          self._grip_cur = target_g
          done = True

    elif st.kind == "pollinate":
      # Gentle sinusoidal brush oscillation at the flowering cluster
      if self._q_goal is None:
        self._q_goal = self.arm.current_q(data)
      q_osc = self._q_goal.copy()
      if q_osc.size >= 6:
        q_osc[-1] += 0.14 * math.sin(14.0 * self._elapsed)
        q_osc[-2] += 0.05 * math.cos(14.0 * self._elapsed)
      self.arm.step_toward_q(data, q_osc, dt, speed_scale=1.2)
      if self._elapsed >= max(0.4, st.duration_s):
        done = True

    elif st.kind == "dwell":
      if self._elapsed >= st.duration_s:
        done = True

    if done:
      self.active = None
      self._q_goal = None
      if not self.queue:
        return True
    return False


def _pick_and_place_steps(
    pick_xyz: np.ndarray,
    place_xyz: np.ndarray,
    *,
    hover_z: float = 0.10,
    grip_closed: float = 0.85,
    approach: tuple[float, float, float] = (0.0, 0.0, -1.0),
    force_limit_n: float | None = None,
    speed: float = 1.0,
    pre_grip: float = 0.0,
    pick_tag: str = "PICK",
    place_tag: str = "PLACE",
) -> list[WaypointStep]:
  p_pick = np.asarray(pick_xyz, dtype=np.float64)
  p_place = np.asarray(place_xyz, dtype=np.float64)
  p_pre = p_pick + np.array([0.0, 0.0, hover_z])
  p_lift = p_pick + np.array([0.0, 0.0, hover_z + 0.02])
  p_over = p_place + np.array([0.0, 0.0, hover_z + 0.02])
  p_ret = p_place + np.array([0.0, 0.0, hover_z])
  return [
      # pre_grip narrows the open jaw on the way down so wide grippers clear tray walls and neighbours
      WaypointStep("ik", p_pre, approach, grip_frac=pre_grip, speed_scale=speed, tag=f"{pick_tag}:HOVER"),
      WaypointStep("ik", p_pick, approach, grip_frac=pre_grip, speed_scale=speed * 0.75, duration_s=1.4, tag=f"{pick_tag}:DESCEND"),
      WaypointStep("grip", grip_frac=grip_closed, duration_s=0.35, force_limit_n=force_limit_n, tag=f"{pick_tag}:GRASP"),
      WaypointStep("ik", p_lift, approach, grip_frac=grip_closed, speed_scale=speed * 0.85, tag=f"{pick_tag}:LIFT"),
      WaypointStep("ik", p_over, approach, grip_frac=grip_closed, speed_scale=speed, tag=f"{place_tag}:TRANSIT"),
      WaypointStep("ik", p_place, approach, grip_frac=grip_closed, speed_scale=speed * 0.75, duration_s=1.4, tag=f"{place_tag}:LOWER"),
      WaypointStep("grip", grip_frac=0.0, duration_s=0.25, tag=f"{place_tag}:RELEASE"),
      WaypointStep("ik", p_ret, approach, grip_frac=0.0, speed_scale=speed, tag=f"{place_tag}:RETRACT"),
  ]


class FarmController:
  """Coordinates all 12 robots, 3 motorized conveyors, camera vision, and metrics."""

  def __init__(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      meta: FarmMetadata,
      *,
      enable_vision: bool = True,
      conveyor_speed: float = 0.18,
      transfer_speed: float = 0.14,
      wash_speed: float = 0.14,
      bruise_threshold_n: float = 10.0,
      fleet: Any = None,
  ) -> None:
    self.model = model
    self.t0 = float(data.time)       # start of this station cycle (the living farm restocks the core without resetting time)
    self.meta = meta
    self.conveyor_speed = conveyor_speed
    self.transfer_speed = transfer_speed
    self.wash_speed = wash_speed
    self.bruise_threshold_n = bruise_threshold_n
    self.paused_autonomy = False

    self.ik = MultiRobotIKSolver(model)
    self.vision = (
        FarmVisionSystem(model, width=320, height=240, min_scan_interval_s=0.45)
        if enable_vision
        else None
    )
    self._post_step_count = 0
    self._hvls_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hvls_fan_vel")
    # Zone fleet (SimReady robots + motorized machines around The Loop)
    from fleet import FleetController
    self._own_fleet = fleet is None
    self.fleet = FleetController(model, enable_vision=None if enable_vision else False) if fleet is None else fleet

    # All tracked Grade-A fragile produce items (exclude pre-bruised items from robot-bruise count!)
    tracked_produce = (
        list(meta.vine_fruit_bodies)
        + [p for p in meta.belt_produce_bodies if not p.get("is_bad", False)]
        + list(meta.lettuce_bodies)
    )
    self.bruise_mon = BruiseMonitor(model, tracked_produce)

    # Roller actuator IDs
    self.transfer_act_ids = np.array(
        [model.actuator(a).id for a in meta.transfer_roller_acts], dtype=np.int32
    )
    self.harvest_act_ids = np.array(
        [model.actuator(a).id for a in meta.harvest_roller_acts], dtype=np.int32
    )
    self.wash_act_ids = np.array(
        [model.actuator(a).id for a in meta.wash_roller_acts], dtype=np.int32
    )
    self.hopper_act_id = int(model.actuator("bruised_hopper_act").id)
    self.hopper_open_until = -1.0

    # Build all 12 industrial robot handles (5x Franka Emika Panda, 3x UR5e + Robotiq 2F-85,
    # 2x Franka FR3 Duo / 4x FR3 + Robotiq 2F-85, 2x Unitree G1 humanoids)
    panda_j = [f"joint{i}" for i in range(1, 8)]
    panda_a = [f"actuator{i}" for i in range(1, 8)]
    panda_home = [0.0, -0.45, 0.0, -2.15, 0.0, 1.70, 0.785]
    ur5_j = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]
    ur5_a = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    ur5_home = [0.0, -1.35, 1.55, -1.75, -1.57, 0.0]
    # Tucked park pose for the bench Pandas: at `panda_home` the hand hovers right over the trays and
    # hides the plugs from the overhead station camera, so every scan is taken from this pose instead.
    panda_park = np.array([0.0, -1.25, 0.0, -2.75, 0.0, 1.60, 0.785])
    self.park_q: dict[str, np.ndarray] = {k: panda_park for k in ("so101_loader", "so101_qc", "so101_wash")}
    fr3_l_home = [1.05, -0.62, -0.45, -2.25, 0.70, 1.95, -0.60]
    fr3_r_home = [-1.05, -0.62, 0.45, -2.25, -0.70, 1.95, 0.60]

    self.arms: dict[str, ArmHandle] = {
        "so101_loader": make_arm_handle(
            model, "panda_loader", "so101_loader_", panda_j, panda_a,
            "grasp_site", "actuator8", (0, 0, 1), panda_home, 255.0, 0.0, max_joint_vel=2.6
        ),
        "so101_qc": make_arm_handle(
            model, "panda_qc", "so101_qc_", panda_j, panda_a,
            "grasp_site", "actuator8", (0, 0, 1), panda_home, 255.0, 0.0, max_joint_vel=2.6
        ),
        "so101_wash": make_arm_handle(
            model, "panda_wash", "so101_wash_", panda_j, panda_a,
            "grasp_site", "actuator8", (0, 0, 1), panda_home, 255.0, 0.0, max_joint_vel=2.6
        ),
        "wxai_north": make_arm_handle(
            model, "panda_nft_north", "wxai_north_", panda_j, panda_a,
            "grasp_site", "actuator8", (0, 0, 1), panda_home, 255.0, 0.0, max_joint_vel=2.6
        ),
        "wxai_south": make_arm_handle(
            model, "panda_nft_south", "wxai_south_", panda_j, panda_a,
            "grasp_site", "actuator8", (0, 0, 1), panda_home, 255.0, 0.0, max_joint_vel=2.6
        ),
        "fr3_care_l": make_arm_handle(
            model, "fr3_care_l", "fr3_care_",
            [f"left_fr3v2_joint{i}" for i in range(1, 8)],
            [f"left_fr3v2_joint{i}" for i in range(1, 8)],
            "left_gripper_pinch", "left_gripper_fingers_actuator",
            (0, 0, 1), fr3_l_home, 0.0, 220.0, max_joint_vel=2.4
        ),
        "fr3_care_r": make_arm_handle(
            model, "fr3_care_r", "fr3_care_",
            [f"right_fr3v2_joint{i}" for i in range(1, 8)],
            [f"right_fr3v2_joint{i}" for i in range(1, 8)],
            "right_gripper_pinch", "right_gripper_fingers_actuator",
            (0, 0, 1), fr3_r_home, 0.0, 220.0, max_joint_vel=2.4
        ),
        "fr3_harvest_l": make_arm_handle(
            model, "fr3_harvest_l", "fr3_harvest_",
            [f"left_fr3v2_joint{i}" for i in range(1, 8)],
            [f"left_fr3v2_joint{i}" for i in range(1, 8)],
            "left_gripper_pinch", "left_gripper_fingers_actuator",
            (0, 0, 1), fr3_l_home, 0.0, 210.0, max_joint_vel=2.4
        ),
        "fr3_harvest_r": make_arm_handle(
            model, "fr3_harvest_r", "fr3_harvest_",
            [f"right_fr3v2_joint{i}" for i in range(1, 8)],
            [f"right_fr3v2_joint{i}" for i in range(1, 8)],
            "right_gripper_pinch", "right_gripper_fingers_actuator",
            (0, 0, 1), fr3_r_home, 0.0, 150.0, max_joint_vel=1.5
        ),
        "yam_qc": make_arm_handle(
            model, "ur5e_qc", "yam_qc_", ur5_j, ur5_a,
            "gripper_grasp_site", "gripper_fingers_actuator", (0, 0, 1), ur5_home, 0.0, 210.0, max_joint_vel=2.8
        ),
        "yam_pack": make_arm_handle(
            model, "ur5e_pack", "yam_pack_", ur5_j, ur5_a,
            "gripper_grasp_site", "gripper_fingers_actuator", (0, 0, 1), ur5_home, 0.0, 210.0, max_joint_vel=2.6
        ),
        "yam_pallet": make_arm_handle(
            model, "ur5e_pallet", "yam_pallet_", ur5_j, ur5_a,
            "gripper_grasp_site", "gripper_fingers_actuator", (0, 0, 1), ur5_home, 0.0, 215.0, max_joint_vel=2.4
        ),
    }
    self.seq: dict[str, ArmSequencer] = {
        k: ArmSequencer(arm, self.ik) for k, arm in self.arms.items()
    }

    self.g1_dispatch = G1HumanoidHandle(model, "g1_dispatch_", "g1_dispatch")
    self.g1_turnaround = G1HumanoidHandle(model, "g1_turnaround_", "g1_turnaround")

    # Station state-machine variables
    self._prop_load_idx = 0
    self._prop_qc_phase = "SCAN"
    self._prop_qc_tray_pushed = False
    self._nft_north_phase = "SCAN"
    self._nft_north_respaced = False
    self._nft_south_phase = "SCAN"
    self._nft_south_respaced = False
    self._nft_transplant_count = 0
    self._nft_harvest_count = 0
    self._care_phase = "SCAN"
    self._care_targets_leaves: list[np.ndarray] = []
    self._care_targets_flowers: list[np.ndarray] = []
    self._harvest_phase = "SCAN"
    self._harvest_ripe_queue: list[np.ndarray] = []
    self._harvest_unripe_seen = 0
    self._yam_qc_last_scan = -1.0
    self._yam_pack_last_scan = -1.0
    self._yam_packed_tomato = 0
    self._yam_packed_strawberry = 0
    self._yam_pallet_phase = "WAIT_PACK"
    self._yam_pallet_idx = 0
    self._clamshell_dock_owner: str | None = None
    self._wash_phase = "SCAN"
    self._wash_tray_pushed = False
    self._g1_disp_phase = "WAIT_CRATE"
    self._g1_disp_timer = 0.0
    self._g1_turn_phase = "WALK_TO_SPENT"
    self._g1_turn_timer = 0.0
    self._crate_ready_for_dispatch = False
    self._last_belt_obs: dict[str, tuple[float, float]] = {}

    # Telemetry & verification metrics
    self.metrics: dict[str, int] = {
        "plugs_loaded": 0,
        "plugs_culled": 0,
        "trays_transferred": 0,
        "seedlings_transplanted": 0,
        "lettuce_respaced": 0,
        "lettuce_harvested": 0,
        "leaves_pruned": 0,
        "flowers_pollinated": 0,
        "fruits_harvested_ripe": 0,
        "fruits_unripe_preserved": 0,
        "fruits_out_of_reach": 0,
        "produce_rejected_qc": 0,
        "produce_packed_grade_a": 0,
        "clamshells_closed": 0,
        "clamshells_palletized": 0,
        "crates_dispatched": 0,
        "clamshells_replenished": 0,
        "trays_washed_returned": 0,
        "collision_avoidance_events": 0,
    }
    self.min_humanoid_dist_m = 2.0
    self._hist_t: list[float] = []
    self._hist_yield: list[float] = []
    self._hist_reject: list[float] = []
    self._hist_bruise: list[float] = []
    self._hist_force: list[float] = []
    self._last_hist_t = -1.0

    self.initialize_pose(data)

  def initialize_pose(self, data: mujoco.MjData) -> None:
    """Initializes all robots to safe camera-clear ready poses and opens clamshells."""
    for arm in self.arms.values():
      data.qpos[arm.qpos_idx] = arm.q_home
      data.ctrl[arm.act_idx] = arm.q_home
      arm.set_gripper(data, 0.0)
    for name, q in self.park_q.items():
      arm = self.arms[name]
      data.qpos[arm.qpos_idx] = q
      data.ctrl[arm.act_idx] = q
      arm.set_gripper(data, 0.0)

    # Open clamshell lids cleanly to +1.72 rad (99 deg: stably held open by hinge friction,
    # and flips cleanly closed to 0.0 rad on a single +Y push from YAM Pro #3!)
    for cs in self.meta.clamshell_bodies:
      jid = self.model.joint(f"{cs['name']}_lid_hinge").id
      data.qpos[self.model.jnt_qposadr[jid]] = 1.72

    # Keep perturbation bruised-batch hopper closed initially
    data.ctrl[self.hopper_act_id] = 0.0

    # Bind initial Unitree G1 frames and relaxed standing poses
    self.g1_dispatch.bind_initial_frame(data, (-1.15, -0.48), -math.pi / 2.0)
    self.g1_turnaround.bind_initial_frame(data, (-1.40, 0.48), math.pi / 2.0)
    for g1 in (self.g1_dispatch, self.g1_turnaround):
      g1.set_arms_pose(data, "idle", dt=1.0, speed=10.0)
      data.ctrl[g1.leg_acts["left_hip_pitch_joint"]] = -0.15
      data.ctrl[g1.leg_acts["left_knee_joint"]] = 0.30
      data.ctrl[g1.leg_acts["left_ankle_pitch_joint"]] = -0.15
      data.ctrl[g1.leg_acts["right_hip_pitch_joint"]] = -0.15
      data.ctrl[g1.leg_acts["right_knee_joint"]] = 0.30
      data.ctrl[g1.leg_acts["right_ankle_pitch_joint"]] = -0.15

    if self._own_fleet:
      self.fleet.initialize_pose(data)
    mujoco.mj_forward(self.model, data)

  def close(self) -> None:
    if self.vision is not None:
      self.vision.close()

  # -------------------------------------------------------------------------
  # Interactive Perturbations (100% physical)
  # -------------------------------------------------------------------------
  def inject_perturbation(self, kind: str, data: mujoco.MjData) -> None:
    if kind == "spawn_bruised_batch":
      # Physically tilt the overhead hopper gate so bruised produce rolls onto belt!
      self.hopper_open_until = float((data.time - self.t0)) + 2.2
    elif kind == "trigger_turnaround":
      if self._g1_turn_phase == "DONE":
        self._g1_turn_phase = "WALK_TO_SPENT"
      self._wash_phase = "SCAN"
      self._wash_tray_pushed = False
    elif kind == "jolt_vines":
      # Apply realistic gentle airflow gust impulse to articulated vine stem hinges
      rng = np.random.default_rng(int(data.time * 1000) & 0xFFFF)
      for info in self.meta.vine_fruit_bodies + self.meta.damaged_leaf_bodies:
        vn = info["vine_name"]
        for ax in ("sway_x", "sway_y"):
          jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{vn}_{ax}")
          if jid >= 0:
            data.qvel[self.model.jnt_dofadr[jid]] += float(rng.uniform(-0.42, 0.42))

  # -------------------------------------------------------------------------
  # Main Control Step (called in PreStepEvent / simulation loop)
  # -------------------------------------------------------------------------
  def pre_step(self, data: mujoco.MjData) -> None:
    dt = float(self.model.opt.timestep)
    # 1. Drive the 3 motorized roller conveyors at calibrated speeds (condim=6 rolling drive)
    data.ctrl[self.transfer_act_ids] = self.transfer_speed / (1.8 * self.meta.roller_radius_transfer)
    # Harvest belt flows in -X direction -> negative angular velocity around +Y!
    data.ctrl[self.harvest_act_ids] = -self.conveyor_speed / (1.8 * self.meta.roller_radius_harvest)
    data.ctrl[self.wash_act_ids] = self.wash_speed / (1.8 * self.meta.roller_radius_wash)

    # Bruised-batch gravity hopper actuator (+0.95 rad tilts South onto harvest_belt!)
    if (data.time - self.t0) <= self.hopper_open_until:
      data.ctrl[self.hopper_act_id] = 0.95
    else:
      data.ctrl[self.hopper_act_id] = 0.0

    # Gentle tropical conservatory HVLS ceiling fan rotation beneath the geodesic apex oculus
    if self._hvls_act_id >= 0:
      data.ctrl[self._hvls_act_id] = 0.85
    self.fleet.pre_step(data)

    if self.paused_autonomy or (data.time - self.t0) < 0.25:
      return

    # 2. Update all 6 stations in parallel
    self._update_station1_propagation(data, dt)
    self._update_station2_nft(data, dt)
    self._update_station3_crop_care(data, dt)
    self._update_station4_selective_harvest(data, dt)
    self._update_station5_grading_packing(data, dt)
    self._update_station6_logistics_wash(data, dt)

  def post_step(self, data: mujoco.MjData) -> None:
    """Monitors real contact forces for bruising (decimated to ~62 Hz for 60 FPS throughput)."""
    self._post_step_count += 1
    if (self._post_step_count & 3) == 0:
      self.bruise_mon.update(data, threshold_override=self.bruise_threshold_n)
      # Track live minimum distance between the two aisle humanoids
      p1 = self.g1_dispatch.world_xy(data)
      p2 = self.g1_turnaround.world_xy(data)
      d_hum = float(np.linalg.norm(p1 - p2))
      self.min_humanoid_dist_m = min(self.min_humanoid_dist_m, d_hum)

    # Update rolling telemetry history at 2 Hz
    if (data.time - self.t0) - self._last_hist_t >= 0.5:
      self._last_hist_t = float((data.time - self.t0))
      total_yield = (
          self.metrics["seedlings_transplanted"]
          + self.metrics["lettuce_harvested"]
          + self.metrics["fruits_harvested_ripe"]
          + self.metrics["produce_packed_grade_a"]
          + self.metrics["clamshells_palletized"]
      )
      total_reject = self.metrics["plugs_culled"] + self.metrics["produce_rejected_qc"]
      self._hist_t.append(float((data.time - self.t0)))
      self._hist_yield.append(float(total_yield))
      self._hist_reject.append(float(total_reject))
      self._hist_bruise.append(float(len(self.bruise_mon.bruised_items)))
      self._hist_force.append(float(self.bruise_mon.max_force()))
      if len(self._hist_t) > 240:
        self._hist_t.pop(0)
        self._hist_yield.pop(0)
        self._hist_reject.pop(0)
        self._hist_bruise.pop(0)
        self._hist_force.pop(0)

  # -------------------------------------------------------------------------
  # STATION 1: Propagation & QC Cell (2x SO-101)
  # -------------------------------------------------------------------------
  def _update_station1_propagation(self, data: mujoco.MjData, dt: float) -> None:
    # 1A: SO-101 Loader loads rockwool seed plugs into prop_tray_load
    s_load = self.seq["so101_loader"]
    if s_load.is_idle() and self._prop_load_idx < 4:
      # Perceive supply plug via cam_prop_qc (fallback to supply grid if camera occluded)
      pick_pt = None
      if self.vision is not None and self.vision.available:
        obs = self.vision.scan_prop_qc(data, BENCH_Z)
        if obs["supply"]:
          # Pick rightmost/closest detected supply plug
          best = max(obs["supply"], key=lambda b: b.pos_world[0])
          pick_pt = np.array([best.pos_world[0], best.pos_world[1], BENCH_Z + 0.022])
      if pick_pt is None:
        # Nominal supply slot position if plug is near bench edge
        idx = self._prop_load_idx
        pick_pt = np.array([
            -3.97 + (idx % 2) * 0.054,
            1.65 + (idx // 2) * 0.066,
            BENCH_Z + 0.022,
        ])
      slot_offsets = [(-0.042, -0.030), (0.042, -0.030), (-0.042, 0.030), (0.042, 0.030)]
      dx, dy = slot_offsets[self._prop_load_idx]
      place_pt = np.array([-3.64 + dx, 1.72 + dy, BENCH_Z + 0.030])
      steps = _pick_and_place_steps(
          pick_pt, place_pt, hover_z=0.075, grip_closed=0.92, speed=1.0,
          pre_grip=0.42, pick_tag="LOAD_PLUG", place_tag="PLACE_TRAY"
      )
      steps.append(WaypointStep("q", self.park_q["so101_loader"], grip_frac=0.0, tag="LOADER_READY"))
      s_load.enqueue(steps, "LOADING_PLUG")
    else:
      if s_load.step(data, dt):
        self._prop_load_idx += 1
        self.metrics["plugs_loaded"] += 1

    # 1B: SO-101 QC inspects prop_tray_qc via cam_prop_qc, culls defects, pushes tray!
    s_qc = self.seq["so101_qc"]
    if not s_qc.is_idle():
      finished = s_qc.step(data, dt)
      if finished:
        if self._prop_qc_phase == "CULLING":
          self.metrics["plugs_culled"] += 1
          self._prop_qc_phase = "SCAN"
        elif self._prop_qc_phase == "PUSHING_TRAY":
          self.metrics["trays_transferred"] += 1
          self._prop_qc_tray_pushed = True
          self._prop_qc_phase = "DONE"
      return

    if self._prop_qc_phase == "SCAN" and not self._prop_qc_tray_pushed:
      defects: list[DetectedBlob] = []
      if self.vision is not None and self.vision.available:
        obs = self.vision.scan_prop_qc(data, BENCH_Z)
        defects = obs["defective"]
      if defects:
        tgt = defects[0].pos_world
        pick_pt = np.array([tgt[0], tgt[1], BENCH_Z + 0.027])
        reject_pt = np.array([-2.95, 1.46, BENCH_Z + 0.095])
        steps = _pick_and_place_steps(
            pick_pt, reject_pt, hover_z=0.075, grip_closed=0.92, speed=1.0,
            pre_grip=0.42, pick_tag="CULL_DEFECT", place_tag="REJECT_BIN"
        )
        steps.append(WaypointStep("q", self.park_q["so101_qc"], grip_frac=0.0, tag="QC_RESCAN"))
        self._prop_qc_phase = "CULLING"
        s_qc.enqueue(steps, "CULLING_DEFECT")
      else:
        # All defective plugs culled! Physically push verified tray onto spinning transfer_belt!
        self._prop_qc_phase = "PUSHING_TRAY"
        # Push with the jaw open and square to the tray: two fingertips 8 cm apart on the trailing
        # wall keep the tray straight. A single closed-finger contact let it yaw and wedge on a guide.
        fd = (0.0, 1.0, 0.0)
        push_steps = [
            WaypointStep("ik", np.array([-3.37, TRANSFER_Y, BENCH_Z + 0.11]), (0, 0, -1), grip_frac=0.0, finger_dir=fd, tag="PUSH_APPROACH"),
            WaypointStep("ik", np.array([-3.37, TRANSFER_Y, BENCH_Z + 0.010]), (0, 0, -1), grip_frac=0.0, finger_dir=fd, duration_s=1.2, tol=0.008, tag="PUSH_ENGAGE"),
            WaypointStep("ik", np.array([-3.12, TRANSFER_Y, BENCH_Z + 0.014]), (0, 0, -1), grip_frac=0.0, finger_dir=fd, speed_scale=0.65, duration_s=1.4, tag="PUSH_STROKE_1"),
            WaypointStep("ik", np.array([-2.94, TRANSFER_Y, BENCH_Z + 0.014]), (0, 0, -1), grip_frac=0.0, finger_dir=fd, speed_scale=0.65, duration_s=1.4, tag="PUSH_ONTO_BELT"),
            WaypointStep("ik", np.array([-2.94, TRANSFER_Y, BENCH_Z + 0.12]), (0, 0, -1), grip_frac=0.0, finger_dir=fd, tag="PUSH_RETRACT"),
            WaypointStep("q", self.park_q["so101_qc"], grip_frac=0.0, tag="QC_VERIFIED"),
        ]
        s_qc.enqueue(push_steps, "PUSHING_TRAY")

  # -------------------------------------------------------------------------
  # STATION 2: Hydroponic NFT Grow & Spacing Line (2x Trossen WXAI)
  # -------------------------------------------------------------------------
  def _update_station2_nft(self, data: mujoco.MjData, dt: float) -> None:
    # Inter-arm collision check between wxai_north and wxai_south
    p_n = self.arms["wxai_north"].site_pos(data)
    p_s = self.arms["wxai_south"].site_pos(data)
    too_close = float(np.linalg.norm(p_n - p_s)) < 0.16
    if too_close:
      self.metrics["collision_avoidance_events"] += 1

    # 2A: WXAI North — re-space expanding North lettuce pod + transplant arriving seedlings
    sn = self.seq["wxai_north"]
    if not sn.is_idle():
      if sn.step(data, dt, self.bruise_mon):
        if self._nft_north_phase == "RESPACING":
          self.metrics["lettuce_respaced"] += 1
          self._nft_north_respaced = True
          self._nft_north_phase = "WAIT_SEEDLINGS"
        elif self._nft_north_phase == "TRANSPLANTING":
          self.metrics["seedlings_transplanted"] += 1
          self._nft_transplant_count += 1
          self._nft_north_phase = "WAIT_SEEDLINGS"
    else:
      if not self._nft_north_respaced and (data.time - self.t0) > 0.6:
        obs = self.vision.scan_nft_table(data, BENCH_Z) if (self.vision and self.vision.available) else {}
        mids = [b for b in obs.get("mid_lettuce", []) if b.pos_world[1] > 1.70]
        if mids:
          pt = mids[0].pos_world
          pick = np.array([pt[0], pt[1], BENCH_Z + 0.014])
        else:
          pick = np.array([-1.48, 1.78, BENCH_Z + 0.014])
        place = np.array([-1.28, 1.94, BENCH_Z + 0.022])
        steps = _pick_and_place_steps(
            pick, place, hover_z=0.11, grip_closed=0.98, force_limit_n=7.5,
            pick_tag="RESPACE_N", place_tag="SLOT_WIDE_N"
        )
        steps.append(WaypointStep("q", self.arms["wxai_north"].q_home, grip_frac=0.0, tag="WXAI_N_READY"))
        self._nft_north_phase = "RESPACING"
        sn.enqueue(steps, "RESPACING_NORTH")
      elif self._nft_north_phase == "WAIT_SEEDLINGS" and self._nft_transplant_count < 2:
        obs = self.vision.scan_nft_table(data, BENCH_Z) if (self.vision and self.vision.available) else {}
        inc = obs.get("incoming_seedlings", [])
        if inc:
          best = max(inc, key=lambda b: b.pos_world[0])
          pick = np.array([best.pos_world[0], best.pos_world[1], BENCH_Z + 0.026])
          slot_y = 1.78 if self._nft_transplant_count == 0 else 1.94
          place = np.array([-1.72, slot_y, BENCH_Z + 0.026])
          steps = _pick_and_place_steps(
              pick, place, hover_z=0.11, grip_closed=0.82,
              pick_tag="PICK_SEEDLING", place_tag="TRANSPLANT_NFT"
          )
          steps.append(WaypointStep("q", self.arms["wxai_north"].q_home, grip_frac=0.0, tag="WXAI_N_READY"))
          self._nft_north_phase = "TRANSPLANTING"
          sn.enqueue(steps, "TRANSPLANTING")

    # 2B: WXAI South — re-space South mid-growth pod + harvest mature lettuce onto tray
    ss = self.seq["wxai_south"]
    if not ss.is_idle():
      if ss.step(data, dt, self.bruise_mon, hold_pause=too_close):
        if self._nft_south_phase == "RESPACING":
          self.metrics["lettuce_respaced"] += 1
          self._nft_south_respaced = True
          self._nft_south_phase = "HARVEST_SCAN"
        elif self._nft_south_phase == "HARVESTING":
          self.metrics["lettuce_harvested"] += 1
          self._nft_harvest_count += 1
          self._nft_south_phase = "HARVEST_SCAN" if self._nft_harvest_count < 2 else "DONE"
    else:
      if not self._nft_south_respaced and (data.time - self.t0) > 0.8:
        obs = self.vision.scan_nft_table(data, BENCH_Z) if (self.vision and self.vision.available) else {}
        mids = [b for b in obs.get("mid_lettuce", []) if b.pos_world[1] <= 1.70]
        if mids:
          pt = mids[0].pos_world
          pick = np.array([pt[0], pt[1], BENCH_Z + 0.014])
        else:
          pick = np.array([-1.40, 1.62, BENCH_Z + 0.014])
        place = np.array([-1.24, 1.62, BENCH_Z + 0.022])
        steps = _pick_and_place_steps(
            pick, place, hover_z=0.11, grip_closed=0.98, force_limit_n=7.5,
            pick_tag="RESPACE_S", place_tag="SLOT_WIDE_S"
        )
        steps.append(WaypointStep("q", self.arms["wxai_south"].q_home, grip_frac=0.0, tag="WXAI_S_READY"))
        self._nft_south_phase = "RESPACING"
        ss.enqueue(steps, "RESPACING_SOUTH")
      elif self._nft_south_phase == "HARVEST_SCAN" and self._nft_harvest_count < 2:
        obs = self.vision.scan_nft_table(data, BENCH_Z) if (self.vision and self.vision.available) else {}
        mats = obs.get("mature_lettuce", [])
        if mats:
          # Pick closest mature lettuce to harvest tray
          best = max(mats, key=lambda b: b.pos_world[0])
          pick = np.array([best.pos_world[0], best.pos_world[1], BENCH_Z + 0.014])
          dx = -0.045 if self._nft_harvest_count == 0 else 0.045
          place = np.array([-0.74 + dx, 1.48, BENCH_Z + 0.036])
          steps = _pick_and_place_steps(
              pick, place, hover_z=0.12, grip_closed=0.98, force_limit_n=7.5,
              pick_tag="HARVEST_LETTUCE", place_tag="COLLECTION_TRAY"
          )
          steps.append(WaypointStep("q", self.arms["wxai_south"].q_home, grip_frac=0.0, tag="WXAI_S_READY"))
          self._nft_south_phase = "HARVESTING"
          ss.enqueue(steps, "HARVESTING_LETTUCE")

  # -------------------------------------------------------------------------
  # STATION 3: FR3 Duo Cell A — Bimanual Crop Care (Pruning + Pollination)
  # -------------------------------------------------------------------------
  def _update_station3_crop_care(self, data: mujoco.MjData, dt: float) -> None:
    sl = self.seq["fr3_care_l"]
    sr = self.seq["fr3_care_r"]

    # Inter-arm safety check
    d_arms = float(np.linalg.norm(
        self.arms["fr3_care_l"].site_pos(data) - self.arms["fr3_care_r"].site_pos(data)
    ))
    pause_r = d_arms < 0.085
    if pause_r:
      self.metrics["collision_avoidance_events"] += 1

    done_l = sl.step(data, dt)
    done_r = sr.step(data, dt, hold_pause=pause_r)
    if not (sl.is_idle() and sr.is_idle()):
      return

    if self._care_phase == "PRUNING":
      self.metrics["leaves_pruned"] += 1
      self._care_phase = "NEXT_TASK"
    elif self._care_phase == "POLLINATING":
      self.metrics["flowers_pollinated"] += 1
      self._care_phase = "NEXT_TASK"

    if self._care_phase == "SCAN":
      obs = self.vision.scan_crop_care(data) if (self.vision and self.vision.available) else {}
      self._care_targets_leaves = [b.pos_world.copy() for b in obs.get("damaged_leaves", [])[:3]]
      self._care_targets_flowers = [b.pos_world.copy() for b in obs.get("flowers", [])[:3]]
      self._care_phase = "NEXT_TASK"

    if self._care_phase == "NEXT_TASK":
      if self._care_targets_leaves:
        leaf_pt = self._care_targets_leaves.pop(0)
        # Bimanual coordination: Left arm stabilizes swaying vine stem above leaf
        stem_hold = leaf_pt + np.array([0.0, 0.0, 0.14])
        # Approach from +Y (FR3 Duo Cell A sits at y=2.40 facing -Y!)
        sl.enqueue([
            WaypointStep("ik", stem_hold + np.array([0, 0.12, 0]), (0, -1, 0), grip_frac=0.0, tag="STEM_APPROACH"),
            WaypointStep("ik", stem_hold, (0, -1, 0), grip_frac=0.0, duration_s=1.4, tag="STEM_ENGAGE"),
            WaypointStep("grip", grip_frac=0.72, duration_s=0.30, tag="STEM_STABILIZE"),
            WaypointStep("dwell", duration_s=3.4, tag="STEM_HOLD"),
            WaypointStep("grip", grip_frac=0.0, duration_s=0.25, tag="STEM_RELEASE"),
            WaypointStep("q", self.arms["fr3_care_l"].q_home, grip_frac=0.0, tag="CARE_L_HOME"),
        ], "STABILIZING_VINE")
        # Right arm gently grasps yellowing leaf, pulls cleanly out of breakaway calyx -> compost chute
        chute = np.array([0.40, 1.66, BENCH_Z + 0.15])
        sr.enqueue([
            WaypointStep("dwell", duration_s=1.2, tag="WAIT_STABILIZE"),
            WaypointStep("ik", leaf_pt + np.array([0, 0.11, 0]), (0, -1, 0), grip_frac=0.0, tag="PRUNE_APPROACH"),
            WaypointStep("ik", leaf_pt, (0, -1, 0), grip_frac=0.0, duration_s=1.3, tag="PRUNE_GRASP_POS"),
            WaypointStep("grip", grip_frac=0.82, duration_s=0.30, tag="PRUNE_CLAMP"),
            WaypointStep("ik", leaf_pt + np.array([0, 0.04, -0.10]), (0, -1, 0), grip_frac=0.82, duration_s=1.0, tag="PRUNE_DETACH"),
            WaypointStep("ik", chute + np.array([0, 0, 0.08]), (0, 0, -1), grip_frac=0.82, tag="TO_COMPOST"),
            WaypointStep("ik", chute, (0, 0, -1), grip_frac=0.82, duration_s=1.0, tag="DROP_COMPOST"),
            WaypointStep("grip", grip_frac=0.0, duration_s=0.25, tag="COMPOST_RELEASE"),
            WaypointStep("q", self.arms["fr3_care_r"].q_home, grip_frac=0.0, tag="CARE_R_HOME"),
        ], "PRUNING_LEAF")
        self._care_phase = "PRUNING"

      elif self._care_targets_flowers:
        fl_pt = self._care_targets_flowers.pop(0)
        stem_hold = fl_pt + np.array([-0.03, 0.0, 0.08])
        sl.enqueue([
            WaypointStep("ik", stem_hold + np.array([0, 0.12, 0]), (0, -1, 0), grip_frac=0.0, tag="PART_FOLIAGE"),
            WaypointStep("ik", stem_hold, (0, -1, 0), grip_frac=0.0, duration_s=1.2, tag="HOLD_FLOWER_STEM"),
            WaypointStep("grip", grip_frac=0.65, duration_s=0.25, tag="STABILIZE_FLOWER"),
            WaypointStep("dwell", duration_s=2.2, tag="HOLDING_STEM"),
            WaypointStep("grip", grip_frac=0.0, duration_s=0.2, tag="RELEASE_STEM"),
            WaypointStep("q", self.arms["fr3_care_l"].q_home, grip_frac=0.0, tag="CARE_L_HOME"),
        ], "STABILIZING_FLOWER")
        sr.enqueue([
            WaypointStep("dwell", duration_s=0.9, tag="WAIT_STEM"),
            WaypointStep("ik", fl_pt + np.array([0, 0.09, 0]), (0, -1, 0), grip_frac=0.55, tag="POLLINATE_APPROACH"),
            WaypointStep("ik", fl_pt + np.array([0, 0.02, 0]), (0, -1, 0), grip_frac=0.55, duration_s=1.1, tag="POLLINATE_TOUCH"),
            WaypointStep("pollinate", duration_s=0.8, tag="POLLINATING_BLOSSOM"),
            WaypointStep("q", self.arms["fr3_care_r"].q_home, grip_frac=0.0, tag="CARE_R_HOME"),
        ], "POLLINATING")
        self._care_phase = "POLLINATING"
      else:
        self._care_phase = "DONE"

  # -------------------------------------------------------------------------
  # STATION 4: FR3 Duo Cell B — Bimanual Selective Harvesting (Ripe Only!)
  # -------------------------------------------------------------------------
  def _update_station4_selective_harvest(self, data: mujoco.MjData, dt: float) -> None:
    sl = self.seq["fr3_harvest_l"]
    sr = self.seq["fr3_harvest_r"]

    d_arms = float(np.linalg.norm(
        self.arms["fr3_harvest_l"].site_pos(data) - self.arms["fr3_harvest_r"].site_pos(data)
    ))
    pause_r = d_arms < 0.085
    if pause_r:
      self.metrics["collision_avoidance_events"] += 1

    # The picking arm is the one on the fruit's side of the cell; it yields when the arms get close.
    if getattr(self, "_harvest_picker", "r") == "l":
      sl.step(data, dt, self.bruise_mon, hold_pause=pause_r)
      sr.step(data, dt)
    else:
      sl.step(data, dt)
      sr.step(data, dt, self.bruise_mon, hold_pause=pause_r)
    if not (sl.is_idle() and sr.is_idle()):
      return

    if self._harvest_phase == "HARVESTING":
      self.metrics["fruits_harvested_ripe"] += 1
      self._harvest_phase = "SCAN"

    if self._harvest_phase == "SCAN" and (data.time - self.t0) > 0.5:
      obs = self.vision.scan_selective_harvest(data) if (self.vision and self.vision.available) else {}
      ripe = obs.get("ripe", [])
      unripe = obs.get("unripe", [])
      self._harvest_unripe_seen = max(self._harvest_unripe_seen, len(unripe))
      self.metrics["fruits_unripe_preserved"] = self._harvest_unripe_seen
      # A ripe fruit that is still hanging where the last pick was aimed was out of reach (the outer
      # vines hang right at the arm shoulders): remember it and move on instead of retrying forever.
      skipped = getattr(self, "_harvest_skip_x", [])
      last_x = getattr(self, "_harvest_last_x", None)
      if last_x is not None and any(abs(b.pos_world[0] - last_x) < 0.04 for b in ripe):
        skipped = skipped + [last_x]
        self._harvest_skip_x = skipped
        self.metrics["fruits_harvested_ripe"] = max(0, self.metrics["fruits_harvested_ripe"] - 1)
      self._harvest_last_x = None
      ripe = [b for b in ripe if all(abs(b.pos_world[0] - sx) >= 0.04 for sx in skipped)]
      # The two outer vines hang right at the arm shoulders, where neither arm can get a gripper
      # onto the fruit without folding onto itself or reaching through the torso. Leave them.
      self.metrics["fruits_out_of_reach"] = sum(1 for b in ripe if not 2.66 <= b.pos_world[0] <= 3.06)
      ripe = [b for b in ripe if 2.66 <= b.pos_world[0] <= 3.06]
      if ripe:
        # Harvest the rightmost detected ripe fruit first (keeps arm paths clean)
        best = max(ripe, key=lambda b: b.pos_world[0])
        fruit_pt = best.pos_world.copy()
        self._harvest_last_x = float(fruit_pt[0])
        # The right arm picks; the left arm steadies the stem of the two middle vines and stays
        # parked for the outer ones (their stems sit right at the arm shoulders).
        pick_side = "r"
        self._harvest_picker = pick_side
        pick_key = f"fr3_harvest_{pick_side}"
        hold_key = "fr3_harvest_r" if pick_side == "l" else "fr3_harvest_l"
        s_pick, s_hold = (sl, sr) if pick_side == "l" else (sr, sl)
        # (holding the stem of the vine next to the left shoulder pushed the outer vine's unripe
        # fruit off with the forearm, so only the vine nearer the middle is steadied)
        hold_stem = 2.86 <= fruit_pt[0] <= 3.06
        # FR3 Duo Cell B sits at y = -2.30 facing +Y!
        stem_hold = fruit_pt + np.array([0.0, 0.0, 0.14])
        s_hold.enqueue([
            WaypointStep("ik", stem_hold + np.array([0, -0.12, 0]), (0, 1, 0), grip_frac=0.0, tag="HARV_STEM_PRE"),
            WaypointStep("ik", stem_hold, (0, 1, 0), grip_frac=0.0, duration_s=1.3, tag="HARV_STEM_POS"),
            WaypointStep("grip", grip_frac=0.70, duration_s=0.30, tag="HARV_STEM_HOLD"),
            WaypointStep("dwell", duration_s=3.6, tag="HARV_STABILIZING"),
            WaypointStep("grip", grip_frac=0.0, duration_s=0.25, tag="HARV_STEM_REL"),
            WaypointStep("q", self.arms[hold_key].q_home, grip_frac=0.0, tag="HARV_L_HOME"),
        ] if hold_stem else [], "STABILIZING_STEM")

        # Right arm gently grasps ONLY ripe fruit (force_limit_n=3.5 N << 8-12 N bruise limit!),
        # pulls down smoothly out of breakaway calyx, and places gently onto harvest_belt!
        drop_pt = np.array([np.clip(fruit_pt[0], 2.55, 3.00), BELT_Y, BENCH_Z + 0.036])
        # The parked grippers reach past the trellis plane beside the outer vines. For an outer vine,
        # first back straight out to the robot side, so the hand does not sweep sideways through the
        # neighbouring vine and knock its (unripe) fruit off.
        back_out = []
        if not hold_stem:
          p_now = self.arms[pick_key].site_pos(data)
          back_out = [WaypointStep("ik", np.array([p_now[0], fruit_pt[1] - 0.16, p_now[2]]), (0, 1, 0),
                                   grip_frac=0.0, speed_scale=0.6, tag="BACK_OUT")]
        s_pick.enqueue([
            WaypointStep("dwell", duration_s=1.0, tag="WAIT_STEM_LOCK"),
            *back_out,
            WaypointStep("ik", fruit_pt + np.array([0, -0.13, -0.015]), (0, 1, 0), grip_frac=0.0, speed_scale=0.7, tag="RIPE_APPROACH"),
            WaypointStep("ik", fruit_pt + np.array([0, -0.005, -0.015]), (0, 1, 0), grip_frac=0.0, speed_scale=0.45, duration_s=1.4, tag="RIPE_ALIGN"),
            WaypointStep("grip", grip_frac=0.52, duration_s=0.45, force_limit_n=3.5, tag="GENTLE_GRASP"),
            WaypointStep("ik", fruit_pt + np.array([0, -0.005, -0.13]), (0, 1, 0), grip_frac=0.52, speed_scale=0.50, duration_s=1.3, tag="CALYX_DETACH"),
            WaypointStep("ik", drop_pt + np.array([0, 0, 0.14]), (0, 0, -1), grip_frac=0.52, speed_scale=0.70, tag="TO_CONVEYOR"),
            WaypointStep("ik", drop_pt, (0, 0, -1), grip_frac=0.52, speed_scale=0.45, duration_s=1.2, tag="PLACE_CONVEYOR"),
            WaypointStep("grip", grip_frac=0.0, duration_s=0.25, tag="RELEASE_BELT"),
            WaypointStep("ik", drop_pt + np.array([0, 0, 0.14]), (0, 0, -1), grip_frac=0.0, tag="RETRACT_BELT"),
            WaypointStep("q", self.arms[pick_key].q_home, grip_frac=0.0, tag="HARV_R_HOME"),
        ], "HARVESTING_RIPE")
        self._harvest_phase = "HARVESTING"
      else:
        self._harvest_phase = "DONE"

  # -------------------------------------------------------------------------
  # STATION 5: High-Speed Grading & Packing Line (3x I2RT YAM Pro)
  # -------------------------------------------------------------------------
  def _update_station5_grading_packing(self, data: mujoco.MjData, dt: float) -> None:
    # 5A: YAM Pro #1 (QC & Spoilage Rejection off moving belt -> compost chute)
    sqc = self.seq["yam_qc"]
    if not sqc.is_idle():
      if sqc.step(data, dt, self.bruise_mon):
        self.metrics["produce_rejected_qc"] += 1
    elif (data.time - self.t0) - self._yam_qc_last_scan >= 0.25:
      self._yam_qc_last_scan = float((data.time - self.t0))
      if self.vision is not None and self.vision.available:
        obs = self.vision.scan_conveyor_zone(data, "cam_grade_qc", BENCH_Z, (1.42, 2.25))
        bads = obs["bruised_or_unripe"]
        # Pick the bad produce item entering YAM #1's intercept window [1.65, 2.20]
        candidates = [b for b in bads if 1.60 <= b.pos_world[0] <= 2.22]
        if candidates:
          best = min(candidates, key=lambda b: abs(b.pos_world[0] - 1.92))
          # Predictive moving-belt lead compensation (matches ~1.25s hover+descend)
          t_lead = 1.25
          x_int = float(np.clip(best.pos_world[0] - self.conveyor_speed * t_lead, 1.44, 1.88))
          pick = np.array([x_int, best.pos_world[1], BENCH_Z + 0.020])
          chute = np.array([1.94, -1.80, BENCH_Z + 0.12])
          steps = _pick_and_place_steps(
              pick, chute, hover_z=0.08, grip_closed=0.86, speed=1.25,
              pick_tag="QC_INTERCEPT", place_tag="QC_COMPOST"
          )
          steps.append(WaypointStep("q", self.arms["yam_qc"].q_home, grip_frac=0.0, tag="YAM_QC_SCAN"))
          sqc.enqueue(steps, "REJECTING_BAD")

    # 5B: YAM Pro #2 (Grading & Clamshell Packing by crop type without crushing!)
    spack = self.seq["yam_pack"]
    if not spack.is_idle():
      # Collision check with YAM #3 near shared clamshell dock x=0.15
      d_yam = float(np.linalg.norm(
          self.arms["yam_pack"].site_pos(data) - self.arms["yam_pallet"].site_pos(data)
      ))
      hold_p = d_yam < 0.16 and self._clamshell_dock_owner == "yam_pallet"
      if hold_p:
        self.metrics["collision_avoidance_events"] += 1
      if spack.step(data, dt, self.bruise_mon, hold_pause=hold_p):
        self.metrics["produce_packed_grade_a"] += 1
        if self._clamshell_dock_owner == "yam_pack":
          self._clamshell_dock_owner = None
    elif (
        (data.time - self.t0) - self._yam_pack_last_scan >= 0.25
        and self._clamshell_dock_owner != "yam_pallet"
        and (self._yam_packed_tomato < 2 or self._yam_packed_strawberry < 2)
    ):
      self._yam_pack_last_scan = float((data.time - self.t0))
      if self.vision is not None and self.vision.available:
        obs = self.vision.scan_conveyor_zone(data, "cam_grade_pack", BENCH_Z, (0.28, 1.05))
        chosen: tuple[DetectedBlob, str] | None = None
        if self._yam_packed_tomato < 2 and obs["grade_a_tomato"]:
          cands = [b for b in obs["grade_a_tomato"] if 0.35 <= b.pos_world[0] <= 0.98]
          if cands:
            chosen = (min(cands, key=lambda b: abs(b.pos_world[0] - 0.62)), "tomato")
        if chosen is None and self._yam_packed_strawberry < 2 and obs["grade_a_strawberry"]:
          cands = [b for b in obs["grade_a_strawberry"] if 0.35 <= b.pos_world[0] <= 0.98]
          if cands:
            chosen = (min(cands, key=lambda b: abs(b.pos_world[0] - 0.62)), "strawberry")
        if chosen is not None:
          blob, crop_kind = chosen
          t_lead = 1.25
          x_int = float(np.clip(blob.pos_world[0] - self.conveyor_speed * t_lead, 0.34, 0.80))
          pick = np.array([x_int, blob.pos_world[1], BENCH_Z + 0.020])
          if crop_kind == "tomato":
            dx = -0.025 if self._yam_packed_tomato == 0 else 0.025
            place = np.array([0.15 + dx, -1.82, BENCH_Z + 0.055])
            self._yam_packed_tomato += 1
            flim = 5.5
          else:
            dx = -0.025 if self._yam_packed_strawberry == 0 else 0.025
            place = np.array([0.15 + dx, -2.14, BENCH_Z + 0.055])
            self._yam_packed_strawberry += 1
            flim = 4.0
          self._clamshell_dock_owner = "yam_pack"
          steps = _pick_and_place_steps(
              pick, place, hover_z=0.08, grip_closed=0.74, force_limit_n=flim,
              speed=1.2, pick_tag=f"GRADE_{crop_kind.upper()}", place_tag="PACK_CLAMSHELL"
          )
          steps.append(WaypointStep("q", self.arms["yam_pack"].q_home, grip_frac=0.0, tag="YAM_PACK_SCAN"))
          spack.enqueue(steps, f"PACKING_{crop_kind.upper()}")

    # 5C: YAM Pro #3 (Close Hinged Clamshell Lids & Stack into Shipping Crate)
    spal = self.seq["yam_pallet"]
    if not spal.is_idle():
      if spal.step(data, dt, self.bruise_mon):
        if self._yam_pallet_phase == "CLOSING":
          self.metrics["clamshells_closed"] += 1
          self._yam_pallet_phase = "PALLETIZING"
        elif self._yam_pallet_phase == "PALLETIZING":
          self.metrics["clamshells_palletized"] += 1
          self._yam_pallet_idx += 1
          self._clamshell_dock_owner = None
          if self._yam_pallet_idx >= 2:
            self._crate_ready_for_dispatch = True
            self._yam_pallet_phase = "DONE"
          else:
            self._yam_pallet_phase = "WAIT_PACK"
      return

    if self._yam_pallet_phase == "WAIT_PACK" and self._clamshell_dock_owner is None:
      # Start closing clamshell 0 once tomato packed (or after 12s), clamshell 1 once strawberry packed (or 18s)
      ready_0 = self._yam_pallet_idx == 0 and (self._yam_packed_tomato >= 1 or (data.time - self.t0) > 12.0)
      ready_1 = self._yam_pallet_idx == 1 and (self._yam_packed_strawberry >= 1 or (data.time - self.t0) > 19.0)
      if ready_0 or ready_1:
        self._clamshell_dock_owner = "yam_pallet"
        cy = -1.82 if self._yam_pallet_idx == 0 else -2.14
        # Physical lid-closing sweep: engage behind open hinged lid (1.72 rad, tip at y=cy-0.074, z=0.93)
        # and sweep +Y across the top to flip the hinged lid cleanly shut to 0.0 rad!
        close_steps = [
            WaypointStep("ik", np.array([0.15, cy - 0.14, BENCH_Z + 0.19]), (0, 0, -1), grip_frac=0.90, tag="LID_PRE"),
            WaypointStep("ik", np.array([0.15, cy - 0.14, BENCH_Z + 0.115]), (0, 0, -1), grip_frac=0.90, duration_s=1.0, tag="LID_CONTACT"),
            WaypointStep("ik", np.array([0.15, cy - 0.02, BENCH_Z + 0.115]), (0, 0, -1), grip_frac=0.90, speed_scale=0.65, duration_s=1.0, tag="LID_FLIP"),
            WaypointStep("ik", np.array([0.15, cy + 0.04, BENCH_Z + 0.085]), (0, 0, -1), grip_frac=0.90, speed_scale=0.65, duration_s=1.0, tag="LID_SWEEP"),
            WaypointStep("ik", np.array([0.15, cy + 0.03, BENCH_Z + 0.048]), (0, 0, -1), grip_frac=0.90, speed_scale=0.65, duration_s=0.9, tag="LID_PRESS_SHUT"),
            WaypointStep("ik", np.array([0.15, cy, BENCH_Z + 0.16]), (0, 0, -1), grip_frac=0.0, tag="LID_RETRACT"),
        ]
        self._yam_pallet_phase = "CLOSING"
        spal.enqueue(close_steps, "CLOSING_LID")

    elif self._yam_pallet_phase == "PALLETIZING":
      cy = -1.82 if self._yam_pallet_idx == 0 else -2.14
      pick = np.array([0.15, cy, BENCH_Z + 0.016])
      crate_dx = -0.075 if self._yam_pallet_idx == 0 else 0.075
      place = np.array([-0.68 + crate_dx, -1.66, BENCH_Z + 0.075])
      steps = _pick_and_place_steps(
          pick, place, hover_z=0.14, grip_closed=0.32, speed=0.95,
          pick_tag="PICK_CLAMSHELL", place_tag="STACK_CRATE"
      )
      steps.append(WaypointStep("q", self.arms["yam_pallet"].q_home, grip_frac=0.0, tag="YAM_PALLET_READY"))
      spal.enqueue(steps, "PALLETIZING_PACK")

  # -------------------------------------------------------------------------
  # STATION 6: Autonomous Aisle Logistics (2x Unitree G1) + Wash Bay (SO-101 #3)
  # -------------------------------------------------------------------------
  def _update_station6_logistics_wash(self, data: mujoco.MjData, dt: float) -> None:
    p_disp = self.g1_dispatch.world_xy(data)
    p_turn = self.g1_turnaround.world_xy(data)

    # --- 6B: SO-101 Wash Bay (strip spent root plugs -> waste chute -> push into wash tunnel) ---
    sw = self.seq["so101_wash"]
    if not sw.is_idle():
      if sw.step(data, dt):
        if self._wash_phase == "STRIPPING":
          self._wash_phase = "SCAN"
        elif self._wash_phase == "PUSHING_WASH":
          self._wash_tray_pushed = True
          self._wash_phase = "DONE"
    elif self._wash_phase == "SCAN" and not self._wash_tray_pushed:
      plugs = self.vision.scan_wash_bay(data, BENCH_Z) if (self.vision and self.vision.available) else []
      if plugs:
        pt = plugs[0].pos_world
        pick = np.array([pt[0], pt[1], BENCH_Z + 0.025])
        waste = np.array([2.26, 1.54, BENCH_Z + 0.095])
        steps = _pick_and_place_steps(
            pick, waste, hover_z=0.075, grip_closed=0.92, speed=1.0,
            pre_grip=0.42, pick_tag="STRIP_ROOT", place_tag="WASTE_CHUTE"
        )
        steps.append(WaypointStep("q", self.park_q["so101_wash"], grip_frac=0.0, tag="WASH_RESCAN"))
        self._wash_phase = "STRIPPING"
        sw.enqueue(steps, "STRIPPING_PLUG")
      else:
        # Tray stripped clean -> physically push into motorized Wash Tunnel rollers!
        self._wash_phase = "PUSHING_WASH"
        sw.enqueue([
            # Tow the empty tray from the inside (closed fingers against its leading wall): pushing the
            # trailing wall with the wide Panda hand yaws the tray and wedges it between the belt guides.
            WaypointStep("ik", np.array([2.50, TRANSFER_Y, BENCH_Z + 0.11]), (0, 0, -1), grip_frac=0.95, tag="WASH_PUSH_PRE"),
            WaypointStep("ik", np.array([2.50, TRANSFER_Y, BENCH_Z + 0.024]), (0, 0, -1), grip_frac=0.95, duration_s=1.1, tag="WASH_PUSH_ENGAGE"),
            WaypointStep("ik", np.array([2.72, TRANSFER_Y, BENCH_Z + 0.024]), (0, 0, -1), grip_frac=0.95, speed_scale=0.65, duration_s=1.5, tag="WASH_PUSH_1"),
            WaypointStep("ik", np.array([2.93, TRANSFER_Y, BENCH_Z + 0.024]), (0, 0, -1), grip_frac=0.95, speed_scale=0.65, duration_s=1.5, tag="FEED_TUNNEL"),
            WaypointStep("ik", np.array([2.90, TRANSFER_Y, BENCH_Z + 0.13]), (0, 0, -1), grip_frac=0.95, tag="WASH_RETRACT"),
            WaypointStep("q", self.park_q["so101_wash"], grip_frac=0.0, tag="WASH_DONE"),
        ], "FEEDING_WASH_TUNNEL")

    # --- 6A: Unitree G1 #1 (Dispatch: Crate -> Cold Storage; Clamshell -> Packing) ---
    g1d = self.g1_dispatch
    self._g1_disp_timer += dt
    ph_d = self._g1_disp_phase

    if ph_d == "WAIT_CRATE":
      _, _, av = g1d.step_walk_toward(data, (-0.68, -0.78), -math.pi / 2.0, dt, p_turn)
      g1d.set_arms_pose(data, "idle", dt)
      if av:
        self.metrics["collision_avoidance_events"] += 1
      # Never reach for the crate while the palletizer's gripper is working inside it (it used to
      # leave on a fixed timer, collide with the UR5e and drag the crate off the bench). Leave once
      # the crate holds at least one packed clamshell, or on a late fallback.
      pallet_clear = self._yam_pallet_phase != "PALLETIZING"
      if self._crate_ready_for_dispatch or (
          pallet_clear and (self._yam_pallet_idx >= 1 or (data.time - self.t0) > 34.0)
      ):
        self._g1_disp_phase = "APPROACH_CRATE"
        self._g1_disp_timer = 0.0
    elif ph_d == "APPROACH_CRATE":
      dist, yerr, av = g1d.step_walk_toward(data, (-0.68, -1.28), -math.pi / 2.0, dt, p_turn, max_lin_vel=0.65)
      g1d.set_arms_pose(data, "reach_open", dt)
      if dist < 0.05 and yerr < 0.10:
        self._g1_disp_phase = "CLAMP_CRATE"
        self._g1_disp_timer = 0.0
    elif ph_d == "CLAMP_CRATE":
      g1d.step_walk_toward(data, (-0.68, -1.28), -math.pi / 2.0, dt, None)
      g1d.set_arms_pose(data, "clamp_crate", dt)
      if self._g1_disp_timer > 0.70:
        self._g1_disp_phase = "LIFT_CRATE"
        self._g1_disp_timer = 0.0
    elif ph_d == "LIFT_CRATE":
      g1d.step_walk_toward(data, (-0.68, -1.20), -math.pi / 2.0, dt, None)
      g1d.set_arms_pose(data, "lift_crate", dt)
      if self._g1_disp_timer > 0.60:
        self._g1_disp_phase = "CARRY_TO_COLD"
        self._g1_disp_timer = 0.0
    elif ph_d == "CARRY_TO_COLD":
      # Walk West along South aisle lane to Cold-Storage Dock
      target = (-3.38, -0.68) if p_disp[0] > -3.15 else (-3.38, -1.20)
      yaw = math.pi if p_disp[0] > -3.15 else -math.pi / 2.0
      dist, yerr, av = g1d.step_walk_toward(data, target, yaw, dt, p_turn, max_lin_vel=0.68, max_yaw_vel=0.95)
      g1d.set_arms_pose(data, "lift_crate", dt)
      if av:
        self.metrics["collision_avoidance_events"] += 1
      if p_disp[0] <= -3.15 and dist < 0.06 and yerr < 0.12:
        self._g1_disp_phase = "PLACE_CRATE"
        self._g1_disp_timer = 0.0
    elif ph_d == "PLACE_CRATE":
      g1d.step_walk_toward(data, (-3.38, -1.20), -math.pi / 2.0, dt, None)
      g1d.set_arms_pose(data, "clamp_crate" if self._g1_disp_timer < 0.45 else "reach_open", dt)
      if self._g1_disp_timer > 0.90:
        self.metrics["crates_dispatched"] += 1
        self._g1_disp_phase = "APPROACH_REPLENISH"
        self._g1_disp_timer = 0.0
    elif ph_d == "APPROACH_REPLENISH":
      dist, yerr, _ = g1d.step_walk_toward(data, (-2.86, -1.04), -math.pi / 2.0, dt, p_turn, max_lin_vel=0.65)
      g1d.set_arms_pose(data, "reach_open", dt)
      if dist < 0.05 and yerr < 0.10:
        self._g1_disp_phase = "PICK_REPLENISH"
        self._g1_disp_timer = 0.0
    elif ph_d == "PICK_REPLENISH":
      g1d.step_walk_toward(data, (-2.86, -1.04), -math.pi / 2.0, dt, None)
      g1d.set_arms_pose(data, "clamp_tray" if self._g1_disp_timer < 0.55 else "lift_tray", dt)
      if self._g1_disp_timer > 1.1:
        self._g1_disp_phase = "RETURN_REPLENISH"
        self._g1_disp_timer = 0.0
    elif ph_d == "RETURN_REPLENISH":
      target = (-0.68, -0.68) if p_disp[0] < -0.90 else (-0.68, -1.26)
      yaw = 0.0 if p_disp[0] < -0.90 else -math.pi / 2.0
      dist, yerr, av = g1d.step_walk_toward(data, target, yaw, dt, p_turn, max_lin_vel=0.68, max_yaw_vel=0.95)
      g1d.set_arms_pose(data, "lift_tray", dt)
      if av:
        self.metrics["collision_avoidance_events"] += 1
      if p_disp[0] >= -0.90 and dist < 0.06 and yerr < 0.12:
        self._g1_disp_phase = "DROP_REPLENISH"
        self._g1_disp_timer = 0.0
    elif ph_d == "DROP_REPLENISH":
      g1d.step_walk_toward(data, (-0.68, -1.26), -math.pi / 2.0, dt, None)
      g1d.set_arms_pose(data, "reach_open", dt)
      if self._g1_disp_timer > 0.7:
        self.metrics["clamshells_replenished"] += 1
        self._g1_disp_phase = "DONE"
    else:
      g1d.step_walk_toward(data, (-1.15, -0.48), -math.pi / 2.0, dt, p_turn)
      g1d.set_arms_pose(data, "idle", dt)

    # --- 6C: Unitree G1 #2 (Turnaround: Spent NFT Tray -> Wash Bay; Washed Tray -> Prop!) ---
    g1t = self.g1_turnaround
    self._g1_turn_timer += dt
    ph_t = self._g1_turn_phase

    if ph_t == "WALK_TO_SPENT":
      dist, yerr, av = g1t.step_walk_toward(data, (-1.40, 0.75), math.pi / 2.0, dt, p_disp, max_lin_vel=0.68)
      g1t.set_arms_pose(data, "reach_open", dt)
      if av:
        self.metrics["collision_avoidance_events"] += 1
      if dist < 0.05 and yerr < 0.10:
        self._g1_turn_phase = "CLAMP_SPENT"
        self._g1_turn_timer = 0.0
    elif ph_t == "CLAMP_SPENT":
      g1t.step_walk_toward(data, (-1.40, 0.75), math.pi / 2.0, dt, None)
      g1t.set_arms_pose(data, "clamp_tray" if self._g1_turn_timer < 0.60 else "lift_tray", dt)
      if self._g1_turn_timer > 1.20:
        self._g1_turn_phase = "CARRY_TO_WASH"
        self._g1_turn_timer = 0.0
    elif ph_t == "CARRY_TO_WASH":
      target = (2.48, 0.56) if p_turn[0] < 2.25 else (2.48, 1.18)
      yaw = 0.0 if p_turn[0] < 2.25 else math.pi / 2.0
      dist, yerr, av = g1t.step_walk_toward(data, target, yaw, dt, p_disp, max_lin_vel=0.70, max_yaw_vel=0.95)
      g1t.set_arms_pose(data, "lift_tray", dt)
      if av:
        self.metrics["collision_avoidance_events"] += 1
      if p_turn[0] >= 2.25 and dist < 0.06 and yerr < 0.12:
        self._g1_turn_phase = "DROP_AT_WASH"
        self._g1_turn_timer = 0.0
    elif ph_t == "DROP_AT_WASH":
      g1t.step_walk_toward(data, (2.48, 1.18), math.pi / 2.0, dt, None)
      g1t.set_arms_pose(data, "clamp_tray" if self._g1_turn_timer < 0.4 else "reach_open", dt)
      if self._g1_turn_timer > 0.85:
        self._g1_turn_phase = "WALK_WASH_EXIT"
        self._g1_turn_timer = 0.0
    elif ph_t == "WALK_WASH_EXIT":
      # Walk to Wash Tunnel exit to collect sanitized tray
      dist, yerr, _ = g1t.step_walk_toward(data, (3.54, 1.32), math.pi / 2.0, dt, p_disp, max_lin_vel=0.70)
      g1t.set_arms_pose(data, "reach_open", dt)
      if dist < 0.06 and yerr < 0.12 and (self._wash_tray_pushed or (data.time - self.t0) > 14.0):
        self._g1_turn_phase = "PICK_SANITIZED"
        self._g1_turn_timer = 0.0
    elif ph_t == "PICK_SANITIZED":
      g1t.step_walk_toward(data, (3.54, 1.32), math.pi / 2.0, dt, None)
      g1t.set_arms_pose(data, "clamp_tray" if self._g1_turn_timer < 0.60 else "lift_tray", dt)
      if self._g1_turn_timer > 1.20:
        self._g1_turn_phase = "RETURN_TO_PROP"
        self._g1_turn_timer = 0.0
    elif ph_t == "RETURN_TO_PROP":
      target = (-3.80, 0.56) if p_turn[0] > -3.55 else (-3.80, 0.75)
      yaw = math.pi if p_turn[0] > -3.55 else math.pi / 2.0
      dist, yerr, av = g1t.step_walk_toward(data, target, yaw, dt, p_disp, max_lin_vel=0.84)
      g1t.set_arms_pose(data, "lift_tray", dt)
      if av:
        self.metrics["collision_avoidance_events"] += 1
      if p_turn[0] <= -3.55 and dist < 0.06 and yerr < 0.12:
        self._g1_turn_phase = "DROP_AT_PROP"
        self._g1_turn_timer = 0.0
    elif ph_t == "DROP_AT_PROP":
      g1t.step_walk_toward(data, (-3.80, 0.75), math.pi / 2.0, dt, None)
      g1t.set_arms_pose(data, "clamp_tray" if self._g1_turn_timer < 0.4 else "reach_open", dt)
      if self._g1_turn_timer > 0.85:
        self.metrics["trays_washed_returned"] += 1
        self._g1_turn_phase = "DONE"
    else:
      g1t.step_walk_toward(data, (-2.80, 0.48), 0.0, dt, p_disp)
      g1t.set_arms_pose(data, "idle", dt)

  def station_state_rows(self) -> tuple[tuple[str, str], ...]:
    return (
        ("1A. Panda Loader", self.seq["so101_loader"].status),
        ("1B. Panda QC", self._prop_qc_phase if self.seq["so101_qc"].is_idle() else self.seq["so101_qc"].status),
        ("2A. Panda NFT North", self._nft_north_phase if self.seq["wxai_north"].is_idle() else self.seq["wxai_north"].status),
        ("2B. Panda NFT South", self._nft_south_phase if self.seq["wxai_south"].is_idle() else self.seq["wxai_south"].status),
        ("3. FR3 Duo Care", f"{self._care_phase} (L:{self.seq['fr3_care_l'].status})"),
        ("4. FR3 Duo Harvest", f"{self._harvest_phase} (R:{self.seq['fr3_harvest_r'].status})"),
        ("5A. UR5e #1 QC", self.seq["yam_qc"].status),
        ("5B. UR5e #2 Pack", self.seq["yam_pack"].status),
        ("5C. UR5e #3 Pallet", f"{self._yam_pallet_phase}"),
        ("6A. G1 #1 Dispatch", self._g1_disp_phase),
        ("6B. G1 #2 Turnaround", self._g1_turn_phase),
        ("6C. Panda Wash Bay", self._wash_phase if self.seq["so101_wash"].is_idle() else self.seq["so101_wash"].status),
    )

  def build_telemetry_dict(self, data: mujoco.MjData) -> dict[str, Any]:
    return {
        "sim_time": float(data.time),
        "seed": self.meta.seed,
        "conveyor_speed": self.conveyor_speed,
        **self.metrics,
        "bruised_count": len(self.bruise_mon.bruised_items),
        "max_produce_force_n": self.bruise_mon.max_force(),
        "min_humanoid_dist_m": self.min_humanoid_dist_m,
        "station_states": self.station_state_rows(),
        "hist_t": tuple(self._hist_t),
        "hist_yield": tuple(self._hist_yield),
        "hist_reject": tuple(self._hist_reject),
        "hist_bruise": tuple(self._hist_bruise),
        "hist_peak_force": tuple(self._hist_force),
    }
