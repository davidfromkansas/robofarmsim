"""Viewer-side Dear ImGui + ImPlot Studio control panel for the CEA Vertical Farm.

Displays live station camera feeds, real-time harvest yield vs. reject/bruise
metrics & curves, conveyor speed controls, randomization controls, perturbation
injection buttons, and a live 12-robot fleet status monitor.
"""

from __future__ import annotations

import os
import pathlib

import messages as user_messages
import farm_hud
import growlight_panel
import scene_tree
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins
from mujoco.studio.implot import implot
import numpy as np

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent

CAMERA_CHOICES: list[tuple[str, str]] = [
    ("FR3 Cell B: Selective Harvest", "fr3_harvest_cam_harvest_head"),
    ("FR3 Cell A: Crop Care", "fr3_care_cam_care_head"),
    ("UR5e #1: High-Speed QC Belt", "cam_grade_qc"),
    ("UR5e #2: Grading & Packing", "cam_grade_pack"),
    ("UR5e #3: Palletizing & Crate", "cam_grade_pallet"),
    ("Panda Prop & QC: Seed Plugs", "cam_prop_qc"),
    ("Panda Hydroponic NFT Line", "cam_nft_overhead"),
    ("Panda Wash & Turnaround Bay", "cam_wash_overhead"),
    ("Cold-Storage Dispatch Dock", "cam_cold_dock"),
    ("North Production Line", "cam_north_line"),
    ("South Packing Line", "cam_south_line"),
    ("Central Humanoid Aisle", "cam_aisle"),
]
# RoboFarm One campus cameras: overview, floor plan, one per lifecycle zone, fleet close-ups
import campus as _campus
CAMERA_CHOICES = [(label, name) for name, label, *_ in _campus.campus_cameras()] + CAMERA_CHOICES
CAMERA_LABELS = [c[0] for c in CAMERA_CHOICES]
CAMERA_NAMES = [c[1] for c in CAMERA_CHOICES]


class ViewerPlugin(plugin.ViewerPlugin):
  """CEA Vertical Farm Control Center (Dear ImGui + ImPlot)."""

  window_open: bool = True
  seed: int = 42
  conveyor_speed: float = 0.18
  transfer_speed: float = 0.14
  wash_speed: float = 0.14
  plug_defect_rate: float = 0.35
  ripe_ratio: float = 0.65
  bruise_threshold_n: float = 10.0
  paused_autonomy: bool = False

  primary_cam_idx: int = 0
  secondary_cam_idx: int = 2
  stream_cameras: bool = True

  telemetry: user_messages.FarmTelemetry = user_messages.FarmTelemetry()
  _pending_cam_feed: user_messages.CameraFeedSnapshot | None = None
  _tex_primary: int = 0
  _tex_secondary: int = 0
  _prim_wh: tuple[int, int] = (0, 0)
  _sec_wh: tuple[int, int] = (0, 0)
  _scene_tree: scene_tree.SceneTreePanel | None = None
  _grow_lights: growlight_panel.GrowLightPanel | None = None
  _farm_hud: farm_hud.FarmHud | None = None
  _hud_first: bool = True

  @messages.handler
  def on_telemetry(self, snap: user_messages.FarmTelemetry) -> None:
    self.telemetry = snap

  @messages.handler
  def on_grow_light_telemetry(self, snap: user_messages.GrowLightTelemetry) -> None:
    if self._grow_lights is not None:
      self._grow_lights.on_telemetry(snap)

  @messages.handler
  def on_farm_live(self, snap: user_messages.FarmLive) -> None:
    if self._farm_hud is None:
      self._farm_hud = farm_hud.FarmHud()
    self._farm_hud.on_live(snap)

  @messages.handler
  def on_cam_feed(self, snap: user_messages.CameraFeedSnapshot) -> None:
    self._pending_cam_feed = snap

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    del event
    feed = self._pending_cam_feed
    if feed is None:
      return
    self._pending_cam_feed = None
    if feed.primary_rgb and feed.primary_w > 0 and feed.primary_h > 0:
      self._tex_primary = self.viewer.upload_image(
          self._tex_primary, feed.primary_rgb, feed.primary_w, feed.primary_h, 3
      )
      self._prim_wh = (feed.primary_w, feed.primary_h)
    if feed.secondary_rgb and feed.secondary_w > 0 and feed.secondary_h > 0:
      self._tex_secondary = self.viewer.upload_image(
          self._tex_secondary,
          feed.secondary_rgb,
          feed.secondary_w,
          feed.secondary_h,
          3,
      )
      self._sec_wh = (feed.secondary_w, feed.secondary_h)

  def _send_config(self, rebuild: bool = False) -> None:
    self.viewer.send_to_sim(
        user_messages.FarmConfig(
            seed=self.seed,
            conveyor_speed=self.conveyor_speed,
            transfer_speed=self.transfer_speed,
            wash_speed=self.wash_speed,
            plug_defect_rate=self.plug_defect_rate,
            ripe_ratio=self.ripe_ratio,
            bruise_threshold_n=self.bruise_threshold_n,
            paused_autonomy=self.paused_autonomy,
            rebuild_requested=rebuild,
        )
    )

  def _send_cam_select(self) -> None:
    self.viewer.send_to_sim(
        user_messages.CameraSelectSnapshot(
            primary_cam=CAMERA_NAMES[self.primary_cam_idx],
            secondary_cam=CAMERA_NAMES[self.secondary_cam_idx],
            stream_enabled=self.stream_cameras,
        )
    )

  def _build_camera_feeds_gui(self) -> None:
    imgui.SeparatorText("Live Station Camera Feeds")
    en_chg, self.stream_cameras = imgui.Checkbox(
        "Stream live station cameras###StreamCamsChk", self.stream_cameras
    )
    if en_chg:
      self._send_cam_select()

    flags = int(imgui.TableFlags.SizingStretchSame) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##cam_feeds_tbl", 2, flags):
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c1, self.primary_cam_idx = imgui.Combo(
          "##cam_primary", self.primary_cam_idx, CAMERA_LABELS
      )
      if self._tex_primary > 0 and self._prim_wh[0] > 0:
        avail_w = max(140.0, imgui.GetContentRegionAvail().x)
        h = avail_w * (self._prim_wh[1] / max(1, self._prim_wh[0]))
        imgui.Image(self._tex_primary, (avail_w, h))
      else:
        imgui.TextDisabled("Waiting for camera frame...")

      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c2, self.secondary_cam_idx = imgui.Combo(
          "##cam_secondary", self.secondary_cam_idx, CAMERA_LABELS
      )
      if self._tex_secondary > 0 and self._sec_wh[0] > 0:
        avail_w = max(140.0, imgui.GetContentRegionAvail().x)
        h = avail_w * (self._sec_wh[1] / max(1, self._sec_wh[0]))
        imgui.Image(self._tex_secondary, (avail_w, h))
      else:
        imgui.TextDisabled("Waiting for camera frame...")

      if c1 or c2:
        self._send_cam_select()
      imgui.EndTable()

  def _build_metrics_gui(self) -> None:
    t = self.telemetry
    imgui.SeparatorText("Real-Time Yield vs. Reject & Bruise Metrics")
    total_yield = (
        t.seedlings_transplanted
        + t.lettuce_harvested
        + t.fruits_harvested_ripe
        + t.produce_packed_grade_a
        + t.clamshells_palletized
    )
    total_rejects = t.plugs_culled + t.produce_rejected_qc

    tbl_flags = (
        int(imgui.TableFlags.BordersInnerV)
        | int(imgui.TableFlags.RowBg)
        | int(imgui.TableFlags.SizingStretchSame)
    )
    if imgui.BeginTable("##kpi_tbl", 4, tbl_flags):
      imgui.TableSetupColumn("Metric")
      imgui.TableSetupColumn("Value")
      imgui.TableSetupColumn("Metric ")
      imgui.TableSetupColumn("Value ")
      rows = [
          ("Sim Time", f"{t.sim_time:.1f} s", "Total Yield Ops", f"{total_yield}"),
          ("Plugs Loaded / Culled", f"{t.plugs_loaded} / {t.plugs_culled}", "Trays Transferred", f"{t.trays_transferred}"),
          ("Seedlings Transplanted", f"{t.seedlings_transplanted}", "Lettuce Respaced / Harv", f"{t.lettuce_respaced} / {t.lettuce_harvested}"),
          ("Leaves Pruned / Pollinated", f"{t.leaves_pruned} / {t.flowers_pollinated}", "Ripe Harv / Unripe Kept", f"{t.fruits_harvested_ripe} / {t.fruits_unripe_preserved}"),
          ("QC Rejects / Grade-A Packed", f"{t.produce_rejected_qc} / {t.produce_packed_grade_a}", "Clamshells Closed / Crate", f"{t.clamshells_closed} / {t.clamshells_palletized}"),
          ("Crates Dispatched", f"{t.crates_dispatched}", "Trays Washed / Replenish", f"{t.trays_washed_returned} / {t.clamshells_replenished}"),
          ("Robot-Bruised Count", f"{t.bruised_count}", "Peak Produce Force", f"{t.max_produce_force_n:.1f} N"),
          ("Min Humanoid Sep", f"{t.min_humanoid_dist_m:.2f} m", "Avoidance Events", f"{t.collision_avoidance_events}"),
      ]
      for m1, v1, m2, v2 in rows:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextUnformatted(m1)
        imgui.TableNextColumn()
        imgui.TextUnformatted(v1)
        imgui.TableNextColumn()
        imgui.TextUnformatted(m2)
        imgui.TableNextColumn()
        imgui.TextUnformatted(v2)
      imgui.EndTable()

    if len(t.hist_t) >= 2:
      xs = np.asarray(t.hist_t, dtype=np.float64)
      ys_y = np.asarray(t.hist_yield, dtype=np.float64)
      ys_r = np.asarray(t.hist_reject, dtype=np.float64)
      ys_b = np.asarray(t.hist_bruise, dtype=np.float64)
      if implot.BeginPlot("Harvest Yield vs. Rejects & Bruises###YieldPlot", (-1, 165)):
        implot.SetupAxes("Time (s)", "Count")
        implot.SetupAxisLimits(
            implot.Axis.X1, float(xs[0]), max(float(xs[-1]) + 1.0, 10.0), implot.Cond.Always
        )
        y_max = max(5.0, float(max(ys_y.max(), ys_r.max(), ys_b.max())) + 2.0)
        implot.SetupAxisLimits(implot.Axis.Y1, 0.0, y_max, implot.Cond.Always)
        implot.PlotLine("Yield Ops", xs, ys_y)
        implot.PlotLine("QC Rejects", xs, ys_r)
        implot.PlotLine("Bruised", xs, ys_b)
        implot.EndPlot()

  def _build_controls_gui(self) -> None:
    imgui.SeparatorText("Conveyor Speeds & Perturbations")
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    changed = False
    if imgui.BeginTable("##speed_tbl", 2, flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))

      def _slider_row(lbl: str, hid: str, val: float, lo: float, hi: float, fmt: str = "%.2f") -> tuple[bool, float]:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted(lbl)
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        return imgui.SliderFloat(hid, val, lo, hi, fmt)

      c, self.conveyor_speed = _slider_row("Grading Belt (m/s):", "##conv_spd", self.conveyor_speed, 0.0, 0.35)
      changed |= c
      c, self.transfer_speed = _slider_row("Transfer Belt (m/s):", "##xfer_spd", self.transfer_speed, 0.0, 0.30)
      changed |= c
      c, self.wash_speed = _slider_row("Wash Tunnel (m/s):", "##wash_spd", self.wash_speed, 0.0, 0.30)
      changed |= c
      c, self.bruise_threshold_n = _slider_row("Bruise Limit (N):", "##bruise_lim", self.bruise_threshold_n, 5.0, 20.0, "%.1f")
      changed |= c
      imgui.EndTable()

    p_chg, self.paused_autonomy = imgui.Checkbox(
        "Pause 12-Robot Autonomy###PauseAutonomyChk", self.paused_autonomy
    )
    if changed or p_chg:
      self._send_config(rebuild=False)

    # Perturbation Injection Buttons
    if imgui.BeginTable("##perturb_tbl", 2, int(imgui.TableFlags.SizingStretchSame)):
      imgui.TableNextRow()
      imgui.TableNextColumn()
      if imgui.Button("Spawn Bruised Batch###SpawnBruisedBtn", (-1, 0)):
        self.viewer.send_to_sim(user_messages.PerturbationEvent(kind="spawn_bruised_batch"))
      imgui.SetItemTooltip("Tilts the overhead gravity hopper to drop\n3 bruised produce items onto the grading belt.")

      imgui.TableNextColumn()
      if imgui.Button("Trigger Tray Turnaround###TriggerTurnaroundBtn", (-1, 0)):
        self.viewer.send_to_sim(user_messages.PerturbationEvent(kind="trigger_turnaround"))
      imgui.SetItemTooltip("Dispatches Unitree G1 #2 and SO-101 Wash Bay\nfor an immediate tray turnaround cycle.")

      imgui.TableNextRow()
      imgui.TableNextColumn()
      if imgui.Button("Gust / Jolt Vines###JoltVinesBtn", (-1, 0)):
        self.viewer.send_to_sim(user_messages.PerturbationEvent(kind="jolt_vines"))
      imgui.SetItemTooltip("Applies an airflow impulse to the compliant\narticulated fruiting stems.")

      imgui.TableNextColumn()
      if imgui.Button("Reset Episode###ResetEpBtn", (-1, 0)):
        self.viewer.send_to_sim(user_messages.PerturbationEvent(kind="reset_episode"))
      imgui.EndTable()

    # Episode Randomization Settings
    imgui.SeparatorText("Episode Randomization")
    r_chg = False
    if imgui.BeginTable("##rand_tbl", 2, flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Seed:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      sc, new_seed = imgui.InputInt("##seed_in", self.seed)
      if sc:
        self.seed = max(0, new_seed)
        r_chg = True
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Plug Defect Rate:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      dc, self.plug_defect_rate = imgui.SliderFloat("##def_rate", self.plug_defect_rate, 0.1, 0.8, "%.2f")
      r_chg |= dc
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Fruit Ripe Ratio:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      rc, self.ripe_ratio = imgui.SliderFloat("##ripe_rat", self.ripe_ratio, 0.2, 0.9, "%.2f")
      r_chg |= rc
      imgui.EndTable()

    if imgui.Button("Rebuild Randomized Episode###RebuildBtn", (-1, 0)) or r_chg:
      self._send_config(rebuild=True)

  def _build_fleet_status_gui(self) -> None:
    imgui.SeparatorText("12-Robot Fleet Live Status")
    tbl_flags = int(imgui.TableFlags.BordersInnerH) | int(imgui.TableFlags.RowBg)
    if imgui.BeginTable("##fleet_tbl", 2, tbl_flags):
      imgui.TableSetupColumn("Robot Unit", int(imgui.TableColumnFlags.WidthFixed), 165.0)
      imgui.TableSetupColumn("Active Closed-Loop State", int(imgui.TableColumnFlags.WidthStretch))
      for unit, state in self.telemetry.station_states:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextUnformatted(unit)
        imgui.TableNextColumn()
        imgui.TextUnformatted(state)
      imgui.EndTable()

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    # Left-side Scene Tree: browsable asset tree of everything in the scene.
    if self._scene_tree is None:
      self._scene_tree = scene_tree.SceneTreePanel()
    self._scene_tree.draw(imgui, self.viewer)
    # Right-side Grow Lights: live light levels per rack, intensity + RGB controls.
    if self._grow_lights is None:
      self._grow_lights = growlight_panel.GrowLightPanel()
    self._grow_lights.draw(imgui, self.viewer)
    cfg = self._grow_lights.take_config()
    if cfg is not None:
      self.viewer.send_to_sim(user_messages.GrowLightConfig(settings=cfg))
    # Farm Live: the living farm's game-style stats (totals, pipeline, batches, robots, events). No controls.
    if self._farm_hud is None:
      self._farm_hud = farm_hud.FarmHud()
    self._farm_hud.draw(imgui, self.viewer, implot, left=scene_tree.SceneTreePanel.PANE_WIDTH + 8)
    if not self.window_open:
      return
    if self._hud_first and hasattr(imgui, "SetNextWindowCollapsed"):
      # the farm runs on its own, so the operator's Control Center starts folded up behind the Farm Live panel
      self._hud_first = False
      try:
        imgui.SetNextWindowCollapsed(True, imgui.Cond.FirstUseEver)
      except Exception:
        pass
    imgui.SetNextWindowSize((490, 760), imgui.Cond.FirstUseEver)
    # Open beside (not on top of) the left-side Scene Tree pane.
    imgui.SetNextWindowPos((scene_tree.SceneTreePanel.PANE_WIDTH + 24 + farm_hud.FarmHud.WIDTH + 8, 48), imgui.Cond.FirstUseEver)
    expanded, self.window_open = imgui.Begin(
        "CEA Vertical Farm Control Center###CEAFarmControlCenter",
        self.window_open,
    )
    try:
      if not expanded:
        return
      # Top quick-action bar: Start/Restart fresh episode & Play/Pause physics
      if imgui.BeginTable("##top_play_bar", 2, int(imgui.TableFlags.SizingStretchSame)):
        imgui.TableNextRow()
        imgui.TableNextColumn()
        if imgui.Button("Start Fresh Cycle (t = 0)###StartFreshBtn", (-1, 0)):
          self.paused_autonomy = False
          self.viewer.send_to_sim(user_messages.PerturbationEvent(kind="reset_episode"))
        imgui.SetItemTooltip("Resets the entire 12-robot farm to t = 0.0 s\nand starts a new closed-loop production run.")
        imgui.TableNextColumn()
        lbl = "Resume Autonomy###ToggleAutoBtn" if self.paused_autonomy else "Pause Autonomy###ToggleAutoBtn"
        if imgui.Button(lbl, (-1, 0)):
          self.paused_autonomy = not self.paused_autonomy
          self._send_config(rebuild=False)
        imgui.SetItemTooltip("Pause or resume the 12-robot controllers.\nTip: press Spacebar in the 3D viewport to pause/play physics.")
        imgui.EndTable()
      if self._scene_tree is not None:
        _, self._scene_tree.open = imgui.Checkbox(
            "Show Scene Tree panel###ShowSceneTreeChk", self._scene_tree.open
        )
        imgui.SetItemTooltip("Left-side tree of every robot, item, prop, camera\nand asset in the scene.")
      if self._farm_hud is not None:
        _, self._farm_hud.open = imgui.Checkbox("Show Farm Live panel###ShowFarmLiveChk", self._farm_hud.open)
      if self._grow_lights is not None:
        _, self._grow_lights.open = imgui.Checkbox("Show Grow Lights panel###ShowGrowLightsChk", self._grow_lights.open)
        imgui.SetItemTooltip("Right-side panel: light levels per rack,\nintensity and red/green/blue controls.")
      imgui.Separator()

      self._build_camera_feeds_gui()
      self._build_metrics_gui()
      self._build_controls_gui()
      self._build_fleet_status_gui()
      imgui.Separator()
      if imgui.Button("Bake to scene.xml###BakeSceneBtn"):
        self.viewer.send_to_sim(user_messages.BakeEvent())
      imgui.SetItemTooltip("Export current procedural MjSpec to scene.xml.")
    finally:
      imgui.End()
