"""Simulation-thread MuJoCo Studio plugin for the 12-robot CEA Vertical Farm.

Builds the full facility MjSpec in Python, runs the closed-loop 12-robot
FarmController in PreStep/PostStep, renders live station camera feeds, and
streams real-time harvest yield / reject / bruise telemetry to viewer_plugin.py.
"""

from __future__ import annotations

import os
from typing import Any

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

from facility_spec import FarmBuildConfig, FarmMetadata, build_farm_spec
from farm_controller import FarmController

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "scene.xml"
)


class SimPlugin(plugin.SimPlugin):
  """Closed-loop 12-robot CEA vertical farm simulation plugin."""

  # Class-level defaults survive Studio hot-reload swaps cleanly
  seed: int = 42
  conveyor_speed: float = 0.18
  transfer_speed: float = 0.14
  wash_speed: float = 0.14
  plug_defect_rate: float = 0.35
  ripe_ratio: float = 0.65
  bruise_threshold_n: float = 10.0
  paused_autonomy: bool = False
  primary_cam: str = "fr3_harvest_cam_harvest_head"
  secondary_cam: str = "cam_grade_qc"
  stream_cameras: bool = True

  spec: mujoco.MjSpec | None = None
  meta: FarmMetadata | None = None
  controller: FarmController | None = None
  reset_requested: bool = False
  auto_loop_s: float = 0.0   # 0 = living farm: no global reset, the core is restocked on its own (production.py)
  _core: Any = None
  _live: Any = None
  _last_live_t: float = -1.0
  _last_telem_t: float = -1.0
  _last_cam_t: float = -1.0
  _cam_toggle: bool = False
  _cached_prim: tuple[bytes, int, int] = (b"", 0, 0)
  _cached_sec: tuple[bytes, int, int] = (b"", 0, 0)
  grow_light_settings: tuple = ()          # last GrowLightConfig from the panel (survives resets)
  _last_light_t: float = -1.0

  def _reset_cycle_in_place(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Resets physics & controllers cleanly in-place without reloading the browser page."""
    mujoco.mj_resetData(model, data)
    if self.controller is not None:
      self.controller.close()
      self.controller = None
    assert self.meta is not None
    self.controller = FarmController(
        model,
        data,
        self.meta,
        enable_vision=True,
        conveyor_speed=self.conveyor_speed,
        transfer_speed=self.transfer_speed,
        wash_speed=self.wash_speed,
        bruise_threshold_n=self.bruise_threshold_n,
    )
    self.controller.paused_autonomy = self.paused_autonomy
    self._apply_grow_lights(data)
    self._last_telem_t = -1.0
    self._last_cam_t = -1.0
    self._last_light_t = -1.0
    self._start_production(model, data)

  def _start_production(self, model, data) -> None:
    import production
    self._core = production.CoreCycle(model, data)
    self._live = production.LiveStats()
    self._last_live_t = -1.0

  def _make_build_cfg(self) -> FarmBuildConfig:
    return FarmBuildConfig(
        seed=self.seed,
        plug_defect_rate=self.plug_defect_rate,
        ripe_ratio=self.ripe_ratio,
        conveyor_speed=self.conveyor_speed,
        transfer_speed=self.transfer_speed,
        wash_speed=self.wash_speed,
    )

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec, self.meta = build_farm_spec(self._make_build_cfg())
    self.handle.set_model(self.spec)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    if self.controller is not None:
      self.controller.close()
      self.controller = None
    if self.meta is None:
      _, self.meta = build_farm_spec(self._make_build_cfg())
    if self.reset_requested or (self.auto_loop_s > 0.0 and float(event.data.time) >= self.auto_loop_s):
      self.reset_requested = False
      mujoco.mj_resetData(event.model, event.data)
    self.controller = FarmController(
        event.model,
        event.data,
        self.meta,
        enable_vision=True,
        conveyor_speed=self.conveyor_speed,
        transfer_speed=self.transfer_speed,
        wash_speed=self.wash_speed,
        bruise_threshold_n=self.bruise_threshold_n,
    )
    self.controller.paused_autonomy = self.paused_autonomy
    self._apply_grow_lights(event.data)
    self._last_telem_t = -1.0
    self._last_cam_t = -1.0
    self._last_light_t = -1.0
    self._start_production(event.model, event.data)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_farm_config(self, snap: user_messages.FarmConfig) -> None:
    need_rebuild = (
        snap.rebuild_requested
        or snap.seed != self.seed
        or abs(snap.plug_defect_rate - self.plug_defect_rate) > 1e-4
        or abs(snap.ripe_ratio - self.ripe_ratio) > 1e-4
    )
    self.seed = int(snap.seed)
    self.conveyor_speed = float(snap.conveyor_speed)
    self.transfer_speed = float(snap.transfer_speed)
    self.wash_speed = float(snap.wash_speed)
    self.plug_defect_rate = float(snap.plug_defect_rate)
    self.ripe_ratio = float(snap.ripe_ratio)
    self.bruise_threshold_n = float(snap.bruise_threshold_n)
    self.paused_autonomy = bool(snap.paused_autonomy)

    if self.controller is not None:
      self.controller.conveyor_speed = self.conveyor_speed
      self.controller.transfer_speed = self.transfer_speed
      self.controller.wash_speed = self.wash_speed
      self.controller.bruise_threshold_n = self.bruise_threshold_n
      self.controller.paused_autonomy = self.paused_autonomy

    if need_rebuild:
      self.reset_requested = True
      self.handle.reload()

  def _grow_lights(self):
    fleet = getattr(self.controller, "fleet", None)
    return getattr(fleet, "lights", None)

  def _apply_grow_lights(self, data) -> None:
    lights = self._grow_lights()
    if lights is None or not self.grow_light_settings:
      return
    for g, st in enumerate(self.grow_light_settings[: len(lights.settings)]):
      lights.set_group(g, st)
    if data is not None:
      lights.apply(data)

  @messages.handler
  def on_grow_light_config(self, snap: user_messages.GrowLightConfig) -> None:
    self.grow_light_settings = tuple(tuple(s) for s in snap.settings)
    self._apply_grow_lights(None)          # posed on the next pre_step (sim thread)
    self._last_light_t = -1.0

  def _send_grow_light_telemetry(self, data) -> None:
    lights = self._grow_lights()
    if lights is None:
      return
    snap = lights.snapshot()
    grow = getattr(self.controller.fleet, "grow", None)
    tau, stage = getattr(grow, "_tau", None), getattr(grow, "stage", "")
    import growline
    if tau is None:
      prog, label = (0.0, "seedlings: not shelved yet") if stage in ("", "wait", "fetch", "to_cart", "lift", "drive", "turn", "set_down", "pick", "to_shelf", "shelve") else (1.0, "harvested")
    elif tau >= 1e2:
      prog, label = 1.0, "grown heads"
    else:
      prog = tau / growline.GROW_T
      label = f"growing {prog * 100:.0f}%"
    self.handle.send_to_viewer(user_messages.GrowLightTelemetry(
        settings=snap["settings"], ppfd=snap["ppfd"], dli=snap["dli"], rate=snap["rate"],
        lab_rate=lights.rate_avg(), tray_growth=float(prog), tray_stage=label))

  @messages.handler
  def on_camera_select(self, snap: user_messages.CameraSelectSnapshot) -> None:
    self.primary_cam = snap.primary_cam
    self.secondary_cam = snap.secondary_cam
    self.stream_cameras = snap.stream_enabled
    self._last_cam_t = -1.0

  @messages.handler
  def on_perturbation(self, event: user_messages.PerturbationEvent) -> None:
    if event.kind == "reset_episode":
      if self.handle.model is not None and self.handle.data is not None and self.meta is not None:
        self._reset_cycle_in_place(self.handle.model, self.handle.data)
      else:
        self.reset_requested = True
        self.handle.reload()
      return
    if self.controller is not None and self.handle.data is not None:
      self.controller.inject_perturbation(event.kind, self.handle.data)

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, "w", encoding="utf-8") as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if self.controller is not None:
      self.controller.pre_step(event.data)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    ctrl = self.controller
    if ctrl is None:
      return
    data = event.data
    ctrl.post_step(data)

    # Continuous closed-loop facility: reset cleanly in-place (no browser page reload!)
    if self.auto_loop_s > 0.0 and float(data.time) >= self.auto_loop_s and not self.paused_autonomy:
      self._reset_cycle_in_place(event.model, data)
      return
    # Living farm: when the core's production cycle is over only the core is restocked; everything else carries on
    if self._core is not None and not self.paused_autonomy and self._core.due(ctrl, data):
      ctrl = self.controller = self._core.restock(
          event.model, data, ctrl, conveyor_speed=self.conveyor_speed, transfer_speed=self.transfer_speed,
          wash_speed=self.wash_speed, bruise_threshold_n=self.bruise_threshold_n)
    if self._live is not None and (data.time - self._last_live_t >= 0.5 or data.time < self._last_live_t):
      self._last_live_t = float(data.time)
      self.handle.send_to_viewer(user_messages.FarmLive(**self._live.snapshot(ctrl, data)))

    # Stream telemetry at ~8 Hz
    if data.time - self._last_telem_t >= 0.12 or data.time < self._last_telem_t:
      self._last_telem_t = float(data.time)
      td = ctrl.build_telemetry_dict(data)
      self.handle.send_to_viewer(user_messages.FarmTelemetry(**td))
    if data.time - self._last_light_t >= 0.25 or data.time < self._last_light_t:
      self._last_light_t = float(data.time)
      self._send_grow_light_telemetry(data)

    # Stream live station camera feeds staggered 1 camera per 0.55s (~1 Hz each -> silky-smooth 60 FPS WebViewer zoom!)
    if (
        self.stream_cameras
        and ctrl.vision is not None
        and ctrl.vision.available
        and (data.time - self._last_cam_t >= 0.55 or data.time < self._last_cam_t)
    ):
      self._last_cam_t = float(data.time)
      self._cam_toggle = not self._cam_toggle
      if self._cam_toggle or not self._cached_prim[0]:
        res1 = ctrl.vision.render_rgb(data, self.primary_cam)
        if res1 is not None:
          rgb1 = np.ascontiguousarray(res1[0], dtype=np.uint8)
          self._cached_prim = (rgb1.tobytes(), int(rgb1.shape[1]), int(rgb1.shape[0]))
      if (not self._cam_toggle) or not self._cached_sec[0]:
        res2 = ctrl.vision.render_rgb(data, self.secondary_cam)
        if res2 is not None:
          rgb2 = np.ascontiguousarray(res2[0], dtype=np.uint8)
          self._cached_sec = (rgb2.tobytes(), int(rgb2.shape[1]), int(rgb2.shape[0]))
      self.handle.send_to_viewer(
          user_messages.CameraFeedSnapshot(
              primary_name=self.primary_cam,
              primary_w=self._cached_prim[1],
              primary_h=self._cached_prim[2],
              primary_rgb=self._cached_prim[0],
              secondary_name=self.secondary_cam,
              secondary_w=self._cached_sec[1],
              secondary_h=self._cached_sec[2],
              secondary_rgb=self._cached_sec[0],
          )
      )

  @messages.handler
  def on_exit(self, event: messages.ExitEvent) -> None:
    del event
    if self.controller is not None:
      self.controller.close()
      self.controller = None
