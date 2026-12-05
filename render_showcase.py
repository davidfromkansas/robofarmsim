"""Renders end-to-end showcase MP4 videos and keyframe sheets of the CEA Vertical Farm.

Produces:
  1. videos/cea_farm_full_end_to_end.mp4   (1280x720 cinematic multi-station tour + HUD)
  2. videos/cea_farm_multicam_mosaic.mp4  (1280x720 synchronized 2x2 facility quad-view + HUD)
  3. videos/cea_farm_keyframes_2x2.png    (1280x720 4-timestamp visual summary sheet)
"""

from __future__ import annotations

import os
import sys
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facility_spec import FarmBuildConfig, build_farm_spec
from farm_controller import FarmController


def _draw_hud(
    frame: np.ndarray,
    ctrl: FarmController,
    data: mujoco.MjData,
    cam_title: str,
    banner_note: str = "",
) -> np.ndarray:
  """Draws a clean dark translucent engineering HUD on top & bottom of a frame."""
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img, "RGBA")
  w, h = img.size

  # Top bar
  draw.rectangle([0, 0, w, 36], fill=(12, 16, 22, 205))
  m = ctrl.metrics
  top_txt = (
      f"CEA VERTICAL FARM (12-ROBOT FLEET)  |  t = {data.time:5.1f} s  |  "
      f"VIEW: {cam_title}"
  )
  draw.text((14, 10), top_txt, fill=(235, 246, 255, 255))
  if banner_note:
    draw.rectangle([w - 310, 4, w - 10, 32], fill=(185, 58, 42, 225))
    draw.text((w - 298, 10), banner_note, fill=(255, 250, 240, 255))

  # Bottom metrics strip
  draw.rectangle([0, h - 34, w, h], fill=(12, 16, 22, 210))
  bot_txt = (
      f"Prop Load/Cull: {m['plugs_loaded']}/{m['plugs_culled']}   "
      f"NFT Respace/Harv: {m['lettuce_respaced']}/{m['lettuce_harvested']}   "
      f"Care Prune/Poll: {m['leaves_pruned']}/{m['flowers_pollinated']}   "
      f"Ripe/Unripe: {m['fruits_harvested_ripe']}/{m['fruits_unripe_preserved']}   "
      f"QC Rej/Pack: {m['produce_rejected_qc']}/{m['produce_packed_grade_a']}   "
      f"Lids/Crates: {m['clamshells_closed']}/{m['crates_dispatched']}   "
      f"G1 Sep: {ctrl.min_humanoid_dist_m:.2f}m"
  )
  draw.text((14, h - 24), bot_txt, fill=(180, 238, 205, 255))
  return np.asarray(img, dtype=np.uint8)


def _label_tile(tile: np.ndarray, label: str) -> Image.Image:
  im = Image.fromarray(tile)
  draw = ImageDraw.Draw(im, "RGBA")
  draw.rectangle([6, 6, 260, 28], fill=(12, 16, 22, 200))
  draw.text((12, 10), label, fill=(235, 246, 255, 255))
  return im


def main() -> None:
  base_dir = os.path.dirname(os.path.abspath(__file__))
  out_dir = os.path.join(base_dir, "videos")
  os.makedirs(out_dir, exist_ok=True)

  tour_path = os.path.join(out_dir, "cea_farm_full_end_to_end.mp4")
  mosaic_path = os.path.join(out_dir, "cea_farm_multicam_mosaic.mp4")
  sheet_path = os.path.join(out_dir, "cea_farm_keyframes_2x2.png")

  spec, meta = build_farm_spec(FarmBuildConfig(seed=42))
  model = spec.compile()
  data = mujoco.MjData(model)
  ctrl = FarmController(model, data, meta, enable_vision=True, conveyor_speed=0.18)

  duration_s = 44.0
  # Capture at 10 Hz sim time and encode at 20 fps (crisp 2x real-time 22s showcase!)
  capture_hz = 10
  fps = 20
  sim_dt = float(model.opt.timestep)
  steps_per_frame = max(1, int(round((1.0 / capture_hz) / sim_dt)))
  total_frames = int(duration_s * capture_hz)

  # Smooth orbital camera schedule for the 1280x720 cinematic tour
  # (t_end, cam_name, display_title)
  tour_schedule = [
      (6.0, "cam_overview", "Facility Overview (All 6 Stations)"),
      (12.0, "cam_north_line", "North Line: Propagation QC, NFT Hydroponics & FR3 Crop Care"),
      (19.0, "cam_south_line", "South Line: FR3 Selective Harvest & 3x YAM Pro Grading/Packing"),
      (25.0, "cam_grade_qc", "Station 5: Moving-Belt QC Rejection & Bruised-Batch Perturbation"),
      (31.0, "cam_aisle", "Central Aisle: Dual Unitree G1 Crate Dispatch & Wash Turnaround"),
      (37.0, "cam_cold_dock", "Station 6: Cold-Storage Dispatch Dock & Clamshell Replenishment"),
      (45.0, "cam_overview", "Full Closed-Loop CEA Vertical Farm Overview"),
  ]

  quad_cams = [
      ("cam_overview", "1. Full Facility Overview"),
      ("cam_north_line", "2. North: Prop QC / NFT / FR3 Care / Wash"),
      ("cam_south_line", "3. South: FR3 Harvest / 3x YAM Packing"),
      ("cam_aisle", "4. Central Aisle: 2x Unitree G1 Logistics"),
  ]

  keyframes: list[tuple[str, np.ndarray]] = []
  keyframe_times = (4.0, 15.0, 27.0, 40.0)
  kf_captured = [False] * len(keyframe_times)

  t_start = time.perf_counter()
  print(f"Rendering {total_frames} frames ({duration_s:.0f}s sim @ 2x = {total_frames/fps:.0f}s video @ {fps} fps)...")

  r_hd = mujoco.Renderer(model, height=540, width=960)
  r_tile = mujoco.Renderer(model, height=270, width=480)
  w_tour = imageio.get_writer(tour_path, fps=fps, codec="libx264", quality=8)
  w_quad = imageio.get_writer(mosaic_path, fps=fps, codec="libx264", quality=8)

  try:
    for f_idx in range(total_frames):
      for _ in range(steps_per_frame):
        t_prev = data.time
        ctrl.pre_step(data)
        mujoco.mj_step(model, data)
        ctrl.post_step(data)
        if t_prev < 8.0 <= data.time:
          ctrl.inject_perturbation("jolt_vines", data)
        if t_prev < 15.0 <= data.time:
          ctrl.inject_perturbation("spawn_bruised_batch", data)

      # Active tour camera & perturbation banner
      cam_name, cam_title = tour_schedule[-1][1], tour_schedule[-1][2]
      for t_end, cn, ct in tour_schedule:
        if data.time < t_end:
          cam_name, cam_title = cn, ct
          break
      banner = ""
      if 8.0 <= data.time <= 10.5:
        banner = "PERTURBATION: VINE AIRFLOW GUST"
      elif 15.0 <= data.time <= 18.5:
        banner = "PERTURBATION: BRUISED BATCH SPAWNED"

      # 1. Render 1280x720 cinematic tour frame
      r_hd.update_scene(data, camera=cam_name)
      hd_rgb = _draw_hud(r_hd.render().copy(), ctrl, data, cam_title, banner)
      w_tour.append_data(hd_rgb)

      # 2. Render 2x2 quad-view mosaic frame (960x540)
      mosaic = Image.new("RGB", (960, 540))
      positions = ((0, 0), (480, 0), (0, 270), (480, 270))
      for (qc, qlabel), (ox, oy) in zip(quad_cams, positions):
        r_tile.update_scene(data, camera=qc)
        mosaic.paste(_label_tile(r_tile.render().copy(), qlabel), (ox, oy))
      quad_rgb = _draw_hud(
          np.asarray(mosaic, dtype=np.uint8),
          ctrl,
          data,
          "Synchronized 4-View Facility Mosaic (2x)",
          banner,
      )
      w_quad.append_data(quad_rgb)

      for ki, kt in enumerate(keyframe_times):
        if not kf_captured[ki] and data.time >= kt:
          kf_captured[ki] = True
          r_tile.update_scene(data, camera="cam_overview" if ki in (0, 3) else ("cam_south_line" if ki == 1 else "cam_aisle"))
          lbl = f"t = {data.time:.1f}s | " + (
              "Startup & Prop/Care" if ki == 0 else (
                  "Selective Harvest & Belt Packing" if ki == 1 else (
                      "Unitree G1 Crate Dispatch" if ki == 2 else "Full Loop Complete"
                  )
              )
          )
          keyframes.append((lbl, r_tile.render().copy()))

      if (f_idx + 1) % 80 == 0:
        elapsed = time.perf_counter() - t_start
        print(f"  Frame {f_idx+1}/{total_frames} (sim t={data.time:.1f}s, wall={elapsed:.1f}s)")
  finally:
    w_tour.close()
    w_quad.close()
    r_hd.close()
    r_tile.close()
    ctrl.close()

  # Compose 2x2 keyframe sheet
  if len(keyframes) == 4:
    sheet = Image.new("RGB", (960, 540))
    for (lbl, arr), (ox, oy) in zip(keyframes, ((0, 0), (480, 0), (0, 270), (480, 270))):
      sheet.paste(_label_tile(arr, lbl), (ox, oy))
    sheet.save(sheet_path)

  wall = time.perf_counter() - t_start
  print(f"\nRendered showcase videos in {wall:.1f}s:")
  for p in (tour_path, mosaic_path, sheet_path):
    if os.path.exists(p):
      print(f"  {p} ({os.path.getsize(p)/1e6:.2f} MB)")


if __name__ == "__main__":
  main()
