"""Camera-driven RGB & metric-depth perception for the CEA Vertical Farm.

All station controllers localize plugs, seedlings, lettuce canopies, damaged
leaves, flower clusters, ripe/unripe hanging fruits, moving conveyor produce,
and spent wash-bay plugs from rendered MuJoCo camera images using exact pinhole
intrinsics and OpenCV-convention camera extrinsics (no privileged body xpos).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import mujoco
import numpy as np
from scipy import ndimage

_CV_FROM_MJ_CAM = np.diag([1.0, -1.0, -1.0])


@dataclasses.dataclass
class DetectedBlob:
  """A 3D-localized object detected strictly from camera RGB (+ optional depth)."""

  label: str  # e.g. "healthy_plug", "defective_plug", "ripe_fruit", "bruised", ...
  pos_world: np.ndarray  # (3,) estimated world coordinate (m)
  pixel_uv: tuple[float, float]
  area_px: int
  mean_rgb: tuple[float, float, float]


def camera_intrinsics_from_model(
    model: mujoco.MjModel, cam_id: int, width: int, height: int
) -> np.ndarray:
  """Computes exact 3x3 MuJoCo pinhole intrinsics K matching mjr_render."""
  ss = model.cam_sensorsize[cam_id]
  intr = model.cam_intrinsic[cam_id]
  if (
      float(ss[0]) > 0.0
      and float(ss[1]) > 0.0
      and float(intr[0]) > 0.0
      and float(intr[1]) > 0.0
  ):
    fx = float(intr[0] / ss[0] * width)
    fy = float(intr[1] / ss[1] * height)
    cx = float((0.5 - intr[2] / ss[0]) * width)
    cy = float((0.5 - intr[3] / ss[1]) * height)
  else:
    fy = float(0.5 * height / np.tan(0.5 * np.deg2rad(model.cam_fovy[cam_id])))
    fx = fy
    cx = 0.5 * float(width)
    cy = 0.5 * float(height)
  return np.array(
      [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
  )


def camera_world_pose_opencv(
    data: mujoco.MjData, cam_id: int
) -> np.ndarray:
  """Returns 4x4 T_world_cam in OpenCV (+X right, +Y down, +Z forward) frame."""
  r_cv = data.cam_xmat[cam_id].reshape(3, 3) @ _CV_FROM_MJ_CAM
  t = np.eye(4, dtype=np.float64)
  t[:3, :3] = r_cv
  t[:3, 3] = data.cam_xpos[cam_id]
  return t


def ray_plane_world(
    u: float,
    v: float,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    z_plane: float,
) -> np.ndarray | None:
  """Intersects pixel ray (u, v) with horizontal plane z = z_plane."""
  fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
  d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
  d_world = T_world_cam[:3, :3] @ d_cam
  if abs(d_world[2]) < 1e-6:
    return None
  origin = T_world_cam[:3, 3]
  t = (z_plane - origin[2]) / d_world[2]
  if t <= 0.05 or t > 8.0:
    return None
  return origin + t * d_world


def ray_yplane_world(
    u: float,
    v: float,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    y_plane: float,
) -> np.ndarray | None:
  """Intersects pixel ray (u, v) with vertical fruiting-trellis plane y = y_plane."""
  fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
  d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
  d_world = T_world_cam[:3, :3] @ d_cam
  if abs(d_world[1]) < 1e-6:
    return None
  origin = T_world_cam[:3, 3]
  t = (y_plane - origin[1]) / d_world[1]
  if t <= 0.05 or t > 6.0:
    return None
  return origin + t * d_world


def _extract_blobs_yplane(
    mask: np.ndarray,
    rgb: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    y_plane: float,
    label: str,
    min_area: int = 8,
    max_area: int = 12000,
    roi_xz: tuple[float, float, float, float] | None = None,
    area_scale: float = 1.0,
) -> list[DetectedBlob]:
  """Connected components -> ray-vertical-plane 3D centroids (immune to GL depth quantization)."""
  labeled, n_comp = ndimage.label(mask)
  blobs: list[DetectedBlob] = []
  for cid in range(1, n_comp + 1):
    ys, xs = np.where(labeled == cid)
    # Areas are compared and reported in 240x180-equivalent pixels, so thresholds hold at any resolution
    area = int(round(xs.size / area_scale))
    if area < min_area or area > max_area:
      continue
    u = float(xs.mean())
    v = float(ys.mean())
    pt = ray_yplane_world(u, v, K, T_wc, y_plane)
    if pt is None:
      continue
    if roi_xz is not None:
      xmin, xmax, zmin, zmax = roi_xz
      if not (xmin <= pt[0] <= xmax and zmin <= pt[2] <= zmax):
        continue
    mrgb = rgb[ys, xs].mean(axis=0)
    blobs.append(
        DetectedBlob(
            label=label,
            pos_world=pt,
            pixel_uv=(u, v),
            area_px=area,
            mean_rgb=(float(mrgb[0]), float(mrgb[1]), float(mrgb[2])),
        )
    )
  return blobs


def depth_unproject_world(
    u: float,
    v: float,
    depth_m: float,
    K: np.ndarray,
    T_world_cam: np.ndarray,
) -> np.ndarray | None:
  """Unprojects (u, v, metric depth_m) into 3D world coordinates."""
  if not np.isfinite(depth_m) or depth_m <= 0.05 or depth_m > 5.0:
    return None
  fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
  p_cam = np.array(
      [(u - cx) / fx * depth_m, (v - cy) / fy * depth_m, depth_m],
      dtype=np.float64,
  )
  return T_world_cam[:3, :3] @ p_cam + T_world_cam[:3, 3]


def _extract_blobs_plane(
    mask: np.ndarray,
    rgb: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    z_plane: float,
    label: str,
    min_area: int = 8,
    max_area: int = 12000,
    roi_xy: tuple[float, float, float, float] | None = None,
    area_scale: float = 1.0,
) -> list[DetectedBlob]:
  """Connected components -> ray-plane 3D world centroids filtered by optional XY ROI."""
  labeled, n_comp = ndimage.label(mask)
  blobs: list[DetectedBlob] = []
  for cid in range(1, n_comp + 1):
    ys, xs = np.where(labeled == cid)
    # Areas are compared and reported in 240x180-equivalent pixels, so thresholds hold at any resolution
    area = int(round(xs.size / area_scale))
    if area < min_area or area > max_area:
      continue
    u = float(xs.mean())
    v = float(ys.mean())
    pt = ray_plane_world(u, v, K, T_wc, z_plane)
    if pt is None:
      continue
    if roi_xy is not None:
      xmin, xmax, ymin, ymax = roi_xy
      if not (xmin <= pt[0] <= xmax and ymin <= pt[1] <= ymax):
        continue
    mrgb = rgb[ys, xs].mean(axis=0)
    blobs.append(
        DetectedBlob(
            label=label,
            pos_world=pt,
            pixel_uv=(u, v),
            area_px=area,
            mean_rgb=(float(mrgb[0]), float(mrgb[1]), float(mrgb[2])),
        )
    )
  return blobs


def _extract_blobs_depth(
    mask: np.ndarray,
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    label: str,
    min_area: int = 10,
    max_area: int = 12000,
    roi_xyz: tuple[float, float, float, float, float, float] | None = None,
    area_scale: float = 1.0,
) -> list[DetectedBlob]:
  """Connected components -> metric-depth 3D unprojection filtered by 3D ROI."""
  labeled, n_comp = ndimage.label(mask)
  blobs: list[DetectedBlob] = []
  for cid in range(1, n_comp + 1):
    ys, xs = np.where(labeled == cid)
    # Areas are compared and reported in 240x180-equivalent pixels, so thresholds hold at any resolution
    area = int(round(xs.size / area_scale))
    if area < min_area or area > max_area:
      continue
    u = float(xs.mean())
    v = float(ys.mean())
    d_vals = depth[ys, xs]
    valid = d_vals[(d_vals > 0.10) & (d_vals < 3.5)]
    if valid.size == 0:
      continue
    # Slight depth offset (+0.015 m) from front surface to fruit/leaf center
    z_m = float(np.percentile(valid, 35)) + 0.015
    pt = depth_unproject_world(u, v, z_m, K, T_wc)
    if pt is None:
      continue
    if roi_xyz is not None:
      x0, x1, y0, y1, z0, z1 = roi_xyz
      if not (x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1 and z0 <= pt[2] <= z1):
        continue
    mrgb = rgb[ys, xs].mean(axis=0)
    blobs.append(
        DetectedBlob(
            label=label,
            pos_world=pt,
            pixel_uv=(u, v),
            area_px=area,
            mean_rgb=(float(mrgb[0]), float(mrgb[1]), float(mrgb[2])),
        )
    )
  return blobs


class FarmVisionSystem:
  """Shared offscreen MuJoCo camera renderer & closed-loop station perceiver."""

  def __init__(
      self,
      model: mujoco.MjModel,
      width: int = 240,
      height: int = 180,
      min_scan_interval_s: float = 0.30,
  ) -> None:
    self.model = model
    self.width = width
    self.height = height
    self.min_scan_interval_s = min_scan_interval_s
    self._area_scale = (width * height) / (240.0 * 180.0)
    self._cache: dict[str, tuple[float, Any]] = {}
    self._renderer: mujoco.Renderer | None = None
    self._render_ok = True
    try:
      self._renderer = mujoco.Renderer(model, height=height, width=width)
    except Exception:
      # Fallback flag if GL context is unavailable (e.g. strict headless sandbox)
      self._renderer = None
      self._render_ok = False

  def _blobs_plane(self, *args, **kw) -> list[DetectedBlob]:
    return _extract_blobs_plane(*args, area_scale=self._area_scale, **kw)

  def _blobs_yplane(self, *args, **kw) -> list[DetectedBlob]:
    return _extract_blobs_yplane(*args, area_scale=self._area_scale, **kw)

  def _blobs_depth(self, *args, **kw) -> list[DetectedBlob]:
    return _extract_blobs_depth(*args, area_scale=self._area_scale, **kw)

  def _get_cached(self, key: str, sim_time: float) -> Any | None:
    entry = self._cache.get(key)
    if entry is not None and abs(sim_time - entry[0]) < self.min_scan_interval_s:
      return entry[1]
    return None

  def _set_cached(self, key: str, sim_time: float, val: Any) -> Any:
    self._cache[key] = (sim_time, val)
    return val

  @property
  def available(self) -> bool:
    return self._render_ok and self._renderer is not None

  def close(self) -> None:
    if self._renderer is not None:
      try:
        self._renderer.close()
      except Exception:
        pass
      self._renderer = None

  def render_rgb(
      self, data: mujoco.MjData, cam_name: str
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Renders RGB + returns (rgb_uint8, K, T_world_cam)."""
    if not self.available or self._renderer is None:
      return None
    cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
      return None
    self._renderer.disable_depth_rendering()
    self._renderer.update_scene(data, camera=cam_id)
    rgb = self._renderer.render().copy()
    K = camera_intrinsics_from_model(self.model, cam_id, self.width, self.height)
    T_wc = camera_world_pose_opencv(data, cam_id)
    return rgb, K, T_wc

  def render_rgbd(
      self, data: mujoco.MjData, cam_name: str
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Renders RGB + metric depth (m) + returns (rgb, depth, K, T_world_cam)."""
    if not self.available or self._renderer is None:
      return None
    cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
      return None
    self._renderer.disable_depth_rendering()
    self._renderer.update_scene(data, camera=cam_id)
    rgb = self._renderer.render().copy()
    self._renderer.enable_depth_rendering()
    self._renderer.update_scene(data, camera=cam_id)
    depth = self._renderer.render().copy()
    self._renderer.disable_depth_rendering()
    K = camera_intrinsics_from_model(self.model, cam_id, self.width, self.height)
    T_wc = camera_world_pose_opencv(data, cam_id)
    return rgb, depth, K, T_wc

  # -----------------------------------------------------------------------
  # Station 1: Propagation QC Camera Perception (cam_prop_qc)
  # -----------------------------------------------------------------------
  def scan_prop_qc(
      self, data: mujoco.MjData, bench_z: float
  ) -> dict[str, list[DetectedBlob]]:
    cached = self._get_cached("prop_qc", float(data.time))
    if cached is not None:
      return cached
    res = self.render_rgb(data, "cam_prop_qc")
    if res is None:
      return {"healthy": [], "defective": [], "supply": []}
    rgb, K, T_wc = res
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    # Healthy green cotyledon sprouts
    green_mask = (g > 105) & ((g - r) > 35) & ((g - b) > 30)
    # Dark brown defective rockwool plugs (textured PBR amber-brown, distinct from green/gray)
    defect_mask = (
        (r >= 28) & (r <= 145) & (g >= 10) & (g <= 95) & (b <= 65)
        & ((r - b) >= 16) & ((r - g) >= 10)
    )
    qc_roi = (-3.32, -3.02, 1.58, 1.82)
    supply_roi = (-4.12, -3.86, 1.56, 1.86)
    healthy = self._blobs_plane(
        green_mask, rgb, K, T_wc, bench_z + 0.036, "healthy_plug", min_area=6, roi_xy=qc_roi
    )
    defective = self._blobs_plane(
        defect_mask, rgb, K, T_wc, bench_z + 0.025, "defective_plug", min_area=18, roi_xy=qc_roi
    )
    # Supply plugs sit on the bare white bench: segment the whole plug (rockwool cube + sprout) as
    # "anything that is not bench white", which localises the cube far better than the off-centre sprout.
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    plug_mask = (mx < 175) | ((mx - mn) > 60)
    # one erosion pass cuts the thin bridges between touching neighbours so each plug is its own blob
    plug_mask = ndimage.binary_erosion(plug_mask, iterations=max(1, int(round(self.width / 160.0))))
    supply = self._blobs_plane(
        plug_mask, rgb, K, T_wc, bench_z + 0.028, "supply_plug", min_area=4, max_area=30, roi_xy=supply_roi
    )
    return self._set_cached(
        "prop_qc", float(data.time), {"healthy": healthy, "defective": defective, "supply": supply}
    )

  # -----------------------------------------------------------------------
  # Station 2: Hydroponic NFT Overhead Perception (cam_nft_overhead)
  # -----------------------------------------------------------------------
  def scan_nft_table(
      self, data: mujoco.MjData, bench_z: float
  ) -> dict[str, list[DetectedBlob]]:
    cached = self._get_cached("nft_table", float(data.time))
    if cached is not None:
      return cached
    res = self.render_rgb(data, "cam_nft_overhead")
    if res is None:
      return {"incoming_seedlings": [], "mid_lettuce": [], "mature_lettuce": []}
    rgb, K, T_wc = res
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    green_mask = (g > 85) & ((g - r) > 25) & ((g - b) > 22)
    incoming = self._blobs_plane(
        green_mask,
        rgb,
        K,
        T_wc,
        bench_z + 0.035,
        "incoming_seedling",
        min_area=5,
        roi_xy=(-2.22, -1.86, 1.56, 1.84),
    )
    all_lettuce = self._blobs_plane(
        green_mask,
        rgb,
        K,
        T_wc,
        bench_z + 0.048,
        "lettuce",
        min_area=18,
        roi_xy=(-1.82, -0.88, 1.36, 2.04),
    )
    mid_l, mat_l = [], []
    for bl in all_lettuce:
      if bl.area_px >= 210 or bl.pos_world[0] > -1.15:
        mat_l.append(dataclasses.replace(bl, label="mature_lettuce"))
      else:
        mid_l.append(dataclasses.replace(bl, label="mid_lettuce"))
    return self._set_cached(
        "nft_table",
        float(data.time),
        {
            "incoming_seedlings": incoming,
            "mid_lettuce": mid_l,
            "mature_lettuce": mat_l,
        },
    )

  # -----------------------------------------------------------------------
  # Station 3: FR3 Duo Cell A (Crop Care — Damaged Leaves & Flowers)
  # -----------------------------------------------------------------------
  def scan_crop_care(
      self, data: mujoco.MjData
  ) -> dict[str, list[DetectedBlob]]:
    cached = self._get_cached("crop_care", float(data.time))
    if cached is not None:
      return cached
    res = self.render_rgb(data, "fr3_care_cam_care_head")
    if res is None:
      return {"damaged_leaves": [], "flowers": []}
    rgb, K, T_wc = res
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    # Bright vivid yellow blossoms (high R and G, low B — calibrated for sunlit glass dome!)
    flower_mask = (r > 155) & (g > 130) & (b < 135) & ((r - b) > 70)
    # Yellowing/ochre damaged leaves (medium-high R & G, distinct from bright petals)
    leaf_mask = (
        (r > 120) & (r <= 235) & (g > 90) & (g <= 195) & (b < 95)
        & ((r - b) > 60) & (~flower_mask)
    )
    roi_xz = (0.38, 1.12, 0.96, 1.44)
    leaves = self._blobs_yplane(
        leaf_mask, rgb, K, T_wc, 1.86, "damaged_leaf", min_area=32, roi_xz=roi_xz
    )
    flowers = self._blobs_yplane(
        flower_mask, rgb, K, T_wc, 1.88, "flower_cluster", min_area=8, roi_xz=roi_xz
    )
    return self._set_cached(
        "crop_care", float(data.time), {"damaged_leaves": leaves, "flowers": flowers}
    )

  # -----------------------------------------------------------------------
  # Station 4: FR3 Duo Cell B (Selective Harvest — Ripe vs Unripe Fruit)
  # -----------------------------------------------------------------------
  def scan_selective_harvest(
      self, data: mujoco.MjData
  ) -> dict[str, list[DetectedBlob]]:
    cached = self._get_cached("selective_harvest", float(data.time))
    if cached is not None:
      return cached
    # Prefer the fixed trellis camera (sees all four vines); fall back to the FR3 head camera.
    res = self.render_rgbd(data, "cam_harvest_trellis")
    if res is None:
      res = self.render_rgbd(data, "fr3_harvest_cam_harvest_head")
    if res is None:
      return {"ripe": [], "unripe": []}
    rgb, depth, K, T_wc = res
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    # Ripe red tomatoes & strawberries
    ripe_mask = (r > 130) & ((r - g) > 50) & ((r - b) > 40)
    # Unripe green hanging fruit (restricted to lower fruit-hanging band z in [1.04, 1.21])
    unripe_mask = (g > 105) & ((g - r) > 22) & ((g - b) > 22)
    roi_xz = (2.46, 3.24, 1.04, 1.22)
    ripe = self._blobs_yplane(
        ripe_mask, rgb, K, T_wc, -1.82, "ripe_fruit", min_area=6, roi_xz=roi_xz
    )
    unripe = self._blobs_yplane(
        unripe_mask, rgb, K, T_wc, -1.82, "unripe_fruit", min_area=10, roi_xz=roi_xz
    )

    # The harvest belt runs 0.3 m behind the trellis, so red produce riding on it shows up right
    # between the vines and used to be "harvested" as vine fruit. Keep only blobs whose measured
    # depth puts them on the trellis plane (coarse gate, so depth-buffer precision does not matter).
    def _on_trellis(blob: DetectedBlob) -> bool:
      u, v = int(round(blob.pixel_uv[0])), int(round(blob.pixel_uv[1]))
      patch = depth[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
      if patch.size == 0:
        return True
      pt = depth_unproject_world(float(u), float(v), float(np.median(patch)), K, T_wc)
      # no valid depth means far background (coloured signage across the hall), not a vine fruit
      return pt is not None and abs(float(pt[1]) - (-1.82)) < 0.15

    ripe = [bl for bl in ripe if _on_trellis(bl)]
    unripe = [bl for bl in unripe if _on_trellis(bl)]
    return self._set_cached(
        "selective_harvest", float(data.time), {"ripe": ripe, "unripe": unripe}
    )

  # -----------------------------------------------------------------------
  # Station 5: High-Speed Grading & Packing Conveyor (cam_grade_qc / pack)
  # -----------------------------------------------------------------------
  def scan_conveyor_zone(
      self,
      data: mujoco.MjData,
      cam_name: str,
      belt_z: float,
      x_range: tuple[float, float],
  ) -> dict[str, list[DetectedBlob]]:
    ckey = f"conv_{cam_name}"
    cached = self._get_cached(ckey, float(data.time))
    if cached is not None:
      return cached
    res = self.render_rgb(data, cam_name)
    if res is None:
      return {"bruised_or_unripe": [], "grade_a_tomato": [], "grade_a_strawberry": []}
    rgb, K, T_wc = res
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    roi = (x_range[0], x_range[1], -1.63, -1.37)
    # Bruised dark purple-brown or unripe green produce (calibrated for PBR bruised skin)
    bruised_mask = (
        (r >= 12) & (r <= 125) & (g <= 65) & (b >= 10) & (b <= 95)
        & ((r - g) >= 8) & ((b - g) >= 4)
    )
    unripe_mask = (g > 105) & ((g - r) > 25) & ((g - b) > 25)
    bad_mask = bruised_mask | unripe_mask

    # Grade-A ripe red produce
    ripe_mask = (r > 135) & ((r - g) > 55) & ((r - b) > 35)

    bad = self._blobs_plane(
        bad_mask, rgb, K, T_wc, belt_z + 0.025, "bruised_or_unripe", min_area=8, roi_xy=roi
    )
    good = self._blobs_plane(
        ripe_mask, rgb, K, T_wc, belt_z + 0.025, "grade_a", min_area=8, roi_xy=roi
    )
    tomatoes, strawberries = [], []
    for bl in good:
      # Classify tomato vs strawberry by projected pixel area + blue/crimson tint
      if bl.area_px >= 42 or (bl.mean_rgb[2] < 48 and bl.area_px >= 32):
        tomatoes.append(dataclasses.replace(bl, label="grade_a_tomato"))
      else:
        strawberries.append(dataclasses.replace(bl, label="grade_a_strawberry"))
    return self._set_cached(
        ckey,
        float(data.time),
        {
            "bruised_or_unripe": bad,
            "grade_a_tomato": tomatoes,
            "grade_a_strawberry": strawberries,
        },
    )

  # -----------------------------------------------------------------------
  # Station 6B: Wash Bay Overhead Camera (cam_wash_overhead)
  # -----------------------------------------------------------------------
  def scan_wash_bay(
      self, data: mujoco.MjData, bench_z: float
  ) -> list[DetectedBlob]:
    cached = self._get_cached("wash_bay", float(data.time))
    if cached is not None:
      return cached
    res = self.render_rgb(data, "cam_wash_overhead")
    if res is None:
      return []
    rgb, K, T_wc = res
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    # Dark brown spent root plugs inside the wash-infeed tray
    # (hue-based: brown = red > green > blue with clear margins, so it holds across exposure levels)
    plug_mask = (
        (r >= 38) & (r <= 185) & (g >= 24) & (g <= 145) & (b >= 10) & (b <= 115)
        & ((r - b) >= 28) & ((r - g) >= 12) & ((g - b) >= 6)
    )
    return self._set_cached(
        "wash_bay",
        float(data.time),
        self._blobs_plane(
            plug_mask,
            rgb,
            K,
            T_wc,
            bench_z + 0.025,
            "spent_plug",
            min_area=8,
            roi_xy=(2.36, 2.60, 1.58, 1.82),
        ),
    )
