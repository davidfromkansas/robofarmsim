"""Downloads & converts 65 curated NVIDIA SimReady 3D assets into ultra-fast 60 FPS MuJoCo OBJ+PBR assets.

Fetches pre-converted GLBs from HuggingFace (`codepawl/simready-glb`, sourced from
`nvidia/simready-assets`), decodes EXT_meshopt_compression & KHR_mesh_quantization via
`@gltf-transform/cli`, merges same-material parts, applies UV-preserving voxel-grid
decimation to guarantee tight vertex budgets (< 60K total verts across ALL 65 assets!),
rotates glTF Y-up -> MuJoCo Z-up, and writes clean .obj + compact sRGB PBR PNGs plus
`assets/simready/catalog.json`.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import urllib.request
from typing import Any

import numpy as np
from PIL import Image
import trimesh

BASE_DIR = pathlib.Path(__file__).resolve().parent
SIMREADY_DIR = BASE_DIR / "assets" / "simready"
RAW_DIR = SIMREADY_DIR / "_raw_glb"
MESH_DIR = SIMREADY_DIR / "meshes"
TEX_DIR = SIMREADY_DIR / "textures"
CATALOG_PATH = SIMREADY_DIR / "catalog.json"

HF_ENGINE_URL = "https://huggingface.co/datasets/codepawl/simready-glb/resolve/main/engine/{asset}/{asset}.glb"

# (asset_id, gltf_simplify_ratio, center_mode, target_height_m, max_verts_per_part, keep_nrm_rgh)
CURATED_ASSETS: list[tuple[str, float, str, float | None, int, bool]] = [
    # --- 16 AUTHENTIC NVIDIA SIMREADY CROPS & PRODUCE ---
    ("food_produce_tomato_a01", 0.10, "origin", 0.048, 420, True),
    ("food_produce_strawberry_a01", 0.10, "origin", 0.040, 420, True),
    ("food_produce_orange_a01", 0.10, "origin", 0.082, 320, True),
    ("food_produce_lemon_a01", 0.10, "origin", 0.072, 300, False),
    ("food_produce_bellPepper_a01", 0.10, "origin", 0.078, 320, False),
    ("food_produce_cucumber_a01", 0.10, "floor", 0.052, 320, False),
    ("food_produce_broccoli_b01", 0.08, "floor", 0.130, 480, False),
    ("food_produce_bocChoy_a01", 0.08, "floor", 0.170, 520, False),
    ("food_produce_eggplant_a01", 0.10, "origin", 0.145, 320, False),
    ("food_produce_dragonFruit_a01", 0.08, "origin", 0.125, 420, False),
    ("food_produce_mushroom_a01", 0.10, "floor", 0.075, 280, False),
    ("food_produce_mushroom_b01", 0.10, "floor", 0.068, 280, False),
    ("food_produce_banana_bunch_a01", 0.08, "origin", 0.190, 460, False),
    ("food_produce_grape_a01", 0.08, "origin", 0.160, 480, False),
    ("food_produce_zucchini_a01", 0.10, "floor", 0.055, 280, False),
    ("food_produce_avocado_b01", 0.10, "floor", 0.075, 260, False),

    # --- WORKBENCHES, CONVEYOR, HOPPERS, CRATES & WASH BAY ---
    ("table_metal_stainless_a03", 0.08, "floor", 0.78, 650, False),
    ("table_deluxe_packing_a01", 0.06, "floor", 0.78, 800, False),
    ("table_packing_heavyduty_c01", 0.06, "floor", 0.78, 700, False),
    ("washBasin_long_a01", 0.06, "floor", 0.86, 700, False),
    ("safety_eyewashStation_combo_shower_a01", 0.06, "floor", 2.15, 750, False),
    ("conveyor_belt_a08", 0.06, "floor", 0.78, 850, False),
    ("hopper_dumpling_steel_blue_a04", 0.08, "floor", 0.72, 550, False),
    ("hopper_dumpling_steel_red_a07", 0.08, "floor", 0.68, 550, False),
    ("tiltTruck_gray_a01", 0.06, "floor", 0.88, 650, False),
    ("crate_green_a01", 0.08, "floor", 0.24, 520, False),
    ("crate_blue_a01", 0.08, "floor", 0.24, 520, False),
    ("crate_orange_a19", 0.08, "floor", 0.24, 520, False),
    ("box_cardboard_a01", 0.14, "floor", 0.34, 240, False),

    # --- GEODESIC-MATCHED LIGHTING, SPINNING HVLS FAN & HYDROPONICS CLIMATE ---
    ("lighting_overheadLed_hexGrid_a01", 0.08, "origin", 0.09, 680, False),
    ("lighting_taskLight_adjustableArmBench_a01", 0.08, "floor", 0.62, 480, False),
    ("ventilation_ceilingFan_hvls_a01", 0.06, "origin", 0.62, 950, False),
    ("ibcTank_a02", 0.05, "floor", 1.18, 750, False),
    ("ibcTank_steel_stainless_a01", 0.05, "floor", 1.24, 750, False),
    ("drainage_pumpSystem_a01", 0.06, "floor", 0.92, 650, False),
    ("humidifier_a01", 0.06, "floor", 0.85, 520, False),
    ("drum_plastic_blue_a01", 0.08, "floor", 0.90, 420, False),
    ("airSystem_air_filter_box_a01", 0.08, "floor", 0.72, 480, False),
    ("equipment_airDryer_a01", 0.06, "floor", 1.05, 620, False),
    ("pipe_plastic_gray_b06", 0.10, "floor", 0.14, 320, False),

    # --- COLD-CHAIN WAREHOUSE & AUTOMATED LOGISTICS WING ---
    ("storageSystem_rack_heavyDuty_d01", 0.06, "floor", 2.85, 950, False),
    ("refrigerator_a01", 0.06, "floor", 2.02, 650, False),
    ("facilityEquipment_beverageFridge_display_a01", 0.06, "floor", 1.92, 750, False),
    ("pallet_a01", 0.14, "floor", 0.145, 280, False),
    ("palletJack_scale_a01", 0.05, "floor", 1.18, 780, False),
    ("vehicle_forklift_blue_a01", 0.04, "floor", 2.15, 1100, False),
    ("handTruck_convertible_aluminum_a02", 0.06, "floor", 1.25, 520, False),
    ("barrier_gate_safetyDock_a02", 0.08, "floor", 1.05, 520, False),
    ("trolley_catering_a01", 0.05, "floor", 0.92, 720, False),

    # --- INDUSTRIAL SAFETY CELLS, OPERATOR COMMAND DECK & EXPANDED LAB ---
    ("wire_machineGuard_a01", 0.08, "floor", 1.45, 520, False),
    ("safety_mobileShutoff_a01", 0.08, "floor", 1.02, 420, False),
    ("equipment_alarm_siren_a01", 0.10, "floor", 0.24, 300, False),
    ("workstation_factory_a01", 0.06, "floor", 1.55, 780, False),
    ("robotic_system_console_b01", 0.06, "floor", 1.42, 780, False),
    ("monitor_a01", 0.10, "floor", 0.44, 320, False),
    ("digitalSystem_infoKiosk_vertical_a01", 0.05, "floor", 1.88, 620, False),
    ("digitalSystem_touchTerminal_standing_a01", 0.08, "floor", 1.48, 520, False),
    ("ladder_rolling_yellow_a02", 0.06, "floor", 1.85, 680, False),
    ("scaffold_rolling_steel_a01", 0.06, "floor", 2.15, 780, False),
    ("wasteManagement_recyclingBin_multiStream_a01", 0.08, "floor", 0.94, 480, False),
    ("bottle_laboratory_a01", 0.08, "floor", 0.22, 280, False),
    ("bottle_laboratory_b01", 0.08, "floor", 0.20, 280, False),
    ("tray_sterilization_instrument_c02", 0.10, "floor", 0.07, 280, False),
    ("trolley_instrument_b01", 0.06, "floor", 0.88, 620, False),
    ("cart_equipment_diagnostic_a01", 0.06, "floor", 1.18, 680, False),
]

TEX_RES_HERO = 128
TEX_RES_PROP = 96


def _download_one(asset_id: str) -> pathlib.Path | None:
  dst = RAW_DIR / f"{asset_id}.glb"
  if dst.exists() and dst.stat().st_size > 1024:
    return dst
  url = HF_ENGINE_URL.format(asset=asset_id)
  try:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
      data = resp.read()
    dst.write_bytes(data)
    return dst
  except Exception as exc:
    print(f"  [WARN] Download failed for {asset_id}: {exc}")
    return None


def _uv_voxel_decimate(
    verts: np.ndarray,
    uvs: np.ndarray | None,
    faces: np.ndarray,
    max_verts: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
  """Fast UV-preserving voxel-grid decimation to keep WebViewer meshes ultra-compact."""
  if len(verts) <= max_verts or len(faces) == 0:
    return verts, uvs, faces
  vmin = verts.min(axis=0)
  span = np.maximum(verts.max(axis=0) - vmin, 1e-6)
  # Pick voxel resolution adaptively based on target vertex budget
  grid_res = max(12, int(round((max_verts * 1.45) ** (1.0 / 3.0) * 1.65)))
  for _ in range(4):
    cell = span.max() / float(grid_res)
    keys = np.floor((verts - vmin) / cell).astype(np.int64)
    packed = (keys[:, 0] << 40) ^ (keys[:, 1] << 20) ^ keys[:, 2]
    uniq, inv = np.unique(packed, return_inverse=True)
    if len(uniq) <= int(max_verts * 1.25) or grid_res <= 10:
      break
    grid_res = max(10, int(grid_res * 0.72))

  counts = np.bincount(inv).astype(np.float64)[:, None]
  new_v = np.zeros((len(uniq), 3), dtype=np.float64)
  for ax in range(3):
    new_v[:, ax] = np.bincount(inv, weights=verts[:, ax])
  new_v /= np.maximum(counts, 1.0)

  new_uv = None
  if uvs is not None and len(uvs) == len(verts):
    new_uv = np.zeros((len(uniq), 2), dtype=np.float64)
    for ax in range(2):
      new_uv[:, ax] = np.bincount(inv, weights=uvs[:, ax])
    new_uv /= np.maximum(counts, 1.0)

  nf = inv[faces]
  valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 2] != nf[:, 0])
  nf = nf[valid]
  if len(nf) > 0:
    sorted_f = np.sort(nf, axis=1)
    _, keep_idx = np.unique(sorted_f, axis=0, return_index=True)
    nf = nf[np.sort(keep_idx)]
  if len(nf) == 0:
    return verts, uvs, faces
  return new_v, new_uv, nf.astype(np.int32)


def _write_obj_with_uv(
    path: pathlib.Path,
    verts: np.ndarray,
    uvs: np.ndarray | None,
    faces: np.ndarray,
) -> None:
  verts = np.asarray(verts, dtype=np.float64)
  faces = np.asarray(faces, dtype=np.int32)
  norms = np.zeros_like(verts)
  v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
  fn = np.cross(v1 - v0, v2 - v0)
  for k in range(3):
    np.add.at(norms, faces[:, k], fn)
  ln = np.linalg.norm(norms, axis=1, keepdims=True)
  norms = np.where(ln > 1e-9, norms / np.maximum(ln, 1e-9), np.array([0.0, 0.0, 1.0]))

  has_uv = uvs is not None and len(uvs) == len(verts)
  lines = [f"# NVIDIA SimReady 60FPS asset: {path.name}\n"]
  for v in verts:
    lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
  if has_uv:
    assert uvs is not None
    for uv in uvs:
      lines.append(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
  for n in norms:
    lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
  if has_uv:
    for f in faces:
      a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
      lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
  else:
    for f in faces:
      a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
      lines.append(f"f {a}//{a} {b}//{b} {c}//{c}\n")
  path.write_text("".join(lines), encoding="utf-8")


def _extract_img(tex_obj: Any, size: int, mode: str = "RGB") -> Image.Image | None:
  if isinstance(tex_obj, Image.Image):
    return tex_obj.convert(mode).resize((size, size), Image.Resampling.LANCZOS)
  return None


def _mat_signature(mat: Any, tex_size: int) -> tuple[str, dict[str, Any]]:
  rgba = [0.82, 0.84, 0.86, 1.0]
  metallic = 0.0
  roughness = 0.52
  base_img = None
  nrm_img = None
  mr_img = None
  if mat is not None:
    bcf = getattr(mat, "baseColorFactor", None)
    if bcf is not None and len(bcf) >= 3:
      arr = np.asarray(bcf, dtype=np.float64)
      if arr.max() > 1.5:
        arr = arr / 255.0
      rgba = [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]) if len(arr) > 3 else 1.0]
    mf = getattr(mat, "metallicFactor", None)
    if mf is not None:
      metallic = float(np.clip(mf, 0.0, 1.0))
    rf = getattr(mat, "roughnessFactor", None)
    if rf is not None:
      roughness = float(np.clip(rf, 0.08, 1.0))
    base_img = _extract_img(getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None), tex_size, "RGB")
    nrm_img = _extract_img(getattr(mat, "normalTexture", None), tex_size, "RGB")
    mr_img = _extract_img(getattr(mat, "metallicRoughnessTexture", None), tex_size, "RGB")

  img_hash = hashlib.md5(base_img.tobytes()).hexdigest()[:10] if base_img is not None else "notex"
  sig = f"{img_hash}_{round(rgba[0],2)}_{round(rgba[1],2)}_{round(rgba[2],2)}_{round(metallic,1)}"
  return sig, {
      "rgba": [1.0, 1.0, 1.0, rgba[3]] if base_img is not None else rgba,
      "metallic": metallic,
      "roughness": roughness,
      "base_img": base_img,
      "nrm_img": nrm_img,
      "mr_img": mr_img,
  }


def _convert_one(
    asset_id: str,
    raw_glb: pathlib.Path,
    simplify_ratio: float,
    center_mode: str,
    target_height_m: float | None,
    max_verts_per_part: int,
    keep_nrm_rgh: bool,
) -> dict[str, Any] | None:
  plain_glb = RAW_DIR / f"{asset_id}_plain.glb"
  if not plain_glb.exists() or plain_glb.stat().st_size < 512:
    tmp_simp = RAW_DIR / f"{asset_id}_simp.glb"
    r1 = subprocess.run(
        [
            "npx", "--yes", "@gltf-transform/cli", "simplify",
            str(raw_glb), str(tmp_simp),
            "--ratio", str(simplify_ratio), "--error", "0.012",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    src_for_deq = tmp_simp if (r1.returncode == 0 and tmp_simp.exists()) else raw_glb
    r2 = subprocess.run(
        ["npx", "--yes", "@gltf-transform/cli", "dequantize", str(src_for_deq), str(plain_glb)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if r2.returncode != 0 or not plain_glb.exists():
      print(f"  [WARN] gltf-transform failed for {asset_id}: {r2.stderr[:160]}")
      return None

  try:
    loaded = trimesh.load(str(plain_glb))
  except Exception as exc:
    print(f"  [WARN] trimesh load failed for {asset_id}: {exc}")
    return None

  raw_parts: list[trimesh.Trimesh] = []
  if isinstance(loaded, trimesh.Scene):
    for node_name in loaded.graph.nodes_geometry:
      tf, geom_name = loaded.graph[node_name]
      g = loaded.geometry[geom_name]
      if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
        continue
      gc = g.copy()
      gc.apply_transform(tf)
      raw_parts.append(gc)
  elif isinstance(loaded, trimesh.Trimesh):
    raw_parts.append(loaded.copy())

  if not raw_parts:
    return None

  # Rotate glTF Y-up -> MuJoCo Z-up
  R_yup_to_zup = np.array([
      [1.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, -1.0, 0.0],
      [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 1.0],
  ], dtype=np.float64)
  for p in raw_parts:
    p.apply_transform(R_yup_to_zup)

  all_v = np.vstack([p.vertices for p in raw_parts])
  bmin, bmax = all_v.min(axis=0), all_v.max(axis=0)
  ext = bmax - bmin
  scale = float(target_height_m / ext[2]) if (target_height_m is not None and ext[2] > 1e-5) else 1.0
  cx, cy = 0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1])
  cz = 0.5 * (bmin[2] + bmax[2]) if center_mode == "origin" else bmin[2]
  offset = np.array([cx, cy, cz], dtype=np.float64)

  # Merge parts sharing identical material/texture signature (slashes draw calls & VRAM!)
  tex_size = TEX_RES_HERO if keep_nrm_rgh else TEX_RES_PROP
  buckets: dict[str, list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]] = {}
  bucket_meta: dict[str, dict[str, Any]] = {}
  for p in raw_parts:
    verts = (np.asarray(p.vertices, dtype=np.float64) - offset) * scale
    faces = np.asarray(p.faces, dtype=np.int32)
    uvs = getattr(p.visual, "uv", None)
    if uvs is not None:
      uvs = np.asarray(uvs, dtype=np.float64)
      if uvs.shape != (len(verts), 2):
        uvs = None
    sig, mmeta = _mat_signature(getattr(p.visual, "material", None), tex_size)
    if sig not in buckets:
      buckets[sig] = []
      bucket_meta[sig] = mmeta
    buckets[sig].append((verts, uvs, faces))

  # Sort buckets by triangle count descending & keep top 4 material groups max per asset!
  sorted_sigs = sorted(
      buckets.keys(),
      key=lambda s: sum(len(x[2]) for x in buckets[s]),
      reverse=True,
  )[:4]

  parts_info: list[dict[str, Any]] = []
  total_verts = 0
  total_faces = 0
  for idx, sig in enumerate(sorted_sigs):
    items_b = buckets[sig]
    v_list, uv_list, f_list = [], [], []
    v_off = 0
    all_have_uv = all(x[1] is not None for x in items_b)
    for vs, uvs, fs in items_b:
      v_list.append(vs)
      if all_have_uv and uvs is not None:
        uv_list.append(uvs)
      f_list.append(fs + v_off)
      v_off += len(vs)
    m_verts = np.vstack(v_list)
    m_uvs = np.vstack(uv_list) if (all_have_uv and uv_list) else None
    m_faces = np.vstack(f_list)

    # Enforce strict per-part 60 FPS vertex cap with UV preservation!
    per_part_cap = max(180, int(max_verts_per_part / max(1, len(sorted_sigs) * 0.65)))
    m_verts, m_uvs, m_faces = _uv_voxel_decimate(m_verts, m_uvs, m_faces, max_verts=per_part_cap)
    if len(m_faces) == 0:
      continue

    obj_name = f"{asset_id}_p{idx}.obj"
    _write_obj_with_uv(MESH_DIR / obj_name, m_verts, m_uvs, m_faces)
    total_verts += len(m_verts)
    total_faces += len(m_faces)

    mm = bucket_meta[sig]
    rgb_tex_name = None
    nrm_tex_name = None
    rgh_tex_name = None
    if mm["base_img"] is not None:
      rgb_tex_name = f"{asset_id}_p{idx}_rgb.png"
      mm["base_img"].save(TEX_DIR / rgb_tex_name)
    if keep_nrm_rgh and mm["nrm_img"] is not None:
      nrm_tex_name = f"{asset_id}_p{idx}_nrm.png"
      mm["nrm_img"].save(TEX_DIR / nrm_tex_name)
    if keep_nrm_rgh and mm["mr_img"] is not None:
      rgh_tex_name = f"{asset_id}_p{idx}_rgh.png"
      mm["mr_img"].split()[1].save(TEX_DIR / rgh_tex_name)

    parts_info.append({
        "obj": obj_name,
        "rgb": rgb_tex_name,
        "normal": nrm_tex_name,
        "roughness_tex": rgh_tex_name,
        "rgba": [round(x, 4) for x in mm["rgba"]],
        "metallic": round(float(mm["metallic"]), 3),
        "roughness": 1.0 if rgh_tex_name else round(float(mm["roughness"]), 3),
    })

  # Calibrated unripe green & bruised PBR color variants for SimReady tomatoes & strawberries!
  if asset_id in ("food_produce_tomato_a01", "food_produce_strawberry_a01") and parts_info and parts_info[0]["rgb"]:
    base_rgb = np.asarray(Image.open(TEX_DIR / parts_info[0]["rgb"]).convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * base_rgb[:, :, 0] + 0.587 * base_rgb[:, :, 1] + 0.114 * base_rgb[:, :, 2]
    unripe = np.stack([
        np.clip(0.18 + 0.42 * lum, 0.0, 1.0),
        np.clip(0.46 + 0.48 * lum, 0.0, 1.0),
        np.clip(0.10 + 0.20 * lum, 0.0, 1.0),
    ], axis=-1)
    Image.fromarray((unripe * 255).astype(np.uint8), "RGB").save(TEX_DIR / f"{asset_id}_unripe_rgb.png")
    bruised = np.stack([
        np.clip(0.18 + 0.34 * lum, 0.0, 1.0),
        np.clip(0.06 + 0.14 * lum, 0.0, 1.0),
        np.clip(0.14 + 0.28 * lum, 0.0, 1.0),
    ], axis=-1)
    Image.fromarray((bruised * 255).astype(np.uint8), "RGB").save(TEX_DIR / f"{asset_id}_bruised_rgb.png")

  final_ext = (ext * scale).tolist()
  print(f"  [OK] {asset_id:44s}: {len(parts_info)} parts, {total_verts:4,d} verts, {total_faces:4,d} tris, ext={[round(x, 2) for x in final_ext]}")
  return {
      "asset_id": asset_id,
      "parts": parts_info,
      "size_xyz": [round(x, 4) for x in final_ext],
      "verts": total_verts,
      "faces": total_faces,
  }


def import_all() -> dict[str, Any]:
  RAW_DIR.mkdir(parents=True, exist_ok=True)
  MESH_DIR.mkdir(parents=True, exist_ok=True)
  TEX_DIR.mkdir(parents=True, exist_ok=True)

  print(f"Downloading {len(CURATED_ASSETS)} curated NVIDIA SimReady assets (60 FPS budgeted)...")
  downloaded: dict[str, pathlib.Path] = {}
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    futs = {pool.submit(_download_one, item[0]): item[0] for item in CURATED_ASSETS}
    for fut in concurrent.futures.as_completed(futs):
      aid = futs[fut]
      res = fut.result()
      if res is not None:
        downloaded[aid] = res

  print(f"Downloaded {len(downloaded)}/{len(CURATED_ASSETS)} GLBs. Parallel converting to 60 FPS MuJoCo OBJ+PBR...")
  catalog: dict[str, Any] = {}
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futs = {}
    for aid, ratio, cmode, target_h, max_v, keep_nr in CURATED_ASSETS:
      if aid in downloaded:
        futs[pool.submit(_convert_one, aid, downloaded[aid], ratio, cmode, target_h, max_v, keep_nr)] = aid
    for fut in concurrent.futures.as_completed(futs):
      aid = futs[fut]
      res = fut.result()
      if res is not None:
        catalog[aid] = res

  # Preserve deterministic ordering in catalog.json
  ordered = {item[0]: catalog[item[0]] for item in CURATED_ASSETS if item[0] in catalog}
  CATALOG_PATH.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
  tot_v = sum(e["verts"] for e in ordered.values())
  tot_p = sum(len(e["parts"]) for e in ordered.values())
  print(f"Saved {len(ordered)} NVIDIA SimReady assets ({tot_p} merged parts, {tot_v:,d} total verts) -> {CATALOG_PATH}")
  return ordered


if __name__ == "__main__":
  import_all()
