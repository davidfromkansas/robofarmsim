"""MuJoCo side of the RoboFarm One campus ("the indoor farm of the future").

`blender/build_campus.py` authors the dome, floors, wayfinding and zone
architecture in Blender and exports them to `assets/campus/`. This module
loads those meshes into the MjSpec and adds everything that needs MuJoCo
objects: instanced SimReady props, plants, motorized set pieces and cameras.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any

import mujoco
import numpy as np

import campus_layout as L

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPUS_DIR = os.path.join(BASE_DIR, "assets", "campus")
CAMPUS_MESH_DIR = os.path.join(CAMPUS_DIR, "meshes")
CAMPUS_MANIFEST = os.path.join(CAMPUS_DIR, "campus_manifest.json")

_STATIC = dict(contype=0, conaffinity=0, group=2, mass=0.0)


def quat_z(yaw: float) -> list[float]:
  return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def load_manifest() -> dict[str, Any]:
  if not os.path.isfile(CAMPUS_MANIFEST):
    return {"materials": {}, "meshes": []}
  with open(CAMPUS_MANIFEST, "r", encoding="utf-8") as fh:
    return json.load(fh)


TEXTURE_DIR = os.path.join(BASE_DIR, "assets", "textures")
PACK_DIR = os.path.join(BASE_DIR, "assets", "packs")


def _ensure_texture(spec: mujoco.MjSpec, tex: str, role: str) -> str | None:
  """Adds assets/textures/<tex>_<role>.png once; returns the texture name or None if missing."""
  fname = os.path.join(TEXTURE_DIR, f"{tex}_{role}.png")
  if not os.path.isfile(fname):
    return None
  name = f"cptex_{tex}_{role}"
  if not any(t.name == name for t in spec.textures):
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=fname,
                     colorspace=(mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if role == "albedo"
                                 else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR))
  return name


def register_mesh_pack(spec: mujoco.MjSpec, man: dict[str, Any], mesh_dir: str) -> None:
  """Registers the materials (flat or PBR-textured) and meshes of a Blender export manifest.

  Mesh names are `<name>_mesh`. Materials already in the spec are reused, so packs can share them.
  """
  have_mats = {m.name for m in spec.materials}
  have_mesh = {m.name for m in spec.meshes}
  for name, p in man["materials"].items():
    if name in have_mats:
      continue
    kw: dict[str, Any] = dict(name=name, rgba=p["rgba"], emission=float(p.get("emission", 0.0)),
                              specular=float(p.get("specular", 0.25)), shininess=float(p.get("shininess", 0.4)))
    if "roughness" in p:
      kw["roughness"] = float(p["roughness"])
    if "metallic" in p:
      kw["metallic"] = float(p["metallic"])
    m = spec.add_material(**kw)
    if p.get("tex"):
      R = mujoco.mjtTextureRole
      for role, slot in (("albedo", R.mjTEXROLE_RGB), ("normal", R.mjTEXROLE_NORMAL), ("rough", R.mjTEXROLE_ROUGHNESS)):
        t = _ensure_texture(spec, p["tex"], role)
        if t is not None:
          m.textures[slot] = t
  for me in man["meshes"]:
    if f"{me['name']}_mesh" in have_mesh:
      continue
    mesh = spec.add_mesh(name=f"{me['name']}_mesh", file=os.path.join(mesh_dir, me["obj"]))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    mesh.maxhullvert = 12


def register_pack(spec: mujoco.MjSpec, pack: str) -> dict[str, Any]:
  """Loads assets/packs/<pack>/manifest.json (local-coordinate prop meshes authored in Blender).

  Returns the manifest ({} if the pack has not been built), so callers can fall back to primitives.
  Add geoms with meshname=f"{mesh['name']}_mesh" and material=mesh["material"].
  """
  d = os.path.join(PACK_DIR, pack)
  mf = os.path.join(d, "manifest.json")
  if not os.path.isfile(mf):
    return {}
  with open(mf, "r", encoding="utf-8") as fh:
    man = json.load(fh)
  register_mesh_pack(spec, man, os.path.join(d, "meshes"))
  return man


def register_campus_assets(spec: mujoco.MjSpec) -> dict[str, Any]:
  """Adds the Blender-authored campus materials + meshes to the spec."""
  man = load_manifest()
  register_mesh_pack(spec, man, CAMPUS_MESH_DIR)
  return man


def add_campus_statics(world: mujoco.MjsBody, man: dict[str, Any]) -> None:
  """One visual-only geom per exported Blender mesh (already in world coordinates)."""
  for m in man["meshes"]:
    alpha = man["materials"].get(m["material"], {}).get("rgba", [1, 1, 1, 1])[3]
    # transparent shells stay separate geoms (name prefix keeps them out of the static batcher)
    prefix = "cp_nobatch_" if alpha < 0.999 else "cp_"
    world.add_geom(name=f"{prefix}{m['name']}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{m['name']}_mesh",
                   material=m["material"], **_STATIC)


# Real-world scans imported with tools/import_scan.py: (pack, zone, u, v, z, yaw, tilt_about_x).
# A row is skipped when its pack has not been imported, so the scene always builds.
SCAN_PROPS: tuple[tuple[str, str, float, float, float, float, float], ...] = (
    # CC0 scanned avocados on the top shelf of the middle Harvest Hall market stand (scan pipeline proof)
    ("scan_avocado", "hall", -0.03, 5.00, 1.106, 1.5708, 1.5708),
    ("scan_avocado", "hall", 0.05, 5.11, 1.106, 1.75, 1.5708),
    ("scan_avocado", "hall", -0.04, 4.89, 1.106, 1.35, 1.5708),
)


def add_scan_props(spec: mujoco.MjSpec, world: mujoco.MjsBody) -> int:
  """Places imported real-world scans (visual-only, like every other decorative prop)."""
  n = 0
  packs: dict[str, dict[str, Any]] = {}
  for pack, zone, u, v, z, yaw, tilt in SCAN_PROPS:
    if pack not in packs:
      packs[pack] = register_pack(spec, pack)
    man = packs[pack]
    if not man:
      continue
    x, y = L.zone_point(zone, u, v)
    a = L.zone_yaw(zone, yaw)
    qz = np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])
    qx = np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, qx)
    for me in man["meshes"]:
      world.add_geom(name=f"scanprop_{n}_{me['name']}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{me['name']}_mesh",
                     material=me["material"], pos=[x, y, z], quat=q.tolist(), **_STATIC)
    n += 1
  return n


def add_zone_dressing(world: mujoco.MjsBody, cat: dict[str, Any], rng: np.random.Generator, place) -> int:
  """Dresses the lifecycle zones with NVIDIA SimReady props, plants and produce.

  `place` is facility_spec._place_simready_asset (visual-only, batched by material).
  Assets that are missing from the catalog are skipped, so the scene still builds.
  """
  n = [0]

  def P(zone: str, asset: str, u: float, v: float, z: float = 0.0, yaw: float = 0.0) -> None:
    if asset not in cat:
      return
    x, y = L.zone_point(zone, u, v)
    place(world, cat, asset, f"zd_{zone}_{n[0]}", (x, y, z), yaw_rad=L.zone_yaw(zone, yaw))
    n[0] += 1

  def first(*ids: str) -> str:
    for i in ids:
      if i in cat:
        return i
    return ids[0]

  H = math.pi / 2
  # ---- 1 SEED: trays on the sowing line, lab kit, seed drums ----------------
  # (the sowing line itself, with its trays, is built by seedline.py)
  P("seed", "table_packing_heavyduty_c01", -2.9, -3.7, 0, 0.0)
  for k in range(4):
    P("seed", first("bottle_laboratory_a01"), -3.3 + 0.2 * k, -3.7, 0.78)
  P("seed", "furniture_workbench_modular_a01", 3.3, -0.9, 0, -H)       # clear of the germination cart run
  P("seed", "drum_plastic_natural_a03", -3.3, -1.2)
  P("seed", "drum_plastic_natural_a03", -2.85, -1.05)
  P("seed", "digitalSystem_touchTerminal_standing_a01", -2.5, -2.9, 0, 0)
  P("seed", "storage_box_a01", 3.9, 0.4, 0, 0.3)

  # ---- 2 PROPAGATE: potted herbs + seedlings on the nursery benches ----------
  pots = [a for a in ("palatial_potted_basil", "palatial_potted_thyme", "palatial_potted_herb_white", "palatial_potted_basil_b") if a in cat]
  for bi, bu in enumerate(L.NURSERY_BENCH_U):
    for r, v in enumerate(np.arange(L.NURSERY_V0 + 0.3, L.NURSERY_V1 - 0.2, 0.62)):
      for c, du in enumerate((-0.38, 0.38)):
        if pots and not (bi == 0 and c == 0 and (r < 3 or r >= 7)):   # bench 1, left lane, Loop end: the seeded trays land here (handoff.py)
          P("propagate", pots[(bi + r + c) % len(pots)], bu + du, float(v), L.NURSERY_TOP_Z, float(rng.uniform(0, 6.28)))
  P("propagate", "humidifier_a01", -4.0, -1.2)
  P("propagate", "humidifier_a01", 4.3, 0.6)                           # clear of the cart run to the grow racks (growline.py)
  P("propagate", "trolley_cleaning_a01", 1.2, -4.62, 0, 0.1)
  P("propagate", "digitalSystem_infoKiosk_vertical_a01", -1.2, -4.3, 0, H)

  # ---- 3 GROW ---------------------------------------------------------------
  P("grow", "equipment_liftTable_scissorMobile_a01", 5.2, 4.4, 0, 0.3)
  P("grow", "digitalSystem_touchTerminal_standing_a01", 1.3, -4.9)
  P("grow", "ibcTank_a02", -5.0, -0.4)
  P("grow", "ibcTank_a02", 5.0, -0.4)
  for k in range(3):
    P("grow", "crate_green_a20", -1.25, -4.9, 0.02 + 0.095 * k, H)

  # ---- 4 CARE ---------------------------------------------------------------
  for u in L.VINE_ROWS_U[1:]:      # Row 1's spot is where cart 4 parks with the vine starts (carehandoff.py)
    P("care", "crate_red_a19" if abs(u) > 2 else "crate_green_a20", u, L.VINE_V0 - 0.75, 0.02, H)
    P("care", "palatial_tomato_vine", u + 0.05, L.VINE_V0 - 0.75, 0.10, 0.4)
  P("care", "construction_wheelbarrow_metal_a01", 4.7, -3.0, 0, 0.5)
  P("care", "pail_plastic_green_a02", -4.6, -4.6)
  P("care", "pail_plastic_green_a02", -4.35, -4.75)
  P("care", "climate_shopFan_pedestal_a01", 4.9, 3.9, 0, 2.6)
  P("care", "climate_shopFan_pedestal_a01", -4.9, 3.9, 0, 0.5)
  P("care", "sign_floor_movable_a01", -1.0, -4.3)

  # ---- R RESET --------------------------------------------------------------
  P("reset", "ibcTank_a02", -2.4, 0.2)
  P("reset", "drum_plastic_blue_a01", 2.2, 0.5)
  P("reset", "drum_plastic_blue_a01", 2.5, 1.2)
  P("reset", "trolley_cleaning_a01", 1.9, -0.2, 0, 0.4)
  P("reset", "sign_wetFloor_a01", -2.0, -4.6)
  P("reset", "fixture_sink_basin_a01", -1.6, 1.05, 0.9)
  P("reset", "pipe_plastic_gray_b06", 0.0, 2.2, 0.1, H)

  # ---- 5 HARVEST ------------------------------------------------------------
  for u in L.BERRY_ROWS_U:
    P("harvest", first("projectsim_picking_basket", "misc_basket_plastic_a01"), u, L.BERRY_V0 - 0.6, 0.0, 0.3)
    for k in range(3):
      P("harvest", "palatial_strawberry", u - 0.06 + 0.06 * k, L.BERRY_V0 - 0.6, 0.06 + 0.02 * k, float(k))
  for k in range(4):
    P("harvest", ("crate_red_a19", "crate_white_a20")[k % 2], 4.4, -3.4, 0.02 + 0.125 * k, H)
  P("harvest", "equipment_robot_trolley_b01", -4.7, 3.4, 0, 0.4)
  P("harvest", "palatial_harvest_basket_wicker", -4.3, -3.4)
  P("harvest", "projectsim_kitchen_scale", -4.3, -2.9, 0.0)

  # ---- 6 PACK: inside the pack house (frame centre v=0.9) ---------------------
  def K(asset: str, u: float, v: float, z: float = 0.0, yaw: float = 0.0) -> None:
    P("pack", asset, u, v + 0.9, z, yaw)
  K("table_packing_heavyduty_c02", 0.4, 0.9)
  K("table_packing_heavyduty_c02", 0.4, -1.2)
  K("shelve_steel_heavyDuty_a06", -1.35, 0.6, 0, H)
  K("computer_printer_barcode_a01", 1.2, 0.9, 0.99, H)
  K("projectsim_kitchen_scale", -0.3, 0.9, 0.99)
  K("computer_scanner_barcode_a01", 1.2, -1.2, 0.99)
  for k, a in enumerate(("projectsim_plastic_compartment_tray", "projectsim_divided_crate_green", "forgecad_attached_lid_tote", "projectsim_stackable_parts_bin")):
    K(a, -0.5 + 0.55 * k, -1.2, 0.99, 0.0)
  K("pallet_block_a01", 3.7, -1.7)
  for k in range(4):
    K("box_cardboard_a01", 3.45 + 0.5 * (k % 2), -1.9 + 0.42 * (k // 2), 0.13)
  K("palletJack_lowProfile_a01", 2.4, -2.3, 0, 0.5)
  K("waste_recycling_container_a01", -4.5, -2.4)
  K("container_recycle_green_a03", -4.0, -2.45)
  K("workshopSystem_scheduleBoard_service_a01", -4.7, 2.6, 0.0, 0.0)
  for k in range(5):
    K(("crate_green_a20", "crate_yellow_a01", "crate_red_a19")[k % 3], -3.2 + 0.7 * k, 2.6, 0.02, 0.0)

  # ---- 7 STORE + SHIP: cold room racks + dock --------------------------------
  cu, cv, csx, csy, _ = L.COLD_ROOM
  for k, dv in enumerate((-1.5, 0.9)):
    P("store", "rack_f10", cu - csx / 2 + 0.65, cv + dv, 0, H)
    for lvl in range(3):
      for j in range(3):
        P("store", ("crate_green_a20", "crate_red_a19", "crate_white_a20", "crate_yellow_a01")[(k + lvl + j) % 4],
          cu - csx / 2 + 0.65, cv + dv - 0.7 + 0.7 * j, 0.2 + 0.62 * lvl, H)
  P("store", "refrigerator_b01", cu + 0.6, cv + csy / 2 - 0.6, 0, math.pi)
  P("store", "pallet_hygiene_a03", cu + 0.9, cv - 1.5)
  for k in range(4):
    P("store", ("crate_gray_a14", "crate_yellow_a01")[k % 2], cu + 0.9, cv - 1.5, 0.19 + 0.2 * k, H)
  fu = L.FORKLIFT_LANE_U
  P("store", "pallet_block_a01", fu + 2.0, L.FORKLIFT_DROP_V - 0.4)
  P("store", "crate_plywood_b01", fu + 2.0, L.FORKLIFT_DROP_V - 0.4, 0.13)
  P("store", "pallet_block_a01", fu + 2.0, L.FORKLIFT_DROP_V - 2.0)
  P("store", "palletJack_lowProfile_a01", fu - 1.6, L.FORKLIFT_DROP_V - 0.6, 0, 0.2)
  P("store", "rail_guard_a09", fu - 2.6, -3.6, 0, 0.0)     # clear of the porter's spur and the palletiser
  P("store", "sign_warning_a04", fu - 1.1, L.FORKLIFT_PICK_V - 1.6)
  P("store", "safetyBoard_hseInformation_a01", 4.6, -2.6, 0.6, 0.0)

  # ---- 8 HARVEST HALL: produce piled on the market stands --------------------
  crops = [a for a in (
      "food_produce_tomato_b01", "food_produce_bellPepper_b01", "food_produce_bellPepper_c01", "food_produce_bellPepper_d01",
      "food_produce_cucumber_b01", "food_produce_eggplant_b01", "palatial_cabbage", "palatial_napa_cabbage", "food_produce_bocChoy_a02",
      "palatial_strawberry", "food_produce_squash_a01", "food_produce_carrot_f01", "palatial_spinach_bunch",
      "food_produce_tomato_e01", "palatial_tomato_pink", "palatial_tomato_yellow", "food_produce_cornCob_a01", "palatial_endive",
      "food_produce_onion_a01", "food_produce_garlic_bulb_a01", "food_produce_potato_a01", "food_produce_apple_redDelicous_a01",
      "food_produce_lime_a01", "food_produce_mango_a01", "food_produce_peach_a01", "food_produce_pear_a01", "food_produce_tangerine_a01",
      "palatial_parsley_sprig", "food_produce_sweetPotato_a01", "food_produce_broccoli_b01", "food_produce_strawberry_a01") if a in cat]
  hx, hy, hyaw = L.zone_frame("hall")
  ch, sh = math.cos(hyaw), math.sin(hyaw)
  hcx, hcy = L.zone_point("hall", *L.HALL_CENTER)
  slot = 0
  for a_deg in (18, 54, 90, 126, 162):
    a = math.radians(a_deg)
    lu, lv = 3.35 * math.cos(a), 3.35 * math.sin(a)                 # stand origin in hall-centre frame
    sx, sy = hcx + ch * lu - sh * lv, hcy + sh * lu + ch * lv
    syaw = hyaw + a - H
    cs, ss = math.cos(syaw), math.sin(syaw)
    for k in range(3):
      for j in range(4):
        if not crops:
          break
        aid = crops[slot % len(crops)]
        slot += 1
        dx, dy = cat[aid].get("size_xyz", [0.08, 0.08, 0.08])[:2]
        nx = int(max(1, min(3, 0.44 // max(dx, 0.045))))
        ny = int(max(1, min(2, 0.40 // max(dy, 0.045))))
        for ix in range(nx):
          for iy in range(ny):
            lx = -0.79 + j * 0.525 + (ix + 0.5) * 0.44 / nx - 0.22 + float(rng.uniform(-0.01, 0.01))
            ly = 0.22 * k + (iy + 0.5) * 0.40 / ny - 0.20
            place(world, cat, aid, f"zd_hall_{n[0]}", (sx + cs * lx - ss * ly, sy + ss * lx + cs * ly, 0.447 + 0.30 * k),
                  yaw_rad=float(rng.uniform(0, 6.28)))
            n[0] += 1
  P("hall", "palatial_potted_fiddle_fig", -4.6, -3.4)
  P("hall", "palatial_potted_snake_plant", 4.6, -3.4)
  P("hall", "water_cooler_a01", 4.9, 2.6, 0, 2.4)
  P("hall", "storage_basket_fruitHanger_a01", -1.4, -3.0, 0.0)

  # ---- i ENTRANCE -----------------------------------------------------------
  P("entrance", "palatial_potted_fiddle_fig", -1.5, -4.4)
  P("entrance", "palatial_potted_fiddle_fig", 1.5, -4.4)
  P("entrance", "digitalSystem_infoKiosk_vertical_a01", 3.0, -3.2, 0, H)  # clear of the welcome wall title
  return n[0]


def add_cam_lookat(world: mujoco.MjsBody, name: str, pos, target, fovy: float = 54.0) -> None:
  p = np.asarray(pos, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - p
  fwd /= np.linalg.norm(fwd)
  up_ref = np.array([0.0, 0.0, 1.0])
  if abs(np.dot(fwd, up_ref)) > 0.96:
    up_ref = np.array([0.0, 1.0, 0.0])
  right = np.cross(fwd, up_ref)
  right /= np.linalg.norm(right)
  up = np.cross(right, fwd)
  world.add_camera(name=name, pos=list(map(float, pos)), xyaxes=[*right.tolist(), *up.tolist()], fovy=fovy)


# Cinematic + per-zone cameras: (name, label, pos, target, fovy)
def campus_cameras() -> list[tuple[str, str, list[float], list[float], float]]:
  cams: list[tuple[str, str, list[float], list[float], float]] = [
      ("cam_overview", "Dome Overview", [-19.5, -15.0, 11.5], [1.5, 1.0, 0.8], 60.0),
      ("cam_plan", "Floor Plan (Top-Down)", [0.0, -0.01, 44.0], [0.0, 0.0, 0.0], 58.0),
      ("cam_pavilion_hero", "Entrance Hero", [-9.9, -2.6, 2.3], [3.0, 2.0, 2.4], 66.0),
      ("cam_dome_sky", "Geodesic Dome Sky", [-6.0, -9.5, 1.7], [1.5, 3.0, 9.5], 72.0),
      ("cam_core", "Robot Works Core", [-0.1, -8.4, 4.4], [-0.1, 0.9, 1.1], 56.0),
  ]
  ex, ey = L.express_point(3.6)
  cams.append(("cam_express", "Harvest Express Conveyor", [ex + 2.6, ey - 4.6, 2.5], [ex - 0.6, ey, 0.8], 56.0))
  for z in L.ZONES:
    # stand at the zone's inner downstream corner (the totem is at the upstream one) and look across the zone
    uc = min(4.2, L.ZONE_R_IN * math.sin(math.radians(z.span / 2)) - 0.9)
    px, py = L.zone_point(z.key, uc, -4.7)
    tx, ty = L.zone_point(z.key, -0.25 * uc, 1.0)
    cams.append((f"cam_zone_{z.key}", f"Zone {z.number}: {z.title.title()}", [px, py, 2.8], [tx, ty, 1.2], 70.0))
  return cams


def build_preview_spec() -> mujoco.MjSpec:
  """Campus-only spec (no robots) for fast look-dev renders."""
  spec = mujoco.MjSpec()
  spec.compiler.degree = False
  spec.visual.global_.offwidth = 1920
  spec.visual.global_.offheight = 1080
  spec.visual.headlight.diffuse = [0.24, 0.25, 0.26]
  spec.visual.headlight.ambient = [0.30, 0.32, 0.34]
  spec.stat.extent = 175.0   # pinned: the Martian far terrain (r up to 420 m) must not push the clip planes out
  spec.visual.map.znear = 0.0008
  spec.visual.map.zfar = 6.0
  spec.visual.rgba.haze = [0.82, 0.62, 0.46, 1.0]
  sky_png = os.path.join(TEXTURE_DIR, "shell_sky.png")   # painted sky cube (blender/tex_shell.py)
  if os.path.isfile(sky_png):
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, file=sky_png, gridsize=[6, 1],
                     gridlayout="RLUDFB......")
  else:
    spec.add_texture(type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.52, 0.36, 0.28], rgb2=[0.90, 0.74, 0.56], width=64, height=384)
  w = spec.worldbody
  w.add_light(name="sun", pos=[3.5, -3.5, 30], dir=[-0.16, 0.22, -0.96], diffuse=[0.6, 0.58, 0.54],
              castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  w.add_light(name="fill", pos=[-3.5, 3.5, 30], dir=[0.14, -0.22, -0.96], diffuse=[0.3, 0.33, 0.38],
              castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[24.5, 24.5, 0.05], rgba=[0.80, 0.78, 0.72, 1])
  man = register_campus_assets(spec)
  add_campus_statics(w, man)
  add_scan_props(spec, w)
  for name, _, pos, tgt, fovy in campus_cameras():
    add_cam_lookat(w, name, pos, tgt, fovy)
  return spec


if __name__ == "__main__":
  import sys
  from PIL import Image
  spec = build_preview_spec()
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/campus"
  os.makedirs(out, exist_ok=True)
  r = mujoco.Renderer(model, 720, 1280)
  for cam in (sys.argv[2:] or ["cam_overview", "cam_plan"]):
    r.update_scene(data, camera=cam)
    Image.fromarray(r.render()).save(os.path.join(out, f"{cam}.png"))
  print("rendered", out, "ngeom", model.ngeom, "nmeshvert", model.nmeshvert)
