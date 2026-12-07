"""Procedural MjSpec builder for the 12-robot CEA Vertical Farm facility.

Composes official MuJoCo Menagerie robots (3x SO-101, 2x Trossen WXAI,
2x FR3 Duo with 4x Robotiq 2F-85, 3x I2RT YAM Pro, 2x Unitree G1) into a
closed-loop Controlled Environment Agriculture facility where every plant,
produce item, tray, hinged clamshell lid, and shipping crate moves strictly
through physical rigid-body contact with robots and motorized roller conveyors.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from typing import Any

import mujoco
import numpy as np

MENAGERIE_ROOT = os.path.expanduser("~/.cache/mujoco_menagerie")
BOTANICAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "botanical")
BOTANICAL_MESH_DIR = os.path.join(BOTANICAL_DIR, "meshes")
BOTANICAL_TEX_DIR = os.path.join(BOTANICAL_DIR, "textures")
SIMREADY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "simready")
SIMREADY_MESH_DIR = os.path.join(SIMREADY_DIR, "meshes")
SIMREADY_TEX_DIR = os.path.join(SIMREADY_DIR, "textures")
SIMREADY_CATALOG_PATH = os.path.join(SIMREADY_DIR, "catalog.json")


def _load_simready_catalog() -> dict[str, Any]:
  if os.path.isfile(SIMREADY_CATALOG_PATH):
    with open(SIMREADY_CATALOG_PATH, "r", encoding="utf-8") as fh:
      return json.load(fh)
  return {}


def _register_simready_assets(spec: mujoco.MjSpec) -> dict[str, Any]:
  """Registers all downloaded NVIDIA SimReady 3D assets (shell inertia + sRGB/linear PBR)."""
  catalog = _load_simready_catalog()
  if not catalog:
    return {}
  tex_added: set[str] = set()

  def _add_sr_tex(fname: str, is_srgb: bool) -> str:
    tname = "sr_tex_" + fname.replace(".png", "")
    if tname not in tex_added:
      spec.add_texture(
          name=tname,
          type=mujoco.mjtTexture.mjTEXTURE_2D,
          file=os.path.join(SIMREADY_TEX_DIR, fname),
          colorspace=(
              mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
              if is_srgb
              else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
          ),
      )
      tex_added.add(tname)
    return tname

  for aid, entry in catalog.items():
    for idx, part in enumerate(entry.get("parts", [])):
      mname = f"sr_{aid}_p{idx}_mesh"
      mesh = spec.add_mesh(
          name=mname,
          file=os.path.join(SIMREADY_MESH_DIR, part["obj"]),
      )
      mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
      mat_name = f"sr_{aid}_p{idx}_mat"
      mat = spec.add_material(
          name=mat_name,
          rgba=part["rgba"],
          metallic=float(part.get("metallic", 0.0)),
          roughness=float(part.get("roughness", 0.55)),
      )
      if part.get("rgb"):
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _add_sr_tex(part["rgb"], is_srgb=True)
      if part.get("normal"):
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = _add_sr_tex(part["normal"], is_srgb=False)
      if part.get("roughness_tex"):
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = _add_sr_tex(part["roughness_tex"], is_srgb=False)
        mat.roughness = 1.0

  # Override produce materials with real NVIDIA SimReady tomato/strawberry/orange textures when present!
  if "food_produce_tomato_a01" in catalog and catalog["food_produce_tomato_a01"]["parts"]:
    p0 = catalog["food_produce_tomato_a01"]["parts"][0]
    for variant, fname in (
        ("sr_tomato_unripe_mat", "food_produce_tomato_a01_unripe_rgb.png"),
        ("sr_tomato_bruised_mat", "food_produce_tomato_a01_bruised_rgb.png"),
    ):
      fpath = os.path.join(SIMREADY_TEX_DIR, fname)
      if os.path.isfile(fpath):
        vmat = spec.add_material(name=variant, metallic=0.0, roughness=1.0)
        vmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _add_sr_tex(fname, is_srgb=True)
        if p0.get("normal"):
          vmat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = _add_sr_tex(p0["normal"], is_srgb=False)
        if p0.get("roughness_tex"):
          vmat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = _add_sr_tex(p0["roughness_tex"], is_srgb=False)

  if "food_produce_strawberry_a01" in catalog and catalog["food_produce_strawberry_a01"]["parts"]:
    p0 = catalog["food_produce_strawberry_a01"]["parts"][0]
    fpath = os.path.join(SIMREADY_TEX_DIR, "food_produce_strawberry_a01_unripe_rgb.png")
    if os.path.isfile(fpath):
      vmat = spec.add_material(name="sr_strawberry_unripe_mat", metallic=0.0, roughness=1.0)
      vmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _add_sr_tex(
          "food_produce_strawberry_a01_unripe_rgb.png", is_srgb=True
      )
      if p0.get("normal"):
        vmat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = _add_sr_tex(p0["normal"], is_srgb=False)
      if p0.get("roughness_tex"):
        vmat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = _add_sr_tex(p0["roughness_tex"], is_srgb=False)
  # Register a compact dynamic-crate visual shell scaled cleanly to our (0.34 x 0.24 x 0.13 m)
  # physical freejoint shipping crate so UR5e #3 & G1 #1 handle REAL SimReady vented crates!
  if "crate_blue_a01" in catalog and catalog["crate_blue_a01"]["parts"]:
    c_ext = catalog["crate_blue_a01"]["size_xyz"]
    sx = 0.35 / max(0.05, float(c_ext[0]))
    sy = 0.25 / max(0.05, float(c_ext[1]))
    sz = 0.135 / max(0.05, float(c_ext[2]))
    cmesh = spec.add_mesh(
        name="sr_dynamic_crate_blue_mesh",
        file=os.path.join(SIMREADY_MESH_DIR, catalog["crate_blue_a01"]["parts"][0]["obj"]),
        scale=[sx, sy, sz],
    )
    cmesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

  # Register a scaled hexagonal LED overhead grow-grid canopy (echoes the geodesic dome!)
  if "lighting_overheadLed_hexGrid_a01" in catalog:
    for idx, part in enumerate(catalog["lighting_overheadLed_hexGrid_a01"]["parts"]):
      hmesh = spec.add_mesh(
          name=f"sr_hex_canopy_p{idx}_mesh",
          file=os.path.join(SIMREADY_MESH_DIR, part["obj"]),
          scale=[4.2, 4.2, 1.4],
      )
      hmesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

  # Register scaled SimReady bok choy for hydroponic grow racks (fit cleanly on 56cm rack tiers!)
  if "food_produce_bocChoy_a01" in catalog and catalog["food_produce_bocChoy_a01"]["parts"]:
    bmesh = spec.add_mesh(
        name="sr_bokchoy_rack_mesh",
        file=os.path.join(SIMREADY_MESH_DIR, catalog["food_produce_bocChoy_a01"]["parts"][0]["obj"]),
        scale=[0.42, 0.42, 0.65],
    )
    bmesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

  # Register a grand 4.2m monumental HVLS greenhouse ceiling fan mesh under the dome apex!
  if "ventilation_ceilingFan_hvls_a01" in catalog:
    for idx, part in enumerate(catalog["ventilation_ceilingFan_hvls_a01"]["parts"]):
      fmesh = spec.add_mesh(
          name=f"sr_hvls_grand_p{idx}_mesh",
          file=os.path.join(SIMREADY_MESH_DIR, part["obj"]),
          scale=[1.55, 1.55, 1.25],
      )
      fmesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

  return catalog


def _place_simready_asset(
    world: mujoco.MjsBody,
    catalog: dict[str, Any],
    asset_id: str,
    instance_name: str,
    pos: tuple[float, float, float] | list[float],
    yaw_rad: float = 0.0,
) -> None:
  """Places a visual-only (contype=0, group=2) multi-part NVIDIA SimReady asset in the scene."""
  entry = catalog.get(asset_id)
  if not entry:
    return
  body = world.add_body(
      name=instance_name,
      pos=[float(pos[0]), float(pos[1]), float(pos[2])],
      quat=_quat_z(yaw_rad),
  )
  for idx in range(len(entry.get("parts", []))):
    body.add_geom(
        name=f"{instance_name}_p{idx}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=f"sr_{asset_id}_p{idx}_mesh",
        material=f"sr_{asset_id}_p{idx}_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _register_botanical_assets(spec: mujoco.MjSpec) -> None:
  """Registers sculpted 3D botanical meshes (shell inertia) & 512x512 multi-layer PBR materials."""
  if not os.path.isdir(BOTANICAL_MESH_DIR):
    from generate_botanical_assets import generate_all
    generate_all()

  # Register meshes at native & scaled variants (all visual-only -> shell inertia)
  mesh_defs = [
      ("tomato_body_mesh", "tomato_body.obj", [1.0, 1.0, 1.0]),
      ("tomato_calyx_mesh", "fruit_calyx_star.obj", [1.05, 1.05, 1.05]),
      ("strawberry_body_mesh", "strawberry_body.obj", [1.05, 1.05, 1.05]),
      ("strawberry_calyx_mesh", "fruit_calyx_star.obj", [0.82, 0.82, 0.82]),
      ("lettuce_rack_mesh", "lettuce_rack_rosette.obj", [1.32, 1.32, 1.20]),
      ("lettuce_aero_mesh", "lettuce_rack_rosette.obj", [1.05, 1.05, 1.05]),
      ("lettuce_mid_mesh", "lettuce_rosette.obj", [0.68, 0.68, 0.72]),
      ("lettuce_mature_mesh", "lettuce_rosette.obj", [0.98, 0.98, 0.96]),
      ("seedling_sprout_mesh", "seedling_sprout.obj", [1.10, 1.10, 1.10]),
      ("vine_leaf_mesh", "vine_leaf.obj", [1.05, 1.05, 1.05]),
      ("damaged_leaf_mesh", "vine_leaf.obj", [0.95, 0.95, 0.95]),
      ("blossom_flower_mesh", "blossom_flower.obj", [1.15, 1.15, 1.15]),
      # Living with the Land conservatory biodome, 3D undulating canal water & lush botanical meshes
      ("geodesic_dome_glass_mesh", "geodesic_dome_glass.obj", [1.0, 1.0, 1.0]),
      ("canal_water_surface_mesh", "canal_water_surface.obj", [1.0, 1.0, 1.0]),
      ("canal_bed_floor_mesh", "canal_bed_floor.obj", [1.0, 1.0, 1.0]),
      ("tropical_palm_frond_mesh", "tropical_palm_frond.obj", [1.15, 1.15, 1.15]),
      ("monstera_leaf_mesh", "monstera_leaf.obj", [1.18, 1.18, 1.18]),
      ("flower_cluster_mesh", "flower_cluster.obj", [1.22, 1.22, 1.22]),
      ("citrus_canopy_mesh", "citrus_canopy.obj", [1.15, 1.15, 1.15]),
      ("citrus_fruit_mesh", "tomato_body.obj", [1.55, 1.55, 1.65]),
  ]
  sr_cat = _load_simready_catalog()
  for mname, fname, scale in mesh_defs:
    # Upgrade produce & citrus visual meshes directly to authentic NVIDIA SimReady meshes!
    mesh_file = os.path.join(BOTANICAL_MESH_DIR, fname)
    mesh_scale = scale
    if mname == "tomato_body_mesh" and "food_produce_tomato_a01" in sr_cat:
      mesh_file = os.path.join(SIMREADY_MESH_DIR, sr_cat["food_produce_tomato_a01"]["parts"][0]["obj"])
      mesh_scale = [0.96, 0.96, 0.96]
    # (Strawberries keep the sculpted botanical body: part 0 of the SimReady strawberry is its leafy
    # cap, so using it as the body left every strawberry as a thin sliver that cameras could not see.)
    elif mname == "citrus_fruit_mesh" and "food_produce_orange_a01" in sr_cat:
      mesh_file = os.path.join(SIMREADY_MESH_DIR, sr_cat["food_produce_orange_a01"]["parts"][0]["obj"])
      mesh_scale = [1.05, 1.05, 1.05]
    mesh = spec.add_mesh(
        name=mname,
        file=mesh_file,
        scale=mesh_scale,
    )
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

  # Helper to add sRGB basecolor + linear normal + linear roughness PBR material
  tex_added: set[str] = set()

  def _ensure_tex(tname: str, fname: str, is_srgb: bool) -> str:
    if tname not in tex_added:
      spec.add_texture(
          name=tname,
          type=mujoco.mjtTexture.mjTEXTURE_2D,
          file=os.path.join(BOTANICAL_TEX_DIR, fname),
          colorspace=(
              mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
              if is_srgb
              else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
          ),
      )
      tex_added.add(tname)
    return tname

  pbr_defs = [
      ("tomato_ripe_mat", "tomato_ripe_basecolor.png", "tomato_normal.png", "tomato_roughness.png"),
      ("tomato_unripe_mat", "tomato_unripe_basecolor.png", "tomato_normal.png", "tomato_roughness.png"),
      ("produce_bruised_mat", "produce_bruised_basecolor.png", "tomato_normal.png", "tomato_roughness.png"),
      ("strawberry_ripe_mat", "strawberry_ripe_basecolor.png", "strawberry_normal.png", "strawberry_roughness.png"),
      ("strawberry_unripe_mat", "strawberry_unripe_basecolor.png", "strawberry_normal.png", "strawberry_roughness.png"),
      ("lettuce_green_mat", "lettuce_green_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("lettuce_red_mat", "lettuce_red_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("vine_leaf_mat", "vine_leaf_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("damaged_leaf_mat", "damaged_leaf_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("blossom_mat", "blossom_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("rockwool_healthy_mat", "rockwool_healthy_basecolor.png", "rockwool_normal.png", "rockwool_roughness.png"),
      ("rockwool_defective_mat", "rockwool_defective_basecolor.png", "rockwool_normal.png", "rockwool_roughness.png"),
      # Conservatory botanical PBR materials
      ("marigold_orange_mat", "marigold_orange_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("flower_pink_mat", "flower_pink_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("palm_frond_mat", "palm_frond_basecolor.png", "leaf_normal.png", "leaf_roughness.png"),
      ("citrus_orange_mat", "citrus_orange_basecolor.png", "tomato_normal.png", "tomato_roughness.png"),
      ("wood_bark_mat", "wood_bark_basecolor.png", "wood_bark_normal.png", "wood_bark_roughness.png"),
  ]
  for mat_name, rgb_f, nrm_f, rgh_f in pbr_defs:
    t_rgb = _ensure_tex(rgb_f.replace(".png", ""), rgb_f, is_srgb=True)
    t_nrm = _ensure_tex(nrm_f.replace(".png", ""), nrm_f, is_srgb=False)
    t_rgh = _ensure_tex(rgh_f.replace(".png", ""), rgh_f, is_srgb=False)
    mat = spec.add_material(
        name=mat_name,
        metallic=0.0,
        roughness=1.0,
        emission=0.25 if mat_name == "blossom_mat" else 0.0,
    )
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t_rgb
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = t_nrm
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = t_rgh

  # Sunlit EPCOT warm travertine stone floor & shimmering turquoise canal water PBR materials
  fl_rgb = _ensure_tex("conservatory_floor_basecolor", "conservatory_floor_basecolor.png", is_srgb=True)
  fl_nrm = _ensure_tex("conservatory_floor_normal", "conservatory_floor_normal.png", is_srgb=False)
  fl_rgh = _ensure_tex("conservatory_floor_roughness", "conservatory_floor_roughness.png", is_srgb=False)
  cfloor = spec.add_material(
      name="conservatory_floor_mat",
      texrepeat=[22, 18],
      texuniform=True,
      metallic=0.0,
      roughness=1.0,
      specular=0.28,
      shininess=0.45,
      reflectance=0.0,
  )
  cfloor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = fl_rgb
  cfloor.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = fl_nrm
  cfloor.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = fl_rgh

  cw_rgb = _ensure_tex("canal_water_basecolor", "canal_water_basecolor.png", is_srgb=True)
  cw_nrm = _ensure_tex("canal_water_normal", "canal_water_normal.png", is_srgb=False)
  cw_rgh = _ensure_tex("canal_water_roughness", "canal_water_roughness.png", is_srgb=False)
  cwater = spec.add_material(
      name="canal_water_mat",
      rgba=[0.94, 0.98, 1.0, 0.86],
      texrepeat=[1, 1],
      metallic=0.0,
      roughness=1.0,
      reflectance=0.0,
      specular=1.0,
      shininess=0.96,
      emission=0.10,
  )
  cwater.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = cw_rgb
  cwater.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = cw_nrm
  cwater.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = cw_rgh

  spec.add_material(
      name="canal_bed_mat",
      rgba=[0.16, 0.38, 0.48, 1.0],
      metallic=0.0,
      roughness=0.78,
  )

  # Architectural biodome glass, pearl-white geodesic aluminum struts & warm sandstone curbs
  spec.add_material(
      name="dome_glass_mat",
      rgba=[0.74, 0.90, 0.99, 0.14],
      specular=0.92,
      shininess=0.96,
      reflectance=0.0,
  )
  spec.add_material(
      name="wall_glass_mat",
      rgba=[0.78, 0.92, 0.99, 0.16],
      specular=0.90,
      shininess=0.94,
      reflectance=0.0,
  )
  spec.add_material(
      name="dome_strut_mat",
      rgba=[0.94, 0.96, 0.98, 1.0],
      metallic=0.32,
      roughness=0.28,
      specular=0.55,
  )
  spec.add_material(
      name="dome_node_mat",
      rgba=[0.78, 0.83, 0.88, 1.0],
      metallic=0.68,
      roughness=0.24,
      specular=0.75,
  )
  spec.add_material(
      name="sandstone_curb_mat",
      rgba=[0.78, 0.70, 0.59, 1.0],
      metallic=0.0,
      roughness=0.78,
  )
  spec.add_material(
      name="garden_soil_mat",
      rgba=[0.24, 0.18, 0.13, 1.0],
      metallic=0.0,
      roughness=0.92,
  )

BENCH_Z = 0.78  # Standard workbench & conveyor belt top elevation (m).
BELT_Y = -1.50  # Center Y of the main high-speed grading/packing conveyor (m).
TRANSFER_Y = 1.70  # Center Y of the North propagation/NFT/wash flow line (m).


@dataclasses.dataclass
class FarmBuildConfig:
  seed: int = 42
  plug_defect_rate: float = 0.35
  ripe_ratio: float = 0.65
  conveyor_speed: float = 0.18
  transfer_speed: float = 0.14
  wash_speed: float = 0.14


@dataclasses.dataclass
class FarmMetadata:
  """Static topology & ground-truth evaluation tags (controllers use cameras)."""

  seed: int
  # Robot actuator/joint prefix map
  robot_prefixes: dict[str, str]
  # Conveyor roller actuator names
  transfer_roller_acts: list[str]
  harvest_roller_acts: list[str]
  wash_roller_acts: list[str]
  roller_radius_transfer: float
  roller_radius_harvest: float
  roller_radius_wash: float
  # Camera names for UI & perception
  station_cameras: list[str]
  overview_cameras: list[str]
  # Dynamic body catalogs (names + evaluation-only initial labels)
  plug_bodies: list[dict[str, Any]]
  seedling_bodies: list[dict[str, Any]]
  lettuce_bodies: list[dict[str, Any]]
  damaged_leaf_bodies: list[dict[str, Any]]
  flower_sites: list[dict[str, Any]]
  vine_fruit_bodies: list[dict[str, Any]]
  belt_produce_bodies: list[dict[str, Any]]
  bruised_reserve_bodies: list[dict[str, Any]]
  clamshell_bodies: list[dict[str, Any]]
  crate_bodies: list[dict[str, Any]]
  tray_bodies: list[dict[str, Any]]
  spent_plug_bodies: list[dict[str, Any]]
  # Key static station landmarks (world coordinates)
  landmarks: dict[str, list[float]]


def _quat_z(angle_rad: float) -> list[float]:
  h = 0.5 * angle_rad
  return [math.cos(h), 0.0, 0.0, math.sin(h)]


def _clean_subspec(sub: mujoco.MjSpec) -> None:
  """Removes keyframes and scene-level lights/floor before attaching."""
  for k in list(sub.keys):
    sub.delete(k)


_OPT_MAP_CACHE: dict[str, str] | None = None


def _get_opt_map() -> dict[str, str]:
  global _OPT_MAP_CACHE
  if _OPT_MAP_CACHE is None:
    from optimize_web_meshes import optimize_all
    _OPT_MAP_CACHE = optimize_all()
  return _OPT_MAP_CACHE


def _apply_robot_mesh_opt(sub: mujoco.MjSpec, robot_dir: str) -> None:
  """Rewrites sub-model mesh files to compact opt22 copies & absolute paths for dedup."""
  opt_map = _get_opt_map()
  assets_dir = os.path.join(MENAGERIE_ROOT, robot_dir, "assets")
  for mesh in sub.meshes:
    if not mesh.file:
      continue
    bname = os.path.basename(mesh.file)
    rkey = f"{robot_dir}/{bname}"
    if rkey in opt_map:
      mesh.file = opt_map[rkey]
      mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    elif not os.path.isabs(mesh.file):
      cand = os.path.join(assets_dir, mesh.file)
      if os.path.isfile(cand):
        mesh.file = cand


def _optimize_and_dedup_meshes(spec: mujoco.MjSpec) -> None:
  """Deduplicates shared robot/SimReady meshes & identical textures for compact WebViewer MjModel."""
  seen: dict[tuple[str, tuple[float, ...], int], str] = {}
  remap: dict[str, str] = {}
  to_delete = []
  for mesh in list(spec.meshes):
    if not mesh.file:
      continue
    key = (
        os.path.abspath(mesh.file),
        tuple(round(float(x), 5) for x in mesh.scale),
        int(mesh.inertia),
    )
    if key in seen:
      remap[mesh.name] = seen[key]
      to_delete.append(mesh)
    else:
      seen[key] = mesh.name

  for g in spec.geoms:
    if g.meshname and g.meshname in remap:
      g.meshname = remap[g.meshname]
  for mesh in to_delete:
    spec.delete(mesh)

  # Deduplicate identical texture files across robots & SimReady parts by content hash!
  seen_tex: dict[tuple[str, int], str] = {}
  remap_tex: dict[str, str] = {}
  del_tex = []
  for tex in list(spec.textures):
    if not tex.file or not os.path.isfile(tex.file):
      continue
    with open(tex.file, "rb") as fh:
      digest = hashlib.md5(fh.read()).hexdigest()
    k = (digest, int(tex.colorspace))
    if k in seen_tex:
      remap_tex[tex.name] = seen_tex[k]
      del_tex.append(tex)
    else:
      seen_tex[k] = tex.name
  if remap_tex:
    for mat in spec.materials:
      for role_idx in range(len(mat.textures)):
        tname = mat.textures[role_idx]
        if tname in remap_tex:
          mat.textures[role_idx] = remap_tex[tname]
    for tex in del_tex:
      spec.delete(tex)


def _add_box_table(
    world: mujoco.MjsBody,
    name: str,
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    top_z: float,
    thickness: float = 0.04,
    top_rgba: tuple[float, float, float, float] = (0.92, 0.94, 0.95, 1.0),
    leg_rgba: tuple[float, float, float, float] = (0.82, 0.85, 0.88, 1.0),
    friction: tuple[float, float, float] = (0.65, 0.01, 0.002),
) -> None:
  """Adds a workbench tabletop with 4 aluminum legs."""
  cx, cy = center_xy
  sx, sy = size_xy
  hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * thickness
  world.add_geom(
      name=f"{name}_top",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, cy, top_z - hz],
      size=[hx, hy, hz],
      rgba=list(top_rgba),
      friction=list(friction),
      condim=4,
      contype=1,
      conaffinity=3,
  )
  leg_h = top_z - thickness
  for lx in (-hx + 0.04, hx - 0.04):
    for ly in (-hy + 0.04, hy - 0.04):
      world.add_geom(
          name=f"{name}_leg_{lx:+.2f}_{ly:+.2f}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[cx + lx, cy + ly, 0.5 * leg_h],
          size=[0.025, 0.025, 0.5 * leg_h],
          rgba=list(leg_rgba),
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )


def _add_open_bin(
    world: mujoco.MjsBody,
    name: str,
    center_xy: tuple[float, float],
    base_z: float,
    inner_xy: tuple[float, float],
    height: float,
    wall_t: float = 0.008,
    rgba: tuple[float, float, float, float] = (0.78, 0.22, 0.18, 1.0),
) -> None:
  """Adds a hollow 5-wall reject bin or compost chute resting at base_z."""
  cx, cy = center_xy
  ix, iy = inner_xy
  hx, hy = 0.5 * ix, 0.5 * iy
  # Floor
  world.add_geom(
      name=f"{name}_floor",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, cy, base_z + 0.5 * wall_t],
      size=[hx + wall_t, hy + wall_t, 0.5 * wall_t],
      rgba=list(rgba),
      contype=1,
      conaffinity=3,
  )
  # 4 walls
  for sgn, tag in ((1.0, "px"), (-1.0, "nx")):
    world.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx + sgn * (hx + 0.5 * wall_t), cy, base_z + 0.5 * height],
        size=[0.5 * wall_t, hy + wall_t, 0.5 * height],
        rgba=list(rgba),
        contype=1,
        conaffinity=3,
    )
  for sgn, tag in ((1.0, "py"), (-1.0, "ny")):
    world.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy + sgn * (hy + 0.5 * wall_t), base_z + 0.5 * height],
        size=[hx, 0.5 * wall_t, 0.5 * height],
        rgba=list(rgba),
        contype=1,
        conaffinity=3,
    )


def _add_motorized_roller_conveyor(
    spec: mujoco.MjSpec,
    name: str,
    x_start: float,
    x_end: float,
    y_center: float,
    top_z: float,
    width_y: float,
    roller_r: float = 0.013,
    pitch: float = 0.030,
    rail_height: float = 0.032,
    end_stop_x: float | None = None,
) -> list[str]:
  """Creates a physically-driven motorized roller conveyor along X."""
  world = spec.worldbody
  x_min, x_max = min(x_start, x_end), max(x_start, x_end)
  length = x_max - x_min
  n_rollers = max(4, int(round(length / pitch)))
  actual_pitch = length / n_rollers
  acts: list[str] = []

  # Frame side rails (collidable low-friction guides so produce stays centered)
  frame_cx = 0.5 * (x_min + x_max)
  hy = 0.5 * width_y
  for sgn, side in ((1.0, "north"), (-1.0, "south")):
    # Structural lower rail
    world.add_geom(
        name=f"{name}_frame_{side}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[frame_cx, y_center + sgn * (hy + 0.014), top_z - 0.025],
        size=[0.5 * length + 0.02, 0.012, 0.028],
        rgba=[0.24, 0.28, 0.33, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Smooth guide rail above belt surface
    world.add_geom(
        name=f"{name}_guide_{side}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[frame_cx, y_center + sgn * (hy + 0.008), top_z + 0.5 * rail_height],
        size=[0.5 * length + 0.01, 0.006, 0.5 * rail_height],
        rgba=[0.62, 0.68, 0.74, 0.85],
        friction=[0.08, 0.002, 0.001],
        condim=3,
        contype=1,
        conaffinity=3,
    )
  # Support legs under conveyor
  for lx in (x_min + 0.08, frame_cx, x_max - 0.08):
    for sgn in (-1.0, 1.0):
      world.add_geom(
          name=f"{name}_leg_{lx:+.2f}_{sgn:+.0f}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[lx, y_center + sgn * hy, 0.5 * (top_z - 0.05)],
          size=[0.022, 0.022, 0.5 * (top_z - 0.05)],
          rgba=[0.28, 0.32, 0.36, 1.0],
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
  if end_stop_x is not None:
    world.add_geom(
        name=f"{name}_endstop",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[end_stop_x, y_center, top_z + 0.022],
        size=[0.008, hy + 0.01, 0.024],
        rgba=[0.85, 0.55, 0.12, 1.0],
        friction=[0.5, 0.005, 0.001],
        solref=[0.030, 1.0],
        contype=1,
        conaffinity=3,
    )

  # Individual motorized rollers (contype=2, conaffinity=1 -> don't collide w/ each other)
  for i in range(n_rollers):
    rx = x_min + (i + 0.5) * actual_pitch
    rb = world.add_body(name=f"{name}_r{i}", pos=[rx, y_center, top_z - roller_r])
    jname = f"{name}_rj{i}"
    rb.add_joint(
        name=jname,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        damping=0.01,
        armature=0.001,
    )
    # Alternating dark/mid charcoal band for clear visual motion feedback
    shade = 0.24 if (i % 3 == 0) else 0.34
    # Individual motorized rollers (contype=2, conaffinity=1 -> no roller-roller contact)
    # Using pitch < 2*r forms a smooth flat tangent bed with condim=6 rolling drive!
    rb.add_geom(
        name=f"{name}_rg{i}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        quat=[0.7071068, 0.7071068, 0.0, 0.0],
        size=[roller_r, hy - 0.002],
        rgba=[shade, shade + 0.03, shade + 0.05, 1.0],
        friction=[1.4, 0.02, 0.025],
        solref=[0.015, 1.0],
        condim=6,
        mass=0.05,
        contype=2,
        conaffinity=1,
    )
    aname = f"{name}_ra{i}"
    act = spec.add_actuator(
        name=aname, target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    act.set_to_velocity(kv=2.5)
    acts.append(aname)
  return acts


def _add_led_grow_rack(
    world: mujoco.MjsBody,
    name: str,
    x_center: float,
    y_center: float,
    length_x: float = 2.15,
    depth_y: float = 0.68,
    tiers: int = 5,
    rng: np.random.Generator | None = None,
    led_mat: str = "led_magenta_mat",
    led_white_mat: str = "led_white_mat",
) -> None:
  """Adds a 5-tier industrial CEA vertical grow rack with LED bars, plumbing, and layered canopies."""
  hx, hy = 0.5 * length_x, 0.5 * depth_y
  post_h = 0.42 + tiers * 0.56 + 0.06
  # 4 vertical anodized aluminum structural uprights + cross braces
  for sx in (-hx, hx):
    for sy in (-hy, hy):
      world.add_geom(
          name=f"{name}_post_{sx:+.2f}_{sy:+.2f}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[x_center + sx, y_center + sy, 0.5 * post_h],
          size=[0.028, 0.028, 0.5 * post_h],
          rgba=[0.78, 0.81, 0.84, 1.0],
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
  # Vertical PVC irrigation riser & return drain manifold on left/right ends
  world.add_geom(
      name=f"{name}_pipe_supply",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[x_center - hx - 0.045, y_center - hy + 0.08, 0.5 * post_h],
      size=[0.018, 0.5 * post_h - 0.05],
      rgba=[0.16, 0.52, 0.82, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  world.add_geom(
      name=f"{name}_pipe_drain",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[x_center + hx + 0.045, y_center - hy + 0.08, 0.5 * post_h],
      size=[0.022, 0.5 * post_h - 0.05],
      rgba=[0.88, 0.90, 0.92, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )

  # Crop color palettes across tiers (emerald butterhead, bright romaine, basil, purple-red lollo rosso)
  tier_palettes = [
      (0.14, 0.56, 0.18),
      (0.20, 0.64, 0.22),
      (0.16, 0.58, 0.24),
      (0.36, 0.22, 0.34),  # Red-leaf/purple lollo rosso lettuce tier!
      (0.18, 0.62, 0.20),
  ]
  tier_zs = [0.42 + t * 0.56 for t in range(tiers)]
  for t, tz in enumerate(tier_zs):
    # Cleanroom white molded NFT hydroponic flood tray
    world.add_geom(
        name=f"{name}_shelf_{t}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x_center, y_center, tz],
        size=[hx, hy, 0.024],
        rgba=[0.93, 0.95, 0.96, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Recessed tray lip trim (brushed aluminum)
    world.add_geom(
        name=f"{name}_trim_{t}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x_center, y_center - hy - 0.004, tz + 0.012],
        size=[hx, 0.006, 0.024],
        rgba=[0.74, 0.78, 0.82, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Nutrient water channel strip
    world.add_geom(
        name=f"{name}_water_{t}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x_center, y_center, tz + 0.025],
        size=[hx - 0.05, hy - 0.06, 0.004],
        rgba=[0.18, 0.54, 0.74, 0.90],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Emissive full-spectrum PAR LED grow light bars (magenta/pink + broad-spectrum white)
    led_z = tz + 0.45
    for bi, (ly, mname) in enumerate((
        (-0.20, led_mat),
        (0.0, led_white_mat),
        (0.20, led_mat),
    )):
      world.add_geom(
          name=f"{name}_led_{t}_{bi}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[x_center, y_center + ly, led_z],
          size=[hx - 0.04, 0.018, 0.010],
          material=mname,
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
    # Multi-crop hydroponic tiers: emerald butterhead lettuce, red Lollo Rosso & real SimReady Bok Choy!
    use_bokchoy = (t % 5 == 2)
    mat_name = "sr_food_produce_bocChoy_a01_p0_mat" if use_bokchoy else ("lettuce_red_mat" if (t % 4 == 3) else "lettuce_green_mat")
    mesh_name = "sr_bokchoy_rack_mesh" if use_bokchoy else "lettuce_rack_mesh"
    n_cols = 6
    for c in range(n_cols):
      px = x_center - hx + 0.20 + c * ((length_x - 0.40) / max(1, n_cols - 1))
      for r_idx, py_off in enumerate((-0.14, 0.14)):
        yaw = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.7 * (c + r_idx)
        world.add_geom(
            name=f"{name}_plant_{t}_{c}_{r_idx}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            material=mat_name,
            pos=[px, y_center + py_off, tz + 0.032],
            quat=_quat_z(yaw),
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )


def _add_aeroponic_tower(
    world: mujoco.MjsBody,
    name: str,
    xy: tuple[float, float],
    height: float = 2.45,
    rng: np.random.Generator | None = None,
) -> None:
  """Adds a vertical white aeroponic grow tower studded with spiral leafy greens + LED rod."""
  cx, cy = xy
  # White nutrient reservoir base drum
  world.add_geom(
      name=f"{name}_base",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.18],
      size=[0.24, 0.18],
      rgba=[0.90, 0.93, 0.95, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Central white vertical aeroponic column
  col_h = height - 0.36
  world.add_geom(
      name=f"{name}_col",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.36 + 0.5 * col_h],
      size=[0.115, 0.5 * col_h],
      rgba=[0.94, 0.96, 0.97, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Adjacent vertical full-spectrum LED grow light wand
  world.add_geom(
      name=f"{name}_led_wand",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx - 0.28, cy - 0.18, 0.36 + 0.5 * col_h],
      size=[0.016, 0.5 * col_h - 0.05],
      material="led_magenta_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Spiral rings of sculpted ruffled leafy-green rosettes emerging from aeroponic ports
  for ring in range(8):
    rz = 0.52 + ring * 0.23
    for p in range(4):
      ang = p * (math.pi / 2.0) + (ring % 2) * (math.pi / 4.0)
      lx = cx + 0.115 * math.cos(ang)
      ly = cy + 0.115 * math.sin(ang)
      # Tilt rosette outward radially along angle `ang` (+55 deg from vertical)
      out_axis = np.array([math.cos(ang), math.sin(ang), 0.75], dtype=np.float64)
      out_axis /= np.linalg.norm(out_axis)
      world.add_geom(
          name=f"{name}_leaf_{ring}_{p}",
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname="lettuce_aero_mesh",
          material="lettuce_red_mat" if (ring % 4 == 2) else "lettuce_green_mat",
          pos=[lx, ly, rz],
          zaxis=out_axis.tolist(),
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )


def _add_suspended_aeroponic_carousel(
    world: mujoco.MjsBody,
    name: str,
    center_xy: tuple[float, float],
    radius: float = 1.38,
    rail_z: float = 3.25,
    n_columns: int = 5,
    rng: np.random.Generator | None = None,
) -> None:
  """Adds a Living with the Land circular overhead carousel track suspending white aeroponic columns."""
  cx, cy = center_xy
  # Circular overhead stainless carousel rail (16 segments) + radial hub spokes
  n_seg = 16
  for i in range(n_seg):
    a0 = 2.0 * math.pi * i / n_seg
    a1 = 2.0 * math.pi * (i + 1) / n_seg
    p0 = [cx + radius * math.cos(a0), cy + radius * math.sin(a0), rail_z]
    p1 = [cx + radius * math.cos(a1), cy + radius * math.sin(a1), rail_z]
    world.add_geom(
        name=f"{name}_rail_{i}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[*p0, *p1],
        size=[0.026],
        material="dome_node_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  # Central overhead suspension hub & 4 radial trusses + support columns outside the ring
  world.add_geom(
      name=f"{name}_hub",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, rail_z],
      size=[0.16, 0.05],
      material="dome_strut_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  for k in range(4):
    ang = k * (math.pi / 2.0) + math.pi / 4.0
    world.add_geom(
        name=f"{name}_spoke_{k}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[cx, cy, rail_z, cx + radius * math.cos(ang), cy + radius * math.sin(ang), rail_z],
        size=[0.018],
        material="dome_strut_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  # Vertical structural support mast in the center rising from a circular planter island!
  world.add_geom(
      name=f"{name}_center_mast",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.5 * rail_z],
      size=[0.045, 0.5 * rail_z],
      material="dome_strut_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Circular sandstone-curbed ground herb bed directly beneath the floating columns (Photo #5!)
  world.add_geom(
      name=f"{name}_ground_curb",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.11],
      size=[radius + 0.34, 0.11],
      material="sandstone_curb_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  world.add_geom(
      name=f"{name}_ground_soil",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.215],
      size=[radius + 0.22, 0.015],
      material="garden_soil_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Lush ground-level herbs & edible flowers circling the base bed
  for gi in range(10):
    gang = 2.0 * math.pi * gi / 10.0 + 0.2
    gr = 0.58 * radius if (gi % 2 == 0) else 0.92 * radius
    gx = cx + gr * math.cos(gang)
    gy = cy + gr * math.sin(gang)
    is_flower = (gi % 3 == 0)
    world.add_geom(
        name=f"{name}_bed_plant_{gi}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="flower_cluster_mesh" if is_flower else "lettuce_rack_mesh",
        material=(
            "marigold_orange_mat"
            if (is_flower and gi % 6 == 0)
            else ("flower_pink_mat" if is_flower else "lettuce_green_mat")
        ),
        pos=[gx, gy, 0.23],
        quat=_quat_z(gang),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )

  # Suspended floating white aeroponic grow columns hanging from overhead carousel trolleys!
  for ci in range(n_columns):
    ang = 2.0 * math.pi * ci / n_columns + 0.32
    tx = cx + radius * math.cos(ang)
    ty = cy + radius * math.sin(ang)
    col_top_z = rail_z - 0.30
    col_bot_z = 0.96
    col_mid_z = 0.5 * (col_top_z + col_bot_z)
    col_hh = 0.5 * (col_top_z - col_bot_z)
    # Trolley hanger cable
    world.add_geom(
        name=f"{name}_hang_{ci}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[tx, ty, rail_z, tx, ty, col_top_z],
        size=[0.014],
        material="dome_node_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Gleaming white floating vertical aeroponic column
    world.add_geom(
        name=f"{name}_col_{ci}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[tx, ty, col_mid_z],
        size=[0.115, col_hh],
        material="dome_strut_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Drip cap & bottom nutrient collector ring
    for end_z, tag in ((col_top_z, "top"), (col_bot_z, "bot")):
      world.add_geom(
          name=f"{name}_cap_{ci}_{tag}",
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[tx, ty, end_z],
          size=[0.132, 0.024],
          material="dome_node_mat",
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
    # Spiral emerald & Lollo Rosso lettuce rosettes erupting from aeroponic ports
    for ring in range(6):
      rz = col_bot_z + 0.18 + ring * 0.31
      for p in range(3):
        pang = p * (2.0 * math.pi / 3.0) + ring * 0.85
        lx = tx + 0.118 * math.cos(pang)
        ly = ty + 0.118 * math.sin(pang)
        out_axis = np.array([math.cos(pang), math.sin(pang), 0.65], dtype=np.float64)
        out_axis /= np.linalg.norm(out_axis)
        world.add_geom(
            name=f"{name}_leaf_{ci}_{ring}_{p}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="lettuce_aero_mesh",
            material="lettuce_red_mat" if ((ring + ci) % 4 == 2) else "lettuce_green_mat",
            pos=[lx, ly, rz],
            zaxis=out_axis.tolist(),
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )


def _add_hydroponic_showcase_monolith(
    world: mujoco.MjsBody,
    name: str,
    xy: tuple[float, float],
    yaw_rad: float,
) -> None:
  """Adds a sleek glossy white EPCOT vertical hydroponic display kiosk (Photo #3!)."""
  b = world.add_body(name=name, pos=[xy[0], xy[1], 0.0], quat=_quat_z(yaw_rad))
  # Sleek white architectural monolith frame (base pedestal + header + 2 side pillars)
  b.add_geom(
      name=f"{name}_base",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.19],
      size=[0.48, 0.19, 0.19],
      material="dome_strut_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  b.add_geom(
      name=f"{name}_top",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 2.08],
      size=[0.48, 0.17, 0.09],
      material="dome_strut_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  for sgn, tag in ((-1.0, "l"), (1.0, "r")):
    b.add_geom(
        name=f"{name}_pillar_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sgn * 0.43, 0.0, 1.14],
        size=[0.055, 0.16, 0.88],
        material="dome_strut_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Interior cool-white glowing grow light bar
    b.add_geom(
        name=f"{name}_led_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sgn * 0.365, 0.0, 1.18],
        size=[0.012, 0.035, 0.78],
        material="led_white_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  # 3 vertical nutrient columns carrying vibrant emerald & purple-red sculpted lettuce towers
  for col_i, (lx, mat_n) in enumerate((
      (-0.22, "lettuce_red_mat"),
      (0.0, "lettuce_green_mat"),
      (0.22, "lettuce_green_mat"),
  )):
    b.add_geom(
        name=f"{name}_tube_{col_i}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[lx, 0.0, 1.18],
        size=[0.022, 0.82],
        material="dome_node_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    for rz_i in range(6):
      rz = 0.52 + rz_i * 0.26
      for side_y in (-0.045, 0.045):
        b.add_geom(
            name=f"{name}_pod_{col_i}_{rz_i}_{'f' if side_y < 0 else 'b'}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="lettuce_aero_mesh",
            material=mat_n,
            pos=[lx, side_y, rz],
            zaxis=[0.0, -1.0 if side_y < 0 else 1.0, 0.42],
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )


def _add_tropical_palm_tree(
    world: mujoco.MjsBody,
    name: str,
    xy: tuple[float, float],
    height: float = 4.2,
    lean_xy: tuple[float, float] = (0.18, -0.14),
    yaw_offset: float = 0.0,
) -> None:
  """Adds a majestic sunlit conservatory palm tree with curving bark trunk & arched pinnate fronds."""
  cx, cy = xy
  # Slightly curved segmented fibrous bark trunk
  n_seg = 5
  prev = np.array([cx, cy, 0.0])
  for s in range(1, n_seg + 1):
    t = s / float(n_seg)
    nxt = np.array([
        cx + lean_xy[0] * (t * t),
        cy + lean_xy[1] * (t * t),
        height * t,
    ])
    rad = 0.145 * (1.0 - 0.38 * t)
    world.add_geom(
        name=f"{name}_trunk_{s}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[*prev.tolist(), *nxt.tolist()],
        size=[rad],
        material="wood_bark_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    prev = nxt

  # Crown of 8 sweeping sculpted pinnate tropical palm fronds arching outward!
  crown = prev
  for fi in range(8):
    ang = yaw_offset + fi * (2.0 * math.pi / 8.0)
    # Alternate slightly higher inner fronds and gracefully arching outer fronds
    pitch_z = 0.28 if (fi % 2 == 0) else 0.05
    ca, sa = math.cos(ang), math.sin(ang)
    # Build orthonormal frame: local +X points outward & slightly up along frond arch
    x_dir = np.array([ca, sa, pitch_z], dtype=np.float64)
    x_dir /= np.linalg.norm(x_dir)
    y_dir = np.array([-sa, ca, 0.0], dtype=np.float64)
    z_dir = np.cross(x_dir, y_dir)
    z_dir /= np.linalg.norm(z_dir)
    world.add_geom(
        name=f"{name}_frond_{fi}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="tropical_palm_frond_mesh",
        material="palm_frond_mat",
        pos=crown.tolist(),
        xyaxes=[*x_dir.tolist(), *y_dir.tolist()],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _add_fruiting_citrus_tree(
    world: mujoco.MjsBody,
    name: str,
    xy: tuple[float, float],
    height: float = 2.45,
    yaw_offset: float = 0.0,
) -> None:
  """Adds a dwarf fruiting conservatory citrus tree with leafy canopy clumps & bright Valencia oranges."""
  cx, cy = xy
  trunk_top = height * 0.56
  world.add_geom(
      name=f"{name}_trunk",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[cx, cy, 0.0, cx, cy, trunk_top],
      size=[0.075],
      material="wood_bark_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # 4 leafy sculpted canopy clusters (zero spherical blobs!)
  clump_offsets = [
      (0.0, 0.0, height * 0.84, 0.0),
      (0.32, 0.16, height * 0.68, 1.1),
      (-0.30, 0.20, height * 0.70, 2.3),
      (0.05, -0.32, height * 0.66, 3.8),
  ]
  for ci, (dx, dy, dz, cyaw) in enumerate(clump_offsets):
    world.add_geom(
        name=f"{name}_canopy_{ci}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="citrus_canopy_mesh",
        material="vine_leaf_mat" if ci % 2 == 0 else "palm_frond_mat",
        pos=[cx + dx, cy + dy, dz],
        quat=_quat_z(yaw_offset + cyaw),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  # 6 bright Valencia oranges & Meyer lemons nestled visibly among the sunlit branches!
  for oi in range(6):
    ang = yaw_offset + oi * (2.0 * math.pi / 6.0) + 0.35
    r_o = 0.44 + 0.08 * (oi % 2)
    oz = height * 0.64 + 0.16 * ((oi % 3) - 0.5)
    is_lemon = (oi % 3 == 2)
    world.add_geom(
        name=f"{name}_orange_{oi}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="sr_food_produce_lemon_a01_p0_mesh" if is_lemon else "citrus_fruit_mesh",
        material="sr_food_produce_lemon_a01_p0_mat" if is_lemon else "citrus_orange_mat",
        pos=[cx + r_o * math.cos(ang), cy + r_o * math.sin(ang), oz],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _add_monstera_grove(
    world: mujoco.MjsBody,
    name: str,
    xy: tuple[float, float],
    n_leaves: int = 6,
    base_z: float = 0.18,
    yaw_offset: float = 0.0,
) -> None:
  """Adds a lush radial fan of glossy tropical monstera/banana broad-leaves."""
  cx, cy = xy
  for li in range(n_leaves):
    ang = yaw_offset + li * (2.0 * math.pi / n_leaves)
    ca, sa = math.cos(ang), math.sin(ang)
    elev = 0.48 + 0.25 * (li % 2)
    x_dir = np.array([ca, sa, elev], dtype=np.float64)
    x_dir /= np.linalg.norm(x_dir)
    y_dir = np.array([-sa, ca, 0.0], dtype=np.float64)
    world.add_geom(
        name=f"{name}_leaf_{li}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="monstera_leaf_mesh",
        material="palm_frond_mat" if li % 2 == 0 else "vine_leaf_mat",
        pos=[cx + 0.08 * ca, cy + 0.08 * sa, base_z + 0.06 * (li % 2)],
        xyaxes=[*x_dir.tolist(), *y_dir.tolist()],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _add_edible_flower_bed(
    world: mujoco.MjsBody,
    name: str,
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    yaw_rad: float = 0.0,
    with_sign: bool = True,
) -> None:
  """Adds a warm stone-curbed Living with the Land edible marigold & pink flower garden bed."""
  b = world.add_body(name=name, pos=[center_xy[0], center_xy[1], 0.0], quat=_quat_z(yaw_rad))
  hx, hy = 0.5 * size_xy[0], 0.5 * size_xy[1]
  # Sandstone planter curb + rich dark organic mulch bed
  b.add_geom(
      name=f"{name}_curb",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.10],
      size=[hx + 0.07, hy + 0.07, 0.10],
      material="sandstone_curb_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  b.add_geom(
      name=f"{name}_soil",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.205],
      size=[hx, hy, 0.012],
      material="garden_soil_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Dense sunlit mosaic of fiery marigold-orange blossoms, pink blooms & emerald foliage!
  nx = max(3, int(round(size_xy[0] / 0.34)))
  ny = max(2, int(round(size_xy[1] / 0.32)))
  xs = np.linspace(-hx + 0.16, hx - 0.16, nx)
  ys = np.linspace(-hy + 0.14, hy - 0.14, ny)
  for ix, px in enumerate(xs):
    for iy, py in enumerate(ys):
      idx = ix * ny + iy
      jx = 0.04 * math.sin(idx * 2.1)
      jy = 0.04 * math.cos(idx * 1.7)
      # Lush leafy base rosette + colorful marigold/pink blossom crown!
      b.add_geom(
          name=f"{name}_fol_{ix}_{iy}",
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname="lettuce_mid_mesh",
          material="vine_leaf_mat" if (idx % 2 == 0) else "lettuce_green_mat",
          pos=[float(px) + jx, float(py) + jy, 0.215],
          quat=_quat_z(idx * 1.1),
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
      if idx % 4 != 3:
        b.add_geom(
            name=f"{name}_flw_{ix}_{iy}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="flower_cluster_mesh",
            material="marigold_orange_mat" if (idx % 3 != 0) else "flower_pink_mat",
            pos=[float(px) + jx, float(py) + jy, 0.255],
            quat=_quat_z(idx * 0.7),
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
  if with_sign:
    # EPCOT-style angled cream & terracotta botanical exhibit plaque (Photo #2 & #4!)
    b.add_geom(
        name=f"{name}_sign_post",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[hx - 0.12, -hy - 0.05, 0.30],
        size=[0.018, 0.30],
        rgba=[0.18, 0.38, 0.32, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    b.add_geom(
        name=f"{name}_sign_board",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[hx - 0.12, -hy - 0.05, 0.62],
        quat=[0.9239, 0.3827, 0.0, 0.0],
        size=[0.22, 0.14, 0.010],
        rgba=[0.96, 0.94, 0.88, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    b.add_geom(
        name=f"{name}_sign_stripe",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[hx - 0.12, -hy - 0.06, 0.64],
        quat=[0.9239, 0.3827, 0.0, 0.0],
        size=[0.20, 0.025, 0.011],
        rgba=[0.84, 0.36, 0.14, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )


def _add_living_vine_arch(
    world: mujoco.MjsBody,
    name: str,
    center_xy: tuple[float, float],
    yaw_rad: float = 0.0,
) -> None:
  """Adds an iconic Living with the Land sculpted flowering vine trellis arch (Photo #4!)."""
  b = world.add_body(name=name, pos=[center_xy[0], center_xy[1], 0.0], quat=_quat_z(yaw_rad))
  # Twin planter bases + parabolic steel trellis arch
  for sgn, tag in ((-1.0, "l"), (1.0, "r")):
    b.add_geom(
        name=f"{name}_pot_{tag}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, sgn * 0.85, 0.18],
        size=[0.26, 0.18],
        material="sandstone_curb_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  n_arc = 14
  pts = []
  for i in range(n_arc + 1):
    th = math.pi * (i / float(n_arc))
    py = 0.85 * math.cos(th)
    pz = 0.34 + 1.88 * math.sin(th)
    pts.append([0.0, py, pz])
  for i in range(n_arc):
    b.add_geom(
        name=f"{name}_arch_{i}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[*pts[i], *pts[i + 1]],
        size=[0.026],
        material="dome_node_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Lush sculpted vine foliage & bright pink conservatory blossoms hugging the arch!
    mid = [0.5 * (pts[i][k] + pts[i + 1][k]) for k in range(3)]
    for side_x in (-0.10, 0.10):
      b.add_geom(
          name=f"{name}_vine_leaf_{i}_{'p' if side_x > 0 else 'n'}",
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname="citrus_canopy_mesh",
          material="vine_leaf_mat" if i % 2 == 0 else "palm_frond_mat",
          pos=[side_x, mid[1], mid[2]],
          quat=_quat_z(i * 0.9 + (0.0 if side_x > 0 else 3.14)),
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
    if i % 2 == 1:
      b.add_geom(
          name=f"{name}_bloom_{i}",
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname="flower_cluster_mesh",
          material="flower_pink_mat",
          pos=[0.18 if (i % 4 == 1) else -0.18, mid[1], mid[2] + 0.05],
          quat=_quat_z(i * 1.2),
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )


def _add_hollow_tray(
    world: mujoco.MjsBody,
    name: str,
    pos: list[float],
    size_xy: tuple[float, float] = (0.21, 0.15),
    height: float = 0.028,
    wall_t: float = 0.008,
    mass: float = 0.30,
    rgba: tuple[float, float, float, float] = (0.20, 0.24, 0.28, 1.0),
) -> mujoco.MjsBody:
  """Adds a movable freejoint hollow propagation or hydroponic tray."""
  b = world.add_body(name=name, pos=pos)
  b.add_freejoint(name=f"{name}_fj")
  hx, hy = 0.5 * size_xy[0], 0.5 * size_xy[1]
  base_h = 0.008
  # Bottom plate (mass distributed across bottom + walls)
  b.add_geom(
      name=f"{name}_bottom",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.5 * base_h],
      size=[hx, hy, 0.5 * base_h],
      rgba=list(rgba),
      mass=mass * 0.55,
      friction=[0.75, 0.02, 0.004],
      condim=4,
      contype=1,
      conaffinity=3,
  )
  wall_m = mass * 0.45 / 4.0
  for sgn, tag in ((1.0, "px"), (-1.0, "nx")):
    b.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sgn * (hx - 0.5 * wall_t), 0.0, base_h + 0.5 * (height - base_h)],
        size=[0.5 * wall_t, hy, 0.5 * (height - base_h)],
        rgba=list(rgba),
        mass=wall_m,
        friction=[1.1, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
  for sgn, tag in ((1.0, "py"), (-1.0, "ny")):
    b.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, sgn * (hy - 0.5 * wall_t), base_h + 0.5 * (height - base_h)],
        size=[hx - wall_t, 0.5 * wall_t, 0.5 * (height - base_h)],
        rgba=list(rgba),
        mass=wall_m,
        friction=[1.1, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
  return b


def _add_hinged_clamshell(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    open_angle: float = 2.05,
    crop_label: str = "tomato",
) -> None:
  """Adds a translucent PET clamshell with a real hinged lid (no weld cheats)."""
  world = spec.worldbody
  b = world.add_body(name=name, pos=pos)
  b.add_freejoint(name=f"{name}_fj")
  # 78mm X-width fits cleanly inside YAM Pro's 92mm jaw opening for palletizing!
  hx, hy, h = 0.039, 0.056, 0.040
  wt = 0.005
  tint = (
      [0.82, 0.94, 0.98, 0.52]
      if crop_label == "tomato"
      else [0.96, 0.88, 0.94, 0.52]
  )
  # Base plate
  b.add_geom(
      name=f"{name}_base",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0, 0.003],
      size=[hx, hy, 0.003],
      rgba=tint,
      mass=0.055,
      friction=[0.85, 0.02, 0.004],
      condim=4,
      contype=1,
      conaffinity=3,
  )
  for sgn, tag in ((1.0, "px"), (-1.0, "nx")):
    b.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sgn * (hx - 0.5 * wt), 0, 0.006 + 0.5 * (h - 0.006)],
        size=[0.5 * wt, hy, 0.5 * (h - 0.006)],
        rgba=tint,
        mass=0.012,
        friction=[1.2, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
  for sgn, tag in ((1.0, "py"), (-1.0, "ny")):
    b.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, sgn * (hy - 0.5 * wt), 0.006 + 0.5 * (h - 0.006)],
        size=[hx - wt, 0.5 * wt, 0.5 * (h - 0.006)],
        rgba=tint,
        mass=0.012,
        friction=[1.2, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
  # Color-coded rim label strip so vision/users distinguish tomato vs strawberry pack
  lbl_rgba = [0.88, 0.22, 0.16, 1.0] if crop_label == "tomato" else [0.92, 0.18, 0.45, 1.0]
  b.add_geom(
      name=f"{name}_label",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, -hy + 0.002, 0.022],
      size=[0.040, 0.002, 0.010],
      rgba=lbl_rgba,
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Hinged lid along -Y edge (0 = closed flat over +Y, ~2.20 rad = stably resting open)
  lid = b.add_body(name=f"{name}_lid", pos=[0, -hy, h])
  lid.add_joint(
      name=f"{name}_lid_hinge",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[1, 0, 0],
      range=[-0.02, 2.40],
      damping=0.04,
      frictionloss=0.08,
      armature=0.002,
      ref=0.0,
  )
  # Lid panel extends along +Y from the hinge at -Y
  lid.add_geom(
      name=f"{name}_lid_panel",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, hy, 0.004],
      size=[hx, hy, 0.004],
      rgba=[tint[0], tint[1], tint[2], 0.48],
      mass=0.028,
      friction=[0.9, 0.01, 0.002],
      condim=4,
      contype=1,
      conaffinity=3,
  )
  # Small front clasp tab on the +Y edge of the lid
  lid.add_geom(
      name=f"{name}_lid_tab",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 2.0 * hy + 0.006, 0.004],
      size=[0.026, 0.007, 0.005],
      rgba=[0.95, 0.97, 1.0, 0.78],
      mass=0.004,
      contype=1,
      conaffinity=3,
  )
  spec.add_exclude(bodyname1=name, bodyname2=f"{name}_lid")


def _add_shipping_crate(
    world: mujoco.MjsBody,
    name: str,
    pos: list[float],
    size_xy: tuple[float, float] = (0.34, 0.24),
    height: float = 0.13,
    mass: float = 0.85,
    rgba: tuple[float, float, float, float] = (0.14, 0.36, 0.58, 1.0),
) -> None:
  """Adds a hollow vented SimReady shipping crate with high-friction side grasp walls."""
  b = world.add_body(name=name, pos=pos)
  b.add_freejoint(name=f"{name}_fj")
  # Authentic NVIDIA SimReady vented crate visual shell riding cleanly on the physical collider!
  b.add_geom(
      name=f"{name}_sr_vis",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname="sr_dynamic_crate_blue_mesh",
      material="sr_crate_blue_a01_p0_mat",
      pos=[0.0, 0.0, 0.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  hx, hy = 0.5 * size_xy[0], 0.5 * size_xy[1]
  wt = 0.012
  b.add_geom(
      name=f"{name}_bottom",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0, 0.006],
      size=[hx, hy, 0.006],
      rgba=[rgba[0], rgba[1], rgba[2], 0.35],
      mass=mass * 0.48,
      friction=[0.75, 0.02, 0.004],
      condim=4,
      group=3,
      contype=1,
      conaffinity=3,
  )
  wm = mass * 0.52 / 4.0
  for sgn, tag in ((1.0, "px"), (-1.0, "nx")):
    b.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sgn * (hx - 0.5 * wt), 0, 0.012 + 0.5 * (height - 0.012)],
        size=[0.5 * wt, hy, 0.5 * (height - 0.012)],
        rgba=[rgba[0], rgba[1], rgba[2], 0.35],
        mass=wm,
        friction=[1.5, 0.04, 0.01],
        condim=4,
        group=3,
        contype=1,
        conaffinity=3,
    )
    # Top lip rim flange on +/-X sides for secure humanoid palm lift!
    b.add_geom(
        name=f"{name}_lip_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sgn * (hx + 0.008), 0, height - 0.008],
        size=[0.010, hy * 0.85, 0.008],
        rgba=[0.22, 0.48, 0.72, 0.35],
        mass=0.02,
        friction=[1.5, 0.04, 0.01],
        condim=4,
        group=3,
        contype=1,
        conaffinity=3,
    )
  for sgn, tag in ((1.0, "py"), (-1.0, "ny")):
    b.add_geom(
        name=f"{name}_w_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, sgn * (hy - 0.5 * wt), 0.012 + 0.5 * (height - 0.012)],
        size=[hx - wt, 0.5 * wt, 0.5 * (height - 0.012)],
        rgba=[rgba[0], rgba[1], rgba[2], 0.35],
        mass=wm,
        friction=[1.5, 0.04, 0.01],
        condim=4,
        group=3,
        contype=1,
        conaffinity=3,
    )


def _add_compliant_vine_with_calyx(
    spec: mujoco.MjSpec,
    vine_name: str,
    anchor_pos: list[float],
    stem_len: float,
    payload_kind: str,  # "tomato" | "strawberry" | "damaged_leaf"
    item_name: str,
    is_ripe: bool = True,
    with_flower: bool = False,
) -> dict[str, Any]:
  """Creates a swaying 2-DOF compliant vine stem with a breakaway spring calyx.

  Zero weld constraints: the fruit or damaged leaf is an independent freejoint
  body whose stem-neck knob sits inside two spring-hinged calyx prongs.
  Gravity is supported stably, while a gentle robot pull (~2.0-2.5 N) flexes
  the calyx open and releases the item cleanly.
  """
  world = spec.worldbody
  # Upper compliant stem segment hanging from overhead trellis
  s1 = world.add_body(name=f"{vine_name}_stem", pos=anchor_pos)
  s1.add_joint(
      name=f"{vine_name}_sway_x",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[1, 0, 0],
      stiffness=0.45,
      damping=0.05,
      range=[-0.55, 0.55],
  )
  s1.add_joint(
      name=f"{vine_name}_sway_y",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[0, 1, 0],
      stiffness=0.45,
      damping=0.05,
      range=[-0.55, 0.55],
  )
  # Vine main stalk (collidable so FR3 Left can physically stabilize it!)
  s1.add_geom(
      name=f"{vine_name}_stalk",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[0, 0, 0, 0, 0, -stem_len],
      size=[0.008],
      rgba=[0.16, 0.48, 0.16, 1.0],
      mass=0.022,
      friction=[1.1, 0.02, 0.004],
      condim=4,
      contype=1,
      conaffinity=1,
  )
  # Sculpted compound serrated green vine foliage leaflets along the vine
  for li, (lz, yaw) in enumerate(
      ((-stem_len * 0.28, 0.4), (-stem_len * 0.48, 2.5), (-stem_len * 0.66, -1.3))
  ):
    s1.add_geom(
        name=f"{vine_name}_foliage_{li}",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="vine_leaf_mesh",
        material="vine_leaf_mat",
        pos=[0.0, 0.0, lz],
        quat=_quat_z(yaw),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  flower_site_name = None
  if with_flower:
    # Sculpted 5-petal star-shaped yellow tomato blossom cluster with stamen cone
    flower_site_name = f"{vine_name}_flower_site"
    fpos = [0.036, 0.022, -stem_len * 0.52]
    s1.add_geom(
        name=f"{vine_name}_flower_petals",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="blossom_flower_mesh",
        material="blossom_mat",
        pos=fpos,
        zaxis=[0.4, -0.8, 0.4],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    s1.add_geom(
        name=f"{vine_name}_flower_center",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        pos=[fpos[0] + 0.004, fpos[1] - 0.006, fpos[2] + 0.002],
        size=[0.004, 0.005],
        rgba=[1.0, 0.94, 0.32, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    s1.add_site(
        name=flower_site_name,
        pos=fpos,
        size=[0.016],
        rgba=[1.0, 0.9, 0.1, 0.35],
        group=4,
    )

  # Lower calyx hub with spring-loaded breakaway prongs (contype=4, conaffinity=4)
  calyx = s1.add_body(name=f"{vine_name}_calyx", pos=[0, 0, -stem_len])
  calyx.add_joint(
      name=f"{vine_name}_calyx_flex",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[1, 0, 0],
      stiffness=0.50,
      damping=0.04,
      range=[-0.6, 0.6],
  )
  calyx.add_geom(
      name=f"{vine_name}_calyx_cap",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=[0.012, 0.006],
      rgba=[0.18, 0.52, 0.16, 1.0],
      mass=0.008,
      contype=0,
      conaffinity=0,
      group=2,
  )
  # Zero-penetration 4-petal radial breakaway calyx (holds 72g tomatoes indefinitely,
  # flexes cleanly open under a gentle 3-4.5N downward robot pull!)
  for side, dx, dy, ax in (
      ("py", 0.0, 1.0, [1, 0, 0]),
      ("ny", 0.0, -1.0, [1, 0, 0]),
      ("px", 1.0, 0.0, [0, 1, 0]),
      ("nx", -1.0, 0.0, [0, 1, 0]),
  ):
    prong = calyx.add_body(
        name=f"{vine_name}_prong_{side}", pos=[dx * 0.016, dy * 0.016, -0.003]
    )
    prong.add_joint(
        name=f"{vine_name}_prong_j_{side}",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=ax,
        stiffness=0.42,
        damping=0.035,
        springref=0.0,
        # The prongs weigh 2.5 g: without armature their tiny inertia makes the knob contact chatter
        # and the fruit shakes itself out of the calyx within a second on some platforms.
        armature=2e-5,
        range=[-0.85, 0.85],
    )
    prong.add_geom(
        name=f"{vine_name}_prong_g_{side}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, -dx * 0.009, -dy * 0.009, -0.018],
        size=[0.0035],
        rgba=[0.20, 0.55, 0.18, 1.0],
        mass=0.0025,
        friction=[0.95, 0.015, 0.003],
        contype=4,
        conaffinity=4,
    )

  # Freejoint hanging fruit or damaged leaf clasped cleanly above the inward calyx lips
  item_z = anchor_pos[2] - stem_len - 0.007
  item = world.add_body(
      name=item_name, pos=[anchor_pos[0], anchor_pos[1], item_z]
  )
  item.add_freejoint(name=f"{item_name}_fj")
  # 18mm diameter top neck knob sits cleanly above the 7mm throat (zero initial overlap!)
  item.add_geom(
      name=f"{item_name}_knob",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      pos=[0, 0, 0.0],
      size=[0.009],
      rgba=[0.20, 0.50, 0.18, 1.0],
      mass=0.004,
      friction=[0.95, 0.015, 0.003],
      contype=4,
      conaffinity=4,
  )

  if payload_kind == "tomato":
    tmat = "tomato_ripe_mat" if is_ripe else "tomato_unripe_mat"
    # Visual sculpted ribbed tomato + 5-point leafy calyx star (group=2, zero mass)
    item.add_geom(
        name=f"{item_name}_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="tomato_body_mesh",
        material=tmat,
        pos=[0, 0, -0.032],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    item.add_geom(
        name=f"{item_name}_calyx_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="tomato_calyx_mesh",
        material="vine_leaf_mat",
        pos=[0, 0, -0.032],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Physical collider (group=3, hidden by default, carries real mass & rolling friction)
    item.add_geom(
        name=f"{item_name}_body",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0, 0, -0.032],
        size=[0.027, 0.027, 0.024],
        rgba=[0.90, 0.20, 0.15, 0.45],
        mass=0.072,
        friction=[1.15, 0.02, 0.025],
        solref=[0.016, 1.0],
        condim=6,
        group=3,
        contype=1,
        conaffinity=3,
    )
    bruise_n = 12.0
  elif payload_kind == "strawberry":
    smat = "strawberry_ripe_mat" if is_ripe else "strawberry_unripe_mat"
    item.add_geom(
        name=f"{item_name}_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="strawberry_body_mesh",
        material=smat,
        pos=[0, 0, -0.028],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    item.add_geom(
        name=f"{item_name}_calyx_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="strawberry_calyx_mesh",
        material="vine_leaf_mat",
        pos=[0, 0, -0.024],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    item.add_geom(
        name=f"{item_name}_body",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0, 0, -0.028],
        size=[0.020, 0.020, 0.024],
        rgba=[0.88, 0.15, 0.25, 0.45],
        mass=0.032,
        friction=[1.15, 0.02, 0.025],
        solref=[0.016, 1.0],
        condim=6,
        group=3,
        contype=1,
        conaffinity=3,
    )
    bruise_n = 8.0
  else:  # damaged_leaf (sculpted yellowing/chlorotic compound vine leaf to prune!)
    item.add_geom(
        name=f"{item_name}_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="damaged_leaf_mesh",
        material="damaged_leaf_mat",
        pos=[0, 0, -0.022],
        quat=_quat_z(0.5),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    item.add_geom(
        name=f"{item_name}_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, 0, -0.028],
        size=[0.028, 0.018, 0.008],
        rgba=[0.84, 0.70, 0.16, 0.45],
        mass=0.018,
        friction=[1.0, 0.02, 0.004],
        condim=4,
        group=3,
        contype=1,
        conaffinity=3,
    )
    bruise_n = 15.0

  return {
      "name": item_name,
      "vine_name": vine_name,
      "stem_body": f"{vine_name}_stem",
      "kind": payload_kind,
      "is_ripe": is_ripe,
      "anchor_pos": list(anchor_pos),
      "stem_len": stem_len,
      "flower_site": flower_site_name,
      "bruise_limit_n": bruise_n,
  }


def _fix_robotiq_mount_inertia(g: mujoco.MjSpec) -> None:
  """Gives the 2F-85 coupling flange its real inertia.

  `base_mount` has no <inertial> in Menagerie, so its mass comes from its mesh. The web-optimised
  mesh uses shell inertia (density x surface area), which turned the 150 g flange into a 27 kg
  wrist payload: FR3 arms saturated their 87 Nm joints and sagged ~0.3 m off every IK target.
  """
  bm = g.body("base_mount")
  if bm is not None:
    bm.explicitinertial = True
    bm.mass = 0.15
    bm.ipos = [-0.00036, 9e-05, -6e-05]
    bm.inertia = [0.000102, 5.36e-05, 5.22e-05]


def _attach_fr3_duo_with_grippers(
    parent: mujoco.MjSpec,
    prefix: str,
    pos: list[float],
    yaw_rad: float,
    head_cam_name: str,
    wrist_l_cam: str,
    wrist_r_cam: str,
) -> None:
  """Attaches an FR3 Duo spine + 2x Robotiq 2F-85 + head & wrist cameras."""
  fr3 = mujoco.MjSpec.from_file(
      os.path.join(MENAGERIE_ROOT, "franka_fr3_duo/fr3_duo_with_spine.xml")
  )
  _clean_subspec(fr3)
  _apply_robot_mesh_opt(fr3, "franka_fr3_duo")
  # Match parent solver options to silence attach conflicts
  fr3.option.cone = parent.option.cone
  fr3.option.impratio = parent.option.impratio

  # Attach Robotiq 2F-85 grippers to left & right attachment sites
  for side in ("left", "right"):
    g = mujoco.MjSpec.from_file(
        os.path.join(MENAGERIE_ROOT, "robotiq_2f85/2f85.xml")
    )
    _clean_subspec(g)
    _apply_robot_mesh_opt(g, "robotiq_2f85")
    _fix_robotiq_mount_inertia(g)
    g.option.cone = parent.option.cone
    g.option.impratio = parent.option.impratio
    site = fr3.site(f"{side}_attachment_site")
    fr3.attach(g, site=site, prefix=f"{side}_gripper_")

    # Attach wrist camera on link7 looking along the gripper approach axis
    link7 = fr3.body(f"{side}_fr3v2_link7")
    wcam = wrist_l_cam if side == "left" else wrist_r_cam
    link7.add_camera(
        name=wcam,
        pos=[0.06, 0.0, 0.14],
        quat=[0.122788, 0.696364, 0.696364, 0.122788],
        fovy=62.0,
    )

  # Overhead head camera on head_link looking forward/down onto the fruiting bench
  head = fr3.body("head_link")
  head.add_camera(
      name=head_cam_name,
      pos=[0.07, 0.0, 0.24],
      quat=[0.643441, 0.293230, -0.293230, -0.643441],
      fovy=78.0,
  )

  frame = parent.worldbody.add_frame(pos=pos, quat=_quat_z(yaw_rad))
  parent.attach(fr3, frame=frame, prefix=prefix)


def _attach_g1_humanoid(
    parent: mujoco.MjSpec,
    prefix: str,
    init_xy: tuple[float, float],
    init_yaw: float,
    accent_rgba: tuple[float, float, float, float],
) -> None:
  """Attaches a Unitree G1 humanoid with planar locomotion base + friction palms.

  Low-level bipedal balance is modeled via actuated planar pelvis DOFs
  (base_x, base_y, base_yaw) while legs execute synchronized walking gaits and
  both 7-DOF arms physically grasp, lift, carry, and set down crates/trays
  strictly through rigid-body palm contact friction (zero welds).
  """
  g1 = mujoco.MjSpec.from_file(
      os.path.join(MENAGERIE_ROOT, "unitree_g1/g1.xml")
  )
  _clean_subspec(g1)
  _apply_robot_mesh_opt(g1, "unitree_g1")
  g1.option.cone = parent.option.cone
  g1.option.impratio = parent.option.impratio

  pelvis = g1.worldbody.first_body()
  for j in list(pelvis.joints):
    if j.type == mujoco.mjtJoint.mjJNT_FREE:
      g1.delete(j)
  pelvis.pos = [0.0, 0.0, 0.793]

  # Planar locomotion actuators (world X/Y + yaw) with low-stiction foot soles
  for g in g1.geoms:
    if g.parent is not None and "ankle" in g.parent.name:
      g.friction = [0.08, 0.002, 0.001]
      g.contype = 0
      g.conaffinity = 0
  for jn, ax, rng, kp in (
      ("base_x", [1, 0, 0], [-5.2, 5.2], 4200.0),
      ("base_y", [0, 1, 0], [-3.0, 3.0], 4200.0),
  ):
    pelvis.add_joint(
        name=jn,
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=ax,
        range=rng,
        damping=120.0,
    )
    act = g1.add_actuator(
        name=jn, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    act.set_to_position(kp=kp, dampratio=1.0)
    act.ctrllimited = True
    act.ctrlrange = rng

  pelvis.add_joint(
      name="base_yaw",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[0, 0, 1],
      range=[-6.283, 6.283],
      damping=40.0,
  )
  act_yaw = g1.add_actuator(
      name="base_yaw", target="base_yaw", trntype=mujoco.mjtTrn.mjTRN_JOINT
  )
  act_yaw.set_to_position(kp=1400.0, dampratio=1.0)
  act_yaw.ctrllimited = True
  act_yaw.ctrlrange = [-6.283, 6.283]

  # High-friction palm grip pads + padded agricultural carry cradle ledges (zero weld cheats!)
  for side, sgn in (("left", 1.0), ("right", -1.0)):
    hand = g1.body(f"{side}_wrist_yaw_link")
    if hand is not None:
      hand.add_geom(
          name=f"{side}_grip_pad",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.095, -sgn * 0.012, 0.0],
          size=[0.075, 0.016, 0.044],
          rgba=list(accent_rgba),
          mass=0.04,
          friction=[2.4, 0.08, 0.02],
          condim=4,
          contype=1,
          conaffinity=3,
      )
      # Bottom support fork tongue + small front retain nub (pure physical cradling!)
      hand.add_geom(
          name=f"{side}_palm_ledge",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.095, -sgn * 0.045, -0.042],
          size=[0.075, 0.036, 0.008],
          rgba=list(accent_rgba),
          mass=0.025,
          friction=[2.4, 0.08, 0.02],
          condim=4,
          contype=1,
          conaffinity=3,
      )
      hand.add_geom(
          name=f"{side}_palm_tip_stop",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.168, -sgn * 0.038, -0.016],
          size=[0.008, 0.028, 0.028],
          rgba=list(accent_rgba),
          mass=0.01,
          friction=[2.0, 0.05, 0.01],
          condim=4,
          contype=1,
          conaffinity=3,
      )
      hand.add_site(
          name=f"{side}_palm_site",
          pos=[0.095, -sgn * 0.022, 0.0],
          size=[0.015],
          rgba=[0.2, 0.9, 0.4, 0.3],
          group=4,
      )

  # High-visibility safety vest accent badge on torso
  torso = g1.body("torso_link")
  if torso is not None:
    torso.add_geom(
        name="vest_badge",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.085, 0.0, 0.24],
        size=[0.012, 0.075, 0.045],
        rgba=list(accent_rgba),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )

  frame = parent.worldbody.add_frame(pos=[init_xy[0], init_xy[1], 0.0], quat=_quat_z(init_yaw))
  parent.attach(g1, frame=frame, prefix=prefix)


def _add_robot_pedestal(
    world: mujoco.MjsBody,
    name: str,
    xy: tuple[float, float],
    top_z: float,
    radius: float = 0.125,
) -> None:
  """Adds a serious brushed-steel & pearl-white industrial floor pedestal for a Panda or UR5e."""
  cx, cy = xy
  # Heavy steel anchor flange plate on the conservatory floor
  world.add_geom(
      name=f"{name}_flange",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.018],
      size=[radius + 0.055, 0.018],
      material="dome_node_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Sleek architectural pearl-white column housing
  world.add_geom(
      name=f"{name}_column",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, 0.5 * top_z],
      size=[radius, 0.5 * top_z],
      material="dome_strut_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Machined brushed-steel ISO robot mounting plate
  world.add_geom(
      name=f"{name}_top_plate",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[cx, cy, top_z - 0.014],
      size=[radius + 0.02, 0.014],
      material="dome_node_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )


def _attach_panda(
    parent: mujoco.MjSpec,
    prefix: str,
    pos: list[float],
    yaw_rad: float,
) -> None:
  """Attaches an official 7-DOF Franka Emika Panda + parallel Franka Hand on an industrial pedestal."""
  sub = mujoco.MjSpec.from_file(
      os.path.join(MENAGERIE_ROOT, "franka_emika_panda/panda.xml")
  )
  _clean_subspec(sub)
  _apply_robot_mesh_opt(sub, "franka_emika_panda")
  sub.option.timestep = parent.option.timestep
  sub.option.iterations = parent.option.iterations
  sub.option.ls_iterations = parent.option.ls_iterations
  sub.option.cone = parent.option.cone
  sub.option.impratio = parent.option.impratio

  # Boost fingertip grip friction & add exact grasp_site midway between closed fingertips
  hand = sub.body("hand")
  if hand is not None:
    hand.add_site(
        name="grasp_site",
        pos=[0.0, 0.0, 0.103],
        size=[0.012],
        rgba=[0.18, 0.88, 0.45, 0.35],
        group=4,
    )
  for g in sub.geoms:
    if g.parent is not None and "finger" in g.parent.name and g.contype != 0:
      g.friction = [1.8, 0.04, 0.01]
      g.condim = 4
      g.conaffinity = 3

  _add_robot_pedestal(parent.worldbody, f"{prefix}pedestal", (pos[0], pos[1]), top_z=pos[2])
  frame = parent.worldbody.add_frame(pos=pos, quat=_quat_z(yaw_rad))
  parent.attach(sub, frame=frame, prefix=prefix)


def _attach_ur5e_with_robotiq(
    parent: mujoco.MjSpec,
    prefix: str,
    pos: list[float],
    yaw_rad: float,
) -> None:
  """Attaches an official 6-DOF Universal Robots UR5e + Robotiq 2F-85 gripper on an industrial pedestal."""
  ur = mujoco.MjSpec.from_file(
      os.path.join(MENAGERIE_ROOT, "universal_robots_ur5e/ur5e.xml")
  )
  _clean_subspec(ur)
  _apply_robot_mesh_opt(ur, "universal_robots_ur5e")
  ur.option.timestep = parent.option.timestep
  ur.option.iterations = parent.option.iterations
  ur.option.ls_iterations = parent.option.ls_iterations
  ur.option.cone = parent.option.cone
  ur.option.impratio = parent.option.impratio

  grip = mujoco.MjSpec.from_file(
      os.path.join(MENAGERIE_ROOT, "robotiq_2f85/2f85.xml")
  )
  _clean_subspec(grip)
  _apply_robot_mesh_opt(grip, "robotiq_2f85")
  _fix_robotiq_mount_inertia(grip)
  grip.option.cone = parent.option.cone
  grip.option.impratio = parent.option.impratio
  # Add exact pinch grasp_site between Robotiq 2F-85 silicone pads + high-friction pads
  base_mount = grip.body("base_mount")
  if base_mount is not None:
    base_mount.add_site(
        name="grasp_site",
        pos=[0.0, 0.0, 0.148],
        size=[0.012],
        rgba=[0.18, 0.78, 0.96, 0.35],
        group=4,
    )
  for g in grip.geoms:
    if g.parent is not None and "pad" in g.parent.name and g.contype != 0:
      g.friction = [1.8, 0.04, 0.01]
      g.condim = 4
      g.conaffinity = 3

  att_site = ur.site("attachment_site")
  assert att_site is not None
  ur.attach(grip, site=att_site, prefix="gripper_")

  _add_robot_pedestal(parent.worldbody, f"{prefix}pedestal", (pos[0], pos[1]), top_z=pos[2], radius=0.115)
  frame = parent.worldbody.add_frame(pos=pos, quat=_quat_z(yaw_rad))
  parent.attach(ur, frame=frame, prefix=prefix)


def _attach_simple_arm(
    parent: mujoco.MjSpec,
    rel_xml: str,
    prefix: str,
    pos: list[float],
    yaw_rad: float,
) -> None:
  sub = mujoco.MjSpec.from_file(os.path.join(MENAGERIE_ROOT, rel_xml))
  _clean_subspec(sub)
  sub.option.timestep = parent.option.timestep
  sub.option.iterations = parent.option.iterations
  sub.option.ls_iterations = parent.option.ls_iterations
  sub.option.cone = parent.option.cone
  sub.option.impratio = parent.option.impratio
  frame = parent.worldbody.add_frame(pos=pos, quat=_quat_z(yaw_rad))
  parent.attach(sub, frame=frame, prefix=prefix)


def _add_core_dressing(spec: mujoco.MjSpec) -> int:
  """Dresses the robotics-core furniture with the Blender-authored "core" pack (visual only).

  Built by blender/build_core_pack.py -> assets/packs/core. Each prop instance in the manifest names
  the primitive it has to line up with ("check"); if that primitive moved or changed size (or the
  pack is missing) the instance is skipped and the plain primitives stay. Only visual-only
  primitives (contype == conaffinity == 0) are ever replaced; colliding geoms are never touched.
  Everything added is contype=0, conaffinity=0, group=2, mass=0 and neutral in colour (vision.py).
  """
  import campus as _campus
  man = _campus.register_pack(spec, "core")
  props = man.get("props") if man else None
  if not props:
    return 0
  world = spec.worldbody
  by_group: dict[str, list[dict[str, Any]]] = {}
  for me in man["meshes"]:
    by_group.setdefault(me["group"], []).append(me)
  geoms = {g.name: g for g in spec.geoms if g.name}

  def _visual_only(g: mujoco.MjsGeom) -> bool:
    return g.contype == 0 and g.conaffinity == 0

  def _lines_up(c: dict[str, Any]) -> bool:
    if "body" in c:
      b = spec.body(c["body"])
      return b is not None and bool(np.allclose(b.pos, c["pos"], atol=1e-3))
    g = geoms.get(c["geom"])
    if g is None:
      return False
    n = len(c["size"])
    return bool(np.allclose(g.pos, c["pos"], atol=1e-3) and np.allclose(list(g.size)[:n], c["size"], atol=1e-3))

  # Accepted instances are merged per material into world-space meshes (one draw call each), cached
  # next to the static batches. They are named cp_* so the static batcher leaves them alone.
  parts: dict[str, list[tuple[str, list[float], float]]] = {}
  for group, p in props.items():
    meshes = by_group.get(group, [])
    for ins in p.get("instances", []):
      if not meshes or ("check" in ins and not _lines_up(ins["check"])):
        continue
      for gname, g in list(geoms.items()):
        if (gname in ins["drop"] or any(gname.startswith(pre) for pre in ins["drop_prefix"])) and _visual_only(g):
          spec.delete(g)
          del geoms[gname]
      for me in meshes:
        parts.setdefault(me["material"], []).append((me["obj"], ins["pos"], ins["yaw"]))
  pack_meshes = {f"{me['name']}_mesh" for me in man["meshes"]}
  for ms in list(spec.meshes):
    if ms.name in pack_meshes:
      spec.delete(ms)

  import hashlib
  from bake_static_batches import CACHE_DIR, _load_obj_raw, _write_fast_obj
  CACHE_DIR.mkdir(parents=True, exist_ok=True)
  mesh_dir = os.path.join(_campus.PACK_DIR, "core", "meshes")
  key = hashlib.md5((man.get("build_id", "0") + json.dumps(parts, sort_keys=True)).encode()).hexdigest()[:10]
  n_added = 0
  for mat_name, plist in sorted(parts.items()):
    path = CACHE_DIR / f"core_{key}_{mat_name}.obj"
    if not path.exists():
      vs, uvs, fs, off = [], [], [], 0
      for obj, pos, yaw in plist:
        raw = _load_obj_raw(os.path.join(mesh_dir, obj), np.ones(3))
        if raw is None:
          continue
        v, uv, f = raw
        c, sn = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        vs.append(v @ rot.T + np.asarray(pos, dtype=np.float64))
        uvs.append(uv if uv is not None else np.zeros((len(v), 2)))
        fs.append(f + off)
        off += len(v)
      if not vs:
        continue
      _write_fast_obj(path, np.vstack(vs), np.vstack(uvs), np.vstack(fs))
    mesh = spec.add_mesh(name=f"{mat_name}_merged_mesh", file=str(path))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    mesh.maxhullvert = 12
    world.add_geom(
        name=f"{mat_name}_dressing",   # cp_core_*: skipped by the static batcher
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=f"{mat_name}_merged_mesh",
        material=mat_name,
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    n_added += 1
  return n_added


# Daylight through the dome, dimmed (David, 2026-12-06) so the pink grow lights read clearly. 1.0 = the old bright day.
DAYLIGHT = 1.0          # sun + sky fill lights (station cameras need them: 0.5 broke S1 and S3)
SKY_DIM = 0.55          # skybox brightness (also the web viewer's ambient sky light)
HEADLIGHT_DIM = 0.6


def _dimmed_sky(src: str) -> str:
  """A darker copy of the painted sky cube (cached next to it); the source path if it can't be made."""
  if SKY_DIM >= 0.999 or not os.path.isfile(src):
    return src
  dst = src.replace(".png", f"_dim{int(round(SKY_DIM * 100))}.png")
  if not os.path.isfile(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
    try:
      from PIL import Image
      im = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) * SKY_DIM
      Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(dst)
    except Exception:
      return src
  return dst


def build_farm_spec(
    cfg: FarmBuildConfig | None = None,
) -> tuple[mujoco.MjSpec, FarmMetadata]:
  """Builds the complete 12-robot CEA Vertical Farm MuJoCo MjSpec."""
  if cfg is None:
    cfg = FarmBuildConfig()
  rng = np.random.default_rng(cfg.seed)

  spec = mujoco.MjSpec()
  spec.modelname = "cea_vertical_farm"
  spec.compiler.degree = False  # Strictly radians for all MjSpec joint ranges!
  # 60 FPS real-time solver tuning: 250 Hz implicitfast + pyramidal cone (4x faster multi-contact!)
  spec.option.timestep = 0.004
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  spec.option.impratio = 5.0
  spec.option.iterations = 24
  spec.option.ls_iterations = 8

  # Visual & offscreen buffer config (supports up to 1280x720 showcase rendering)
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 720
  spec.visual.global_.azimuth = 128
  spec.visual.global_.elevation = -18
  spec.visual.headlight.diffuse = [0.24 * HEADLIGHT_DIM, 0.25 * HEADLIGHT_DIM, 0.26 * HEADLIGHT_DIM]
  spec.visual.headlight.ambient = [0.24 * HEADLIGHT_DIM, 0.26 * HEADLIGHT_DIM, 0.28 * HEADLIGHT_DIM]
  spec.visual.headlight.specular = [0.10, 0.10, 0.10]
  spec.visual.rgba.haze = [0.82, 0.62, 0.46, 1.0]   # Martian dust haze on the horizon

  # Butterscotch Martian sky visible right through the geodesic glass dome (dimmed copy, see SKY_DIM)
  sky_png = _dimmed_sky(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "textures", "shell_sky.png"))
  if os.path.isfile(sky_png):
    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        file=sky_png,
        gridsize=[6, 1],
        gridlayout="RLUDFB......",
    )
  else:
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.52, 0.36, 0.28],
        rgb2=[0.90, 0.74, 0.56],
        width=64,
        height=384,
    )

  # Emissive horticultural LED grow-bar materials (PAR magenta/violet + 4000K white)
  spec.add_material(
      name="led_magenta_mat",
      rgba=[0.98, 0.42, 0.96, 1.0],
      emission=0.95,
      specular=0.1,
      shininess=0.2,
  )
  spec.add_material(
      name="led_white_mat",
      rgba=[0.98, 0.97, 0.94, 1.0],
      emission=0.85,
      specular=0.1,
      shininess=0.2,
  )
  _register_botanical_assets(spec)
  sr_catalog = _register_simready_assets(spec)

  spec.default.geom.solref = [0.005, 1.0]
  spec.default.geom.friction = [0.75, 0.015, 0.003]

  world = spec.worldbody

  # Radiant sunlit conservatory daylight streaming cleanly through the transparent glass biodome
  world.add_light(
      name="sun_key",
      pos=[3.5, -3.5, 9.5],
      dir=[-0.16, 0.22, -0.96],
      diffuse=[0.56 * DAYLIGHT, 0.54 * DAYLIGHT, 0.49 * DAYLIGHT],
      specular=[0.16 * DAYLIGHT, 0.15 * DAYLIGHT, 0.14 * DAYLIGHT],
      castshadow=False,
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_light(
      name="sky_dome_fill",
      pos=[-3.5, 3.5, 8.0],
      dir=[0.14, -0.22, -0.96],
      diffuse=[0.28 * DAYLIGHT, 0.32 * DAYLIGHT, 0.38 * DAYLIGHT],
      specular=[0.06 * DAYLIGHT, 0.08 * DAYLIGHT, 0.10 * DAYLIGHT],
      castshadow=False,
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )

  # Warm sunlit EPCOT travertine limestone conservatory paving floor
  world.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[24.5, 24.5, 0.05],
      material="conservatory_floor_mat",
      friction=[0.95, 0.02, 0.004],
      condim=4,
      contype=1,
      conaffinity=3,
  )

  # Subtle conservatory promenade aisle inlay borders (emerald agritech accent)
  for y_lane, col, tag in (
      (0.88, [0.16, 0.62, 0.44, 1.0], "north_border"),
      (-0.88, [0.16, 0.62, 0.44, 1.0], "south_border"),
  ):
    world.add_geom(
        name=f"aisle_line_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.1, y_lane, 0.001],
        size=[4.6, 0.026, 0.001],
        rgba=col,
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )

  # RoboFarm One campus ("the indoor farm of the future"): Blender-authored geodesic dome,
  # The Loop promenade, eight numbered lifecycle zones + Harvest Hall, SimReady set dressing,
  # and the zone fleet (SimReady robots + motorized machines). See campus.py / fleet.py.
  import campus as _campus
  import fleet as _fleet
  # The dome makes the scene ~4x larger; clip planes scale with model extent, so pull the near
  # plane back in or the close-up station cameras clip away the benches they look at.
  spec.stat.extent = 175.0   # pinned: the Martian far terrain (r up to 420 m) must not push the clip planes out
  spec.visual.map.znear = 0.0008
  spec.visual.map.zfar = 6.0
  campus_man = _campus.register_campus_assets(spec)
  if os.environ.get("ROBOFARM_FAST_BUILD") != "1":     # test builds: same bodies and physics, no static scenery
    _campus.add_campus_statics(world, campus_man)
    _campus.add_scan_props(spec, world)
    _campus.add_zone_dressing(world, sr_catalog, rng, _place_simready_asset)
  fleet_info = _fleet.add_fleet(spec, world, sr_catalog, rng)
  import mars_fleet as _mars_fleet
  fleet_info.update(_mars_fleet.add_mars_rover(spec, world))   # RF1-04 hauls the harvest out across the Martian yard
  import living_plants as _living_plants
  _living_plants.add_living_plants(spec, world)   # swaying vine shoots + Growth Lab time-lapse (own RNG)

  # Slow-spinning SimReady HVLS fan hanging under the dome's oculus
  if "ventilation_ceilingFan_hvls_a01" in sr_catalog:
    fan_body = world.add_body(name="hvls_ceiling_fan", pos=[0.0, 0.0, 10.6])
    fan_body.add_joint(
        name="hvls_fan_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        limited=False,
        damping=2.0,
        armature=0.5,
    )
    for pidx in range(len(sr_catalog["ventilation_ceilingFan_hvls_a01"]["parts"])):
      fan_body.add_geom(
          name=f"hvls_fan_p{pidx}",
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname=f"sr_hvls_grand_p{pidx}_mesh",
          material=f"sr_ventilation_ceilingFan_hvls_a01_p{pidx}_mat",
          contype=0,
          conaffinity=0,
          group=2,
          mass=1.0 if pidx == 0 else 0.0,
      )
    world.add_geom(name="hvls_fan_drop_rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 11.9],
                   size=[0.05, 1.3], rgba=[0.75, 0.78, 0.80, 1.0], contype=0, conaffinity=0, group=2, mass=0.0)
    fan_act = spec.add_actuator(
        name="hvls_fan_vel",
        target="hvls_fan_hinge",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    fan_act.set_to_velocity(kv=12.0)

  # =========================================================================
  # STATION 1: PROPAGATION & QC CELL (2x LeRobot SO-101)
  # =========================================================================
  _add_box_table(
      world,
      "prop_bench",
      center_xy=(-3.55, 1.66),
      size_xy=(1.28, 0.72),
      top_z=BENCH_Z,
      top_rgba=(0.88, 0.91, 0.92, 1.0),
  )
  # Lane divider strip on dual-lane propagation bench
  world.add_geom(
      name="prop_lane_stripe",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[-3.55, 1.84, BENCH_Z + 0.001],
      size=[0.60, 0.006, 0.001],
      rgba=[0.18, 0.62, 0.42, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Reject bin for defective rockwool plugs
  _add_open_bin(
      world,
      "prop_reject_bin",
      center_xy=(-2.95, 1.46),
      base_z=BENCH_Z,
      inner_xy=(0.12, 0.11),
      height=0.07,
      rgba=(0.82, 0.20, 0.16, 1.0),
  )
  # Sanitized tray return stand at West-South edge of Propagation bench (for G1 #2!)
  _add_box_table(
      world,
      "prop_return_stand",
      center_xy=(-3.80, 1.12),
      size_xy=(0.36, 0.30),
      top_z=BENCH_Z,
      top_rgba=(0.76, 0.88, 0.84, 1.0),
  )

  # Transfer conveyor belt from Prop QC (-2.90) -> NFT Grow (-1.92)
  transfer_acts = _add_motorized_roller_conveyor(
      spec,
      "transfer_belt",
      x_start=-2.90,
      x_end=-1.92,
      y_center=TRANSFER_Y,
      top_z=BENCH_Z,
      width_y=0.22,
      roller_r=0.012,
      pitch=0.022,
      rail_height=0.022,
      end_stop_x=-1.91,
  )

  # Propagation Trays & Rockwool Seed Plugs
  tray_bodies: list[dict[str, Any]] = []
  plug_bodies: list[dict[str, Any]] = []

  # Tray 1 (Loader lane): empty slots awaiting seed plugs loaded by SO-101 #1
  _add_hollow_tray(
      world,
      "prop_tray_load",
      pos=[-3.64, 1.72, BENCH_Z + 0.002],
      size_xy=(0.20, 0.15),
      rgba=(0.20, 0.25, 0.30, 1.0),
  )
  tray_bodies.append({"name": "prop_tray_load", "role": "propagation_load"})

  # Supply rockwool plugs for SO-101 #1 to pick and load into prop_tray_load
  for pi in range(4):
    px = -3.97 + (pi % 2) * 0.054 + float(rng.uniform(-0.003, 0.003))
    py = 1.65 + (pi // 2) * 0.066 + float(rng.uniform(-0.003, 0.003))
    b = world.add_body(name=f"seed_plug_supply_{pi}", pos=[px, py, BENCH_Z + 0.017])
    b.add_freejoint(name=f"seed_plug_supply_{pi}_fj")
    b.add_geom(
        name=f"seed_plug_supply_{pi}_cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.015, 0.015, 0.016],
        material="rockwool_healthy_mat",
        mass=0.032,
        friction=[1.1, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
    # Sculpted twin-cotyledon green seedling sprout emerging from rockwool cube
    b.add_geom(
        name=f"seed_plug_supply_{pi}_sprout",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="seedling_sprout_mesh",
        material="lettuce_green_mat",
        pos=[0, 0, 0.012],
        quat=_quat_z(float(rng.uniform(0.0, 6.28))),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    plug_bodies.append({
        "name": f"seed_plug_supply_{pi}",
        "lane": "supply",
        "is_defective": False,
        "init_pos": [px, py, BENCH_Z + 0.017],
    })

  # Tray 2 (QC lane): pre-loaded with randomized mix of healthy & defective plugs!
  # Guarantee at least 1 defective and 2 healthy plugs so QC culling & transfer always verify.
  qc_tray_x, qc_tray_y = -3.18, TRANSFER_Y
  _add_hollow_tray(
      world,
      "prop_tray_qc",
      pos=[qc_tray_x, qc_tray_y, BENCH_Z + 0.002],
      size_xy=(0.20, 0.15),
      rgba=(0.18, 0.32, 0.28, 1.0),
  )
  tray_bodies.append({"name": "prop_tray_qc", "role": "propagation_qc"})

  qc_slot_offsets = [(-0.045, -0.032), (0.045, -0.032), (-0.045, 0.032), (0.045, 0.032)]
  defect_flags = [bool(rng.random() < cfg.plug_defect_rate) for _ in range(4)]
  if not any(defect_flags):
    defect_flags[int(rng.integers(0, 4))] = True
  if sum(not f for f in defect_flags) < 2:
    # Ensure at least 2 healthy seedlings survive to reach NFT!
    idxs = [i for i, f in enumerate(defect_flags) if f]
    for i in idxs[: 2 - sum(not f for f in defect_flags)]:
      defect_flags[i] = False

  seedling_bodies: list[dict[str, Any]] = []
  for qi, ((dx, dy), is_def) in enumerate(zip(qc_slot_offsets, defect_flags)):
    px = qc_tray_x + dx + float(rng.uniform(-0.003, 0.003))
    py = qc_tray_y + dy + float(rng.uniform(-0.003, 0.003))
    pname = f"qc_plug_{qi}"
    b = world.add_body(name=pname, pos=[px, py, BENCH_Z + 0.025])
    b.add_freejoint(name=f"{pname}_fj")
    rw_mat = "rockwool_defective_mat" if is_def else "rockwool_healthy_mat"
    b.add_geom(
        name=f"{pname}_cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.015, 0.015, 0.016],
        material=rw_mat,
        mass=0.032,
        friction=[1.15, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
    if not is_def:
      b.add_geom(
          name=f"{pname}_sprout",
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname="seedling_sprout_mesh",
          material="lettuce_green_mat",
          pos=[0, 0, 0.012],
          quat=_quat_z(float(rng.uniform(0.0, 6.28))),
          contype=0,
          conaffinity=0,
          group=2,
          mass=0.0,
      )
      seedling_bodies.append({"name": pname, "is_defective": False})
    plug_bodies.append({
        "name": pname,
        "lane": "qc",
        "is_defective": is_def,
        "init_pos": [px, py, BENCH_Z + 0.025],
    })

  # =========================================================================
  # STATION 2: HYDROPONIC NFT GROW & SPACING LINE (2x Trossen WXAI)
  # =========================================================================
  _add_box_table(
      world,
      "nft_table",
      center_xy=(-1.28, 1.70),
      size_xy=(1.26, 0.84),
      top_z=BENCH_Z,
      top_rgba=(0.85, 0.90, 0.92, 1.0),
  )
  # 4 parallel slotted NFT hydroponic irrigation channels along X
  channel_ys = (1.46, 1.62, 1.78, 1.94)
  for ci, cy in enumerate(channel_ys):
    # Blue nutrient-film strip inside channel
    world.add_geom(
        name=f"nft_channel_water_{ci}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-1.30, cy, BENCH_Z + 0.001],
        size=[0.54, 0.042, 0.001],
        rgba=[0.16, 0.56, 0.78, 0.90],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Raised white NFT rail dividers between channels
    if ci < len(channel_ys) - 1:
      world.add_geom(
          name=f"nft_rail_{ci}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[-1.30, cy + 0.08, BENCH_Z + 0.008],
          size=[0.54, 0.006, 0.008],
          rgba=[0.92, 0.94, 0.95, 1.0],
          contype=1,
          conaffinity=3,
      )
  # Harvest collection tray at East-South corner of NFT table
  _add_hollow_tray(
      world,
      "nft_harvest_tray",
      pos=[-0.74, 1.48, BENCH_Z + 0.002],
      size_xy=(0.24, 0.18),
      rgba=(0.18, 0.45, 0.30, 1.0),
  )
  tray_bodies.append({"name": "nft_harvest_tray", "role": "nft_harvest"})

  # Lettuce pods on NFT table:
  # - 2 expanding mid-growth lettuce pods (crowded -> WXAI re-spaces them!)
  # - 2 mature large lettuce heads (ready -> WXAI harvests onto nft_harvest_tray!)
  lettuce_bodies: list[dict[str, Any]] = []
  lettuce_specs = [
      ("lettuce_mid_0", -1.48, 1.78, "mid", 0.026, [0.24, 0.72, 0.22, 1.0]),
      ("lettuce_mid_1", -1.40, 1.62, "mid", 0.026, [0.22, 0.74, 0.24, 1.0]),
      ("lettuce_mature_0", -1.04, 1.78, "mature", 0.036, [0.14, 0.62, 0.16, 1.0]),
      ("lettuce_mature_1", -1.02, 1.46, "mature", 0.036, [0.12, 0.60, 0.18, 1.0]),
  ]
  for lname, lx, ly, stage, rad, lrgba in lettuce_specs:
    lx_j = lx + float(rng.uniform(-0.008, 0.008))
    ly_j = ly + float(rng.uniform(-0.008, 0.008))
    b = world.add_body(name=lname, pos=[lx_j, ly_j, BENCH_Z + 0.018])
    b.add_freejoint(name=f"{lname}_fj")
    # Standard 2-inch net-cup pot base (48mm diameter for solid WXAI parallel-jaw grasp!)
    b.add_geom(
        name=f"{lname}_pot",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.0],
        size=[0.024, 0.018],
        rgba=[0.18, 0.20, 0.22, 1.0],
        mass=0.055 if stage == "mid" else 0.095,
        friction=[1.35, 0.03, 0.005],
        solref=[0.014, 1.0],
        condim=4,
        contype=1,
        conaffinity=3,
    )
    # Sculpted 20-leaf ruffled lettuce rosette rising out of the hydroponic net-cup!
    b.add_geom(
        name=f"{lname}_canopy",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="lettuce_mid_mesh" if stage == "mid" else "lettuce_mature_mesh",
        material="lettuce_green_mat",
        pos=[0, 0, 0.016],
        quat=_quat_z(float(rng.uniform(0.0, 6.28))),
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    lettuce_bodies.append({
        "name": lname,
        "stage": stage,
        "init_pos": [lx_j, ly_j, BENCH_Z + 0.018],
        "bruise_limit_n": 10.0,
    })

  # Spent Hydroponic Tray Pickup Stand (South edge of NFT zone -> G1 #2 pickup!)
  _add_box_table(
      world,
      "nft_spent_stand",
      center_xy=(-1.40, 1.12),
      size_xy=(0.36, 0.28),
      top_z=BENCH_Z,
      top_rgba=(0.82, 0.78, 0.72, 1.0),
  )
  _add_hollow_tray(
      world,
      "spent_tray_0",
      pos=[-1.40, 1.12, BENCH_Z + 0.002],
      size_xy=(0.22, 0.16),
      mass=0.34,
      rgba=(0.26, 0.30, 0.34, 1.0),
  )
  tray_bodies.append({"name": "spent_tray_0", "role": "spent_nft"})
  # Spent root plugs inside spent_tray_0 (carried physically inside tray to Wash Bay!)
  spent_plug_bodies: list[dict[str, Any]] = []
  for si, (dx, dy) in enumerate(((-0.045, 0.0), (0.045, 0.0))):
    sp_name = f"spent_root_plug_{si}"
    b = world.add_body(
        name=sp_name, pos=[-1.40 + dx, 1.12 + dy, BENCH_Z + 0.025]
    )
    b.add_freejoint(name=f"{sp_name}_fj")
    b.add_geom(
        name=f"{sp_name}_g",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.016, 0.016, 0.016],
        rgba=[0.36, 0.26, 0.16, 1.0],
        mass=0.028,
        friction=[1.2, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
    spent_plug_bodies.append({"name": sp_name, "tray": "spent_tray_0"})

  # =========================================================================
  # STATION 3: FR3 DUO CELL A — CROP CARE (Pruning + Pollination)
  # =========================================================================
  _add_box_table(
      world,
      "care_bench",
      center_xy=(0.75, 1.78),
      size_xy=(1.10, 0.64),
      top_z=BENCH_Z,
      top_rgba=(0.82, 0.88, 0.84, 1.0),
  )
  # Overhead fruiting trellis frame above Care Bench
  for sx in (0.24, 1.26):
    world.add_geom(
        name=f"care_trellis_post_{sx:.2f}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[sx, 1.88, 1.15],
        size=[0.014, 0.37],
        rgba=[0.50, 0.56, 0.58, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  world.add_geom(
      name="care_trellis_bar",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.75, 1.88, 1.50],
      size=[0.54, 0.018, 0.018],
      rgba=[0.46, 0.52, 0.56, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Suspended PAR LED grow light fixture bar directly over Crop Care trellis
  world.add_geom(
      name="care_trellis_led",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.75, 1.88, 1.535],
      size=[0.50, 0.025, 0.012],
      material="led_magenta_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Compost Chute A on Care Bench
  _add_open_bin(
      world,
      "care_compost_chute",
      center_xy=(0.40, 1.66),
      base_z=BENCH_Z,
      inner_xy=(0.16, 0.14),
      height=0.09,
      rgba=(0.42, 0.30, 0.16, 1.0),
  )
  # 3 swaying articulated vines with yellowing damaged leaves + flowering clusters
  damaged_leaf_bodies: list[dict[str, Any]] = []
  flower_sites: list[dict[str, Any]] = []
  for vi, vx in enumerate((0.58, 0.78, 0.98)):
    vy = 1.86 + float(rng.uniform(-0.02, 0.02))
    info = _add_compliant_vine_with_calyx(
        spec,
        vine_name=f"care_vine_{vi}",
        anchor_pos=[vx, vy, 1.48],
        stem_len=0.32,
        payload_kind="damaged_leaf",
        item_name=f"damaged_leaf_{vi}",
        with_flower=True,
    )
    damaged_leaf_bodies.append(info)
    if info["flower_site"]:
      flower_sites.append({
          "site": info["flower_site"],
          "vine_name": info["vine_name"],
          "stem_body": info["stem_body"],
          "anchor_pos": info["anchor_pos"],
      })

  # =========================================================================
  # STATION 6B (NORTH-EAST): TRAY WASH & TURNAROUND BAY (SO-101 #3 + Wash Tunnel)
  # =========================================================================
  _add_box_table(
      world,
      "wash_infeed_bench",
      center_xy=(2.48, 1.66),
      size_xy=(0.56, 0.62),
      top_z=BENCH_Z,
      top_rgba=(0.80, 0.86, 0.90, 1.0),
  )
  # Waste chute for stripped spent root plugs
  _add_open_bin(
      world,
      "wash_waste_chute",
      center_xy=(2.26, 1.54),
      base_z=BENCH_Z,
      inner_xy=(0.12, 0.12),
      height=0.075,
      rgba=(0.35, 0.30, 0.25, 1.0),
  )
  # Motorized Wash Tunnel Roller Conveyor (x = 2.74 -> 3.64)
  wash_acts = _add_motorized_roller_conveyor(
      spec,
      "wash_belt",
      # starts just past the infeed bench edge (x = 2.76): a roller overlapping the bench top jams
      # against it, spins backwards and stalls trays at the hand-off
      x_start=2.766,
      x_end=3.64,
      y_center=TRANSFER_Y,
      top_z=BENCH_Z,
      width_y=0.22,
      roller_r=0.012,
      pitch=0.022,
      rail_height=0.022,
      end_stop_x=3.66,
  )
  # Translucent cyan misting Wash Tunnel enclosure over middle of wash_belt
  world.add_geom(
      name="wash_tunnel_roof",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[3.12, TRANSFER_Y, BENCH_Z + 0.24],
      size=[0.26, 0.17, 0.012],
      rgba=[0.22, 0.72, 0.90, 0.38],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  for sgn, tag in ((1.0, "n"), (-1.0, "s")):
    world.add_geom(
        name=f"wash_tunnel_side_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[3.12, TRANSFER_Y + sgn * 0.165, BENCH_Z + 0.12],
        size=[0.26, 0.010, 0.12],
        rgba=[0.22, 0.72, 0.90, 0.30],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  # Sanitized tray outfeed stand (ready at wash exit for G1 #2 pickup!)
  _add_box_table(
      world,
      "wash_outfeed_stand",
      center_xy=(3.78, 1.38),
      size_xy=(0.44, 0.42),
      top_z=BENCH_Z,
      top_rgba=(0.76, 0.90, 0.94, 1.0),
  )
  # Pre-staged spent tray #1 at wash_infeed so SO-101 Wash begins stripping immediately,
  # while G1 #2 delivers spent_tray_0 and collects the washed tray from wash exit!
  wash_tray = _add_hollow_tray(
      world,
      "wash_tray_active",
      pos=[2.48, TRANSFER_Y, BENCH_Z + 0.002],
      size_xy=(0.20, 0.15),
      mass=0.30,
      rgba=(0.26, 0.30, 0.34, 1.0),
  )
  # The empty tray weighs 300 g. With the stiff default contact (time constant below 2 x timestep)
  # it chattered on the wash rollers and got almost no traction; match the rollers' softer contact.
  for g in wash_tray.geoms:
    g.solref = [0.015, 1.0]
  tray_bodies.append({"name": "wash_tray_active", "role": "wash_infeed"})
  for wi, (dx, dy) in enumerate(((-0.042, 0.0), (0.042, 0.0))):
    wn = f"wash_plug_{wi}"
    b = world.add_body(name=wn, pos=[2.48 + dx, TRANSFER_Y + dy, BENCH_Z + 0.025])
    b.add_freejoint(name=f"{wn}_fj")
    b.add_geom(
        name=f"{wn}_g",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.015, 0.015, 0.016],
        rgba=[0.32, 0.22, 0.14, 1.0],
        mass=0.026,
        friction=[1.15, 0.02, 0.004],
        condim=4,
        contype=1,
        conaffinity=3,
    )
    spent_plug_bodies.append({"name": wn, "tray": "wash_tray_active"})

  # =========================================================================
  # STATION 4 (SOUTH-EAST): FR3 DUO CELL B — SELECTIVE HARVESTING
  # =========================================================================
  _add_box_table(
      world,
      "harvest_bench",
      center_xy=(2.85, -1.86),
      size_xy=(1.04, 0.44),
      top_z=BENCH_Z,
      top_rgba=(0.82, 0.87, 0.83, 1.0),
  )
  # Overhead fruiting trellis for selective harvest vines
  for sx in (2.38, 3.32):
    world.add_geom(
        name=f"harvest_trellis_post_{sx:.2f}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[sx, -1.82, 1.15],
        size=[0.014, 0.37],
        rgba=[0.50, 0.56, 0.58, 1.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  world.add_geom(
      name="harvest_trellis_bar",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[2.85, -1.82, 1.50],
      size=[0.50, 0.018, 0.018],
      rgba=[0.46, 0.52, 0.56, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Suspended PAR LED grow light fixture over Selective Harvest fruiting trellis
  world.add_geom(
      name="harvest_trellis_led",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[2.85, -1.82, 1.535],
      size=[0.46, 0.025, 0.012],
      material="led_magenta_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )

  # 4 hanging fruits (tomatoes + strawberries) with randomized ripeness
  # Guarantee at least 2 ripe and 1 unripe so selective harvesting is always verified!
  ripe_flags = [bool(rng.random() < cfg.ripe_ratio) for _ in range(4)]
  if sum(ripe_flags) < 2:
    ripe_flags[0] = True
    ripe_flags[2] = True
  if all(ripe_flags):
    ripe_flags[int(rng.integers(0, 4))] = False

  vine_fruit_bodies: list[dict[str, Any]] = []
  fruit_kinds = ("tomato", "strawberry", "tomato", "strawberry")
  for fi, (fx, fkind, is_ripe) in enumerate(
      zip((2.56, 2.76, 2.96, 3.16), fruit_kinds, ripe_flags)
  ):
    fy = -1.82 + float(rng.uniform(-0.018, 0.018))
    info = _add_compliant_vine_with_calyx(
        spec,
        vine_name=f"harvest_vine_{fi}",
        anchor_pos=[fx, fy, 1.48],
        stem_len=0.31,
        payload_kind=fkind,
        item_name=f"vine_{fkind}_{fi}",
        is_ripe=is_ripe,
        with_flower=False,
    )
    vine_fruit_bodies.append(info)

  # =========================================================================
  # STATION 5 (SOUTH LINE): HIGH-SPEED GRADING & PACKING LINE (3x YAM Pro)
  # =========================================================================
  # Main straight motorized roller conveyor flowing -X from FR3 Cell B (x=3.15)
  # past YAM Pro #1 (x=1.65), YAM Pro #2 (x=0.55), YAM Pro #3 (x=-0.25)
  harvest_acts = _add_motorized_roller_conveyor(
      spec,
      "harvest_belt",
      x_start=-0.38,
      x_end=3.15,
      y_center=BELT_Y,
      top_z=BENCH_Z,
      width_y=0.24,
      roller_r=0.013,
      pitch=0.0235,
      rail_height=0.030,
      end_stop_x=-0.40,
  )

  # YAM Pro robot mounting & packing bench running South of the conveyor
  _add_box_table(
      world,
      "packing_bench",
      center_xy=(0.55, -2.02),
      size_xy=(2.90, 0.62),
      top_z=BENCH_Z,
      top_rgba=(0.86, 0.89, 0.92, 1.0),
  )
  # Compost chute for YAM Pro #1 (QC & Spoilage Rejection)
  _add_open_bin(
      world,
      "yam_qc_compost_chute",
      center_xy=(1.94, -1.80),
      base_z=BENCH_Z,
      inner_xy=(0.16, 0.14),
      height=0.09,
      rgba=(0.55, 0.24, 0.16, 1.0),
  )

  # Open hinged clamshells in the shared dock between YAM #2 (x=0.55) and YAM #3 (x=-0.25)
  clamshell_bodies: list[dict[str, Any]] = []
  for ci, (cx, cy, clabel) in enumerate(
      ((0.15, -1.82, "tomato"), (0.15, -2.14, "strawberry"))
  ):
    cname = f"clamshell_{ci}"
    _add_hinged_clamshell(spec, cname, pos=[cx, cy, BENCH_Z], crop_label=clabel)
    clamshell_bodies.append({
        "name": cname,
        "crop_label": clabel,
        "dock_pos": [cx, cy, BENCH_Z],
        "role": "packing",
    })

  # Crate Pickup Table (shared between YAM #3 palletizer and Unitree G1 #1 dispatch!)
  _add_box_table(
      world,
      "crate_pickup_table",
      center_xy=(-0.68, -1.72),
      size_xy=(0.50, 0.44),
      top_z=BENCH_Z,
      top_rgba=(0.82, 0.86, 0.90, 1.0),
  )
  crate_bodies: list[dict[str, Any]] = []
  _add_shipping_crate(
      world, "shipping_crate_0", pos=[-0.68, -1.66, BENCH_Z]
  )
  crate_bodies.append({
      "name": "shipping_crate_0",
      "init_pos": [-0.68, -1.66, BENCH_Z],
      "role": "active_dispatch",
  })

  # Pre-seeded produce stream on the high-speed conveyor (randomized poses & defects)
  # so YAM #1, #2, #3 immediately demonstrate QC rejection, grading/packing, and palletizing,
  # while newly harvested fruit from FR3 Duo Cell B physically joins the same belt!
  belt_produce_bodies: list[dict[str, Any]] = []
  belt_seed_specs = [
      # (name, x0, kind, is_bad, bruise_limit)
      ("belt_bruised_0", 2.02, "tomato", True, 12.0),
      ("belt_tomato_0", 1.72, "tomato", False, 12.0),
      ("belt_strawberry_0", 1.48, "strawberry", False, 8.0),
      ("belt_bruised_1", 2.34, "strawberry", True, 8.0),
      ("belt_tomato_1", 2.58, "tomato", False, 12.0),
      ("belt_strawberry_1", 2.82, "strawberry", False, 8.0),
  ]
  for pname, x0, kind, is_bad, blim in belt_seed_specs:
    xj = x0 + float(rng.uniform(-0.02, 0.02))
    yj = BELT_Y + float(rng.uniform(-0.045, 0.045))
    b = world.add_body(name=pname, pos=[xj, yj, BENCH_Z + 0.026])
    b.add_freejoint(name=f"{pname}_fj")
    if is_bad:
      pmat = "produce_bruised_mat"
      vmesh = "tomato_body_mesh" if kind == "tomato" else "strawberry_body_mesh"
      cmesh = "tomato_calyx_mesh" if kind == "tomato" else "strawberry_calyx_mesh"
      sz = [0.025, 0.025, 0.022] if kind == "tomato" else [0.020, 0.019, 0.019]
    elif kind == "tomato":
      pmat = "tomato_ripe_mat"
      vmesh = "tomato_body_mesh"
      cmesh = "tomato_calyx_mesh"
      sz = [0.026, 0.026, 0.023]
    else:
      pmat = "strawberry_ripe_mat"
      vmesh = "strawberry_body_mesh"
      cmesh = "strawberry_calyx_mesh"
      sz = [0.020, 0.018, 0.020]
    # Sculpted PBR fruit body + green leafy calyx crown (visual, group=2)
    b.add_geom(
        name=f"{pname}_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=vmesh,
        material=pmat,
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    b.add_geom(
        name=f"{pname}_calyx_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=cmesh,
        material="vine_leaf_mat",
        pos=[0, 0, 0.003 if kind == "strawberry" else 0.0],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    # Physical rolling collider (group=3)
    b.add_geom(
        name=f"{pname}_g",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        size=sz,
        rgba=[0.85, 0.25, 0.25, 0.45],
        mass=0.070 if kind == "tomato" else 0.032,
        friction=[1.15, 0.02, 0.025],
        solref=[0.016, 1.0],
        condim=6,
        group=3,
        contype=1,
        conaffinity=3,
    )
    belt_produce_bodies.append({
        "name": pname,
        "kind": kind,
        "is_bad": is_bad,
        "bruise_limit_n": blim,
        "init_pos": [xj, yj, BENCH_Z + 0.026],
    })

  # Reserve bruised batch bodies staged in a physical gravity hopper chute above the
  # conveyor entrance (released via a hinged physical trapdoor gate on UI perturbation!)
  # Wait: even cleaner — held on a tiny motorized tilt-chute tray above x=2.20 so clicking
  # "Spawn Bruised Batch" opens the chute actuator and drops them physically onto the belt!
  hopper_body = world.add_body(name="bruised_hopper_gate", pos=[2.22, -1.28, BENCH_Z + 0.19])
  hopper_body.add_joint(
      name="bruised_hopper_hinge",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[1, 0, 0],
      range=[-0.2, 1.15],
      damping=0.2,
  )
  hopper_body.add_geom(
      name="bruised_hopper_tray",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0.0, 0.0],
      size=[0.16, 0.08, 0.008],
      rgba=[0.52, 0.32, 0.36, 0.88],
      mass=0.2,
      contype=1,
      conaffinity=3,
  )
  hopper_body.add_geom(
      name="bruised_hopper_lip_n",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0.076, 0.024],
      size=[0.16, 0.006, 0.024],
      rgba=[0.52, 0.32, 0.36, 0.88],
      mass=0.05,
      contype=1,
      conaffinity=3,
  )
  hopper_act = spec.add_actuator(
      name="bruised_hopper_act",
      target="bruised_hopper_hinge",
      trntype=mujoco.mjtTrn.mjTRN_JOINT,
  )
  hopper_act.set_to_position(kp=40.0, dampratio=1.0)
  hopper_act.ctrllimited = True
  hopper_act.ctrlrange = [-0.2, 1.15]

  bruised_reserve_bodies: list[dict[str, Any]] = []
  for bi in range(3):
    bn = f"perturb_bruised_{bi}"
    b = world.add_body(
        name=bn, pos=[2.14 + bi * 0.075, -1.28, BENCH_Z + 0.222]
    )
    b.add_freejoint(name=f"{bn}_fj")
    b.add_geom(
        name=f"{bn}_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="tomato_body_mesh",
        material="produce_bruised_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    b.add_geom(
        name=f"{bn}_calyx_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="tomato_calyx_mesh",
        material="vine_leaf_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
    b.add_geom(
        name=f"{bn}_g",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        size=[0.024, 0.024, 0.021],
        rgba=[0.32, 0.16, 0.24, 0.45],
        mass=0.068,
        friction=[1.15, 0.02, 0.025],
        solref=[0.016, 1.0],
        condim=6,
        group=3,
        contype=1,
        conaffinity=3,
    )
    bruised_reserve_bodies.append({
        "name": bn,
        "kind": "tomato",
        "is_bad": True,
        "bruise_limit_n": 12.0,
    })

  # =========================================================================
  # STATION 6A (SOUTH-WEST): COLD-STORAGE DISPATCH DOCK
  # =========================================================================
  _add_box_table(
      world,
      "cold_dock_table",
      center_xy=(-3.25, -1.65),
      size_xy=(1.25, 0.80),
      top_z=BENCH_Z,
      top_rgba=(0.76, 0.88, 0.96, 1.0),
  )
  # Sleek architectural pearl-white & icy-glass Cold-Chain Harvest Portal (matches EPCOT conservatory!)
  world.add_geom(
      name="cold_room_portal_top",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(-4.06, -1.65, 2.08),
      size=[0.16, 0.76, 0.14],
      material="dome_strut_mat",
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  for sgn, tag in ((-1.0, "s"), (1.0, "n")):
    world.add_geom(
        name=f"cold_room_pillar_{tag}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(-4.06, -1.65 + sgn * 0.70, 1.02),
        size=[0.14, 0.08, 1.02],
        material="dome_strut_mat",
        contype=0,
        conaffinity=0,
        group=2,
        mass=0.0,
    )
  world.add_geom(
      name="cold_room_glass_door",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(-4.06, -1.65, 1.02),
      size=[0.025, 0.62, 0.96],
      rgba=[0.66, 0.90, 0.98, 0.36],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  world.add_geom(
      name="cold_room_glow_strip",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(-3.90, -1.65, 2.08),
      size=[0.014, 0.66, 0.032],
      rgba=[0.18, 0.86, 0.96, 1.0],
      contype=0,
      conaffinity=0,
      group=2,
      mass=0.0,
  )
  # Empty clamshell replenishment stack staged at Cold-Storage Dock for G1 #1
  _add_hinged_clamshell(
      spec,
      "clamshell_replenish_0",
      pos=[-2.86, -1.42, BENCH_Z],
      crop_label="tomato",
  )
  clamshell_bodies.append({
      "name": "clamshell_replenish_0",
      "crop_label": "tomato",
      "dock_pos": [-2.86, -1.42, BENCH_Z + 0.002],
      "role": "replenish",
  })

  # =========================================================================
  # ATTACH THE 12-ROBOT INDUSTRIAL FLEET (Official MuJoCo Menagerie Assets)
  #   5x Franka Emika Panda | 3x UR5e + Robotiq 2F-85 | 2x FR3 Duo | 2x G1
  # =========================================================================
  # 1-2: Propagation & QC Cell (2x Franka Emika Panda on industrial pedestals)
  _attach_panda(spec, "so101_loader_", [-4.12, 1.24, 0.64], 1.15)
  _attach_panda(spec, "so101_qc_", [-3.12, 2.26, 0.64], -math.pi / 2.0)
  # 3-4: Hydroponic Grow & Spacing Line (2x Franka Emika Panda on opposite sides of NFT table)
  _attach_panda(spec, "wxai_north_", [-1.60, 2.34, 0.64], -math.pi / 2.0)
  _attach_panda(spec, "wxai_south_", [-1.00, 1.16, 0.64], math.pi / 2.0)
  # 5-6: FR3 Duo Cell A (Crop Care — 2 FR3 arms + 2 Robotiq 2F-85)
  _attach_fr3_duo_with_grippers(
      spec,
      prefix="fr3_care_",
      pos=[0.75, 2.40, 0.0],
      yaw_rad=-math.pi / 2.0,
      head_cam_name="cam_care_head",
      wrist_l_cam="cam_care_wrist_l",
      wrist_r_cam="cam_care_wrist_r",
  )
  # 7-8: FR3 Duo Cell B (Selective Harvest — 2 FR3 arms + 2 Robotiq 2F-85)
  _attach_fr3_duo_with_grippers(
      spec,
      prefix="fr3_harvest_",
      pos=[2.85, -2.30, 0.0],
      yaw_rad=math.pi / 2.0,
      head_cam_name="cam_harvest_head",
      wrist_l_cam="cam_harvest_wrist_l",
      wrist_r_cam="cam_harvest_wrist_r",
  )
  # 9-11: High-Speed Grading & Packing Line (3x Universal Robots UR5e + Robotiq 2F-85)
  _attach_ur5e_with_robotiq(spec, "yam_qc_", [1.68, -2.08, 0.72], math.pi / 2.0)
  _attach_ur5e_with_robotiq(spec, "yam_pack_", [0.55, -2.08, 0.72], math.pi / 2.0)
  _attach_ur5e_with_robotiq(spec, "yam_pallet_", [-0.36, -2.08, 0.72], math.pi / 2.0)
  # The UR5e bases are sunk 6 cm into the packing bench, so each shoulder collision capsule sat
  # permanently inside the bench top. The solver answered that unresolvable overlap with an
  # effectively infinite contact force whose friction could seize the shoulder-pan joint (the
  # palletizer never swung to the clamshells). The mount is not a real contact: exclude it.
  for _p in ("yam_qc_", "yam_pack_", "yam_pallet_"):
    spec.add_exclude(bodyname1="world", bodyname2=f"{_p}shoulder_link")
  # 12a: Wash & Turnaround Bay (1x Franka Emika Panda)
  _attach_panda(spec, "so101_wash_", [2.48, 2.28, 0.64], -math.pi / 2.0)
  # 12b-12c: Autonomous Aisle Logistics (2x Unitree G1 Humanoids)
  _attach_g1_humanoid(
      spec,
      prefix="g1_dispatch_",
      init_xy=(-1.15, -0.48),
      init_yaw=-math.pi / 2.0,
      accent_rgba=(0.15, 0.72, 0.96, 1.0),
  )
  _attach_g1_humanoid(
      spec,
      prefix="g1_turnaround_",
      init_xy=(-1.40, 0.48),
      init_yaw=math.pi / 2.0,
      accent_rgba=(0.24, 0.86, 0.44, 1.0),
  )

  # =========================================================================
  # STATION & FACILITY CAMERAS (Overhead Perception + Overview)
  # =========================================================================
  def _add_cam_lookat(name: str, pos: list[float], target: list[float], fovy: float = 54.0) -> None:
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
    up /= np.linalg.norm(up)
    world.add_camera(
        name=name,
        pos=pos,
        xyaxes=[*right.tolist(), *up.tolist()],
        fovy=fovy,
    )

  # Campus overview, per-zone and fleet cameras (see campus.campus_cameras)
  for cam_name, _label, cam_pos, cam_tgt, cam_fovy in _campus.campus_cameras():
    _add_cam_lookat(cam_name, cam_pos, cam_tgt, fovy=cam_fovy)
  _add_cam_lookat("cam_north_line", [-0.5, -1.6, 2.9], [-0.5, 1.75, 0.85], fovy=50.0)
  _add_cam_lookat("cam_south_line", [0.8, 1.4, 2.8], [0.8, -1.70, 0.85], fovy=50.0)
  _add_cam_lookat("cam_aisle", [-4.6, 0.0, 2.3], [1.2, 0.0, 0.85], fovy=52.0)

  # Station perception cameras (used by vision.py + live Studio panel!)
  _add_cam_lookat("cam_prop_qc", [-3.56, 1.68, 1.76], [-3.56, 1.70, BENCH_Z], fovy=58.0)
  _add_cam_lookat("cam_nft_overhead", [-1.30, 1.68, 1.98], [-1.30, 1.70, BENCH_Z], fovy=56.0)
  # Fixed trellis camera for selective harvest: looks at the fruiting band from the belt side, so all
  # four vines are in view. (The FR3 head camera sits 14 cm from the trellis and its own arms hide
  # the two outer vines.)
  _add_cam_lookat("cam_harvest_trellis", [2.86, -1.22, 1.24], [2.86, -1.82, 1.15], fovy=55.0)
  _add_cam_lookat("cam_grade_qc", [1.70, -1.52, 1.64], [1.70, BELT_Y, BENCH_Z], fovy=54.0)
  _add_cam_lookat("cam_grade_pack", [0.45, -1.72, 1.66], [0.45, -1.70, BENCH_Z], fovy=56.0)
  _add_cam_lookat("cam_grade_pallet", [-0.35, -1.76, 1.68], [-0.35, -1.78, BENCH_Z], fovy=56.0)
  _add_cam_lookat("cam_wash_overhead", [2.62, 1.66, 1.60], [2.62, 1.68, BENCH_Z], fovy=56.0)
  _add_cam_lookat("cam_cold_dock", [-2.95, -0.65, 1.95], [-3.15, -1.65, BENCH_Z + 0.1], fovy=54.0)

  meta = FarmMetadata(
      seed=cfg.seed,
      robot_prefixes={
          "so101_loader": "so101_loader_",
          "so101_qc": "so101_qc_",
          "wxai_north": "wxai_north_",
          "wxai_south": "wxai_south_",
          "fr3_care": "fr3_care_",
          "fr3_harvest": "fr3_harvest_",
          "yam_qc": "yam_qc_",
          "yam_pack": "yam_pack_",
          "yam_pallet": "yam_pallet_",
          "so101_wash": "so101_wash_",
          "g1_dispatch": "g1_dispatch_",
          "g1_turnaround": "g1_turnaround_",
      },
      transfer_roller_acts=transfer_acts,
      harvest_roller_acts=harvest_acts,
      wash_roller_acts=wash_acts,
      roller_radius_transfer=0.012,
      roller_radius_harvest=0.013,
      roller_radius_wash=0.012,
      station_cameras=[
          "cam_prop_qc",
          "cam_nft_overhead",
          "fr3_care_cam_care_head",
          "fr3_harvest_cam_harvest_head",
          "cam_harvest_trellis",
          "cam_grade_qc",
          "cam_grade_pack",
          "cam_grade_pallet",
          "cam_wash_overhead",
          "cam_cold_dock",
      ],
      overview_cameras=[c[0] for c in _campus.campus_cameras()] + [
          "cam_north_line",
          "cam_south_line",
          "cam_aisle",
      ],
      plug_bodies=plug_bodies,
      seedling_bodies=seedling_bodies,
      lettuce_bodies=lettuce_bodies,
      damaged_leaf_bodies=damaged_leaf_bodies,
      flower_sites=flower_sites,
      vine_fruit_bodies=vine_fruit_bodies,
      belt_produce_bodies=belt_produce_bodies,
      bruised_reserve_bodies=bruised_reserve_bodies,
      clamshell_bodies=clamshell_bodies,
      crate_bodies=crate_bodies,
      tray_bodies=tray_bodies,
      spent_plug_bodies=spent_plug_bodies,
      landmarks={
          "prop_tray_load": [-3.64, 1.72, BENCH_Z],
          "prop_tray_qc": [qc_tray_x, qc_tray_y, BENCH_Z],
          "prop_reject_bin": [-2.95, 1.46, BENCH_Z + 0.08],
          "transfer_belt_start": [-2.88, TRANSFER_Y, BENCH_Z],
          "transfer_belt_end": [-2.00, TRANSFER_Y, BENCH_Z],
          "nft_transplant_slots": [-1.72, 1.78, BENCH_Z],
          "nft_respace_targets": [-1.22, 1.78, BENCH_Z],
          "nft_harvest_tray": [-0.74, 1.48, BENCH_Z + 0.03],
          "nft_spent_stand": [-1.40, 1.12, BENCH_Z],
          "care_compost_chute": [0.40, 1.66, BENCH_Z + 0.10],
          "harvest_belt_drop": [2.85, BELT_Y, BENCH_Z + 0.05],
          "yam_qc_compost": [1.94, -1.80, BENCH_Z + 0.10],
          "clamshell_tomato": [0.15, -1.82, BENCH_Z + 0.04],
          "clamshell_strawberry": [0.15, -2.14, BENCH_Z + 0.04],
          "crate_pickup": [-0.68, -1.78, BENCH_Z],
          "cold_dock_drop": [-3.40, -1.65, BENCH_Z],
          "cold_dock_replenish": [-2.86, -1.42, BENCH_Z],
          "wash_infeed": [2.48, TRANSFER_Y, BENCH_Z],
          "wash_waste_chute": [2.26, 1.54, BENCH_Z + 0.08],
          "wash_outfeed": [3.55, TRANSFER_Y, BENCH_Z],
          "prop_return_stand": [-3.80, 1.12, BENCH_Z],
      },
  )
  _add_core_dressing(spec)  # visual-only furniture detail (assets/packs/core); no-op if the pack is absent
  _optimize_and_dedup_meshes(spec)
  from bake_static_batches import bake_static_visual_batches
  bake_static_visual_batches(spec)
  return spec, meta
