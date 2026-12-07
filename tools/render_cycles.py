"""Film-quality (path-traced) rendering of the RoboFarm One sim with Blender Cycles.

MuJoCo still does all the physics. This tool replays a recorded episode (the cache written by
`tools/film_demo.py record`) and draws it with Cycles: sun + physical (Mars-tinted) sky through the glass dome,
soft ray-traced shadows, reflections, emissive grow lights that really light the plants, depth of
field and motion blur. It reuses the shot list and cameras of tools/film_demo.py.

  python tools/render_cycles.py stills --shots open,s1,s5 --at 0.5      # one still per shot
  python tools/render_cycles.py still  --still s4:0.62                   # one still at shot:u
  python tools/render_cycles.py shot   --shots s5                        # PNG frames + mp4 (resumable)
  python tools/render_cycles.py reel                                     # every shot + joined reel
  python tools/render_cycles.py blend                                    # self-contained .blend, whole reel baked
  python tools/render_cycles.py finish --raw DIR                         # lens + captions + mp4 for frames of that .blend

Options: --ep DIR (episode cache, default /tmp/video)  --out DIR (default /tmp/film)
         --size 1920x1080  --samples 96  --noise 0.04  --no-mblur  --no-dof  --no-overlays
         --sun-elev 46  --exposure 0.0  --device auto|cpu|gpu  --rebuild  --frames A:B  --draft

Needs the pip `bpy` module (Blender as a Python module). Renders on the GPU when Cycles finds one
(Metal / OptiX / CUDA / HIP / oneAPI), otherwise on the CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import bpy  # noqa: E402  (before bmesh)
import bmesh  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Quaternion, Vector  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

import film_demo as FD  # noqa: E402  (shot list, cameras, captions; no GL context is created on import)

G = mujoco.mjtGeom
ROLE = mujoco.mjtTextureRole
METAL_WORDS = ("steel", "stainless", "alu", "galvan", "brass", "chrome", "copper", "metal", "strut", "anod")
VISIBLE_GROUPS = (0, 1, 2)
INNER_FLOOR_R = 26.0


# ----------------------------------------------------------------------------------------------
# Episode playback without any GL renderer
# ----------------------------------------------------------------------------------------------
class Playback:
  def __init__(self, ep_dir: str) -> None:
    self.model = m = mujoco.MjModel.from_binary_path(os.path.join(ep_dir, "episode.mjb"))
    z = np.load(os.path.join(ep_dir, "episode.npz"))
    self.t, self.qpos, self.mp, self.mq = z["t"], z["qpos"], z["mocap_pos"], z["mocap_quat"]
    self.data = mujoco.MjData(m)
    self._dq = np.zeros(m.nv)
    self._bid: dict[str, int] = {}
    self.set_time(float(self.t[0]))

  set_time = FD.Episode.set_time
  body = FD.Episode.body

  def geom_poses(self, ids: np.ndarray):
    d = self.data
    pos = d.geom_xpos[ids].copy()
    quat = np.zeros((len(ids), 4))
    q = np.zeros(4)
    for k, g in enumerate(ids):
      mujoco.mju_mat2Quat(q, d.geom_xmat[g])
      quat[k] = q
    return pos, quat


# ----------------------------------------------------------------------------------------------
# MuJoCo model -> Blender scene
# ----------------------------------------------------------------------------------------------
def visible_geoms(m: mujoco.MjModel) -> np.ndarray:
  out = []
  for g in range(m.ngeom):
    if int(m.geom_group[g]) not in VISIBLE_GROUPS:
      continue
    if geom_rgba(m, g)[3] < 0.01:
      continue
    if m.geom_type[g] in (G.mjGEOM_HFIELD, G.mjGEOM_SDF):
      continue
    out.append(g)
  return np.array(out, int)


def geom_rgba(m: mujoco.MjModel, g: int) -> np.ndarray:
  """MuJoCo rule: the material colour is used unless the geom overrides the default grey."""
  rgba = m.geom_rgba[g]
  mid = int(m.geom_matid[g])
  if mid >= 0 and np.allclose(rgba, (0.5, 0.5, 0.5, 1.0)):
    return m.mat_rgba[mid]
  return rgba


def _tex_image(m: mujoco.MjModel, tid: int, cache: str, srgb: bool):
  name = f"mjtex_{tid}"
  img = bpy.data.images.get(name)
  if img is None:
    path = os.path.join(cache, f"{name}.png")
    if not os.path.isfile(path):
      w, h, c = int(m.tex_width[tid]), int(m.tex_height[tid]), int(m.tex_nchannel[tid])
      a = m.tex_data[m.tex_adr[tid]: m.tex_adr[tid] + w * h * c].reshape(h, w, c)
      # MuJoCo stores rows bottom-up (GL); PNG files are top-down
      Image.fromarray(a[::-1].squeeze() if c == 1 else a[::-1]).save(path)
    img = bpy.data.images.load(path)
    img.name = name
  img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
  return img


def _mat_name(m: mujoco.MjModel, mid: int) -> str:
  return m.material(mid).name if mid >= 0 else ""


def make_material(m: mujoco.MjModel, mid: int, rgba, has_uv: bool, cache: str, look: dict):
  rgba = [float(c) for c in rgba]
  key = f"M{mid}_{int(has_uv)}_" + "_".join(f"{int(round(c * 255)):02x}" for c in rgba)
  mat = bpy.data.materials.get(key)
  if mat is not None:
    return mat
  mat = bpy.data.materials.new(key)
  mat.use_nodes = True
  nt = mat.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  name = _mat_name(m, mid).lower()
  emission = float(m.mat_emission[mid]) if mid >= 0 else 0.0
  spec = float(m.mat_specular[mid]) if mid >= 0 else 0.5
  shin = float(m.mat_shininess[mid]) if mid >= 0 else 0.5
  rough = float(m.mat_roughness[mid]) if mid >= 0 else -1.0
  metal = float(m.mat_metallic[mid]) if mid >= 0 else -1.0
  tex = {r: int(m.mat_texid[mid, int(r)]) for r in (ROLE.mjTEXROLE_RGB, ROLE.mjTEXROLE_NORMAL, ROLE.mjTEXROLE_ROUGHNESS,
                                                   ROLE.mjTEXROLE_RGBA)} if mid >= 0 else {}
  t_rgb = tex.get(ROLE.mjTEXROLE_RGB, -1)
  if t_rgb < 0:
    t_rgb = tex.get(ROLE.mjTEXROLE_RGBA, -1)
  if t_rgb >= 0 and m.tex_type[t_rgb] != mujoco.mjtTexture.mjTEXTURE_2D:
    t_rgb = -1
  t_nrm, t_rgh = tex.get(ROLE.mjTEXROLE_NORMAL, -1), tex.get(ROLE.mjTEXROLE_ROUGHNESS, -1)
  if rough < 0 or (rough >= 0.999 and t_rgh < 0 and shin not in (0.5,)):
    # classic-only materials: derive a plausible roughness from the Phong terms
    rough = float(np.clip(1.0 - 0.75 * shin - 0.15 * spec, 0.12, 0.95))
  if metal < 0:
    metal = 0.9 if any(w in name for w in METAL_WORDS) and "paint" not in name and "powder" not in name else 0.0
  alpha = rgba[3]

  # -- thin glass / film: transparent + sharp reflection, lets sun and shadows through cheaply
  decal = any(w in name for w in ("wear_dust", "wear_stain", "wear_tyre", "wear_wet", "decal"))
  if alpha < 0.62 and emission < 0.05 and not decal:
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    k = 0.30 * alpha
    tr.inputs["Color"].default_value = (1 - k * (1 - rgba[0]), 1 - k * (1 - rgba[1]), 1 - k * (1 - rgba[2]), 1.0)
    gl = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.35 if ("mist" in name or "etfe" in name or "film" in name or "frit" in name) else 0.015
    fr = nt.nodes.new("ShaderNodeFresnel")
    fr.inputs["IOR"].default_value = 1.5
    mix = nt.nodes.new("ShaderNodeMixShader")
    if "mist" in name:
      fac = nt.nodes.new("ShaderNodeValue"); fac.outputs[0].default_value = 0.06
      nt.links.new(fac.outputs[0], mix.inputs[0])
    elif "frit" in name or "etfe" in name:
      dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
      dif.inputs["Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
      fac = nt.nodes.new("ShaderNodeValue"); fac.outputs[0].default_value = min(0.75, alpha * 1.6)
      nt.links.new(fac.outputs[0], mix.inputs[0])
      gl = dif
    else:
      # Schlick reflectance from |N.V| so panes seen from their back face do not turn into mirrors
      lw = nt.nodes.new("ShaderNodeLayerWeight")
      lw.inputs["Blend"].default_value = 0.5
      pw = nt.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 5.0
      ma = nt.nodes.new("ShaderNodeMath"); ma.operation = "MULTIPLY_ADD"
      ma.inputs[1].default_value = 0.96; ma.inputs[2].default_value = 0.04
      nt.links.new(lw.outputs["Facing"], pw.inputs[0])
      nt.links.new(pw.outputs[0], ma.inputs[0])
      nt.links.new(ma.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    mat["film_glass"] = 1
    return mat

  p = nt.nodes.new("ShaderNodeBsdfPrincipled")
  nt.links.new(p.outputs[0], out.inputs["Surface"])
  p.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
  p.inputs["Roughness"].default_value = rough
  p.inputs["Metallic"].default_value = metal
  if "Specular IOR Level" in p.inputs:
    p.inputs["Specular IOR Level"].default_value = float(np.clip(0.25 + spec * 0.5, 0.0, 1.0))
  coord = None

  def tex_node(tid: int, srgb: bool):
    nonlocal coord
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = _tex_image(m, tid, cache, srgb)
    if coord is None:
      tc = nt.nodes.new("ShaderNodeTexCoord")
      mp = nt.nodes.new("ShaderNodeMapping")
      rep = m.mat_texrepeat[mid]
      mp.inputs["Scale"].default_value = (float(rep[0]), float(rep[1]), 1.0)
      nt.links.new(tc.outputs["UV" if has_uv else "Object"], mp.inputs["Vector"])
      coord = mp
    if not has_uv:
      n.projection = "BOX"
      n.projection_blend = 0.15
    nt.links.new(coord.outputs[0], n.inputs["Vector"])
    return n

  if t_rgb >= 0:
    tn = tex_node(t_rgb, True)
    if np.allclose(rgba[:3], 1.0, atol=0.01):
      nt.links.new(tn.outputs["Color"], p.inputs["Base Color"])
      col_out = tn.outputs["Color"]
    else:
      mul = nt.nodes.new("ShaderNodeMix")
      mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
      mul.inputs["Factor"].default_value = 1.0
      nt.links.new(tn.outputs["Color"], mul.inputs["A"])
      mul.inputs["B"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
      nt.links.new(mul.outputs["Result"], p.inputs["Base Color"])
      col_out = mul.outputs["Result"]
  else:
    col_out = None
  if t_rgh >= 0 and m.tex_type[t_rgh] == mujoco.mjtTexture.mjTEXTURE_2D:
    rn = tex_node(t_rgh, False)
    nt.links.new(rn.outputs["Color"], p.inputs["Roughness"])
  if t_nrm >= 0 and has_uv and m.tex_type[t_nrm] == mujoco.mjtTexture.mjTEXTURE_2D:
    nn = tex_node(t_nrm, False)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.0
    nt.links.new(nn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], p.inputs["Normal"])
  if emission > 0.0:
    strength = look["led"] * emission if emission >= 0.75 else look["glow"] * emission
    if col_out is not None:
      nt.links.new(col_out, p.inputs["Emission Color"])
    else:
      p.inputs["Emission Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
    p.inputs["Emission Strength"].default_value = strength
  if decal:
    p.inputs["Alpha"].default_value = alpha
    p.inputs["Roughness"].default_value = 0.25 if "wet" in name else 0.85
    mat["film_glass"] = 1  # floor marks never cast shadows
  elif alpha < 0.999:
    if "water" in name:
      p.inputs["Transmission Weight"].default_value = 0.9
      p.inputs["Roughness"].default_value = 0.03
      p.inputs["IOR"].default_value = 1.33
    else:
      p.inputs["Alpha"].default_value = alpha
  # a thin clear coat on painted / plastic robot shells and produce gives the wet highlight of real parts
  if metal < 0.5 and rough < 0.45 and "Coat Weight" in p.inputs and emission <= 0:
    p.inputs["Coat Weight"].default_value = 0.25
    p.inputs["Coat Roughness"].default_value = 0.08
  return mat


def _mesh_from_arrays(name: str, verts, faces, loop_normals=None, loop_uv=None):
  me = bpy.data.meshes.new(name)
  nv, nf = len(verts), len(faces)
  me.vertices.add(nv)
  me.loops.add(nf * 3)
  me.polygons.add(nf)
  me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
  me.loops.foreach_set("vertex_index", np.asarray(faces, np.int32).ravel())
  me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
  try:
    me.polygons.foreach_set("loop_total", np.full(nf, 3, np.int32))
  except Exception:  # derived in recent Blender
    pass
  me.update(calc_edges=True)
  if loop_uv is not None:
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.asarray(loop_uv, np.float32).ravel())
  me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
  if loop_normals is not None:
    n = np.asarray(loop_normals, np.float32)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-8, n / np.maximum(ln, 1e-8), np.array([[0, 0, 1.0]], np.float32))
    try:
      me.normals_split_custom_set(n.tolist())
    except Exception as e:  # keep going with smooth shading
      print("custom normals failed for", name, e)
  return me


def mj_mesh(m: mujoco.MjModel, mid: int):
  name = f"mj_mesh_{mid}"
  me = bpy.data.meshes.get(name)
  if me is not None:
    return me, bool(me.uv_layers)
  va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
  fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
  verts = m.mesh_vert[va: va + vn]
  faces = m.mesh_face[fa: fa + fn]
  normals = None
  if m.mesh_normalnum[mid] > 0:
    na = int(m.mesh_normaladr[mid])
    normals = m.mesh_normal[na: na + int(m.mesh_normalnum[mid])][m.mesh_facenormal[fa: fa + fn].ravel()]
  uv = None
  if m.mesh_texcoordadr[mid] >= 0 and m.mesh_texcoordnum[mid] > 0:
    ta = int(m.mesh_texcoordadr[mid])
    uv = m.mesh_texcoord[ta: ta + int(m.mesh_texcoordnum[mid])][m.mesh_facetexcoord[fa: fa + fn].ravel()]
  mname = m.mesh(mid).name
  robot_like = uv is None and "__" not in mname and not mname.startswith(("cp_", "sr_", "baked_"))
  if robot_like:
    # Web-optimised robot shells arrive split at every smoothing seam, some with flipped faces. A ray tracer
    # shows those as cracks and dark patches, so weld them, make the winding consistent and re-derive normals.
    me = _mesh_from_arrays(name, verts, faces, None, None)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=3e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    try:
      me.set_sharp_from_angle(angle=math.radians(38))
    except Exception:
      pass
    return me, False
  return _mesh_from_arrays(name, verts, faces, normals, uv), uv is not None


def _bm_to_mesh(name: str, bm, smooth: bool = True, bevel: float = 0.0):
  if bevel > 0:
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, profile=0.5, affect="EDGES")
  bmesh.ops.triangulate(bm, faces=bm.faces[:])
  me = bpy.data.meshes.new(name)
  bm.to_mesh(me)
  bm.free()
  me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth, bool))
  return me


def primitive_mesh(gtype: int, size) -> "bpy.types.Mesh":
  sx, sy, sz = (float(round(v, 5)) for v in size)
  name = f"prim_{gtype}_{sx}_{sy}_{sz}"
  me = bpy.data.meshes.get(name)
  if me is not None:
    return me
  bm = bmesh.new()
  if gtype == G.mjGEOM_BOX:
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
      v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
    b = min(0.004, 0.18 * min(sx, sy, sz))
    me = _bm_to_mesh(name, bm, smooth=False, bevel=b if b > 0.0004 else 0.0)
    return me
  if gtype == G.mjGEOM_SPHERE:
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=sx)
  elif gtype == G.mjGEOM_ELLIPSOID:
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1.0)
    for v in bm.verts:
      v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
  elif gtype == G.mjGEOM_CYLINDER:
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=48, radius1=sx, radius2=sx, depth=2.0 * sy)
    me = _bm_to_mesh(name, bm, smooth=True, bevel=0.0)
    # crisp cap edge: split by angle through custom shading
    try:
      me.set_sharp_from_angle(angle=math.radians(40))
    except Exception:
      pass
    return me
  elif gtype == G.mjGEOM_CAPSULE:
    if True:
      bm = bmesh.new()
      n, rings = 40, 10
      prof = [(sx * math.cos(a), -sy + sx * math.sin(a)) for a in np.linspace(-math.pi / 2, 0, rings)]
      prof += [(sx * math.cos(a), sy + sx * math.sin(a)) for a in np.linspace(0, math.pi / 2, rings)]
      vs = []
      for r, z in prof:
        vs.append([bm.verts.new((r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z)) for k in range(n)])
      for i in range(len(vs) - 1):
        for k in range(n):
          a, b, c, d = vs[i][k], vs[i][(k + 1) % n], vs[i + 1][(k + 1) % n], vs[i + 1][k]
          if (a.co - b.co).length < 1e-9:
            bm.faces.new((a, c, d))
          elif (c.co - d.co).length < 1e-9:
            bm.faces.new((a, b, c))
          else:
            bm.faces.new((a, b, c, d))
      bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
  elif gtype == G.mjGEOM_PLANE:
    if sx <= 0 or sy <= 0:
      # infinite plane: keep the sim's floor look under the building, farmland takes over outside (see build_scene)
      bmesh.ops.create_circle(bm, cap_ends=True, segments=96, radius=INNER_FLOOR_R)
    else:
      vs = [bm.verts.new(c) for c in ((-sx, -sy, 0), (sx, -sy, 0), (sx, sy, 0), (-sx, sy, 0))]
      bm.faces.new(vs)
    return _bm_to_mesh(name, bm, smooth=False)
  else:
    bmesh.ops.create_cube(bm, size=0.02)
  return _bm_to_mesh(name, bm, smooth=True)


def ground_material():
  """The MuJoCo floor plane runs to the horizon; outside the modelled park it becomes rolling farmland."""
  mat = bpy.data.materials.get("film_ground")
  if mat is not None:
    return mat
  mat = bpy.data.materials.new("film_ground")
  mat.use_nodes = True
  nt = mat.node_tree
  p = nt.nodes["Principled BSDF"]
  tc = nt.nodes.new("ShaderNodeTexCoord")
  big = nt.nodes.new("ShaderNodeTexNoise"); big.inputs["Scale"].default_value = 0.012; big.inputs["Detail"].default_value = 6.0
  fine = nt.nodes.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value = 0.9; fine.inputs["Detail"].default_value = 8.0
  ramp = nt.nodes.new("ShaderNodeValToRGB")
  ramp.color_ramp.elements[0].position = 0.35; ramp.color_ramp.elements[0].color = (0.045, 0.11, 0.022, 1)
  ramp.color_ramp.elements[1].position = 0.70; ramp.color_ramp.elements[1].color = (0.16, 0.20, 0.055, 1)
  mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.inputs["Factor"].default_value = 0.55
  nt.links.new(tc.outputs["Object"], big.inputs["Vector"])
  nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
  nt.links.new(big.outputs["Fac" if "Fac" in big.outputs else 0], ramp.inputs[0])
  nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
  nt.links.new(fine.outputs["Color"], mix.inputs["B"])
  nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
  p.inputs["Roughness"].default_value = 0.95
  return mat


def build_scene(pb: Playback, cache: str, look: dict) -> dict:
  """Creates one Blender object per visible geom (meshes shared between instances)."""
  m = pb.model
  t0 = time.time()
  bpy.ops.wm.read_factory_settings(use_empty=True)
  scene = bpy.context.scene
  coll = bpy.data.collections.new("mujoco")
  scene.collection.children.link(coll)
  ids = visible_geoms(m)
  pb.set_time(float(pb.t[0]))
  pos, quat = pb.geom_poses(ids)
  for k, g in enumerate(ids):
    gt = int(m.geom_type[g])
    if gt == G.mjGEOM_MESH:
      me, has_uv = mj_mesh(m, int(m.geom_dataid[g]))
    else:
      me, has_uv = primitive_mesh(gt, m.geom_size[g]), False
    ob = bpy.data.objects.new(f"g{g:05d}", me)
    coll.objects.link(ob)
    ob.rotation_mode = "QUATERNION"
    ob.location = pos[k]
    ob.rotation_quaternion = quat[k]
    mat = make_material(m, int(m.geom_matid[g]), geom_rgba(m, g), has_uv, cache, look)
    if not ob.material_slots:
      me.materials.append(None) if not me.materials else None
    ob.material_slots[0].link = "OBJECT"
    ob.material_slots[0].material = mat
    ob["mj_geom"] = int(g)
    ob["mj_name"] = m.geom(g).name
  bm = bmesh.new()
  h = 3000.0
  bm.faces.new([bm.verts.new(c) for c in ((-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0))])
  gm = _bm_to_mesh("film_ground", bm, smooth=False)
  gm.materials.append(ground_material())
  go = bpy.data.objects.new("film_ground", gm)
  go.location = (0, 0, -0.04)
  coll.objects.link(go)
  print(f"scene bridge: {len(ids)} objects, {len(bpy.data.meshes)} meshes, {len(bpy.data.materials)} materials, "
        f"{len(bpy.data.images)} images in {time.time() - t0:.0f}s", flush=True)
  return {"ids": ids}


# ----------------------------------------------------------------------------------------------
# Lighting, camera and render settings
# ----------------------------------------------------------------------------------------------
def setup_world(look: dict) -> None:
  scene = bpy.context.scene
  world = bpy.data.worlds.new("sky")
  scene.world = world
  world.use_nodes = True
  nt = world.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputWorld")
  bg = nt.nodes.new("ShaderNodeBackground")
  sky = nt.nodes.new("ShaderNodeTexSky")
  kinds = [e.identifier for e in sky.bl_rna.properties["sky_type"].enum_items]
  for want in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
    if want in kinds:
      sky.sky_type = want
      break
  elev, rot = math.radians(look["sun_elev"]), math.radians(look["sun_rot"])
  for attr, val in (("sun_elevation", elev), ("sun_rotation", rot), ("sun_size", math.radians(1.6)),
                    ("sun_intensity", 1.0), ("air_density", 0.6), ("dust_density", 4.0),
                    ("aerosol_density", 1.0), ("ozone_density", 1.0), ("sun_disc", True)):
    if hasattr(sky, attr):
      try:
        setattr(sky, attr, val)
      except Exception:
        pass
  if sky.sky_type == "HOSEK_WILKIE":
    sky.sun_direction = (math.sin(rot) * math.cos(elev), math.cos(rot) * math.cos(elev), math.sin(elev))
  bg.inputs["Strength"].default_value = look["sky"]
  # Mars: suspended iron-oxide dust turns the physical sky butterscotch (same look as the viewer's sky cube)
  tint = nt.nodes.new("ShaderNodeMix")
  tint.data_type = "RGBA"
  tint.blend_type = "MULTIPLY"
  tint.inputs[0].default_value = 1.0
  ca, cb = [i for i in tint.inputs if i.type == "RGBA"][:2]          # (Mix has one A/B pair per data type)
  cb.default_value = (1.0, 0.66, 0.46, 1.0)
  nt.links.new(sky.outputs[0], ca)
  nt.links.new([o for o in tint.outputs if o.type == "RGBA"][0], bg.inputs["Color"])
  nt.links.new(bg.outputs[0], out.inputs["Surface"])
  print("sky:", sky.sky_type, flush=True)


def pick_device(want: str) -> str:
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  dev = "CPU"
  if want in ("auto", "gpu"):
    try:
      prefs = bpy.context.preferences.addons["cycles"].preferences
      for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
          prefs.compute_device_type = kind
        except Exception:
          continue
        prefs.get_devices() if hasattr(prefs, "get_devices") else None
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
          for d in prefs.devices:
            d.use = d.type == kind
          dev = "GPU"
          print("Cycles device:", kind, [d.name for d in gpus], flush=True)
          break
    except Exception as e:
      print("GPU probe failed:", e)
  scene.cycles.device = dev
  if dev == "CPU":
    print("Cycles device: CPU,", os.cpu_count(), "threads", flush=True)
  return dev


def setup_render(a, look: dict) -> None:
  scene = bpy.context.scene
  w, h = a.size
  r = scene.render
  r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
  r.fps = FD.FPS
  r.image_settings.file_format = "PNG"
  r.image_settings.color_mode = "RGB"
  r.use_persistent_data = True
  r.use_motion_blur = not a.no_mblur
  r.motion_blur_shutter = 0.5
  try:
    r.motion_blur_position = "CENTER"
  except Exception:
    pass
  r.film_transparent = False
  c = scene.cycles
  c.samples = a.samples
  c.use_adaptive_sampling = True
  c.adaptive_threshold = a.noise
  c.adaptive_min_samples = 16
  c.use_denoising = True
  try:
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "ACCURATE"
  except Exception as e:
    print("denoiser:", e)
  c.max_bounces = 6 if not a.draft else 4
  c.diffuse_bounces = 3 if not a.draft else 2
  c.glossy_bounces = 3 if not a.draft else 2
  c.transmission_bounces = 8
  c.transparent_max_bounces = 24
  c.volume_bounces = 0
  c.caustics_reflective = False
  c.caustics_refractive = False
  c.sample_clamp_indirect = 6.0
  c.sample_clamp_direct = 0.0
  c.blur_glossy = 0.6
  c.use_light_tree = True
  try:
    c.debug_use_spatial_splits = False
    c.debug_use_compact_bvh = True
  except Exception:
    pass
  c.pixel_filter_type = "BLACKMAN_HARRIS"
  c.filter_width = 1.5
  vs = scene.view_settings
  for vt in ("AgX", "Filmic", "Standard"):
    try:
      vs.view_transform = vt
      break
    except Exception:
      continue
  for lk in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Base Contrast", "None"):
    try:
      vs.look = lk
      break
    except Exception:
      continue
  vs.exposure = look["exposure"]
  try:
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
  except Exception:
    pass
  print("view transform:", vs.view_transform, "| look:", vs.look, flush=True)


def get_camera():
  scene = bpy.context.scene
  cam = bpy.data.objects.get("film_cam")
  if cam is None:
    cd = bpy.data.cameras.new("film_cam")
    cam = bpy.data.objects.new("film_cam", cd)
    scene.collection.objects.link(cam)
  cam.rotation_mode = "QUATERNION"
  cam.data.sensor_fit = "VERTICAL"
  cam.data.sensor_height = 24.0
  cam.data.clip_start, cam.data.clip_end = 0.02, 4000.0
  scene.camera = cam
  return cam


def cam_pose(pos, tgt):
  d = Vector(tgt) - Vector(pos)
  return d.to_track_quat("-Z", "Y"), d.length


# ----------------------------------------------------------------------------------------------
# Baking recorded physics into Blender animation
# ----------------------------------------------------------------------------------------------
def shot_by_name(name: str):
  for si, sh in enumerate(FD.SHOTS):
    if sh[0] == name:
      return si, sh
  raise SystemExit(f"unknown shot {name}; have {[s[0] for s in FD.SHOTS]}")


def clear_animation() -> None:
  for ob in bpy.data.objects:
    if ob.animation_data is not None:
      ob.animation_data_clear()
  for cd in bpy.data.cameras:
    if cd.animation_data is not None:
      cd.animation_data_clear()
  for act in list(bpy.data.actions):
    bpy.data.actions.remove(act)


def bake(pb: Playback, ids: np.ndarray, samples: list[tuple[float, float]], shot, a, frame0: int = 0) -> None:
  """samples: [(u, sim_t)] one per Blender frame starting at frame0. Keys movers + camera."""
  name, sec, keys, step, camfn = shot
  cam = get_camera()
  P, Q, C = [], [], []
  for u, t in samples:
    pb.set_time(t)
    p, q = pb.geom_poses(ids)
    P.append(p); Q.append(q)
    c = camfn(pb, float(np.clip(u, 0.0, 1.0)))
    C.append((np.asarray(c[0], float), np.asarray(c[1], float), float(c[2])))
  P = np.array(P); Q = np.array(Q)
  # keep quaternion signs continuous so linear interpolation never takes the long way round
  for k in range(1, len(Q)):
    flip = np.sum(Q[k] * Q[k - 1], axis=1) < 0
    Q[k][flip] *= -1.0
  moving = (np.abs(P - P[0]).max(axis=(0, 2)) > 1e-5) | (np.abs(Q - Q[0]).max(axis=(0, 2)) > 1e-5)
  obs = [bpy.data.objects[f"g{g:05d}"] for g in ids]
  for j, ob in enumerate(obs):
    ob.location = P[0, j]
    ob.rotation_quaternion = Q[0, j]
  mv = np.where(moving)[0]
  for k in range(len(samples)):
    f = frame0 + k
    for j in mv:
      ob = obs[j]
      ob.location = P[k, j]
      ob.rotation_quaternion = Q[k, j]
      ob.keyframe_insert("location", frame=f)
      ob.keyframe_insert("rotation_quaternion", frame=f)
    pos, tgt, fovy = C[k]
    q, dist = cam_pose(pos, tgt)
    if k > 0 and cam.rotation_quaternion.dot(q) < 0:
      q.negate()
    cam.location = pos
    cam.rotation_quaternion = q
    cam.data.lens = 12.0 / math.tan(math.radians(fovy) / 2.0)
    # subtle, realistic depth of field: stopped down on close-ups so the whole subject stays sharp
    close = dist < 6.0
    cam.data.dof.use_dof = bool(close and not a.no_dof)
    cam.data.dof.focus_distance = dist
    cam.data.dof.aperture_fstop = 11.0 if dist < 1.2 else (8.0 if dist < 2.5 else 5.6)
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_quaternion", frame=f)
    cam.data.keyframe_insert("lens", frame=f)
    cam.data.dof.keyframe_insert("focus_distance", frame=f)
  print(f"baked {len(samples)} frames, {len(mv)} moving objects of {len(obs)}", flush=True)


def shot_samples(shot, frames: list[int]) -> list[tuple[float, float]]:
  """(u, sim_t) for the given video frame indices of a shot (indices may run one past each end)."""
  n = int(round(shot[1] * FD.FPS))
  keys = shot[2]
  out = []
  for k in frames:
    u = k / max(n - 1, 1)
    uc = float(np.clip(u, 0.0, 1.0))
    t = FD.remap(keys, uc)
    if u < 0 or u > 1:  # extrapolate sim time so motion blur stays right on the first / last frame
      du = 1.0 / max(n - 1, 1)
      slope = (FD.remap(keys, min(uc + du, 1.0)) - FD.remap(keys, max(uc - du, 0.0))) / (2 * du if 0 < uc < 1 else du)
      t = t + slope * (u - uc)
    out.append((u, float(t)))
  return out


# ----------------------------------------------------------------------------------------------
# Finishing: lens + film response, captions (2D, after the ray tracer)
# ----------------------------------------------------------------------------------------------
class Finish:
  def __init__(self, w: int, h: int) -> None:
    self.w, self.h = w, h
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    self.nx, self.ny = (x - w / 2) / (w / 2), (y - h / 2) / (w / 2)
    r2 = self.nx ** 2 + self.ny ** 2
    self.vig = (1.0 / (1.0 + 0.32 * r2) ** 2)[..., None]
    self.r2 = r2
    self.post = FD.Post(w, h)

  def lens(self, im: np.ndarray, seed: int = 0) -> np.ndarray:
    f = im.astype(np.float32) / 255.0
    # bloom from the hottest pixels (emissive lights, sun glints)
    lum = f.max(axis=-1, keepdims=True)
    hot = f * np.clip((lum - 0.86) / 0.14, 0, 1)
    small = Image.fromarray((hot * 255).astype(np.uint8)).resize((self.w // 6, self.h // 6), Image.BILINEAR)
    glow = np.asarray(small.filter(ImageFilter.GaussianBlur(7)).resize((self.w, self.h), Image.BILINEAR), np.float32) / 255.0
    f = 1.0 - (1.0 - f) * (1.0 - 0.45 * glow)
    # a touch of lateral chromatic aberration towards the corners
    sh = 1.2 * self.w / 1920.0
    red = np.asarray(Image.fromarray((f[..., 0] * 255).astype(np.uint8)).resize((int(self.w + 2 * sh), int(self.h + 2 * sh * self.h / self.w)), Image.BICUBIC))
    oy, ox = (red.shape[0] - self.h) // 2, (red.shape[1] - self.w) // 2
    f[..., 0] = red[oy: oy + self.h, ox: ox + self.w].astype(np.float32) / 255.0
    # gentle print-film contrast and a little extra colour
    f = np.clip(f, 0, 1)
    f = f + 0.10 * (f * f * (3.0 - 2.0 * f) - f) * 2.0
    lum2 = f.mean(axis=-1, keepdims=True)
    f = lum2 + (f - lum2) * 1.10
    f *= self.vig
    # fine film grain, stronger in the mid tones
    rng = np.random.default_rng(seed)
    g = rng.normal(0.0, 1.0, (self.h, self.w, 1)).astype(np.float32)
    mid = 1.0 - np.abs(f.mean(axis=-1, keepdims=True) - 0.45) * 1.4
    f += g * 0.012 * np.clip(mid, 0.2, 1.0)
    return (np.clip(f, 0, 1) * 255.0 + 0.5).astype(np.uint8)

  def overlays(self, im: np.ndarray, si: int, k: int, n: int) -> np.ndarray:
    name, sec, keys, step, cam = FD.SHOTS[si]
    post = self.post
    if step is not None:
      first = si == 0 or FD.SHOTS[si - 1][3] != step
      al = FD.ease(k / 7.0) if first else 1.0
      last = si == len(FD.SHOTS) - 1 or FD.SHOTS[si + 1][3] != step
      if last:
        al = min(al, FD.ease((n - 1 - k) / 4.0 + 0.4))
      num, title, sub = FD.STEPS[step]
      im = post.caption(im, num, title, getattr(FD, "SHOT_LINES", {}).get(name, sub), al, step)
    if name == "open":
      im = post.card(im, FD.TITLE[0], FD.TITLE[1], min(FD.ease(k / 5.0 + 0.3), FD.ease((n - 1 - k) / 12.0)), dim=0.25)
    if name == "close":
      im = post.card(im, FD.END[0], FD.END[1], FD.ease((k - n * 0.42) / 14.0), dim=0.55, tag=FD.END[2])
    return im


# ----------------------------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------------------------
def prepare(a):
  """Loads (or builds and caches) the static Blender scene for the episode model."""
  look = {"sun_elev": a.sun_elev, "sun_rot": a.sun_rot, "sky": a.sky, "exposure": a.exposure, "led": a.led, "glow": a.glow}
  pb = Playback(a.ep)
  mjb = os.path.join(a.ep, "episode.mjb")
  st = os.stat(mjb)
  tag = hashlib.md5(f"{st.st_size}_{int(st.st_mtime)}_{a.led}_{a.glow}_v12".encode()).hexdigest()[:10]
  cache = os.path.join(a.out, "cache")
  os.makedirs(os.path.join(cache, "tex"), exist_ok=True)
  base = os.path.join(cache, f"scene_{tag}.blend")
  if os.path.isfile(base) and not a.rebuild:
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=base)
    ids = visible_geoms(pb.model)
    print(f"loaded cached scene {base} in {time.time() - t0:.0f}s", flush=True)
  else:
    ids = build_scene(pb, os.path.join(cache, "tex"), look)["ids"]
    bpy.ops.wm.save_as_mainfile(filepath=base, compress=False)
    print("cached scene ->", base, flush=True)
  # Glazing never shadows: sun and sky light pass straight through (as through clean glass), which
  # saves a transparent-shadow lookup on almost every light sample inside the dome.
  for ob in bpy.data.objects:
    if ob.type == "MESH" and ob.material_slots and ob.material_slots[0].material is not None:
      if ob.material_slots[0].material.get("film_glass"):
        ob.visible_shadow = False
  if os.environ.get("FILM_HIDE_GLASS"):
    for ob in bpy.data.objects:
      if "glass" in str(ob.get("mj_name", "")):
        ob.hide_render = True
  setup_world(look)
  pick_device(a.device)
  setup_render(a, look)
  get_camera()
  return pb, ids


def render_frame(path: str, frame: int) -> float:
  scene = bpy.context.scene
  scene.frame_set(frame)
  scene.render.filepath = path
  t0 = time.time()
  bpy.ops.render.render(write_still=True)
  return time.time() - t0


def cmd_stills(a) -> None:
  pb, ids = prepare(a)
  fin = Finish(*a.size)
  wanted = []
  if a.still:
    for item in a.still.split(","):
      nm, uu = item.split(":")
      wanted.append((nm, float(uu)))
  else:
    for sh in FD.SHOTS:
      if a.shots and sh[0] not in a.shots:
        continue
      for uu in a.at:
        wanted.append((sh[0], uu))
  os.makedirs(os.path.join(a.out, "stills"), exist_ok=True)
  for nm, uu in wanted:
    si, shot = shot_by_name(nm)
    n = int(round(shot[1] * FD.FPS))
    k = int(round(uu * (n - 1)))
    clear_animation()
    bake(pb, ids, shot_samples(shot, [k - 1, k, k + 1]), shot, a, frame0=0)
    raw = os.path.join(a.out, "stills", f"raw_{nm}_{int(uu * 100):03d}.png")
    dt = render_frame(raw, 1)
    im = fin.lens(np.asarray(Image.open(raw).convert("RGB")), seed=k)
    if not a.no_overlays:
      im = fin.overlays(im, si, k, n)
    out = os.path.join(a.out, "stills", f"cycles_{nm}_{int(uu * 100):03d}.png")
    Image.fromarray(im).save(out)
    print(f"still {nm}:{uu:.2f}  {dt:.0f}s  -> {out}", flush=True)


def cmd_shots(a, names: list[str]) -> list[str]:
  pb, ids = prepare(a)
  fin = Finish(*a.size)
  segs = []
  for nm in names:
    si, shot = shot_by_name(nm)
    n = int(round(shot[1] * FD.FPS))
    lo, hi = (0, n) if a.frames is None else (max(0, a.frames[0]), min(n, a.frames[1]))
    raw_dir = os.path.join(a.out, "frames", nm, "raw")
    fin_dir = os.path.join(a.out, "frames", nm, "final")
    os.makedirs(raw_dir, exist_ok=True); os.makedirs(fin_dir, exist_ok=True)
    todo = [k for k in range(lo, hi) if not os.path.isfile(os.path.join(raw_dir, f"{k:04d}.png"))]
    if todo:
      clear_animation()
      # Blender frame f = video frame f - 1, with one pad frame each side for motion blur
      bake(pb, ids, shot_samples(shot, list(range(-1, n + 1))), shot, a, frame0=0)
      t0 = time.time()
      for i, k in enumerate(todo):
        render_frame(os.path.join(raw_dir, f"{k:04d}.png"), k + 1)
        print(f"  {nm} frame {k + 1}/{n}  {(time.time() - t0) / (i + 1):.0f} s/frame", flush=True)
    for k in range(lo, hi):
      im = fin.lens(np.asarray(Image.open(os.path.join(raw_dir, f"{k:04d}.png")).convert("RGB")), seed=k)
      if not a.no_overlays:
        im = fin.overlays(im, si, k, n)
      if k == 0 and si > 0:
        im = (im.astype(np.float32) * 0.55).astype(np.uint8)
      Image.fromarray(im).save(os.path.join(fin_dir, f"{k:04d}.png"))
    seg = os.path.join(a.out, f"cycles_{nm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FD.FPS), "-start_number", str(lo),
                    "-i", os.path.join(fin_dir, "%04d.png"), "-frames:v", str(hi - lo), "-c:v", "libx264",
                    "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-profile:v", "high", seg], check=True)
    print("shot ->", seg, flush=True)
    segs.append(seg)
  return segs


def cmd_reel(a) -> None:
  segs = cmd_shots(a, [sh[0] for sh in FD.SHOTS])
  lst = os.path.join(a.out, "cycles_list.txt")
  with open(lst, "w") as fh:
    for s in segs:
      fh.write(f"file '{s}'\n")
  mp4 = os.path.join(a.out, "robofarm_demo_cycles.mp4")
  subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                  "-movflags", "+faststart", mp4], check=True)
  print("reel ->", mp4)


def cmd_blend(a) -> None:
  """Self-contained .blend: every shot's physics + camera baked on one timeline (markers name the shots)."""
  pb, ids = prepare(a)
  names = a.shots or [sh[0] for sh in FD.SHOTS]
  scene = bpy.context.scene
  clear_animation()
  for mk in list(scene.timeline_markers):
    scene.timeline_markers.remove(mk)
  f0 = 1
  t0 = time.time()
  for nm in names:
    si, shot = shot_by_name(nm)
    n = int(round(shot[1] * FD.FPS))
    bake(pb, ids, shot_samples(shot, list(range(n))), shot, a, frame0=f0)
    scene.timeline_markers.new(nm, frame=f0)
    f0 += n
  # hard cuts: hold every key so nothing (objects or camera) interpolates across a cut or within a frame gap
  scene.frame_start, scene.frame_end = 1, f0 - 1
  scene.render.filepath = "//raw/"
  scene.render.use_file_extension = True
  # motion blur would smear across cuts on the shared timeline; `reel` (per-shot bake with pad frames) keeps it
  scene.render.use_motion_blur = False
  path = os.path.join(a.out, f"robofarm_{'_'.join(names) if len(names) <= 3 else 'reel'}.blend")
  try:
    bpy.ops.file.pack_all()
  except Exception as e:
    print("pack:", e)
  bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
  print(f"blend -> {path}  ({os.path.getsize(path) / 1e6:.0f} MB, frames 1..{f0 - 1}, baked in {time.time() - t0:.0f}s)")
  print("render it anywhere:  blender -b", os.path.basename(path), "-a -- --cycles-device METAL   (or OPTIX / CUDA / CPU)")
  print("then finish it:      python tools/render_cycles.py finish --raw <dir with raw/0001.png ...> --shots", ",".join(names))


def cmd_finish(a) -> None:
  """Lens + captions + encode for frames rendered from the `blend` file (raw/0001.png ... on one timeline)."""
  names = a.shots or [sh[0] for sh in FD.SHOTS]
  first = Image.open(os.path.join(a.raw, "0001.png"))
  fin = Finish(*first.size)
  out_dir = os.path.join(a.out, "finish")
  os.makedirs(out_dir, exist_ok=True)
  g = 1
  for nm in names:
    si, shot = shot_by_name(nm)
    n = int(round(shot[1] * FD.FPS))
    for k in range(n):
      src = os.path.join(a.raw, f"{g:04d}.png")
      if not os.path.isfile(src):
        raise SystemExit(f"missing {src}")
      im = fin.lens(np.asarray(Image.open(src).convert("RGB")), seed=k)
      if not a.no_overlays:
        im = fin.overlays(im, si, k, n)
      if k == 0 and si > 0:
        im = (im.astype(np.float32) * 0.55).astype(np.uint8)
      Image.fromarray(im).save(os.path.join(out_dir, f"{g:04d}.png"))
      g += 1
  mp4 = os.path.join(a.out, "robofarm_demo_cycles.mp4")
  subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FD.FPS), "-start_number", "1",
                  "-i", os.path.join(out_dir, "%04d.png"), "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                  "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", mp4], check=True)
  print(f"finished {g - 1} frames ->", mp4)


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("cmd", choices=["stills", "still", "shot", "reel", "blend", "finish"])
  ap.add_argument("--ep", default="/tmp/video")
  ap.add_argument("--out", default="/tmp/film")
  ap.add_argument("--size", default="1920x1080")
  ap.add_argument("--shots", default="")
  ap.add_argument("--at", default="0.5")
  ap.add_argument("--still", default="")
  ap.add_argument("--frames", default="")
  ap.add_argument("--raw", default="", help="finish: folder of frames rendered from the .blend")
  ap.add_argument("--samples", type=int, default=96)
  ap.add_argument("--noise", type=float, default=0.04)
  ap.add_argument("--sun-elev", dest="sun_elev", type=float, default=46.0)
  ap.add_argument("--sun-rot", dest="sun_rot", type=float, default=144.0)
  ap.add_argument("--sky", type=float, default=0.035)
  ap.add_argument("--exposure", type=float, default=0.0)
  ap.add_argument("--led", type=float, default=14.0)
  ap.add_argument("--glow", type=float, default=3.0)
  ap.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
  ap.add_argument("--no-mblur", dest="no_mblur", action="store_true")
  ap.add_argument("--no-dof", dest="no_dof", action="store_true")
  ap.add_argument("--no-overlays", dest="no_overlays", action="store_true")
  ap.add_argument("--rebuild", action="store_true")
  ap.add_argument("--draft", action="store_true", help="fast preset: 16 samples, fewer bounces, no motion blur")
  a = ap.parse_args()
  if a.draft:
    a.samples, a.noise, a.no_mblur = min(a.samples, 16), max(a.noise, 0.12), True
  a.size = tuple(int(v) for v in a.size.split("x"))
  a.shots = [s for s in a.shots.split(",") if s]
  a.at = [float(v) for v in a.at.split(",")]
  a.frames = tuple(int(v) for v in a.frames.split(":")) if a.frames else None
  os.makedirs(a.out, exist_ok=True)
  if a.cmd in ("stills", "still"):
    cmd_stills(a)
  elif a.cmd == "shot":
    cmd_shots(a, a.shots or [FD.SHOTS[0][0]])
  elif a.cmd == "reel":
    cmd_reel(a)
  elif a.cmd == "finish":
    cmd_finish(a)
  else:
    cmd_blend(a)
