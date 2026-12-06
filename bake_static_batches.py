"""Static visual geometry batch-merger for locked 60 FPS MuJoCo Studio WebViewer performance.

Merges thousands of static decorative visual-only geoms (geodesic dome struts, glass panes,
racks, flower beds, palms, carousels, static SimReady props) by material/color into ~25
single-draw-call .obj meshes using exact MuJoCo forward-kinematics world poses (geom_xpos,
geom_xmat). Caches baked meshes on disk keyed by scene fingerprint so Studio startup stays fast.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from typing import Any

import mujoco
import numpy as np
import trimesh

BASE_DIR = pathlib.Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "assets" / "baked_static_batches"


def _write_fast_obj(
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
  lines = [f"# Baked 60 FPS static visual batch: {path.name}\n"]
  for v in verts:
    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
  if has_uv:
    assert uvs is not None
    for uv in uvs:
      lines.append(f"vt {uv[0]:.4f} {uv[1]:.4f}\n")
  for n in norms:
    lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
  if has_uv:
    for f in faces:
      a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
      lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
  else:
    for f in faces:
      a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
      lines.append(f"f {a}//{a} {b}//{b} {c}//{c}\n")
  path.write_text("".join(lines), encoding="utf-8")


def _load_obj_raw(path: str, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
  """Fast OBJ parser preserving exact vertex positions, UVs, and triangle indices."""
  if not os.path.isfile(path):
    return None
  vs: list[list[float]] = []
  vts: list[list[float]] = []
  out_v: list[list[float]] = []
  out_uv: list[list[float]] = []
  faces: list[list[int]] = []
  pair_map: dict[tuple[int, int], int] = {}
  with open(path, "r", encoding="utf-8", errors="ignore") as fh:
    for line in fh:
      if line.startswith("v "):
        p = line.split()
        vs.append([float(p[1]) * scale[0], float(p[2]) * scale[1], float(p[3]) * scale[2]])
      elif line.startswith("vt "):
        p = line.split()
        vts.append([float(p[1]), float(p[2])])
      elif line.startswith("f "):
        toks = line.split()[1:]
        poly = []
        for tk in toks:
          parts = tk.split("/")
          vi = int(parts[0]) - 1
          ti = int(parts[1]) - 1 if (len(parts) > 1 and parts[1]) else -1
          key = (vi, ti)
          idx = pair_map.get(key)
          if idx is None:
            idx = len(out_v)
            pair_map[key] = idx
            out_v.append(vs[vi])
            out_uv.append(vts[ti] if (0 <= ti < len(vts)) else [0.0, 0.0])
          poly.append(idx)
        for k in range(1, len(poly) - 1):
          faces.append([poly[0], poly[k], poly[k + 1]])
  if not faces:
    return None
  uvs_arr = np.asarray(out_uv, dtype=np.float64) if vts else None
  return np.asarray(out_v, dtype=np.float64), uvs_arr, np.asarray(faces, dtype=np.int32)


def _geom_local_mesh(
    gtype: int,
    size: np.ndarray,
    mesh_cache: dict[tuple[str, tuple[float, ...]], tuple[np.ndarray, np.ndarray | None, np.ndarray] | None],
    mesh_file: str | None = None,
    mesh_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
  if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
    tm = trimesh.creation.box(extents=(2.0 * size[0], 2.0 * size[1], 2.0 * size[2]))
    return np.asarray(tm.vertices, dtype=np.float64), None, np.asarray(tm.faces, dtype=np.int32)
  if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
    tm = trimesh.creation.cylinder(radius=float(size[0]), height=float(2.0 * size[1]), sections=10)
    return np.asarray(tm.vertices, dtype=np.float64), None, np.asarray(tm.faces, dtype=np.int32)
  if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
    # Lightweight 8-sided cylinder+caps capsule for struts/trunks/rails
    tm = trimesh.creation.capsule(height=float(2.0 * size[1]), radius=float(size[0]), count=[6, 8])
    return np.asarray(tm.vertices, dtype=np.float64), None, np.asarray(tm.faces, dtype=np.int32)
  if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
    tm = trimesh.creation.icosphere(subdivisions=1, radius=float(size[0]))
    return np.asarray(tm.vertices, dtype=np.float64), None, np.asarray(tm.faces, dtype=np.int32)
  if gtype == int(mujoco.mjtGeom.mjGEOM_MESH) and mesh_file:
    sc = np.ones(3, dtype=np.float64) if mesh_scale is None else np.asarray(mesh_scale, dtype=np.float64)
    key = (mesh_file, tuple(round(float(x), 5) for x in sc))
    if key not in mesh_cache:
      mesh_cache[key] = _load_obj_raw(mesh_file, sc)
    return mesh_cache[key]
  return None


def _collect_static_bodies(spec: mujoco.MjSpec) -> set[str]:
  """Returns names of all bodies with zero joints on themselves or any ancestor."""
  static_names: set[str] = {"world"}

  def _walk(body: mujoco.MjsBody, parent_static: bool) -> None:
    is_static = parent_static and (len(list(body.joints)) == 0)
    if is_static and body.name:
      static_names.add(body.name)
    for child in body.bodies:
      _walk(child, is_static)

  for child in spec.worldbody.bodies:
    _walk(child, True)
  return static_names


def _fingerprint_static_geoms(spec: mujoco.MjSpec, static_bodies: set[str]) -> str:
  h = hashlib.md5()
  h.update(b"static_batch_v3")
  for g in spec.geoms:
    pname = g.parent.name if g.parent is not None else "world"
    if pname not in static_bodies:
      continue
    if g.contype != 0 or g.conaffinity != 0 or g.group != 2:
      continue
    if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
      continue
    h.update(f"{g.name}|{g.type}|{g.material}|{g.meshname}|{list(g.pos)}|{list(g.size)}|{list(g.rgba)}".encode())
  return h.hexdigest()[:16]


def bake_static_visual_batches(spec: mujoco.MjSpec) -> dict[str, int]:
  """Batches all static visual-only geoms by (material, rgba) into single-draw-call meshes."""
  CACHE_DIR.mkdir(parents=True, exist_ok=True)
  static_bodies = _collect_static_bodies(spec)

  # Identify candidate static visual geoms (exclude planes & dynamic/collidable bodies)
  candidates: list[mujoco.MjsGeom] = []
  for g in list(spec.geoms):
    pname = g.parent.name if g.parent is not None else "world"
    if pname not in static_bodies:
      continue
    if g.contype != 0 or g.conaffinity != 0 or g.group != 2:
      continue
    if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
      continue
    # Skip geoms without a name (shouldn't happen for static conservatory geoms)
    if not g.name:
      continue
    # Skip the single large water mesh & dome glass mesh (already 1 draw call each!)
    if g.name in ("canal_water_3d_surface", "canal_bed_floor", "biodome_glass_shell"):
      continue
    # Blender-authored campus meshes are already one mesh per material
    if g.name.startswith("cp_"):
      continue
    candidates.append(g)

  if not candidates:
    return {"merged_geoms": 0, "batches": 0}

  # Bucket by (material_name, rounded_rgba) — only batch buckets with >= 2 geoms!
  buckets_spec: dict[tuple[str, tuple[float, ...]], list[mujoco.MjsGeom]] = {}
  for g in candidates:
    mat = g.material or ""
    rgba_key = (0.0, 0.0, 0.0, 0.0) if mat else tuple(round(float(x), 3) for x in g.rgba)
    buckets_spec.setdefault((mat, rgba_key), []).append(g)

  # Keep only buckets that actually save draw calls (>= 2 geoms)
  batch_keys = [k for k, gl in buckets_spec.items() if len(gl) >= 2]
  if not batch_keys:
    return {"merged_geoms": 0, "batches": 0}

  fp = _fingerprint_static_geoms(spec, static_bodies)
  manifest_path = CACHE_DIR / f"manifest_{fp}.json"

  if manifest_path.exists():
    batch_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  else:
    # Compile once to read 100% exact MuJoCo world poses (geom_xpos, geom_xmat, geom_size)!
    m_tmp = spec.compile()
    d_tmp = mujoco.MjData(m_tmp)
    mujoco.mj_forward(m_tmp, d_tmp)

    mesh_info = {
        ms.name: (ms.file, np.asarray(ms.scale, dtype=np.float64))
        for ms in spec.meshes
        if ms.file
    }
    mesh_cache: dict[tuple[str, tuple[float, ...]], tuple[np.ndarray, np.ndarray | None, np.ndarray] | None] = {}

    batch_manifest = []
    for bi, bkey in enumerate(sorted(batch_keys)):
      mat_name, rgba_key = bkey
      glist = buckets_spec[bkey]
      v_list: list[np.ndarray] = []
      uv_list: list[np.ndarray] = []
      f_list: list[np.ndarray] = []
      any_uv = False
      v_off = 0
      merged_names: list[str] = []

      for g in glist:
        gid = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_GEOM, g.name)
        if gid < 0:
          continue
        gtype = int(m_tmp.geom_type[gid])
        gsize = m_tmp.geom_size[gid]
        mfile, mscale = mesh_info.get(g.meshname, (None, None)) if g.meshname else (None, None)
        lm = _geom_local_mesh(gtype, gsize, mesh_cache, mfile, mscale)
        if lm is None:
          continue
        lv, luv, lf = lm
        pos = d_tmp.geom_xpos[gid]
        rot = d_tmp.geom_xmat[gid].reshape(3, 3)
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
          # The compiler re-centres and re-orients mesh vertices to the mesh's inertial frame
          # (mesh_pos / mesh_quat); geom_xpos / geom_xmat refer to that frame, not to the OBJ file frame.
          mid = int(m_tmp.geom_dataid[gid])
          mrot = np.zeros(9)
          mujoco.mju_quat2Mat(mrot, m_tmp.mesh_quat[mid])
          lv = (lv - m_tmp.mesh_pos[mid][None, :]) @ mrot.reshape(3, 3)
        wv = (lv @ rot.T) + pos[None, :]
        v_list.append(wv)
        if luv is not None:
          any_uv = True
          uv_list.append(luv)
        else:
          uv_list.append(np.zeros((len(wv), 2), dtype=np.float64))
        f_list.append(lf + v_off)
        v_off += len(wv)
        merged_names.append(g.name)

      if not f_list:
        continue
      all_v = np.vstack(v_list)
      all_uv = np.vstack(uv_list) if any_uv else None
      all_f = np.vstack(f_list)
      obj_fname = f"batch_{fp}_{bi:02d}.obj"
      _write_fast_obj(CACHE_DIR / obj_fname, all_v, all_uv, all_f)
      batch_manifest.append({
          "idx": bi,
          "obj": obj_fname,
          "material": mat_name,
          "rgba": list(rgba_key),
          "geoms": merged_names,
          "verts": int(len(all_v)),
          "faces": int(len(all_f)),
      })

    manifest_path.write_text(json.dumps(batch_manifest), encoding="utf-8")

  # Delete batched individual static geoms & replace each bucket with ONE single mesh geom!
  to_remove: set[str] = set()
  for entry in batch_manifest:
    to_remove.update(entry["geoms"])

  for g in list(spec.geoms):
    if g.name in to_remove:
      spec.delete(g)

  for entry in batch_manifest:
    mname = f"baked_static_batch_{entry['idx']:02d}_mesh"
    mesh = spec.add_mesh(name=mname, file=str(CACHE_DIR / entry["obj"]))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    mesh.maxhullvert = 12
    kwargs: dict[str, Any] = {
        "name": f"baked_static_batch_{entry['idx']:02d}",
        "type": mujoco.mjtGeom.mjGEOM_MESH,
        "meshname": mname,
        "pos": [0.0, 0.0, 0.0],
        "contype": 0,
        "conaffinity": 0,
        "group": 2,
        "mass": 0.0,
    }
    if entry["material"]:
      kwargs["material"] = entry["material"]
    else:
      kwargs["rgba"] = entry["rgba"]
    spec.worldbody.add_geom(**kwargs)

  # Drop any meshes no longer referenced by any geom after static batching (saves VRAM & WASM MB!)
  used_meshes = {g.meshname for g in spec.geoms if g.meshname}
  for ms in list(spec.meshes):
    if ms.name not in used_meshes:
      spec.delete(ms)

  return {"merged_geoms": len(to_remove), "batches": len(batch_manifest)}
