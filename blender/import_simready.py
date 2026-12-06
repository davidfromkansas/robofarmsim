"""Converts NVIDIA SimReady assets (GLB or OpenUSD packages) to MuJoCo OBJ + PNG with Blender.

  python blender/import_simready.py <raw_dir> [asset_id ...]

<raw_dir> is the folder written by tools/fetch_simready.py:
  <raw_dir>/glb/<asset>.glb                       (codepawl/simready-glb mirrors of nvidia/simready-assets)
  <raw_dir>/usd/<owner>/<package>/simready_usd/   (SimReady Central partner packages)

For every asset Blender imports the file, bakes object transforms, joins the
meshes per material, decimates each part to a vertex budget, down-samples the
base-colour texture and writes `assets/simready/meshes/*.obj`,
`assets/simready/textures/*.png`. Entries are merged into
`assets/simready/catalog.json` (same schema the existing importer used).
"""
from __future__ import annotations

import json
import math
import os
import sys

import bpy  # must be imported before bmesh when using the pip `bpy` module
import bmesh
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from simready_manifest import ASSETS  # noqa: E402

OUT = os.path.join(ROOT, "assets", "simready")
MESH_DIR, TEX_DIR = os.path.join(OUT, "meshes"), os.path.join(OUT, "textures")
CATALOG = os.path.join(OUT, "catalog.json")


def _base_color(material):
  """Returns (rgba, image or None, metallic, roughness) from a Principled BSDF."""
  rgba, img, met, rough = [0.8, 0.8, 0.8, 1.0], None, 0.0, 0.6
  if material is None:
    return rgba, img, met, rough
  rgba = list(material.diffuse_color)
  if material.use_nodes and material.node_tree:
    for n in material.node_tree.nodes:
      if n.type == "BSDF_PRINCIPLED":
        bc = n.inputs["Base Color"]
        rgba = list(bc.default_value)
        met = float(n.inputs["Metallic"].default_value)
        rough = float(n.inputs["Roughness"].default_value)
        if "Alpha" in n.inputs and not n.inputs["Alpha"].is_linked:
          rgba[3] = float(n.inputs["Alpha"].default_value)
        # walk back through mix / multiply nodes to the first image texture
        stack, seen = [l.from_node for l in bc.links], set()
        while stack:
          nd = stack.pop()
          if nd.name in seen:
            continue
          seen.add(nd.name)
          if nd.type == "TEX_IMAGE" and nd.image is not None:
            img = nd.image
            break
          for inp in nd.inputs:
            stack += [l.from_node for l in inp.links]
        break
  return rgba, img, met, rough


def _save_texture(img, path: str, res: int) -> bool:
  try:
    w, h = img.size
    if w == 0 or h == 0:
      return False
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[::-1]
    from PIL import Image
    rgb = (np.clip(px[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(rgb, "RGB")
    if max(w, h) > res:
      im = im.resize((res, res), Image.LANCZOS)
    im.save(path, optimize=True)
    return True
  except Exception as e:  # pragma: no cover
    print("   texture failed:", e)
    return False


def _voxel_cluster(v, uvs, faces, budget: int):
  """Fallback for meshes the collapse decimator cannot shrink (vented crates, wire guards):
  snaps vertices to the coarsest grid that keeps the vertex count under budget."""
  ext = float((v.max(0) - v.min(0)).max())
  lo_c, hi_c = ext / 400.0, ext / 4.0
  best = None
  for _ in range(14):
    cell = math.sqrt(lo_c * hi_c)
    keys = np.floor((v - v.min(0)) / cell).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    if len(first) > budget:
      lo_c = cell
    else:
      hi_c = cell
      best = (first, inv)
  if best is None:
    return v, uvs, faces
  first, inv = best
  cnt = np.bincount(inv, minlength=len(first)).astype(np.float64)[:, None]
  nv = np.zeros((len(first), 3)); np.add.at(nv, inv, v); nv /= cnt
  return nv, uvs[first], inv[faces]


def convert(asset_id: str, src: str, *, center: str = "floor", max_verts: int = 900, tex_res: int = 128,
            scale: float | None = None, target_height: float | None = None, keep_parts: int = 6) -> dict | None:
  bpy.ops.wm.read_factory_settings(use_empty=True)
  if src.lower().endswith(".glb"):
    bpy.ops.import_scene.gltf(filepath=src)
  else:
    bpy.ops.wm.usd_import(filepath=src, import_materials=True, import_usd_preview=True, set_material_blend=False,
                          import_visible_only=True, import_guide=False, import_proxy=False, import_render=True)
  bpy.context.view_layer.update()
  objs = []
  for ob in bpy.context.scene.objects:
    if ob.type != "MESH" or ob.hide_render or len(ob.data.polygons) == 0:
      continue
    low = ob.name.lower()
    if any(k in low for k in ("collision", "collider", "_col_", "proxy", "guide")):
      continue
    if ob.data.users > 1:
      ob.data = ob.data.copy()
    objs.append(ob)
  if not objs:
    print(f"!! {asset_id}: no geometry")
    return None
  # join everything into one mesh (native), bake transforms, weld, then decimate natively
  if len(objs) > 1:
    with bpy.context.temp_override(active_object=objs[0], selected_editable_objects=objs, selected_objects=objs, object=objs[0]):
      bpy.ops.object.join()
  ob = objs[0]
  ob.data.transform(ob.matrix_world)
  ob.matrix_world.identity()
  bm = bmesh.new()
  bm.from_mesh(ob.data)
  bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
  bm.to_mesh(ob.data)
  bm.free()
  n_mats = max(1, min(keep_parts, len([sl for sl in ob.material_slots if sl.material])))
  budget = max_verts * n_mats
  mod = ob.modifiers.new("dec", "DECIMATE")
  mod.ratio = max(0.002, min(1.0, 0.8 * budget / max(1, len(ob.data.vertices))))
  for _attempt in range(5):
    ob.update_tag()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    eo = ob.evaluated_get(dg)
    me = eo.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    uv = bm.loops.layers.uv.active
    parts: dict[str, dict] = {}
    corners = set()
    for f in bm.faces:
      mat = ob.material_slots[f.material_index].material if f.material_index < len(ob.material_slots) else None
      key = mat.name if mat else "_none"
      p = parts.setdefault(key, {"mat": mat, "v": [], "uv": [], "has_uv": uv is not None})
      for lp in f.loops:
        u = tuple(lp[uv].uv) if uv is not None else (0.0, 0.0)
        p["v"].append(tuple(lp.vert.co))
        p["uv"].append(u)
        corners.add((lp.vert.index, round(u[0], 4), round(u[1], 4)))
    bm.free()
    eo.to_mesh_clear()
    # UV seams split vertices again on export: tighten until the real vertex count fits the budget
    if len(corners) <= 1.25 * budget or mod.ratio <= 0.002:
      break
    mod.ratio = max(0.002, mod.ratio * 0.85 * budget / len(corners))
  if not parts:
    print(f"!! {asset_id}: no geometry")
    return None
  allv = np.vstack([np.asarray(p["v"]) for p in parts.values()])
  lo, hi = allv.min(0), allv.max(0)
  size = hi - lo
  s = 1.0
  if target_height:
    s = target_height / max(1e-6, size[2])
  elif scale:
    s = scale
  elif size.max() > 30.0:      # centimetre-authored asset that slipped through unit conversion
    s = 0.01
  off = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2] if center == "floor" else 0.5 * (lo[2] + hi[2])])
  # biggest parts first, cap the part count
  ordered = sorted(parts.items(), key=lambda kv: -len(kv[1]["v"]))[:keep_parts]
  out_parts, tot_v, tot_f = [], 0, 0
  for idx, (mname, p) in enumerate(ordered):
    v = (np.asarray(p["v"]) - off) * s
    uvs = np.asarray(p["uv"])
    # weld identical (pos, uv) corners
    key = np.round(np.hstack([v, uvs]), 5)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    v, uvs = uniq[:, :3], uniq[:, 3:]
    if len(v) > 1.3 * max_verts:
      v, uvs, faces = _voxel_cluster(v, uvs, faces, max_verts)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    if len(faces) == 0:
      continue
    rgba, img, met, rough = _base_color(p["mat"])
    obj_name = f"{asset_id}_p{len(out_parts)}.obj"
    with open(os.path.join(MESH_DIR, obj_name), "w", encoding="utf-8") as fh:
      fh.write(f"# NVIDIA SimReady asset {asset_id} (converted with Blender {bpy.app.version_string})\n")
      for a in v:
        fh.write(f"v {a[0]:.5f} {a[1]:.5f} {a[2]:.5f}\n")
      for a in uvs:
        fh.write(f"vt {a[0]:.4f} {a[1]:.4f}\n")
      for f in faces:
        fh.write(f"f {f[0]+1}/{f[0]+1} {f[1]+1}/{f[1]+1} {f[2]+1}/{f[2]+1}\n")
    tex_name = None
    if img is not None and p["has_uv"]:
      tex_name = f"{asset_id}_p{len(out_parts)}_rgb.png"
      if not _save_texture(img, os.path.join(TEX_DIR, tex_name), tex_res):
        tex_name = None
    out_parts.append({"obj": obj_name, "rgb": tex_name, "normal": None, "roughness_tex": None,
                      "rgba": [1.0, 1.0, 1.0, round(float(rgba[3]), 3)] if tex_name else [round(float(c), 4) for c in rgba],
                      "metallic": round(met, 3), "roughness": round(max(0.25, rough), 3)})
    tot_v += len(v); tot_f += len(faces)
  entry = {"asset_id": asset_id, "parts": out_parts, "size_xyz": [round(float(x * s), 4) for x in size], "verts": tot_v, "faces": tot_f,
           "source": os.path.relpath(src, os.path.dirname(os.path.dirname(src)))}
  print(f"ok {asset_id}: parts={len(out_parts)} verts={tot_v} size={entry['size_xyz']} tex={[bool(p['rgb']) for p in out_parts]}")
  return entry


def main() -> None:
  raw = os.path.abspath(sys.argv[1])
  only = set(sys.argv[2:])
  os.makedirs(MESH_DIR, exist_ok=True); os.makedirs(TEX_DIR, exist_ok=True)
  catalog = json.load(open(CATALOG)) if os.path.isfile(CATALOG) else {}
  for a in ASSETS:
    if only and a["id"] not in only:
      continue
    src = os.path.join(raw, a["src"])
    if not os.path.isfile(src):
      print(f"!! missing {src}")
      continue
    try:
      e = convert(a["id"], src, **a.get("opts", {}))
    except Exception as ex:  # keep going, report at the end
      print(f"!! {a['id']} failed: {ex}")
      e = None
    if e:
      e["license_source"] = a.get("origin", "")
      catalog[a["id"]] = e
      json.dump(catalog, open(CATALOG, "w"), indent=2)


if __name__ == "__main__":
  main()
