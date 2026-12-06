"""Turns a real-world 3D scan (photogrammetry) into a RoboFarm One prop pack.

  python -I tools/import_scan.py <scan.glb|.gltf|.obj|.fbx|.usd*> --name lettuce_crate --height 0.32 \
         [--verts 6000] [--tex 1024] [--min-island 0.02] [--yup] [--license "CC0 1.0"] [--source "<url>"]

What it does (all in Blender, `pip install bpy`):
  1. imports the scan with its PBR textures and joins it into one high-poly mesh,
  2. cleans it: drops floating fragments (islands smaller than --min-island of the largest),
     recentres it on the ground (XY centre, lowest point at z = 0), scales it to --height metres,
     Z up (pass --yup for raw OBJ/PLY scans that are Y up; glTF/USD/FBX importers already convert),
  3. makes a low-poly copy within the --verts budget, unwraps it to a fresh UV atlas, and bakes the
     scan's colour, roughness and its high-poly surface detail (tangent normal map) onto it with Cycles,
  4. writes  assets/packs/scan_<name>/{manifest.json, meshes/<name>.obj, LICENSE.txt}  and
     assets/textures/scan_<name>_{albedo,normal,rough}.png, the same layout campus.register_pack() reads.

Place it in the scene by adding a row to campus.SCAN_PROPS. Scan files are untrusted input: keep each
download in its own folder and run this script with `python -I`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import bpy  # must be imported before bmesh when using the pip `bpy` module
import bmesh
from mathutils import Matrix, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _import(path: str) -> None:
  ext = os.path.splitext(path)[1].lower()
  if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=path)
  elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=path)
  elif ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=path)
  elif ext in (".usd", ".usda", ".usdc", ".usdz"):
    bpy.ops.wm.usd_import(filepath=path)
  elif ext == ".ply":
    bpy.ops.wm.ply_import(filepath=path)
  else:
    raise SystemExit(f"unsupported scan format: {ext}")


def _only(ob) -> None:
  bpy.ops.object.select_all(action="DESELECT")
  ob.select_set(True)
  bpy.context.view_layer.objects.active = ob


def _join_meshes():
  meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
  if not meshes:
    raise SystemExit("the scan contains no mesh")
  bpy.ops.object.select_all(action="DESELECT")
  for o in meshes:
    o.select_set(True)
  bpy.context.view_layer.objects.active = meshes[0]
  if len(meshes) > 1:
    bpy.ops.object.join()
  ob = bpy.context.view_layer.objects.active
  bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
  bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
  return ob


def _drop_floaters(ob, min_frac: float) -> int:
  """Deletes connected pieces with fewer than min_frac of the largest piece's faces."""
  bm = bmesh.new()
  bm.from_mesh(ob.data)
  bm.faces.ensure_lookup_table()
  seen: set[int] = set()
  islands = []
  for f in bm.faces:
    if f.index in seen:
      continue
    stack, isl = [f], []
    seen.add(f.index)
    while stack:
      g = stack.pop()
      isl.append(g)
      for e in g.edges:
        for h in e.link_faces:
          if h.index not in seen:
            seen.add(h.index)
            stack.append(h)
    islands.append(isl)
  biggest = max(len(i) for i in islands)
  kill = [f for isl in islands if len(isl) < min_frac * biggest for f in isl]
  if kill:
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
      bmesh.ops.delete(bm, geom=loose, context="VERTS")
  bm.to_mesh(ob.data)
  bm.free()
  return len(islands) - sum(1 for isl in islands if len(isl) >= min_frac * biggest)


def _ground_and_scale(ob, height: float, yup: bool) -> None:
  if yup:
    ob.data.transform(Matrix.Rotation(1.5707963, 4, "X"))
  cs = [v.co.copy() for v in ob.data.vertices]
  lo = Vector((min(c.x for c in cs), min(c.y for c in cs), min(c.z for c in cs)))
  hi = Vector((max(c.x for c in cs), max(c.y for c in cs), max(c.z for c in cs)))
  s = height / max(hi.z - lo.z, 1e-9)
  ob.data.transform(Matrix.Translation((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
  ob.data.transform(Matrix.Scale(s, 4))
  ob.data.update()


def _bake(hi, low, kind: str, size: int, path: str, extrusion: float) -> None:
  img = bpy.data.images.new(f"bake_{kind}", size, size, alpha=False)
  if kind != "DIFFUSE":
    img.colorspace_settings.name = "Non-Color"
  nt = low.data.materials[0].node_tree
  node = nt.nodes.new("ShaderNodeTexImage")
  node.image = img
  nt.nodes.active = node
  bpy.ops.object.select_all(action="DESELECT")
  hi.select_set(True)
  low.select_set(True)
  bpy.context.view_layer.objects.active = low
  sc = bpy.context.scene
  sc.render.bake.use_selected_to_active = True
  sc.render.bake.cage_extrusion = extrusion
  sc.render.bake.max_ray_distance = extrusion * 4
  sc.render.bake.margin = max(4, size // 64)
  kw = {}
  if kind == "DIFFUSE":
    kw["pass_filter"] = {"COLOR"}
  bpy.ops.object.bake(type=kind, **kw)
  img.filepath_raw = path
  img.file_format = "PNG"
  img.save()
  nt.nodes.remove(node)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("scan")
  ap.add_argument("--name", required=True)
  ap.add_argument("--height", type=float, required=True, help="real height of the object in metres")
  ap.add_argument("--verts", type=int, default=6000, help="vertex budget of the game-ready mesh")
  ap.add_argument("--tex", type=int, default=1024, help="atlas resolution (albedo + normal; roughness is half)")
  ap.add_argument("--min-island", type=float, default=0.02)
  ap.add_argument("--yup", action="store_true")
  ap.add_argument("--license", default="unknown (check the source before shipping)")
  ap.add_argument("--source", default="")
  ap.add_argument("--license-file", default="")
  ap.add_argument("--out-root", default=ROOT)
  a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)

  name = a.name.lower().replace(" ", "_")
  tex = f"scan_{name}"
  pack_dir = os.path.join(a.out_root, "assets", "packs", f"scan_{name}")
  mesh_dir = os.path.join(pack_dir, "meshes")
  tex_dir = os.path.join(a.out_root, "assets", "textures")
  os.makedirs(mesh_dir, exist_ok=True)
  os.makedirs(tex_dir, exist_ok=True)

  bpy.ops.wm.read_factory_settings(use_empty=True)
  _import(os.path.abspath(a.scan))
  hi = _join_meshes()
  hi.name = "scan_hi"
  n_src = len(hi.data.vertices)
  dropped = _drop_floaters(hi, a.min_island)
  _ground_and_scale(hi, a.height, a.yup)
  size = max(hi.dimensions)

  # --- game-ready copy: decimate to budget, fresh UV atlas, smooth shading -------------------------------
  _only(hi)
  bpy.ops.object.duplicate()
  low = bpy.context.view_layer.objects.active
  low.name = "scan_low"
  if len(low.data.vertices) > a.verts:
    mod = low.modifiers.new("dec", "DECIMATE")
    mod.ratio = a.verts / len(low.data.vertices)
    bpy.ops.object.modifier_apply(modifier=mod.name)
  for uv in list(low.data.uv_layers):
    low.data.uv_layers.remove(uv)
  low.data.uv_layers.new(name="atlas")
  bpy.ops.object.mode_set(mode="EDIT")
  bpy.ops.mesh.select_all(action="SELECT")
  bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
  bpy.ops.object.mode_set(mode="OBJECT")
  bpy.ops.object.shade_smooth()
  low.data.materials.clear()
  m = bpy.data.materials.new(tex)
  m.use_nodes = True
  low.data.materials.append(m)

  # --- bake the scan onto the atlas ---------------------------------------------------------------------------
  sc = bpy.context.scene
  sc.render.engine = "CYCLES"
  sc.cycles.device = "CPU"
  sc.cycles.samples = 8
  ext = 0.03 * size
  paths = {k: os.path.join(tex_dir, f"{tex}_{k}.png") for k in ("albedo", "normal", "rough")}
  _bake(hi, low, "DIFFUSE", a.tex, paths["albedo"], ext)
  _bake(hi, low, "NORMAL", a.tex, paths["normal"], ext)
  _bake(hi, low, "ROUGHNESS", max(a.tex // 2, 64), paths["rough"], ext)

  # --- OBJ with the atlas UVs (triangles, metres, Z up, origin on the ground under the centre) ---------------
  bm = bmesh.new()
  bm.from_mesh(low.data)
  bmesh.ops.triangulate(bm, faces=bm.faces[:])
  uvl = bm.loops.layers.uv.active
  bm.verts.ensure_lookup_table()
  obj = os.path.join(mesh_dir, f"{name}.obj")
  with open(obj, "w", encoding="utf-8") as fh:
    fh.write(f"# scan_{name}: imported by tools/import_scan.py (Blender {bpy.app.version_string})\n")
    for v in bm.verts:
      fh.write(f"v {v.co.x:.5f} {v.co.y:.5f} {v.co.z:.5f}\n")
    k = 1
    for f in bm.faces:
      idx = []
      for lp in f.loops:
        u, w = lp[uvl].uv
        fh.write(f"vt {u:.5f} {w:.5f}\n")
        idx.append(f"{lp.vert.index + 1}/{k}")
        k += 1
      fh.write("f " + " ".join(idx) + "\n")
  nv, nf = len(bm.verts), len(bm.faces)
  bm.free()

  man = {
      "source": a.source or os.path.basename(a.scan), "license": a.license, "height_m": a.height,
      "size_m": [round(float(d), 4) for d in low.dimensions],
      "materials": {tex: {"rgba": [1.0, 1.0, 1.0, 1.0], "emission": 0.0, "specular": 0.2, "shininess": 0.3,
                          "roughness": 1.0, "metallic": 0.0, "tex": tex, "tile": 1.0}},
      "meshes": [{"name": tex, "obj": f"{name}.obj", "material": tex, "group": "scan", "verts": nv, "faces": nf}],
  }
  with open(os.path.join(pack_dir, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(man, fh, indent=1)
  with open(os.path.join(pack_dir, "LICENSE.txt"), "w", encoding="utf-8") as fh:
    fh.write(f"Asset: {name}\nSource: {man['source']}\nLicence: {a.license}\n")
    if a.license_file and os.path.isfile(a.license_file):
      fh.write("\n--- licence file shipped with the source ---\n")
      with open(a.license_file, "r", encoding="utf-8", errors="replace") as lf:
        fh.write(lf.read())
  print(f"scan_{name}: {n_src} -> {nv} verts, {nf} tris, {dropped} floating pieces removed, "
        f"size {man['size_m']} m, atlas {a.tex}px -> {pack_dir}")


if __name__ == "__main__":
  main()
