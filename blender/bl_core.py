"""Blender (bpy) geometry toolkit for the RoboFarm One campus.

Everything the campus builder makes goes through `Builder`: geometry is
accumulated per (collection, material) and turned into real Blender mesh
objects, saved in a .blend the team can open and edit, then exported as
one OBJ per (collection, material) for MuJoCo.

Run with the `bpy` Python module (`pip install bpy`) or inside Blender.
"""
from __future__ import annotations

import json
import math
import os

import bpy  # must be imported before bmesh when using the pip `bpy` module
import bmesh
import numpy as np
from mathutils import Matrix, Vector

# ----------------------------------------------------------------------------
# Material palette: name -> (rgba, extra MuJoCo material attributes)
# ----------------------------------------------------------------------------
PALETTE: dict[str, dict] = {}

# Clean shared texture sets are swapped for their worn versions (blender/tex_wear.py) when those
# exist, so every material built on them picks up dirt, scratches and age. ROBOFARM_NO_WEAR=1 keeps
# the factory-new look.
TEX_WEAR = {"concrete": "wear_concrete", "shell_resin": "wear_resin", "metal_painted": "wear_paint",
            "steel_brushed": "wear_stainless", "plastic_grain": "wear_plastic", "rubber_tread": "wear_rubber"}
_TEX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "textures")


def _worn(tex: str) -> str:
  w = TEX_WEAR.get(tex)
  if w and os.environ.get("ROBOFARM_NO_WEAR", "0") in ("0", "") and os.path.isfile(os.path.join(_TEX_DIR, f"{w}_albedo.png")):
    return w
  return tex


def mat(name: str, rgba, emission: float = 0.0, specular: float = 0.25,
        shininess: float = 0.4, roughness: float | None = None, metallic: float | None = None,
        tex: str | None = None, tile: float = 1.0, uv: str | None = None) -> str:
  """Registers a material (idempotent) and returns its name.

  `tex` names a PBR texture set in assets/textures (see blender/texlib.py); the
  exporter then writes box-projected UVs so the texture repeats every `tile` metres.
  With a texture, `rgba` tints the albedo (use white for the texture's own colour).
  """
  full = name if name.startswith("cp_") else f"cp_{name}"
  if full not in PALETTE:
    d = {"rgba": [round(float(c), 4) for c in rgba], "emission": emission,
         "specular": specular, "shininess": shininess}
    if roughness is not None:
      d["roughness"] = roughness
    if metallic is not None:
      d["metallic"] = metallic
    if tex is not None:
      d["tex"] = _worn(tex)
      d["tile"] = float(tile)
      if uv is not None:   # uv="mesh": export the UVs passed to Builder.add(uvs=...) instead of box-projecting
        d["uv"] = uv
    PALETTE[full] = d
  return full


def mix(c1, c2, t: float):
  return tuple(c1[i] * (1 - t) + c2[i] * t for i in range(3))


class Frame:
  """A 2D pose (x, y, yaw) + base height. Maps local (u, v, z) to world."""

  def __init__(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, z: float = 0.0):
    self.x, self.y, self.yaw, self.z = x, y, yaw, z
    self.c, self.s = math.cos(yaw), math.sin(yaw)

  def pt(self, u: float, v: float, z: float = 0.0):
    return (self.x + self.c * u - self.s * v, self.y + self.s * u + self.c * v, self.z + z)

  def sub(self, u: float, v: float, yaw: float = 0.0, z: float = 0.0) -> "Frame":
    x, y, zz = self.pt(u, v, z)
    return Frame(x, y, self.yaw + yaw, zz)

  def matrix(self) -> np.ndarray:
    m = np.eye(4)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = self.c, -self.s, self.s, self.c
    m[:3, 3] = (self.x, self.y, self.z)
    return m


WORLD = Frame()


class Builder:
  def __init__(self) -> None:
    # (collection, material) -> [verts list, faces list, vertex offset]
    self.buckets: dict[tuple[str, str], list] = {}
    self.group = "misc"
    self.double = False  # when True every face is emitted two-sided (leaves, thin sheets)
    self._font_cache: dict = {}
    self._uvs: dict[tuple[str, str], list] = {}   # (collection, material) -> [(vertex offset, uv array)]

  # -- low level -------------------------------------------------------------
  def add(self, material: str, verts, faces, frame: Frame | None = None, group: str | None = None,
          double: bool = False, uvs=None) -> None:
    """uvs: optional per-vertex (u, v) for materials registered with uv="mesh" (leaf / fruit atlases)."""
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    if double or self.double:
      faces = list(faces) + [tuple(reversed(f)) for f in faces]
    if frame is not None:
      m = frame.matrix()
      v = v @ m[:3, :3].T + m[:3, 3]
    key = (group or self.group, material)
    b = self.buckets.setdefault(key, [[], [], 0])
    off = b[2]
    b[0].append(v)
    b[1].extend([tuple(int(i) + off for i in f) for f in faces])
    if uvs is not None:
      self._uvs.setdefault(key, []).append((off, np.asarray(uvs, dtype=np.float64).reshape(-1, 2)))
    b[2] += len(v)

  # -- primitives (local coords, z up) ----------------------------------------
  def box(self, material, center, size, frame=None, yaw: float = 0.0, group=None) -> None:
    cx, cy, cz = center
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    c, s = math.cos(yaw), math.sin(yaw)
    vs = []
    for dz in (-hz, hz):
      for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        vs.append((cx + c * dx - s * dy, cy + s * dx + c * dy, cz + dz))
    fs = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    self.add(material, vs, fs, frame, group)

  def tube(self, material, p0, p1, r: float, n: int = 8, frame=None, caps: bool = True, r1: float | None = None, group=None) -> None:
    """Cylinder / cone between two arbitrary points."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    ax = p1 - p0
    L = np.linalg.norm(ax)
    if L < 1e-9:
      return
    ax /= L
    ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    ra, rb = r, (r if r1 is None else r1)
    vs = []
    for k in range(n):
      a = 2 * math.pi * k / n
      d = math.cos(a) * e1 + math.sin(a) * e2
      vs.append(p0 + ra * d)
    for k in range(n):
      a = 2 * math.pi * k / n
      d = math.cos(a) * e1 + math.sin(a) * e2
      vs.append(p1 + rb * d)
    fs = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    if caps:
      fs.append(tuple(reversed(range(n))))
      fs.append(tuple(range(n, 2 * n)))
    self.add(material, vs, fs, frame, group)

  def cyl(self, material, center, r: float, h: float, n: int = 16, frame=None, r1=None, group=None) -> None:
    cx, cy, cz = center
    self.tube(material, (cx, cy, cz), (cx, cy, cz + h), r, n, frame, True, r1, group)

  def sector(self, material, r0: float, r1: float, a0_deg: float, a1_deg: float, z0: float, z1: float,
             seg_deg: float = 3.0, frame=None, center=(0.0, 0.0), group=None) -> None:
    """Annular sector slab (a wedge of a ring), CCW from a0 to a1."""
    n = max(1, int(math.ceil(abs(a1_deg - a0_deg) / seg_deg)))
    vs, fs = [], []
    for i in range(n + 1):
      a = math.radians(a0_deg + (a1_deg - a0_deg) * i / n)
      ca, sa = math.cos(a), math.sin(a)
      for r in (r0, r1):
        for z in (z0, z1):
          vs.append((center[0] + r * ca, center[1] + r * sa, z))
    # per step: idx base 4*i: (r0,z0),(r0,z1),(r1,z0),(r1,z1)
    for i in range(n):
      a, b = 4 * i, 4 * (i + 1)
      fs.append((a + 1, a + 3, b + 3, b + 1))      # top
      if z1 - z0 > 0.02:
        fs.append((a, b, b + 2, a + 2))            # bottom
        fs.append((a + 2, b + 2, b + 3, a + 3))    # outer
        if r0 > 1e-6:
          fs.append((a, a + 1, b + 1, b))          # inner
    if z1 - z0 > 0.02 and abs(a1_deg - a0_deg) < 359.9:
      fs.append((0, 2, 3, 1))
      e = 4 * n
      fs.append((e, e + 1, e + 3, e + 2))
    self.add(material, vs, fs, frame, group)

  def disk(self, material, center, r: float, z: float, n: int = 48, frame=None, group=None) -> None:
    vs = [(center[0] + r * math.cos(2 * math.pi * k / n), center[1] + r * math.sin(2 * math.pi * k / n), z) for k in range(n)]
    self.add(material, vs, [tuple(range(n))], frame, group)

  def poly(self, material, pts_xy, z0: float, z1: float, frame=None, group=None) -> None:
    """Extruded convex polygon (CCW)."""
    n = len(pts_xy)
    vs = [(x, y, z0) for x, y in pts_xy] + [(x, y, z1) for x, y in pts_xy]
    fs = [tuple(range(n, 2 * n))]
    if z1 - z0 > 0.02:
      fs.append(tuple(reversed(range(n))))
      fs += [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    self.add(material, vs, fs, frame, group)

  def quad(self, material, p0, p1, p2, p3, frame=None, double: bool = False, group=None) -> None:
    fs = [(0, 1, 2, 3)] + ([(3, 2, 1, 0)] if double else [])
    self.add(material, [p0, p1, p2, p3], fs, frame, group)

  def lathe(self, material, center, profile, n: int = 20, frame=None, group=None) -> None:
    """Revolves [(r, z), ...] around the vertical axis through `center`."""
    cx, cy, cz = center
    vs, fs = [], []
    m = len(profile)
    for k in range(n):
      a = 2 * math.pi * k / n
      for r, z in profile:
        vs.append((cx + r * math.cos(a), cy + r * math.sin(a), cz + z))
    for k in range(n):
      k2 = (k + 1) % n
      for j in range(m - 1):
        fs.append((k * m + j, k2 * m + j, k2 * m + j + 1, k * m + j + 1))
    self.add(material, vs, fs, frame, group)

  def path_tube(self, material, pts, r: float, n: int = 6, frame=None, group=None) -> None:
    for a, b in zip(pts[:-1], pts[1:]):
      self.tube(material, a, b, r, n, frame, True, None, group)

  # -- Blender-native pieces ---------------------------------------------------
  _text_flip_floor = False

  def text(self, material, s: str, frame: Frame, height: float, *, upright: bool = True, depth: float = 0.012,
           align: str = "CENTER", z: float = 0.0, group=None, face_yaw: float = 0.0) -> float:
    """3D lettering made with Blender's font engine.

    upright=True  -> letters stand vertically, reading along local +u, facing local -v.
    upright=False -> letters lie flat on the floor, reading along local +u, top toward +v.
    Returns the text width in metres.
    """
    key = (s, align)
    if key not in self._font_cache:
      cu = bpy.data.curves.new("txt", "FONT")
      cu.body = s
      cu.align_x = align
      cu.align_y = "BOTTOM_BASELINE"
      cu.size = 1.0
      cu.extrude = 0.0          # flat lettering: one face per glyph keeps the model light
      cu.resolution_u = 1
      ob = bpy.data.objects.new("txt", cu)
      bpy.context.scene.collection.objects.link(ob)
      dg = bpy.context.evaluated_depsgraph_get()
      me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
      vs = np.array([v.co[:] for v in me.vertices], dtype=np.float64).reshape(-1, 3)
      fs = [tuple(p.vertices) for p in me.polygons]
      bpy.data.objects.remove(ob)
      bpy.data.curves.remove(cu)
      bpy.data.meshes.remove(me)
      self._font_cache[key] = (vs, fs)
    vs, fs = self._font_cache[key]
    if len(vs) == 0:
      return 0.0
    v = vs.copy()
    v[:, 0] *= height
    v[:, 1] *= height
    v[:, 2] = 0.5 * depth     # flat face sitting `depth/2` proud of the sign
    width = float(v[:, 0].max() - v[:, 0].min())
    if upright:
      # font XY plane -> local (u, z); thickness along v, front faces -v
      out = np.stack([v[:, 0], -v[:, 2], v[:, 1] + z], axis=1)
    else:
      out = np.stack([v[:, 0], v[:, 1], v[:, 2] + z + depth / 2], axis=1)
      fs = [tuple(reversed(f)) for f in fs] if self._text_flip_floor else fs
    fr = frame if face_yaw == 0.0 else frame.sub(0, 0, face_yaw)
    self.add(material, out, fs, fr, group)
    return width

  # -- finalise ------------------------------------------------------------------
  def realize(self, edge_split_deg: float = 40.0) -> None:
    """Turns every bucket into a Blender mesh object inside a per-group collection."""
    scene = bpy.context.scene
    for (group, material), (vl, fl, _) in sorted(self.buckets.items()):
      coll = bpy.data.collections.get(group)
      if coll is None:
        coll = bpy.data.collections.new(group)
        scene.collection.children.link(coll)
      me = bpy.data.meshes.new(f"{group}__{material}")
      verts = np.vstack(vl)
      me.from_pydata(verts.tolist(), [], fl)
      me.update()
      if (group, material) in self._uvs:
        uv = np.zeros((len(verts), 2))
        for off, a in self._uvs[(group, material)]:
          uv[off:off + len(a)] = a
        lay = me.uv_layers.new(name="UVMap")
        li = np.zeros(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", li)
        lay.data.foreach_set("uv", uv[li].ravel())
      ob = bpy.data.objects.new(f"{group}__{material}", me)
      coll.objects.link(ob)
      ob.data.materials.append(get_bl_material(material))
      ob["mj_material"] = material
      ob["mj_group"] = group
    self.buckets.clear()
    self._uvs.clear()


def get_bl_material(name: str):
  m = bpy.data.materials.get(name)
  if m is None:
    m = bpy.data.materials.new(name)
    p = PALETTE.get(name, {"rgba": [0.8, 0.8, 0.8, 1.0], "emission": 0.0})
    m.diffuse_color = p["rgba"]
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
      bsdf.inputs["Base Color"].default_value = p["rgba"]
      bsdf.inputs["Alpha"].default_value = p["rgba"][3]
      if p.get("emission", 0.0) > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = p["rgba"]
        bsdf.inputs["Emission Strength"].default_value = p["emission"] * 2.0
    for k, v in p.items():
      m[f"mj_{k}"] = v
  return m


def reset_scene() -> None:
  bpy.ops.wm.read_factory_settings(use_empty=True)


def export_scene(out_dir: str, manifest_name: str = "campus_manifest.json", edge_split_deg: float = 40.0) -> dict:
  """Exports every mesh object carrying `mj_material` as a triangulated OBJ.

  Sharp edges are split so MuJoCo's smooth per-vertex normals keep crisp corners.
  Works on procedurally built scenes and on hand-edited .blend files alike.
  """
  os.makedirs(out_dir, exist_ok=True)
  manifest = {"materials": {}, "meshes": []}
  dg = bpy.context.evaluated_depsgraph_get()
  cos_lim = math.cos(math.radians(edge_split_deg))
  for ob in sorted(bpy.data.objects, key=lambda o: o.name):
    if ob.type != "MESH" or "mj_material" not in ob:
      continue
    me = ob.evaluated_get(dg).to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(ob.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < cos_lim]
    if sharp and not PALETTE.get(ob["mj_material"], {}).get("smooth"):   # "smooth": organic surfaces keep shared normals
      bmesh.ops.split_edges(bm, edges=sharp)
    bm.verts.ensure_lookup_table()
    fname = f"{ob.name}.obj"
    mname = ob["mj_material"]
    tex_tile = None
    if PALETTE.get(mname, {}).get("tex"):
      tex_tile = float(PALETTE[mname].get("tile", 1.0))
    elif ob.data.materials and ob.data.materials[0] is not None and ob.data.materials[0].get("mj_tex"):
      tex_tile = float(ob.data.materials[0].get("mj_tile", 1.0))
    with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fh:
      fh.write(f"# {ob.name} (RoboFarm One, exported from Blender {bpy.app.version_string})\n")
      for v in bm.verts:
        fh.write(f"v {v.co.x:.4f} {v.co.y:.4f} {v.co.z:.4f}\n")
      uv_lay = bm.loops.layers.uv.active
      mesh_uv = PALETTE.get(mname, {}).get("uv") == "mesh" or (
          ob.data.materials and ob.data.materials[0] is not None and ob.data.materials[0].get("mj_uv") == "mesh")
      pal = PALETTE.get(mname, {})
      smooth, twosided = bool(pal.get("smooth")), bool(pal.get("twosided"))
      if smooth:
        # organic surfaces: explicit smooth vertex normals. "twosided" blades also get their faces a second time,
        # reversed but with the same normals, so the underside is lit like the top (cheap leaf translucency).
        for v in bm.verts:
          fh.write(f"vn {v.normal.x:.3f} {v.normal.y:.3f} {v.normal.z:.3f}\n")
        use_uv = mesh_uv and uv_lay is not None and tex_tile is not None
        k = 1
        for f in bm.faces:
          idx = []
          for lp in f.loops:
            vi = lp.vert.index + 1
            if use_uv:
              u, w = lp[uv_lay].uv
              fh.write(f"vt {u:.4f} {w:.4f}\n")
              idx.append(f"{vi}/{k}/{vi}")
              k += 1
            else:
              idx.append(f"{vi}//{vi}")
          fh.write("f " + " ".join(idx) + "\n")
          if twosided:
            fh.write("f " + " ".join(reversed(idx)) + "\n")
      elif tex_tile is None:
        for f in bm.faces:
          a, b, c = (v.index + 1 for v in f.verts)
          fh.write(f"f {a} {b} {c}\n")
      elif mesh_uv and uv_lay is not None:
        # authored UVs: one UV per face corner from the Blender UV layer
        k = 1
        for f in bm.faces:
          idx = []
          for lp in f.loops:
            u, w = lp[uv_lay].uv
            fh.write(f"vt {u:.4f} {w:.4f}\n")
            idx.append(f"{lp.vert.index + 1}/{k}")
            k += 1
          fh.write("f " + " ".join(idx) + "\n")
      else:
        # box (tri-planar) projection: one UV per face corner, 1 UV unit = `tile` metres
        k = 1
        for f in bm.faces:
          n = f.normal
          ax = max(range(3), key=lambda i: abs(n[i]))
          ua, va = ((1, 2), (0, 2), (0, 1))[ax]
          idx = []
          for v in f.verts:
            fh.write(f"vt {v.co[ua] / tex_tile:.4f} {v.co[va] / tex_tile:.4f}\n")
            idx.append(f"{v.index + 1}/{k}")
            k += 1
          fh.write("f " + " ".join(idx) + "\n")
    bl_m = ob.data.materials[0] if ob.data.materials else None
    entry = dict(PALETTE.get(mname, {}))
    if not entry and bl_m is not None:
      entry = {"rgba": list(bl_m.diffuse_color), "emission": float(bl_m.get("mj_emission", 0.0)),
               "specular": float(bl_m.get("mj_specular", 0.25)), "shininess": float(bl_m.get("mj_shininess", 0.4))}
      for key in ("roughness", "metallic", "tex", "tile", "uv"):
        if bl_m.get(f"mj_{key}") is not None:
          entry[key] = bl_m.get(f"mj_{key}")
    elif bl_m is not None:
      # hand edits to the viewport colour in Blender win over the generated palette
      entry["rgba"] = [round(float(c), 4) for c in bl_m.diffuse_color]
    manifest["materials"][mname] = entry
    manifest["meshes"].append({"name": ob.name, "obj": fname, "material": mname, "group": ob.get("mj_group", "misc"),
                               "verts": len(bm.verts), "faces": len(bm.faces)})
    bm.free()
    ob.evaluated_get(dg).to_mesh_clear()
  with open(os.path.join(out_dir, manifest_name), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=1)
  return manifest
