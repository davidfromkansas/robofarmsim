"""Scene asset tree for the MuJoCo Studio Control Center.

Builds a grouped, browsable tree of everything in the compiled MjModel
(robots, moving produce, conveyors, vines, SimReady props, scenery, cameras,
lights, actuators, sensors and mesh/material/texture assets) and draws it as a
Dear ImGui left-side panel. Selecting an item highlights it in the 3D view and
shows live details; bodies can be framed by the camera and station cameras
can be looked through.

Viewer-side only: it reads the viewer's own copy of the model and data, so it
never touches physics or the sim thread.
"""

from __future__ import annotations

import dataclasses
import re

import mujoco
import numpy as np

# Friendly names for the 12 robots, keyed by the root-body name prefix.
ROBOT_LABELS: tuple[tuple[str, str], ...] = (
    ("so101_loader_", "Panda: Station 1 Plug Loader"),
    ("so101_qc_", "Panda: Station 1 Seed QC"),
    ("wxai_north_", "Panda: Station 2 NFT North"),
    ("wxai_south_", "Panda: Station 2 NFT South"),
    ("fr3_care_", "FR3 Duo: Station 3 Crop Care"),
    ("fr3_harvest_", "FR3 Duo: Station 4 Selective Harvest"),
    ("yam_qc_", "UR5e #1: Station 5 QC Belt"),
    ("yam_pack_", "UR5e #2: Station 5 Grading & Packing"),
    ("yam_pallet_", "UR5e #3: Station 5 Palletizing"),
    ("so101_wash_", "Panda: Station 6B Wash Bay"),
    ("g1_dispatch", "Unitree G1 #1: Crate Dispatch"),
    ("g1_turnaround", "Unitree G1 #2: Tray Turnaround"),
)

_BELT_ROLLER_RE = re.compile(r"^(.*_belt)_r\d+$")

GEOM_TYPE_NAMES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_HFIELD): "hfield",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    int(mujoco.mjtGeom.mjGEOM_SDF): "sdf",
}
JOINT_TYPE_NAMES = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}

# MjModel element kinds shown in the tree.
BODY, GEOM, JOINT, SITE, CAMERA, LIGHT, ACTUATOR, SENSOR, MESH, MATERIAL, TEXTURE = (
    "body", "geom", "joint", "site", "camera", "light", "actuator", "sensor",
    "mesh", "material", "texture",
)
_OBJ_TYPES = {
    BODY: mujoco.mjtObj.mjOBJ_BODY,
    GEOM: mujoco.mjtObj.mjOBJ_GEOM,
    JOINT: mujoco.mjtObj.mjOBJ_JOINT,
    SITE: mujoco.mjtObj.mjOBJ_SITE,
    CAMERA: mujoco.mjtObj.mjOBJ_CAMERA,
    LIGHT: mujoco.mjtObj.mjOBJ_LIGHT,
    ACTUATOR: mujoco.mjtObj.mjOBJ_ACTUATOR,
    SENSOR: mujoco.mjtObj.mjOBJ_SENSOR,
    MESH: mujoco.mjtObj.mjOBJ_MESH,
    MATERIAL: mujoco.mjtObj.mjOBJ_MATERIAL,
    TEXTURE: mujoco.mjtObj.mjOBJ_TEXTURE,
}


def element_name(model: mujoco.MjModel, kind: str, idx: int) -> str:
  name = mujoco.mj_id2name(model, _OBJ_TYPES[kind], idx)
  return name if name else f"{kind} #{idx}"


@dataclasses.dataclass
class Node:
  """One row in the tree: a group heading or a model element."""

  label: str
  kind: str = ""  # "" for group headings, else an element kind above.
  idx: int = -1
  children: list["Node"] = dataclasses.field(default_factory=list)
  bodies: frozenset[int] = frozenset()

  @property
  def is_group(self) -> bool:
    return not self.kind

  def count(self) -> int:
    """Number of model elements in this subtree (excluding headings)."""
    return (0 if self.is_group else 1) + sum(c.count() for c in self.children)


def _collect_bodies(node: Node) -> frozenset[int]:
  """Caches, on every node, the set of bodies in its subtree (for reveal)."""
  own = {node.idx} if node.kind == BODY else set()
  for c in node.children:
    own |= _collect_bodies(c)
  node.bodies = frozenset(own)
  return node.bodies


@dataclasses.dataclass
class SceneIndex:
  """Grouped tree plus a flat, searchable list of every element."""

  roots: list[Node]
  flat: list[tuple[str, str, int]]  # (lower-case name, kind, idx)
  totals: dict[str, int]


def _body_node(model: mujoco.MjModel, b: int, kids: dict[int, list[int]], label: str | None = None) -> Node:
  node = Node(label or element_name(model, BODY, b), BODY, b)
  for c in kids.get(b, ()):
    node.children.append(_body_node(model, c, kids))
  _add_attached(model, node, b)
  return node


def _add_attached(model: mujoco.MjModel, node: Node, b: int) -> None:
  """Adds the joints, geoms, sites, cameras and lights fixed to body b."""
  for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
    jt = JOINT_TYPE_NAMES.get(int(model.jnt_type[j]), "joint")
    node.children.append(Node(f"{element_name(model, JOINT, j)}  ({jt} joint)", JOINT, j))
  for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]):
    gt = GEOM_TYPE_NAMES.get(int(model.geom_type[g]), "geom")
    node.children.append(Node(f"{element_name(model, GEOM, g)}  ({gt})", GEOM, g))
  for s in np.flatnonzero(model.site_bodyid == b):
    node.children.append(Node(f"{element_name(model, SITE, int(s))}  (site)", SITE, int(s)))
  for c in np.flatnonzero(model.cam_bodyid == b):
    node.children.append(Node(f"{element_name(model, CAMERA, int(c))}  (camera)", CAMERA, int(c)))
  for li in np.flatnonzero(model.light_bodyid == b):
    node.children.append(Node(f"{element_name(model, LIGHT, int(li))}  (light)", LIGHT, int(li)))


def _flat_group(model: mujoco.MjModel, label: str, kind: str, n: int) -> Node:
  return Node(label, children=[Node(element_name(model, kind, i), kind, i) for i in range(n)])


def build_scene_index(model: mujoco.MjModel) -> SceneIndex:
  """Groups every element of the compiled model into a readable tree."""
  kids: dict[int, list[int]] = {}
  for b in range(1, model.nbody):
    kids.setdefault(int(model.body_parentid[b]), []).append(b)

  robots = Node("Robots")
  produce = Node("Produce, Trays & Crates (moving)")
  belts: dict[str, Node] = {}
  vines = Node("Vines & Stems")
  props = Node("SimReady Props")
  scenery = Node("Stations, Biodome & Scenery")

  robot_slots: dict[str, Node] = {}
  for b in kids.get(0, ()):
    name = element_name(model, BODY, b)
    robot = next((lbl for pre, lbl in ROBOT_LABELS if name.startswith(pre)), None)
    if robot is not None:
      robot_slots[robot] = _body_node(model, b, kids, f"{robot}  [{name}]")
      continue
    has_free = any(
        int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b])
    )
    m = _BELT_ROLLER_RE.match(name)
    if m:
      belt = m.group(1)
      if belt not in belts:
        belts[belt] = Node(belt.replace("_", " ").title() + " rollers")
      belts[belt].children.append(_body_node(model, b, kids))
    elif has_free:
      produce.children.append(_body_node(model, b, kids))
    elif name.endswith("_stem"):
      vines.children.append(_body_node(model, b, kids))
    elif name.startswith("sr_"):
      props.children.append(_body_node(model, b, kids))
    else:
      scenery.children.append(_body_node(model, b, kids))
  # Keep robots in the station order of ROBOT_LABELS.
  robots.children = [robot_slots[lbl] for _, lbl in ROBOT_LABELS if lbl in robot_slots]
  conveyors = Node("Conveyors", children=list(belts.values()))

  world = Node("World (static floor, benches, glass & batched decor)", BODY, 0)
  _add_attached(model, world, 0)
  scenery.children.insert(0, world)

  scene = Node("Scene", children=[robots, produce, conveyors, vines, props, scenery])
  cams = _flat_group(model, "Cameras", CAMERA, model.ncam)
  lights = _flat_group(model, "Lights", LIGHT, model.nlight)
  acts = _flat_group(model, "Actuators", ACTUATOR, model.nu)
  sens = _flat_group(model, "Sensors", SENSOR, model.nsensor)
  assets = Node(
      "Assets",
      children=[
          _flat_group(model, "Meshes", MESH, model.nmesh),
          _flat_group(model, "Materials", MATERIAL, model.nmat),
          _flat_group(model, "Textures", TEXTURE, model.ntex),
      ],
  )

  counts = {
      BODY: model.nbody, GEOM: model.ngeom, JOINT: model.njnt, SITE: model.nsite,
      CAMERA: model.ncam, LIGHT: model.nlight, ACTUATOR: model.nu,
      SENSOR: model.nsensor, MESH: model.nmesh, MATERIAL: model.nmat,
      TEXTURE: model.ntex,
  }
  flat = [
      (element_name(model, kind, i).lower(), kind, i)
      for kind, n in counts.items()
      for i in range(n)
  ]
  roots = [scene, cams, lights, acts, sens, assets]
  for r in roots:
    _collect_bodies(r)
  return SceneIndex(roots=roots, flat=flat, totals=counts)


def body_of(model: mujoco.MjModel, kind: str, idx: int) -> int:
  """The body an element is attached to, or -1 if it has none."""
  if kind == BODY:
    return idx
  if kind == GEOM:
    return int(model.geom_bodyid[idx])
  if kind == JOINT:
    return int(model.jnt_bodyid[idx])
  if kind == SITE:
    return int(model.site_bodyid[idx])
  if kind == CAMERA:
    return int(model.cam_bodyid[idx])
  if kind == LIGHT:
    return int(model.light_bodyid[idx])
  if kind == ACTUATOR and int(model.actuator_trntype[idx]) == int(mujoco.mjtTrn.mjTRN_JOINT):
    return int(model.jnt_bodyid[int(model.actuator_trnid[idx, 0])])
  return -1


def world_pos(model: mujoco.MjModel, data: mujoco.MjData, kind: str, idx: int) -> np.ndarray | None:
  """Live world position of an element, if it has one."""
  if kind == BODY:
    return data.xpos[idx]
  if kind == GEOM:
    return data.geom_xpos[idx]
  if kind == JOINT:
    return data.xanchor[idx]
  if kind == SITE:
    return data.site_xpos[idx]
  if kind == CAMERA:
    return data.cam_xpos[idx]
  if kind == LIGHT:
    return data.light_xpos[idx]
  return None


def details(model: mujoco.MjModel, data: mujoco.MjData, kind: str, idx: int) -> list[tuple[str, str]]:
  """Key/value rows describing one element, for the details pane."""
  rows: list[tuple[str, str]] = [("Type", kind), ("Name", element_name(model, kind, idx)), ("ID", str(idx))]
  b = body_of(model, kind, idx)
  if kind != BODY and b >= 0:
    rows.append(("Attached to", element_name(model, BODY, b)))
  pos = world_pos(model, data, kind, idx)
  if pos is not None:
    rows.append(("World pos (m)", f"{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}"))
  if kind == BODY:
    if idx > 0:
      rows.append(("Parent", element_name(model, BODY, int(model.body_parentid[idx]))))
    rows.append(("Mass (kg)", f"{model.body_mass[idx]:.3f}"))
    rows.append(("Subtree mass (kg)", f"{model.body_subtreemass[idx]:.3f}"))
    rows.append(("Geoms / Joints", f"{model.body_geomnum[idx]} / {model.body_jntnum[idx]}"))
  elif kind == GEOM:
    rows.append(("Shape", GEOM_TYPE_NAMES.get(int(model.geom_type[idx]), "?")))
    rows.append(("Size", ", ".join(f"{v:.3f}" for v in model.geom_size[idx])))
    if int(model.geom_dataid[idx]) >= 0 and int(model.geom_type[idx]) == int(mujoco.mjtGeom.mjGEOM_MESH):
      rows.append(("Mesh", element_name(model, MESH, int(model.geom_dataid[idx]))))
    if int(model.geom_matid[idx]) >= 0:
      rows.append(("Material", element_name(model, MATERIAL, int(model.geom_matid[idx]))))
    collides = bool(model.geom_contype[idx] or model.geom_conaffinity[idx])
    rows.append(("Collides", "yes" if collides else "no (visual only)"))
    rows.append(("Group", str(int(model.geom_group[idx]))))
  elif kind == JOINT:
    rows.append(("Joint type", JOINT_TYPE_NAMES.get(int(model.jnt_type[idx]), "?")))
    qa = int(model.jnt_qposadr[idx])
    if int(model.jnt_type[idx]) in (2, 3):
      rows.append(("Position", f"{data.qpos[qa]:+.4f}"))
      if model.jnt_limited[idx]:
        lo, hi = model.jnt_range[idx]
        rows.append(("Range", f"{lo:+.3f} .. {hi:+.3f}"))
  elif kind == ACTUATOR:
    rows.append(("Control", f"{data.ctrl[idx]:+.4f}"))
    if model.actuator_ctrllimited[idx]:
      lo, hi = model.actuator_ctrlrange[idx]
      rows.append(("Ctrl range", f"{lo:+.3f} .. {hi:+.3f}"))
  elif kind == SENSOR:
    adr, dim = int(model.sensor_adr[idx]), int(model.sensor_dim[idx])
    rows.append(("Value", ", ".join(f"{v:+.3f}" for v in data.sensordata[adr:adr + dim])))
  elif kind == MESH:
    rows.append(("Vertices / Faces", f"{model.mesh_vertnum[idx]} / {model.mesh_facenum[idx]}"))
    users = int(np.count_nonzero((model.geom_dataid == idx) & (model.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH))))
    rows.append(("Used by geoms", str(users)))
  elif kind == MATERIAL:
    r, g, bb, a = model.mat_rgba[idx]
    rows.append(("RGBA", f"{r:.2f}, {g:.2f}, {bb:.2f}, {a:.2f}"))
    rows.append(("Used by geoms", str(int(np.count_nonzero(model.geom_matid == idx)))))
  elif kind == TEXTURE:
    rows.append(("Size (px)", f"{model.tex_width[idx]} x {model.tex_height[idx]}"))
  return rows


def focus_radius(model: mujoco.MjModel, data: mujoco.MjData, b: int) -> float:
  """Rough radius of body b plus everything below it (e.g. a whole robot arm)."""
  if b <= 0:
    return float(model.stat.extent) * 0.5
  in_subtree = np.zeros(model.nbody, dtype=bool)
  in_subtree[b] = True
  for i in range(b + 1, model.nbody):  # parents always precede children
    in_subtree[i] = in_subtree[int(model.body_parentid[i])]
  geoms = np.flatnonzero(in_subtree[model.geom_bodyid])
  if geoms.size == 0:
    return 0.3
  reach = np.linalg.norm(data.geom_xpos[geoms] - data.xpos[b], axis=1) + model.geom_rbound[geoms]
  return float(np.max(reach))


class SceneTreePanel:
  """Dear ImGui "Scene Tree" panel, docked on the left next to Studio's Options."""

  WINDOW = "Scene Tree###RoboFarmSceneTree"
  MAX_SEARCH_RESULTS = 400
  DETAILS_HEIGHT = 230.0
  PANE_WIDTH = 340.0

  def __init__(self) -> None:
    self.open = True
    self.search = ""
    self.selected: tuple[str, int] | None = None
    self.index: SceneIndex | None = None
    self._model_key: int | None = None
    self._place_frames = 0
    self._reveal = False
    self._last_pick = 0

  # -- Model / selection helpers ----------------------------------------------

  def _sync_model(self, model: mujoco.MjModel) -> None:
    if id(model) != self._model_key:
      self._model_key = id(model)
      self.index = build_scene_index(model)
      self.selected = None
      self._last_pick = 0

  @staticmethod
  def _studio_app(viewer):
    """Studio's built-in App plugin (owns camera mode + Options pane), if present."""
    registry = getattr(viewer, "plugins", None)
    for p in getattr(registry, "plugins", ()):
      if hasattr(p, "ux_state") and hasattr(p, "config"):
        return p
    return None

  def _select(self, viewer, kind: str, idx: int) -> None:
    self.selected = (kind, idx)
    b = body_of(viewer.model, kind, idx)
    pert = viewer.perturb
    pert.select = b if b > 0 else 0
    pert.flexselect = -1
    pert.skinselect = -1
    pert.localpos[:] = 0.0
    self._last_pick = int(pert.select)

  def _follow_3d_pick(self, viewer) -> None:
    """When a body is double-clicked in the 3D view, select & reveal it here."""
    picked = int(viewer.perturb.select)
    if picked != self._last_pick:
      self._last_pick = picked
      if picked > 0:
        cur = self.selected
        if cur is None or body_of(viewer.model, *cur) != picked:
          self.selected = (BODY, picked)
          self._reveal = True

  def _focus(self, viewer, kind: str, idx: int) -> None:
    pos = world_pos(viewer.model, viewer.data, kind, idx)
    if pos is None:
      return
    from mujoco.studio import ux  # pylint: disable=g-import-not-at-top
    app = self._studio_app(viewer)
    cam = viewer.camera
    if app is not None and app.ux_state.camera_index not in (ux.TUMBLE_CAMERA_IDX, ux.FREE_CAMERA_IDX):
      app.ux_state.camera_index = ux.set_camera(viewer.model, cam, ux.TUMBLE_CAMERA_IDX)
    elif app is None and cam.type != int(mujoco.mjtCamera.mjCAMERA_FREE):
      cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    b = body_of(viewer.model, kind, idx)
    radius = focus_radius(viewer.model, viewer.data, b) if kind == BODY else 0.25
    cam.lookat[:] = pos
    cam.distance = float(np.clip(radius * 3.0, 0.8, 30.0))
    cam.elevation = -25.0

  def _look_through(self, viewer, cam_id: int) -> None:
    from mujoco.studio import ux  # pylint: disable=g-import-not-at-top
    app = self._studio_app(viewer)
    if app is not None:
      app.ux_state.camera_index = ux.set_camera(viewer.model, viewer.camera, cam_id)
    else:
      viewer.camera.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
      viewer.camera.fixedcamid = cam_id

  def _place_window(self, imgui, viewer) -> None:
    """First frames only: dock as the active tab of Studio's left Options pane."""
    if self._place_frames >= 3:
      return
    self._place_frames += 1
    app = self._studio_app(viewer)
    dock_id, pane_h = 0, 700.0
    if app is not None and getattr(app.config, "show_options", False):
      imgui.Begin("Options")  # Appends to the already-submitted Options window.
      dock_id = int(imgui.GetWindowDockID())
      pane_h = float(imgui.GetWindowHeight())
      imgui.End()
    if dock_id:
      if self._place_frames == 1:
        # Widen the left pane a little so long names fit.
        imgui.DockBuilderSetNodeSize(dock_id, (self.PANE_WIDTH, pane_h))
      imgui.SetNextWindowDockID(dock_id, imgui.Cond.FirstUseEver)
      imgui.SetNextWindowFocus()
    elif self._place_frames == 1:
      imgui.SetNextWindowPos((8, 48), imgui.Cond.FirstUseEver)
      imgui.SetNextWindowSize((self.PANE_WIDTH, 720), imgui.Cond.FirstUseEver)

  # -- Drawing ---------------------------------------------------------------

  def _draw_node(self, imgui, viewer, node: Node, path: str, default_open: bool = False) -> None:
    tf = imgui.TreeNodeFlags
    sel = self.selected
    sel_body = body_of(viewer.model, *sel) if sel is not None else -1
    is_sel = sel is not None and not node.is_group and (node.kind, node.idx) == sel
    flags = int(tf.SpanAvailWidth) | int(tf.OpenOnArrow) | int(tf.OpenOnDoubleClick)
    if is_sel:
      flags |= int(tf.Selected)
    if not node.children:
      flags |= int(tf.Leaf) | int(tf.NoTreePushOnOpen)
    elif default_open:
      flags |= int(tf.DefaultOpen)
    if self._reveal and sel_body > 0 and node.children and sel_body in node.bodies and not is_sel:
      imgui.SetNextItemOpen(True, imgui.Cond.Always)

    label = node.label
    if node.is_group and path != "0":  # Category headings show their item count.
      label = f"{label}  ({len(node.children)})"
    item_id = f"{node.kind}:{node.idx}" if not node.is_group else f"grp:{path}"
    opened = imgui.TreeNodeEx(item_id, flags, label)
    if not node.is_group and imgui.IsItemClicked() and not imgui.IsItemToggledOpen():
      self._select(viewer, node.kind, node.idx)
    if not node.is_group and imgui.IsItemHovered() and imgui.IsMouseDoubleClicked(imgui.MouseButton.Left):
      self._focus(viewer, node.kind, node.idx)
    if is_sel and self._reveal:
      imgui.SetScrollHereY(0.4)
      self._reveal = False
    if opened and node.children:
      for i, child in enumerate(node.children):
        self._draw_node(imgui, viewer, child, f"{path}/{i}")
      imgui.TreePop()

  def _draw_search_results(self, imgui, viewer) -> None:
    assert self.index is not None
    q = self.search.strip().lower()
    hits = [(k, i) for name, k, i in self.index.flat if q in name]
    imgui.TextDisabled(f"{len(hits)} match{'es' if len(hits) != 1 else ''}")
    for kind, idx in hits[: self.MAX_SEARCH_RESULTS]:
      is_sel = self.selected == (kind, idx)
      if imgui.Selectable(f"{element_name(viewer.model, kind, idx)}  ({kind})###hit:{kind}:{idx}", is_sel):
        self._select(viewer, kind, idx)
      if imgui.IsItemHovered() and imgui.IsMouseDoubleClicked(imgui.MouseButton.Left):
        self._focus(viewer, kind, idx)
    if len(hits) > self.MAX_SEARCH_RESULTS:
      imgui.TextDisabled(f"... {len(hits) - self.MAX_SEARCH_RESULTS} more, refine your search")

  def _draw_details(self, imgui, viewer) -> None:
    assert self.selected is not None
    kind, idx = self.selected
    imgui.SeparatorText("Selected")
    tbl = int(imgui.TableFlags.RowBg) | int(imgui.TableFlags.SizingStretchProp)
    if imgui.BeginTable("##scene_sel_tbl", 2, tbl):
      for k, v in details(viewer.model, viewer.data, kind, idx):
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextDisabled(k)
        imgui.TableNextColumn()
        imgui.TextUnformatted(v)
      imgui.EndTable()
    if world_pos(viewer.model, viewer.data, kind, idx) is not None:
      if imgui.Button("Focus camera###SceneFocusBtn"):
        self._focus(viewer, kind, idx)
      imgui.SetItemTooltip("Point the 3D view at this item.\nTip: double-click any row to do the same.")
      imgui.SameLine()
    if kind == CAMERA:
      if imgui.Button("Look through###SceneLookBtn"):
        self._look_through(viewer, idx)
      imgui.SameLine()
    if imgui.Button("Clear###SceneClearBtn"):
      self.selected = None
      viewer.perturb.select = 0
      self._last_pick = 0

  def draw(self, imgui, viewer) -> None:
    if not self.open:
      return
    model = viewer.model
    self._sync_model(model)
    self._follow_3d_pick(viewer)
    self._place_window(imgui, viewer)
    expanded, self.open = imgui.Begin(self.WINDOW, self.open)
    try:
      if not expanded or self.index is None:
        return
      t = self.index.totals
      imgui.TextDisabled(f"{t[BODY]} bodies, {t[GEOM]} geoms, {t[MESH]} meshes")
      imgui.SetNextItemWidth(-1)
      _, self.search = imgui.InputTextWithHint("##scene_search", "Search by name...", self.search)

      details_h = self.DETAILS_HEIGHT if self.selected is not None else 0.0
      if imgui.BeginChild("##scene_tree_scroll", (0, -details_h), int(imgui.ChildFlags.Borders)):
        if self.search.strip():
          self._draw_search_results(imgui, viewer)
        else:
          for i, root in enumerate(self.index.roots):
            self._draw_node(imgui, viewer, root, str(i), default_open=(i == 0))
      imgui.EndChild()
      if self.selected is not None:
        self._draw_details(imgui, viewer)
    finally:
      imgui.End()
