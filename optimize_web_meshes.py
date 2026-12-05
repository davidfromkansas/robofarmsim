"""Creates lightweight WebViewer-friendly copies of oversized (>1.5 MB) robot visual meshes.

Reads from ~/.cache/mujoco_menagerie (read-only) and writes vertex-clustered
.obj copies into assets/optimized_robot_meshes/ so the 12-robot CEA facility
MjModel stays compact (< 60 MB) and loads rapidly in MuJoCo Studio WebViewer WASM.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import trimesh

MENAGERIE_ROOT = pathlib.Path(os.path.expanduser("~/.cache/mujoco_menagerie"))
OUT_DIR = pathlib.Path(__file__).resolve().parent / "assets" / "optimized_robot_meshes"

TARGETS = [
    "franka_fr3_duo/assets/fr3_duo_mount.obj",
    "franka_fr3_duo/assets/franka_head.obj",
    "franka_fr3_duo/assets/link6_9.obj",
    "franka_fr3_duo/assets/fr3_duo_cover.obj",
    "franka_fr3_duo/assets/link0_1.obj",
    "franka_fr3_duo/assets/link0_0.obj",
    "franka_fr3_duo/assets/link7_0.obj",
    "robotstudio_so101/assets/wrist_roll_pitch_so101_v2.stl",
    "robotstudio_so101/assets/under_arm_so101_v1.stl",
    "robotstudio_so101/assets/base_motor_holder_so101_v1.stl",
    "unitree_g1/assets/torso_link_rev_1_0.STL",
    "unitree_g1/assets/left_rubber_hand.STL",
    "unitree_g1/assets/right_rubber_hand.STL",
    "unitree_g1/assets/left_hand_palm_link.STL",
    "unitree_g1/assets/right_hand_palm_link.STL",
]


def _voxel_cluster_decimate(mesh: trimesh.Trimesh, grid_res: int = 44) -> trimesh.Trimesh:
  """Fast topology-preserving vertex-grid clustering decimation (pure NumPy)."""
  verts = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces, dtype=np.int64)
  vmin = verts.min(axis=0)
  span = np.maximum(verts.max(axis=0) - vmin, 1e-6)
  cell = span.max() / float(grid_res)
  keys = np.floor((verts - vmin) / cell).astype(np.int64)
  # Pack 3D cell index into a single int64 hash
  packed = (keys[:, 0] << 40) ^ (keys[:, 1] << 20) ^ keys[:, 2]
  uniq, inv = np.unique(packed, return_inverse=True)
  # Average vertex positions per cell
  new_verts = np.zeros((len(uniq), 3), dtype=np.float64)
  counts = np.bincount(inv).astype(np.float64)[:, None]
  for axis in range(3):
    new_verts[:, axis] = np.bincount(inv, weights=verts[:, axis])
  new_verts /= np.maximum(counts, 1.0)
  # Remap faces and drop degenerate triangles
  nf = inv[faces]
  valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 2] != nf[:, 0])
  nf = nf[valid]
  # Deduplicate identical triangles
  if len(nf) > 0:
    sorted_f = np.sort(nf, axis=1)
    _, keep_idx = np.unique(sorted_f, axis=0, return_index=True)
    nf = nf[np.sort(keep_idx)]
  out = trimesh.Trimesh(vertices=new_verts, faces=nf, process=False)
  return out


ROBOT_DIRS = (
    "franka_fr3_duo",
    "franka_emika_panda",
    "universal_robots_ur5e",
    "robotiq_2f85",
    "unitree_g1",
)
SIZE_THRESHOLD_BYTES = 100_000  # Decimate Menagerie meshes > 100 KB for <45 MB WebViewer MjModel!


def _find_targets() -> list[pathlib.Path]:
  found: list[pathlib.Path] = []
  for rdir in ROBOT_DIRS:
    base = MENAGERIE_ROOT / rdir
    if not base.exists():
      continue
    for ext in ("*.obj", "*.OBJ", "*.stl", "*.STL"):
      for p in base.rglob(ext):
        if p.stat().st_size >= SIZE_THRESHOLD_BYTES:
          found.append(p)
  return sorted(found)


def optimize_all() -> dict[str, str]:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  mapping: dict[str, str] = {}
  for src in _find_targets():
    robot_dir = src.parent.parent.name
    dst_name = f"{robot_dir}_{src.stem}_opt22.obj"
    dst = OUT_DIR / dst_name
    if not dst.exists():
      loaded = trimesh.load(str(src), force="mesh", process=False)
      if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
      dec = _voxel_cluster_decimate(loaded, grid_res=24)
      dec.export(str(dst))
      print(
          f"  {robot_dir}/{src.name:30s}: {len(loaded.vertices):7,d} -> {len(dec.vertices):5,d} verts"
          f" ({src.stat().st_size/1e6:.2f} MB -> {dst.stat().st_size/1e3:.0f} KB)"
      )
    # Key by robot_dir/filename to avoid collisions between franka_fr3_duo & franka_emika_panda!
    mapping[f"{robot_dir}/{src.name}"] = str(dst)
  return mapping


if __name__ == "__main__":
  optimize_all()
