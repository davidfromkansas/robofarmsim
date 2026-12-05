# RoboFarmSim — Autonomous 12-Robot CEA Vertical Farm & Living Biodome in MuJoCo

![Grand Biodome Overview](docs/grand_biodome_preview.png)

**RoboFarmSim** is an end-to-end, closed-loop **Controlled Environment Agriculture (CEA)** vertical farm simulation built in **MuJoCo** and **MuJoCo Studio**, set inside an aspirational **33 m × 28 m × 11.4 m sunlit geodesic glass biodome** inspired by Disney EPCOT's *Living with the Land* pavilion.

Every seed plug, seedling, lettuce head, vine fruit, hinged PET clamshell lid, and vented shipping crate moves **strictly through physical rigid-body contact** driven by a coordinated **12-robot industrial fleet** and three motorized `condim=6` roller conveyors—with **zero weld constraints or teleport cheats**—running at **locked 60 FPS** in MuJoCo Studio WebViewer (`RTF ≈ 2.8×` real-time).

---

## Highlights

- **12-Robot Coordinated Industrial Fleet (MuJoCo Menagerie):**
  | Station | Robots | Closed-Loop Physical Task |
  | :--- | :--- | :--- |
  | **1. Propagation & QC Cell** | `2× Franka Emika Panda` (7-DOF + Franka Hand) | Loads rockwool seed plugs into trays; camera-based QC culls defective plugs into a reject bin and pushes verified trays onto the transfer belt. |
  | **2. Hydroponic NFT Grow & Spacing** | `2× Franka Emika Panda` (opposing sides) | Transplants healthy seedlings into NFT channels, re-spaces expanding lettuce canopies, and harvests mature heads onto a collection tray. |
  | **3. Crop Care Cell** | `1× Franka FR3 Duo` (`2× FR3` + `2× Robotiq 2F-85`) | Bimanual stem stabilization on 2-DOF swaying vines while pruning chlorotic leaves into a compost chute and pollinating yellow blossom clusters. |
  | **4. Selective Harvest Cell** | `1× Franka FR3 Duo` (`2× FR3` + `2× Robotiq 2F-85`) | Vision distinguishes ripe vs. unripe hanging tomatoes & strawberries; stabilizes stems and gently pulls ripe fruit from 4-petal breakaway spring calyxes under bruise-force limits onto the main belt. |
  | **5. High-Speed Grading & Packing Line** | `3× Universal Robots UR5e` + `3× Robotiq 2F-85` | **#1** intercepts bruised/unripe produce off the moving belt; **#2** grades & packs Grade-A produce into open clamshells; **#3** physically flips hinged clamshell lids shut and stacks packs into SimReady shipping crates. |
  | **6. Autonomous Aisle Logistics & Wash Bay** | `2× Unitree G1` humanoids + `1× Franka Emika Panda` | **G1 #1** cradles & carries filled crates to Cold-Storage Dispatch and replenishes clamshells; **G1 #2** brings spent trays to the Wash Bay where the Wash Panda strips spent root plugs and feeds trays through the wash tunnel back to propagation. |

- **Spacious *Living with the Land* Geodesic Glass Biodome (`33 m × 28 m × 11.4 m`):**
  - Frequency-4 triangulated geodesic glass dome with 360° floor-to-dome (`3.2 m`) transparent curtain walls, pentagonal skylight apex oculus, and a motorized slow-spinning **4.8 m HVLS greenhouse ceiling fan**.
  - Curving **3D 6-octave Gerstner rippling specular water canal** (`25 m × 18 m`) with beveled sandstone curbs, floating lily pads & lotus blossoms, and curved edible marigold & pink flower beds.
  - Dedicated spacious architectural wings separated by wide sunlit travertine promenades: **North 5-Tier LED Grow Rack Gallery** (emerald lettuce, Lollo Rosso, & SimReady bok choy), **NW Glowing Magenta Glass Micropropagation Lab**, **NE Gourmet Mushroom Chamber & Operator Command Deck**, **West Cold-Chain Warehouse & Fertigation Wing**, and **East Botanical Showcase Wing** (2× overhead circular aeroponic carousels, 4× white hydroponic monoliths, exotic living vine trellis arch, tropical palms & fruiting citrus groves).
- **65 Integrated NVIDIA SimReady 3D Assets:**
  - Downloaded and 60-FPS optimized from `nvidia/simready-assets` / `codepawl/simready-glb` via [`import_simready_assets.py`](import_simready_assets.py), spanning 16 real crops (tomatoes, strawberries, oranges, lemons, bok choy, bell peppers, cucumbers, broccoli, mushrooms, dragonfruit, eggplants, banana bunches, grapes, zucchini, avocados), IBC nutrient tanks, drainage pump skids, chillers, high-bay cold racking, forklift, pallet jack, safety guarding, command consoles, and dynamic vented shipping crates.
- **Interactive MuJoCo Studio Control Center (`viewer_plugin.py` + `sim_plugin.py`):**
  - **Scene Tree** (left panel, next to Studio's *Options* tab): a searchable tree of everything in the scene, grouped into Robots, Produce/Trays/Crates, Conveyors, Vines, SimReady Props, Scenery, Cameras, Lights, Actuators, Sensors and Assets (meshes, materials, textures). Click an item to highlight it and see live details; double-click (or *Focus camera*) to fly the view to it; *Look through* any station camera. Double-clicking a body in the 3D view selects it in the tree.
  - Dual live station camera feeds (`16` selectable cameras), live yield vs. reject/bruise ImPlot curves, conveyor speed & bruise-limit sliders, physical perturbation triggers (*Spawn Bruised Batch*, *Trigger Tray Turnaround*, *Airflow Vine Jolt*), in-place episode reset (*Start Fresh Cycle*), and live 12-robot status telemetry.

---

## Quick Start

### 1. Environment & Dependencies
Requires Python 3.11+, `mujoco >= 3.3` (tested on `4.1.0`), `mujoco-studio`, `numpy`, `scipy`, `pillow`, `trimesh`, and `node`/`npx` (only needed if re-importing NVIDIA SimReady GLBs).

```bash
# Install Python dependencies in your MuJoCo Studio venv
pip install mujoco numpy scipy pillow trimesh imageio imageio-ffmpeg

# Clone required MuJoCo Menagerie robots into ~/.cache/mujoco_menagerie
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git ~/.cache/mujoco_menagerie
git -C ~/.cache/mujoco_menagerie sparse-checkout set \
  franka_emika_panda franka_fr3_duo universal_robots_ur5e robotiq_2f85 unitree_g1
```

### 2. Generate / Refresh Procedural & NVIDIA SimReady Assets
Pre-generated lightweight meshes and textures are included (or can be regenerated cleanly at any time):

```bash
# 1. Generate sculpted botanical meshes, geodesic dome glass, 3D rippling water & PBR maps
python generate_botanical_assets.py

# 2. Download & 60-FPS optimize all 65 curated NVIDIA SimReady assets (requires npx)
python import_simready_assets.py

# 3. Pre-decimate large Menagerie robot meshes for fast browser WASM loading
python optimize_web_meshes.py
```

### 3. Launch Live Interactive MuJoCo Studio (60 FPS)
```bash
# Launch via MuJoCo Studio sidecar daemon (serves WebViewer at http://localhost:8080/)
python /path/to/studiod.py --workspace_dir=$(pwd)
```
Then open **http://localhost:8080/** in your browser:
- Switch cameras via **View → Camera** (or `[` / `]`) to `cam_overview`, `cam_pavilion_hero`, `cam_water_canal`, `cam_dome_sky`, or `cam_aisle`.
- Press **Spacebar** in the 3D viewport to play/pause physics, or use **Start Fresh Cycle (t = 0)** in the *CEA Vertical Farm Control Center* panel.

### 4. Headless Multi-Seed Verification & Showcase Video Rendering
```bash
# Verify all 6 workstations end-to-end across randomized seeds
python verify_stations.py

# Render full facility showcase MP4s & keyframe contact sheet
python render_showcase.py
```

---

## Repository Structure

```text
.
├── facility_spec.py             # Procedural MuJoCo MjSpec builder (12 robots, biodome, conveyors, 65 SimReady assets)
├── farm_controller.py           # Closed-loop state machines for all 6 stations, perturbations & telemetry
├── ik_control.py                # Fast DLS Jacobian IK, Unitree G1 bipedal carry handle & BruiseMonitor
├── vision.py                    # Offscreen MuJoCo RGB pinhole camera perception with timestamp caching
├── sim_plugin.py                # MuJoCo Studio SimPlugin (PreStep/PostStep, in-place auto-loop, staggered camera stream)
├── viewer_plugin.py             # MuJoCo Studio Dear ImGui + ImPlot Control Center dashboard
├── scene_tree.py                # Left-side Scene Tree panel (searchable asset tree of the compiled model)
├── messages.py                  # Frozen dataclasses for Sim <-> Viewer snapshot/event IPC
├── generate_botanical_assets.py # Procedural 3D geodesic dome, 3D Gerstner water, plants, flowers & PBR maps
├── import_simready_assets.py    # Parallel downloader, gltf-transform simplifier & Z-up converter for 65 SimReady assets
├── optimize_web_meshes.py       # NumPy voxel-clustering optimizer for Menagerie robot meshes
├── bake_static_batches.py       # Cached static visual geometry batch-merger (slashes WebGL draw calls >5x)
├── verify_stations.py           # Multi-seed physics & contact verification harness
├── render_showcase.py           # Multi-camera MP4 showcase & keyframe renderer
├── AGENTS.md                    # Developer & AI agent onboarding guide (architecture, invariants & gotchas)
└── assets/                      # Botanical meshes/textures, converted SimReady OBJ+PBR catalog & optimized robot meshes
```

---

## Credits & Asset Licenses
- **Robot Models:** [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`franka_emika_panda`, `franka_fr3_duo`, `universal_robots_ur5e`, `robotiq_2f85`, `unitree_g1`).
- **Industrial & Agricultural 3D Props:** [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) (`CC-BY-4.0`) via [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central) / `codepawl/simready-glb`.
