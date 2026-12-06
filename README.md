# RoboFarmSim — RoboFarm One: The Indoor Farm of the Future in MuJoCo

![RoboFarm One overview](docs/robofarm_one_overview.png)

![RoboFarm One floor plan](docs/robofarm_one_plan.png)

**RoboFarmSim** is an end-to-end, closed-loop **Controlled Environment Agriculture (CEA)** indoor farm simulation built in **MuJoCo** and **MuJoCo Studio**. The scene, **RoboFarm One**, is a 46 m wide, 13.6 m tall geodesic glass dome that shows the whole life of the crop, from seed to the harvest on display.

**How to read the layout:** enter at the West door and walk **The Loop** clockwise. Each zone has a number, a colour, a gateway arch and a totem that lists the robot tasks there:

| # | Zone | What happens | Robots and machines at work |
| :-- | :-- | :-- | :-- |
| 1 | **Seed** | Seed vault, sowing line, germination chambers | Seeding line: gantry destacks trays; they roll through the filler, get dibbled and vacuum-sown, roll through the coverer and granule doser, then are stacked on the cart |
| 2 | **Propagate** | Seedling nursery benches | Misting boom (plus core Station 1: plug loading + camera QC) |
| 3 | **Grow** | Six-tier vertical racks, tower carousels | Rack shuttle lifts, DEEP Robotics M20 rack scanner (plus core Station 2) |
| 4 | **Care** | High-wire vine house | FANUC CRX-10iA/L on a rail cart, pollinator drones (plus core Station 3) |
| R | **Reset** | Water, nutrients, tray wash | UV-C robot (plus core Wash Bay) |
| 5 | **Harvest** | Table-top berry rows | AgiBot G2 harvest porter (plus core Station 4) |
| 6 | **Pack** | Wash, grade, pack house | (core Station 5: belt QC, clamshell packing, crate filling) |
| 7 | **Store + Ship** | Glass cold room, dispatch dock | Robot forklift (plus core cold dock and G1 crate runner) |
| 8 | **Harvest Hall** | Today's harvest on show | Harvest Express roller conveyor, turntable, market stands |

The original six closed-loop robot stations sit untouched in the middle as the **Robot Works** core. A DEEP Robotics Lite3 scout and a tray tug circle The Loop.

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

- **Blender-authored campus (`blender/`, `campus.py`, `campus_layout.py`):**
  - The dome, The Loop, zone floors, gateway arches, totems, signs and all zone architecture are built procedurally in Blender (`python blender/build_campus.py`) and saved to `blender/robofarm_one.blend` and `assets/campus/`. Open the `.blend` file to edit the scene by hand, then re-export with `python blender/build_campus.py --from-blend`.
- **Zone fleet (`fleet.py`), all actuator-driven MuJoCo bodies:**
  - Four robots converted from NVIDIA SimReady Central USD packages: **DEEP Robotics Lite3** and **M20**, **AgiBot G2**, **FANUC CRX-10iA/L**. Mobile robots ride an actuated planar base, the same way the Unitree G1s do.
  - Motorized machines: Harvest Express roller conveyor (crates ride on roller friction only), rack shuttle lifts, tower carousels, seeding line (`seedline.py`, film it with `python tools/film_seeding.py render`), misting boom, pollinator drones, UV-C robot, robot forklift, harvest turntable, HVLS fan.
- **183 NVIDIA SimReady assets:**
  - The original 65 from `import_simready_assets.py`, plus 118 converted with Blender by `blender/import_simready.py` (list in `simready_manifest.py`): 30 more crops, herbs and potted plants, seed trays, harvest baskets, crates, pallets, racks, lab and pack-house equipment.
- **Interactive MuJoCo Studio Control Center (`viewer_plugin.py` + `sim_plugin.py`):**
  - **Scene Tree** (left panel, next to Studio's *Options* tab): a searchable tree of everything in the scene, grouped into Robots, Produce/Trays/Crates, Conveyors, Vines, SimReady Props, Scenery, Cameras, Lights, Actuators, Sensors and Assets (meshes, materials, textures). Click an item to highlight it and see live details; double-click (or *Focus camera*) to fly the view to it; *Look through* any station camera. Double-clicking a body in the 3D view selects it in the tree.
  - Dual live station camera feeds (overview, floor plan, one camera per zone, and the station cameras), live yield vs. reject/bruise ImPlot curves, conveyor speed & bruise-limit sliders, physical perturbation triggers (*Spawn Bruised Batch*, *Trigger Tray Turnaround*, *Airflow Vine Jolt*), in-place episode reset (*Start Fresh Cycle*), and live 12-robot status telemetry.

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

# 4. (Optional, needs `pip install bpy`) Rebuild the Blender campus, SimReady props and SimReady robots
python blender/build_campus.py
python tools/fetch_simready.py <download_dir>            # needs access to huggingface.co
python blender/import_simready.py <download_dir>
python -I tools/usd_robot_extract.py <robot.usd> <raw_dir> && python blender/reduce_robot_meshes.py <raw_dir> <robot_id>
```

### 3. Launch Live Interactive MuJoCo Studio (60 FPS)
```bash
# Launch via MuJoCo Studio sidecar daemon (serves WebViewer at http://localhost:8080/)
python /path/to/studiod.py --workspace_dir=$(pwd)
```
Then open **http://localhost:8080/** in your browser:
- Switch cameras via **View → Camera** (or `[` / `]`) to `cam_overview`, `cam_plan`, `cam_zone_seed` … `cam_zone_hall`, `cam_express`, or `cam_aisle`.
- Press **Spacebar** in the 3D viewport to play/pause physics, or use **Start Fresh Cycle (t = 0)** in the *CEA Vertical Farm Control Center* panel.

### 4. Headless Multi-Seed Verification & Showcase Video Rendering
```bash
# Verify all 6 workstations end-to-end across randomized seeds
python verify_stations.py

# Render full facility showcase MP4s & keyframe contact sheet
python render_showcase.py
```

---

## Filming the Demo Reel

`tools/film_demo.py` films a 56 second, 1080p reel that follows the produce in order, from seed to Harvest Hall.
It is cut from one real simulated episode (seed 42, same controller, vision and perturbations as
`verify_stations.py`; nothing is staged). Each scene shows a robot starting and finishing one task.

```bash
python tools/film_demo.py record --duration 64   # simulate once (redo after changing the sim)
python tools/film_demo.py render --name robofarm_demo.mp4   # render every shot and encode (~45 min on CPU)
python tools/film_demo.py events          # print when each item moves, to pick shot times
python tools/film_demo.py stills --size 640x360 --at 0.05,0.35,0.65,0.95   # quick framing check -> contact.png
python tools/film_demo.py render --shots s4,s5 --name test.mp4        # re-render only some shots
```

The episode state is cached in `--out` (default `/tmp/video`, or `$ROBOFARM_FILM_DIR`), so shots can be re-framed
without re-simulating. The edit lives in the `SHOTS` table: video seconds, sim-time keys (speed ramps, at most
about 2x), caption step and a camera function per shot. `STEPS` and `SHOT_LINES` hold the caption text, and the
bar along the bottom shows which of the eight lifecycle steps is on screen. Shot times are picked from the
`events` output of this recording, so re-check them after any change to the sim. Filming turns on sun shadows
and hides the dome glass for interior shots; the sim itself is untouched.
Needs `ffmpeg` on the PATH and an offscreen GL (`MUJOCO_GL=egl`, set automatically).

## Film-Quality Rendering (ray traced)

`tools/render_cycles.py` keeps MuJoCo for the physics and draws the same recorded episode with Blender Cycles:
physical sun and sky through the glass dome, soft ray-traced shadows, reflections, grow lights that really light
the plants, subtle depth of field and motion blur. It replays the cache written by `tools/film_demo.py record`
and reuses that file's `SHOTS`, cameras, speed ramps and captions, so the ray-traced reel is shot for shot the
same film. Needs `pip install bpy` (Blender as a Python module, 4.2 or newer; tested with 5.3) and `ffmpeg`.

```bash
python tools/film_demo.py record --out /tmp/film/ep --duration 64          # simulate once
python tools/render_cycles.py still --ep /tmp/film/ep --still s4:0.45,s6:0.5   # stills at shot:u
python tools/render_cycles.py shot  --ep /tmp/film/ep --shots s4 --frames 40:100   # frames + mp4, resumable
python tools/render_cycles.py reel  --ep /tmp/film/ep                      # every shot + joined reel
python tools/render_cycles.py blend --ep /tmp/film/ep --out /tmp/film      # self-contained .blend of the whole reel
python tools/render_cycles.py finish --raw /tmp/film/raw                   # lens, captions, mp4 for frames of that .blend
```

Useful options: `--size 1920x1080`, `--samples 48 --noise 0.06` (quality), `--draft` (16 samples, fewer bounces,
no motion blur), `--no-mblur`, `--no-dof`, `--no-overlays`, `--exposure`, `--sun-elev`, `--device auto|cpu|gpu`.
The first run converts the MuJoCo model to a Blender scene and caches it under `<out>/cache`.

**Speed.** Cycles uses a GPU when it finds one (Metal, OptiX, CUDA, HIP, oneAPI) and the CPU otherwise. On a
4-core CPU with no GPU, one 1920x1080 frame at 48 samples takes about 5 minutes, and a 960x540 draft frame about
half a minute, so the 56 s reel (1,680 frames) is not practical there. Render the reel on a machine with a GPU:

```bash
# on the Mac, in the repo, with the episode cache copied over (episode.mjb + episode.npz):
python tools/render_cycles.py reel --ep ~/robofarm_ep --out ~/robofarm_film --samples 64
# or open/render the baked .blend with stock Blender and finish the frames:
blender -b robofarm_reel.blend -a -- --cycles-device METAL
python tools/render_cycles.py finish --raw ./raw --out ~/robofarm_film
```

Limits: the look is only as good as the assets (low-poly trees and some decimated robot shells still show); the
`.blend` timeline has motion blur off because blur would smear across cuts (the `reel` command bakes each shot
with pad frames and keeps it); MuJoCo decals and flat signage stay flat; no volumetric haze.

## Repository Structure

```text
.
├── facility_spec.py             # Procedural MuJoCo MjSpec builder (12 robots, biodome, conveyors, 65 SimReady assets)
├── campus_layout.py             # Master plan: dome, The Loop, zone positions (shared by Blender and MuJoCo)
├── campus.py                    # Loads the Blender campus, dresses zones with SimReady props, cameras
├── fleet.py                     # Zone fleet: SimReady USD robots, motorized machines, scripted controller
├── blender/                     # Blender scene builder, .blend file, SimReady prop + robot mesh converters
├── tools/                       # SimReady downloader and USD robot extractor
├── simready_manifest.py         # List of the 118 extra SimReady assets and 6 robot packages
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
- **SimReady robots (via SimReady Central):** DEEP Robotics Lite3 and M20 (BSD-3-Clause source, CC-BY-4.0 package), AgiBot G2 (Apache-2.0), FANUC CRX-10iA/L (Apache-2.0). Licence files are in `assets/robots/<robot>/`.
- **Partner props (via SimReady Central, CC-BY-4.0):** PalatialSim plants and produce, projectsim crates and baskets, ForgeCAD tote.
- **Industrial & Agricultural 3D Props:** [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) (`CC-BY-4.0`) via [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central) / `codepawl/simready-glb`.
