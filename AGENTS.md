# AGENTS.md — Guide for AI Agents & Contributors

This repository implements **RoboFarmSim**, a closed-loop 12-robot Controlled Environment Agriculture (CEA) vertical farm simulation in MuJoCo + MuJoCo Studio. Read this file before modifying physics, robot layouts, SimReady assets, vision thresholds, or Studio plugins.

---

## 1. Core Design Invariants (Do Not Break)

1. **Zero Cheats / Strictly Physical Contact:**
   - Every produce item, seed plug, seedling, lettuce head, hinged PET clamshell lid, tray, and shipping crate moves strictly via rigid-body MuJoCo contact and motorized `condim=6` roller conveyors.
   - **Never** add weld constraints, teleport `qpos` during an episode, or read privileged ground-truth body `xpos` where station cameras are expected (controllers localize targets via `vision.py`; `FarmMetadata` catalogs exist for initialization & evaluation grading).
2. **Keep `MjSpec` Procedural in Python:**
   - The authoritative scene definition is `build_farm_spec()` in `facility_spec.py` loaded by `sim_plugin.py`. Do not check in a giant hand-edited `scene.xml` as the source of truth (`on_bake` only exports on user demand).
3. **Preserve 60 FPS WebViewer Performance:**
   - Keep `spec.option.timestep = 0.004`, `integrator = mjINT_IMPLICITFAST`, `cone = mjCONE_PYRAMIDAL`, `iterations = 24`, `ls_iterations = 8`.
   - **Never** set `reflectance > 0` on large floor/glass/water materials—in MuJoCo/Filament this triggers a full duplicate planar-reflection render pass per frame and makes browser zoom choppy.
   - All decorative architectural, botanical, and static SimReady geoms **must** be `contype=0, conaffinity=0, group=2, mass=0.0` with `mesh.inertia = mjMESH_INERTIA_SHELL` so `bake_static_batches.py` automatically merges them by material into single-draw-call meshes.
   - **Living-farm exceptions (keep this list short):** the farm no longer resets as a whole, so supplies are put back at three restock points, each at a moment when nothing visible changes or a machine has just handed the thing over: (a) `SeedLineController.restock` (clean trays, seed, cover granules at the supply end, after the seeded trays on the bench were replaced by identical twins), (b) `production.CoreCycle.restock` (the robot core's joints go back to their start pose once a minute; this replaces the old 54 s global reset), (c) `Lifecycle` putting the tower plugs back on cart 2 and the ready tray (`gt_tray`) at the far end of the bench when its cohort arrives. Crates, lids, cut heads and picked trusses downstream of the harvest are visual mocap bodies that follow their carrier's pose (`flow.py`, `crops.py`); they are never dropped or teleported while in view.
4. **Never Call `handle.reload()` Inside Auto-Loop / Reset:**
   - `handle.reload()` reloads the browser page in MuJoCo Studio WebViewer. Use `SimPlugin._reset_cycle_in_place()` (`mujoco.mj_resetData` + re-instantiating `FarmController`) for a fresh episode (the Start Fresh button). Continuous running needs no reset at all (see the living farm below).

---

## 2. Spatial Coordinate Map & Workspace Boundaries

World frame is Z-up (`BENCH_Z = 0.78 m`, `TRANSFER_Y = +1.70 m`, `BELT_Y = -1.50 m`).

- **Protected Active Robotics Core (`X ∈ [-4.4, +3.9]`, `Y ∈ [-2.5, +2.6]`):**
  - **Central Humanoid Aisle:** `Y ∈ [-0.88, +0.88]` must stay 100% obstacle-free for `g1_dispatch` and `g1_turnaround`.
  - **Station 1 (Propagation & QC):** Bench `(-3.55, 1.66)`; `so101_loader_` (Panda) at `[-4.12, 1.24, 0.64]`, `so101_qc_` (Panda) at `[-3.12, 2.26, 0.64]`.
  - **Station 2 (Hydroponic NFT):** Channels around `(-1.30, 1.70)`; `wxai_north_` (Panda) at `[-1.60, 2.34, 0.64]`, `wxai_south_` (Panda) at `[-1.00, 1.16, 0.64]`.
  - **Station 3 (FR3 Duo Crop Care):** `fr3_care_` at `[0.75, 2.40, 0.0]`, vine trellis plane at `Y = +1.86 m`.
  - **Station 4 (FR3 Duo Selective Harvest):** `fr3_harvest_` at `[2.85, -2.30, 0.0]`, vine trellis plane at `Y = -1.82 m`.
  - **Station 5 (High-Speed UR5e Grading/Packing):** Motorized roller conveyor along `Y = -1.50 m` flowing `-X`; `yam_qc_` (`[1.68, -2.08, 0.72]`), `yam_pack_` (`[0.55, -2.08, 0.72]`), `yam_pallet_` (`[-0.36, -2.08, 0.72]`) are **Universal Robots UR5e + Robotiq 2F-85**.
  - **Station 6A (Cold-Storage Dock):** Table `(-3.25, -1.65)`.
  - **Station 6B (Wash Bay):** `so101_wash_` (Panda) at `[2.48, 2.28, 0.64]`, wash rollers along `Y = +1.70 m`.
  - *(Note: internal prefix keys `so101_*`, `wxai_*`, `yam_*` are preserved for backward compatibility across `FarmController` state machines even though the attached Menagerie robots are now `5× Franka Emika Panda` and `3× UR5e + Robotiq 2F-85`.)*
- **RoboFarm One campus (round dome, base radius 23 m, apex 13.6 m; constants in `campus_layout.py`):**
  - Keep decorative props outside `X ∈ [-4.6, +4.4], Y ∈ [-3.0, +3.0]` so the robotics core stays uncluttered. Its floor is left as the plain conservatory floor on purpose (station vision depends on it).
  - **The Loop** promenade is the ring `r ∈ [7.2, 9.2]`, walked clockwise from the West entrance. Lifecycle zones are wedges at `r ∈ [9.5, 19.6]`; each has a local frame from `campus_layout.zone_frame()` (`+u` clockwise travel, `+v` outward).
  - Static architecture comes from Blender (`blender/build_campus.py` → `assets/campus/`); geoms are named `cp_*` and are skipped by the static batcher because Blender already merges them per material.
  - Moving things live in `fleet.py`. They are real bodies with joints and actuators, driven by `FleetController.pre_step` (called from `FarmController.pre_step`). Their meshes are visual only (`contype=0`); only the Harvest Express rollers, guides, deck and crates collide.
  - Camera-guided fleet behaviours live in `fleet_vision.py` (pollinator drones find blossom trusses, the FANUC vine-care arm finds pruning tags and reaches them with its RG2 gripper, the scout stops for obstacles seen by its depth camera). They use rendered on-board cameras only, are event driven because every render draws the whole farm, and fall back to the scripted routines with `FleetController(model, enable_vision=False)` or `ROBOFARM_FLEET_VISION=0`. After changing fleet cameras, target colours or Care-zone planting, run `MUJOCO_GL=egl python tools/check_fleet_vision.py`.
  - The Seed zone's sowing line is `seedline.py` (built from `fleet.py`, run by `SeedLineController` inside `FleetController`). Trays ride real rollers; they roll through a filler and a coverer hood (the mix and vermiculite rows rise inside the hood, timed by dead reckoning from roller speed), stop at one pop-up gate for dibbling and sowing, and pass under a pocket doser that drops real vermiculite beads (collision bit 8 only, so they never disturb seeds). Seeds are 0.4 g free spheres held by a MuJoCo adhesion actuator (keep its gain low: a strong pull tunnels seeds through the needle tip). Its visuals are the `sl_*` groups in `blender/build_fleet_pack.py`. Standalone check: build only `add_seed_line` on a table and step `SeedLineController` for 80 s; expect 15 seeds in the first tray, and every tray flat on the cart.
  - Seed -> Propagate hand-off is `handoff.py` (built from `fleet.py`, run by `HandoffController` inside `FleetController`, starts when the seeding line reports `done`). The seeding gantry stacks trays on a free-body germination cart parked past the table end; an AMR (planar position-servo base, prefix `amr_`) raises a lift plate into the cart's saddle (a skirt keeps it located), carries it along a Bezier floor path to the first nursery bench and sets it down; the nursery unloader (`nu_*`: rail, cantilever arm, hook head) sets the trays side by side on the bench (collision pad `nu_benchpad`; the bench mesh is visual only). Keep the cart's path and the bench-1 left lane at the Loop end clear of props. Visuals are the `gc_*`, `amr_*`, `nu_*` groups in `blender/build_fleet_pack.py`. Expect all three trays flat at z = 0.853 on the bench about 280 s into the run.
  - Propagate -> Grow hand-off is `growline.py` (built from `fleet.py`, run by `GrowController`, starts when the Seed -> Propagate hand-off reports `done`). A real tray of grown seedlings (`gt_tray`, same shell as the seed trays) waits at the far end of the first nursery bench; the nursery loader (its rail now runs the whole bench) sets it on the same cart; the AMR carries the cart past the Loop end of the nursery to a station in front of rack A, turns on the spot and sets it down; rack shuttle 0 (`shuttle0_*`: two-stage telescopic gripper with hook fingers, the only shuttle that collides with anything) lifts the tray off the cart and shelves it on rack A, tier 2 (collision pad `gl_shelfpad`; two lettuce rows are left out there in `bl_zones.grow_rack(empty=...)`). Until then shuttle 0 runs the idle loop from `FleetController._write`; `GrowController` takes its actuators over when the cart sets off. Keep the cart run (Propagate `v` about -3.7, then Grow `u = -4.0` from the Loop to `v = -1.9`) clear of props. Expect the tray flat at z = 1.711 on the shelf about 75 s after the first hand-off ends. Then the seedlings grow (time-lapse mocap leaves `gh_leaf*`, `GrowthFX`) and shuttle 0 puts the tray back on the cart. Also in `growline.py`: shuttle 1 (same gripper) moves `gt_tray_s1` between two rack C/D slots forever (`ShuttleLoop`); carts 2 and 3 (`handoff.add_cart_unit(k="2"/"3")`) follow cart 1 as a convoy; cart 2 parks beside the tower planter (`pl_*`: yaw/lift/reach column robot with a vacuum pad, `pl_vacuum` adhesion) which plugs three seedlings (`gp_plug*`) into sockets on carousel 0 while the carousel indexes (the carousel is under `GrowController` control while `planting`). Planter motions must be ramped (`_move`); step commands drop the plug. Full run: planting about 347-392 s, all three plugs ride the tower afterwards.
  - Nursery effects are visual only and use mocap bodies in geom group 1 (so the static batcher leaves them alone): `mist.py` (droplet clusters + haze puffs under the boom nozzles; it keeps a short history of the boom's own position) and `sprouts.py` (a stem and two seed leaves per cell that rise out of the trays on the bench after the hand-off; time-lapse). After the unload the hand-off controller parks the boom over the new trays (`boom_override`), sprays, sprouts the seeds, then releases the boom to its sweep.
  - **Outside is Mars** (`blender/bl_mars.py`, textures `blender/tex_mars.py`, sky in `blender/tex_shell.py`): crater-basin terrain from `terrain_height()` (graded flat around the dome, yard, entrance and solar farms via `flat_mask()`), rocks, three solar farms, comms mast, glass entry tunnel + airlock, and the docked cargo rover RF1-03 with its bellows tunnel. A coarse far skirt runs to r = 420 m, so `spec.stat.extent` is pinned to 175 in `facility_spec.py` (keeps the clip planes where they were). Nothing orange/tan outside is visible to the station cameras (checked with `vision.py` scans against main).
  - **Real Mars ground**: `assets/terrain/mars_dtm.npz` (+ `mars_ortho_gray.png`, the photo guide) is a 1.2 km patch of NASA HiRISE data (Melas Chasma, DTEEC_008669_1705_009025_1705, centre row 14400 col 2912: a valley floor between ridges), cut with `tools/import_mars_dtm.py`. When present, `bl_mars.terrain_height()` uses the real heights 1:1 (`ROBOFARM_MARS_DTM=0` falls back to the procedural basin). The surface is a sharp replica, not the photo: to r = 300 m faces get tiled materials by real slope (`mars_dune` sand, `mars_scree`, `mars_cliff`; `mars_scan_sand` / `_gravel` / `_cliff` / `_boulder` / `_road` / `_pad` are David's generated Martian images in `assets/terrain/sources/` (add new ones to `GENERATED`), processed by `python tools/import_scans.py`; cliff faces carry mesh UVs so the rock beds stay level; source zips in /mnt/project-files); beyond that the far skirt (to 590 m) uses `mars_ortho`, painted by `python tools/import_mars_dtm.py bake` from heights + photo guide. The z = 0 floor plane is finite (24.5 m) so real hollows outside are not cut off. Never add a mesh with zero faces (MuJoCo renders its convex hull).
  - RF1-04, the driving rover (`mars_fleet.py`, meshes from `python blender/build_mars_pack.py` -> `assets/packs/mars`), is a planar base whose zero pose is the start of its haul-road route, driven from `FleetController._write` like the indoor fleet.
  - **The living farm (no global reset; `SimPlugin.auto_loop_s = 0`).** The farm runs batch after batch for ever:
    - `lifecycle.py` closes the Seed -> Propagate -> Grow loop. One round is about 500 s: seeding line (3 trays), cart to the nursery, loader, mist + sprouts, the ready tray to rack A, growth, back on the cart, harvest cell (`hv_*`: cutter bridge on a cantilever), cart back to the seeding line, gantry puts the used tray in the magazine, restock. `BenchFlow` keeps the nursery bench full of cohorts (mocap twins `nb_tray*`/`nb_can*`) that move one stage down the lane each round and carry batch numbers; the first batch sown at t = 0 is batch 4 (1-3 are on the bench already) and is cut in round 4. Keep the first round's timings as they are (the demo clips are filmed from them).
    - `flow.py` moves the harvest on: the porter (`fp_porter`, lane r = 8.0 on the Loop, spurs up the rack A cart lane, to the Pack lidder at Pack (1.0, -4.4) and under the Store palletiser at Store (1.3, -2.95)), lid press, cantilever palletiser over the forklift bay, empties dispenser, forklift (now drives only when the pallet holds `FORK_MIN` crates or the first has waited `FORK_WAIT`; its forks point at the dock), dock stock, and the rover RF1-04, which waits on the apron until `ROVER_MIN` crates are at the dock (or `ROVER_WAIT`). Keep those floor spots and the porter's ring clear of props. `flow.Ledger` holds totals, the event feed and each batch's trace.
    - `crops.py`: Care trusses go blossom -> fruit set (after a drone hovers there) -> green -> ripe -> picked by the next passing drone -> tote at the aisle end -> new blossom. Blossoms of a truss that carries fruit are hidden from the drone cameras.
    - `production.py`: `CoreCycle` restocks the robot core alone every 54 s and builds a fresh `FarmController` on the same `FleetController` (`FarmController(..., fleet=...)`; station timers are relative to `ctrl.t0`). `LiveStats` builds `messages.FarmLive` for the Farm Live panel (`farm_hud.py`).
    - Check: `MUJOCO_GL=egl python tools/check_living_farm.py` follows batch 4 from seed to hauled off (about 45 sim minutes) and checks the physical evidence at every step. Quick iteration: `ROBOFARM_FAST_BUILD=1` builds the same bodies without static scenery.
  - The Harvest Express conveyor runs radially from just outside the cold dock (`campus_layout.EXPRESS_START`) to the Harvest Hall arrivals deck.

---

## 3. Critical MuJoCo & Rendering Gotchas

- **`spec.compiler.degree = False`:** Always keep this set at the top of `build_farm_spec()`; MjSpec otherwise compiles radian hinge limits (clamshell lids, vine calyx prongs, G1 yaw) as degrees.
- **Overhead Glass Dome + Directional Shadows:** the campus dome glass (`cp_nobatch_dome_glass__*`) covers the sky overhead. In MuJoCo OpenGL shadow mapping, translucent meshes still cast opaque shadows—keep `castshadow=False` on `sun_key` so sunlight streams cleanly through the glass dome and station vision cameras stay properly illuminated.
- **Multi-Robot Mesh Name Collisions:** `franka_fr3_duo/assets/` and `franka_emika_panda/assets/` share filenames like `link0_0.obj`. Always run `_apply_robot_mesh_opt(sub, robot_dir)` *before* `parent.attach(sub)` so paths are keyed by `<robot_dir>/<filename>` and deduplicated by `os.path.abspath(mesh.file)`.
- **Static Batching Cache (`bake_static_batches.py`):** Fingerprints static visual geoms and caches merged `.obj` batches under `assets/baked_static_batches/` (gitignored). If you change static geom transforms or materials, the fingerprint auto-updates and re-bakes cleanly on next compile. Always keep `mesh.maxhullvert = 12` on visual-only batches so `qhull` compiles in milliseconds.
- **macOS OpenGL Depth Precision:** `vision.py` uses exact RGB ray-plane intersection (`ray_plane_world` for horizontal tables/belts, `ray_yplane_world` for vertical vine trellises at `y = 1.86` and `y = -1.82`) instead of depth unprojection, avoiding macOS Classic OpenGL `ARB_clip_control` depth quantization issues.
- **Panda vs. Robotiq Gripper Polarity:**
  - Franka Emika Panda `actuator8`: `255.0 = open`, `0.0 = closed`.
  - Robotiq 2F-85 `fingers_actuator`: `0.0 = open`, `210–220 = closed`.

---

## 4. Common Extension Workflows

### Adding a New NVIDIA SimReady Asset
1. Append `(asset_id, gltf_ratio, center_mode, target_height_m, max_verts_per_part, keep_nrm_rgh)` to `CURATED_ASSETS` in `import_simready_assets.py`.
2. Run `python import_simready_assets.py` (downloads from `codepawl/simready-glb`, decodes `EXT_meshopt_compression` via `@gltf-transform/cli`, merges same-material parts, applies UV-preserving voxel decimation, rotates Y-up → Z-up, and updates `assets/simready/catalog.json`).
3. Place it with `P(zone, asset_id, u, v, z, yaw)` inside `add_zone_dressing()` in `campus.py`.

Assets that are not in `codepawl/simready-glb` (partner USD packages) go through Blender instead: add them to `simready_manifest.py` and run `python blender/import_simready.py <download_dir> <asset_id>`.

### Editing the Scene in Blender
1. `python blender/build_campus.py` rebuilds everything from code; `--only zone_grow,signage` rebuilds some groups.
2. Or open `blender/robofarm_one.blend`, edit by hand, and run `python blender/build_campus.py --from-blend` to re-export `assets/campus/`.
3. Flat lettering and edge-split normals keep the model small. Check the size of the compiled model after big changes.

### Wear, Dirt and Real-World Scans
- `blender/tex_wear.py` builds worn versions of the shared texture sets; `bl_core.TEX_WEAR` swaps them in for every material built on the clean sets (`ROBOFARM_NO_WEAR=1` when building keeps the clean look). `blender/bl_wear.py` adds floor decals (tyre tracks, stains, wet patches, dust) and working-farm clutter (fire points, hose reels, cleaning stations, wrapped pallets, conduit, rack labels). Decals are thin translucent slabs at `z = 0.017`; keep new floor markings below that.
- The Care station camera looks north through its trellis and already picks up tan and yellow background objects as small false "flower" blobs. Keep anything yellow, orange or tan out of the Grow and Propagate zones' core-facing side, and re-run `verify_stations.py` after changing textures or props there.
- `python -I tools/import_scan.py <scan> --name <n> --height <m>` converts a photogrammetry scan into `assets/packs/scan_<n>/` (cleaned, decimated, baked albedo/normal/roughness atlas). Add a row to `campus.SCAN_PROPS` to place it. `docs/scan_shortlist.md` lists scans worth getting.

### Modifying Lighting or Produce Textures
Whenever lighting or fruit textures change, run a quick vision sanity check across all 6 stations (`scan_prop_qc`, `scan_nft_table`, `scan_crop_care`, `scan_selective_harvest`, `scan_conveyor_zone`, `scan_wash_bay` in `vision.py`) and confirm `verify_stations.py` passes with zero NaNs and `RTF >= 1.5x`.

### Verifying MuJoCo Studio Live Stream
After editing `facility_spec.py`, `sim_plugin.py`, or `viewer_plugin.py`:
1. Check `GET http://127.0.0.1:<control_port>/_studio/status` reports `"ok": true` for `scene`, `sim_plugin`, and `viewer_plugin`.
2. Check `GET http://127.0.0.1:8080/model` returns HTTP 200 and remains lightweight (`< 120 MB` / fast download).
3. Visually inspect rendered camera views (`cam_overview`, `cam_plan`, `cam_zone_*`, `cam_aisle`) before finalizing.
