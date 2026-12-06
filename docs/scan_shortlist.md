# Real-world scan shortlist for RoboFarm One

The cloud build machine cannot reach the scan libraries, so nothing here has been downloaded yet.
Once approved, the files are fetched through David's Mac into `~/repos/robofarmsim-assets/scans/<name>/`
and converted with:

```
python -I tools/import_scan.py <file> --name <name> --height <metres> --verts 6000 --tex 1024 \
       --license "CC0 1.0" --source "<page url>"
```

The tool cleans the scan, bakes it to a game-ready mesh with albedo, normal and roughness maps, and writes
`assets/packs/scan_<name>/`. A row in `campus.SCAN_PROPS` places it. The pipeline has been tested end to end on
the CC0 Avocado scan from `KhronosGroup/glTF-Sample-Assets` (three of them sit on a Harvest Hall market stand).

**Confidence key:** *known* = I am confident this asset exists under this name and licence.
*to verify* = the category exists on that site, but the exact asset name needs checking on the page before download.
Every licence must be re-read on the asset page at download time and copied into the pack's `LICENSE.txt`.

## 1. Lighting first: HDRI skies (Poly Haven, CC0)

These matter most for realism per megabyte: one file relights the whole farm in the ray-traced renderer.

| Rank | Asset | Use | Confidence |
| :-- | :-- | :-- | :-- |
| 1 | `kloofendal_48d_partly_cloudy_puresky` | Bright daytime hero sky through the dome | known |
| 2 | `kloofendal_43d_clear_puresky` | Clean clear-sky variant for hard sun shadows from the struts | known |
| 3 | `kiara_1_dawn` | Golden-hour look for the reel's opening and closing shots | known |
| 4 | `syferfontein_18d_clear_puresky` | Low sun, long shadows | known |
| 5 | `studio_small_08` | Soft studio light for prop turntables and thumbnails | known |

## 2. Scanned surface materials (ambientCG and Poly Haven, CC0)

Drop-in replacements for the procedural sets in `blender/tex_common.py` and `blender/tex_wear.py`.
Names on ambientCG are numbered families, so pick the best-looking number at download time.

| Rank | Surface | Suggested source | Replaces | Confidence |
| :-- | :-- | :-- | :-- | :-- |
| 1 | Polished / worn concrete floor | ambientCG `Concrete0xx` family; Poly Haven `concrete_floor_worn_001` | `wear_concrete` (The Loop) | family known, exact item to verify |
| 2 | Epoxy / painted floor with scuffs | ambientCG `PaintedConcrete` or `Paint0xx`; to verify | `wear_resin` (zone floors) | to verify |
| 3 | Brushed and scratched stainless | ambientCG `Metal0xx` family | `wear_stainless` | family known, exact item to verify |
| 4 | Galvanised steel | ambientCG `Metal0xx` (zinc spangle variants); to verify | `galvanized` | to verify |
| 5 | Powder-coated / chipped painted metal | ambientCG `PaintedMetal0xx` family | `wear_paint` | family known, exact item to verify |
| 6 | Diamond tread plate | ambientCG `DiamondPlate0xx` family | `zones_tread_plate`, `fleet_tread` | family known, exact item to verify |
| 7 | Timber planks and pallet wood | ambientCG `Planks0xx`, `Wood0xx` families; Poly Haven `wood_planks` variants | `zones_wood`, `fleet_maple`, pallets | families known, exact item to verify |
| 8 | Corrugated cardboard | ambientCG `Cardboard0xx` family | `zones_kraft` | family known, exact item to verify |
| 9 | Potting soil / substrate, gravel, mulch | ambientCG `Ground0xx`, `Gravel0xx`; Poly Haven `brown_mud_leaves_01`, `forrest_ground_01` | `zones_substrate`, `shell_gravel` | Poly Haven items known; ambientCG exact item to verify |
| 10 | Asphalt for the service yard | ambientCG `Asphalt0xx`; Poly Haven `asphalt_02` | `shell_asphalt` | known |
| 11 | Rubber mat / conveyor belt | ambientCG `Rubber0xx`; to verify | `wear_rubber` | to verify |
| 12 | Leaf surface (veins, translucency) | ambientCG `Leaf0xx` / foliage atlases; to verify | `zones_leaf`, botanical leaves | to verify |

## 3. Scanned plants

Good free scans of the exact crops are rare. These are the ones worth checking, best first.

| Rank | Asset | Source and licence | Use | Confidence |
| :-- | :-- | :-- | :-- | :-- |
| 1 | Potted plants (`potted_plant_01`, `potted_plant_02`, `potted_plant_04`) | Poly Haven models, CC0 | Entrance, Harvest Hall, mission control | known |
| 2 | Ground-cover and shrub scans (for example `shrub_01` to `shrub_04`, fern and grass sets) | Poly Haven models, CC0 | Perimeter planter and landscape, replacing low-poly blobs | category known, names to verify |
| 3 | Tree scans (for example `island_tree_01` to `island_tree_03`, `tree_small_02`, `jacaranda_tree`) | Poly Haven models, CC0 | Parkland outside the dome | `tree_small_02`, `island_tree_*` known; others to verify |
| 4 | Lettuce head, basil pot, strawberry plant, tomato truss | Sketchfab (filter: Downloadable + CC0 or CC BY) | Hero crops in Grow, Care and Harvest | to verify (no specific model confirmed) |
| 5 | Fruit and vegetable scans (tomato, strawberry, pepper, cucumber, lemon, apple) | Sketchfab CC0 / CC BY photogrammetry collections; Poly Haven `food_*` items | Market stands and crates | Poly Haven food items (for example `food_apple_01`, `food_lemon_01`) known; the rest to verify |

Because true crop scans are hard to find, the best plan for lettuce, basil, tomato vines and strawberries is
a short capture session: 40 to 80 phone photos of a real plant from a garden centre, processed with any
photogrammetry app (Polycam, RealityScan or Apple Object Capture), exported as USDZ or GLB, then run
through `tools/import_scan.py`. That gives exactly the crops the farm grows, with no licence questions.

## 4. Scanned equipment, trays and crates

| Rank | Asset | Source and licence | Use | Confidence |
| :-- | :-- | :-- | :-- | :-- |
| 1 | Wooden pallet, plastic crate, cardboard boxes | Poly Haven models, CC0 (for example `wooden_crate_01`, `wooden_crate_02`, `cardboard_box_01`) | Store + Ship, Pack house, forklift load | `wooden_crate_01/02`, `cardboard_box_01` known; pallet name to verify |
| 2 | Barrels, jerry cans, buckets, watering can | Poly Haven models, CC0 (for example `Barrel_01`, `metal_jerrycan`, `plastic_bucket`) | Reset zone, fertigation skid, cleaning stations | `Barrel_01` known; others to verify |
| 3 | Hand tools: secateurs, trowel, garden fork, gloves | Poly Haven models, CC0 (garden tool set to verify) | Care and Harvest benches | to verify |
| 4 | Fire extinguisher, traffic cone, wet-floor sign, hose reel | Poly Haven models, CC0 (`fire_extinguisher`, `traffic_cone` variants to verify) | Replace the modelled clutter in `blender/bl_wear.py` | to verify |
| 5 | Industrial shelving, steel trolley, hand truck | Poly Haven models, CC0 (`steel_frame_shelves_01` to `_03`) | Store + Ship, seed vault | `steel_frame_shelves_*` known; others to verify |
| 6 | Seed trays, plug trays, nursery pots, grow bags | Sketchfab CC0 / CC BY; or capture session | Seed and Propagate zones | to verify (capture is likely needed) |
| 7 | Greenhouse hardware: gutter sections, drip stakes, climate sensors | Capture session or vendor CAD | Care and Grow zones | to verify (no free scan known) |

## 5. Suggested order of work

1. HDRI skies (section 1) into the ray-traced renderer.
2. Floor, stainless and painted-metal scans (section 2, ranks 1 to 5): the largest visible area.
3. Poly Haven potted plants, crates, boxes and shelves (sections 3 and 4, known items).
4. A capture session for the farm's own crops and trays.

Budget guide: 6,000 vertices and one 1024 px atlas per hero prop, 2,000 vertices and 512 px for repeated props.
Each 1024 px prop adds about 7 MB to the compiled model, so prefer few, well-chosen hero scans.
