"""Download NVIDIA SimReady assets for RoboFarmSim (run on a machine that can reach huggingface.co).
Usage: python3 fetch_simready.py <dest_dir>
"""
import json, os, sys, urllib.request, concurrent.futures as cf
DEST = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "simready_downloads")
HF = "https://huggingface.co"
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "robofarmsim-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()
def tree(repo, rev, path):
    out, url = [], f"{HF}/api/datasets/{repo}/tree/{rev}/{path}?recursive=true&limit=1000"
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "robofarmsim-fetch"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out += json.load(r)
            link = r.headers.get("Link") or ""
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return out
# --- A) codepawl/simready-glb engine GLBs (same source the repo's importer already uses) ---
GLB_BASES = """
food_produce_tomato_b01 food_produce_tomato_e01 food_produce_bellPepper_b01 food_produce_bellPepper_c01 food_produce_bellPepper_d01
food_produce_cucumber_b01 food_produce_eggplant_b01 food_produce_bocChoy_a02 food_produce_bocChoy_a03 food_produce_carrot_f01
food_produce_freshCarrot_a01 food_produce_mushroom_c01 food_produce_mushroom_d01 food_produce_onion_a01 food_produce_garlic_bulb_a01
food_produce_kiwi_a01 food_produce_lime_a01 food_produce_peach_a01 food_produce_squash_a01 food_produce_sweetPotato_a01
food_produce_potato_a01 food_produce_cornCob_a01 food_produce_mango_a01 food_produce_apple_grannySmith_a01 food_produce_apple_redDelicous_a01
food_produce_bitterMelon_a01 food_produce_tangerine_a01 food_produce_pear_a01
crate_green_a20 crate_white_a20 crate_red_a19 crate_yellow crate_gray_a14 crate_plywood_b01
pallet_rackable_blue pallet_hygiene pallet_block storage_basket_plastic storage_basket_fruitHanger misc_basket_plastic
palletJack_lowProfile vehicle_forklift_red_b01 equipment_liftTable_scissorMobile equipment_robot_charger
equipment_robot_trolley equipment_robot_trolley_b01 equipment_robot_trolley_c01 robotics_small_bot lamp_uvc_robot lamp_uvc
hvac_vent_system_straight hvac_vent_system_center climate_shopFan_pedestal airSystem_compressor ibcTank_heater
drum_plastic_natural pail_plastic_green pipe_plastic_black_b06 drainage water_cooler
bottle_laboratory_c01 container_vial_glass storage_box storage_shelf_basic rack_f10 shelve_steel_heavyDuty furniture_workbench_modular
lighting_overheadLed_lightPanel lighting_taskLight_linearStripBench lighting_taskLight_suspendedLinearBench lighting_overheadLed_rectangularFrame
computer_printer_barcode computer_scanner_barcode table_packing_heavyduty_c02 refrigerator_b01 digitalSystem_displayPanel_wall
sign_floor_movable sign_warning safetyBoard_hseInformation workshopSystem_scheduleBoard_service
container_recycle_green waste_recycling_container wasteManagement_trashBin_wheeled construction_wheelbarrow_metal
trolley_cleaning sign_wetFloor cleaning_squeegee fixture_sink_basin detector_camera rail_guard barrier_fence_metal
""".split()
# --- B) SimReady Central partner packages (USD folders) ---
PACKAGES = [
 ("deeproboticslab/simready-assets", "27b4c1211a073eaf0afa9bea4c5e2041a53ff72a", "M20"),
 ("deeproboticslab/simready-assets", "f2eb1409e132797a927726a9ab614eff9b9a9830", "Lite3"),
 ("agibot-assets/simready-assets", "b0628c2800bb1d64559489d6b2b8643b0d502fcc", "g2_omnipicker"),
 ("FANUC-CORPORATION/SimReady-Assets", "328736bb4533f04d0e58d9f7dc290ec0576e347c", "crx10ia_l"),
 ("onrobot/simready-grippers", "507c28d73ba3082a221e906e9800e22d1d00de3d", "onrobot_rg2"),
 ("Robotiq-Official/simready-assets", "9254b29d4e99bac89de2004a4922f8facf0179b1", "Robotiq_Hand_E"),
 ("projectsim/simready-assets", "6896514acd38398c47f2d382d509fea816b9558a", "picking_basket"),
 ("projectsim/simready-assets", "aec2cea7f181837265fd60e0581f22f9fba8c46f", "plastic_compartment_tray"),
 ("projectsim/simready-assets", "00df61f5cd6c5b7430307506983c694006dd3400", "divided_crate_green"),
 ("projectsim/simready-assets", "05d9a519feeae165c3249cb063ef0167d45fe208", "kitchen_scale"),
 ("projectsim/simready-assets", "e970e8523fb9c22b068aa9f26fef57677b0026a2", "stackable_parts_bin"),
 ("ForgeCAD/simready-assets", "2bf134c5b19e0f3d31b82350be9af96c4f5a4e49", "attached_lid_tote"),
] + [("PalatialSim/palatial-nv-asset-library", "69a87329036cec0440403351c12230970c4e67d8", d) for d in
     "D00378 D00377 D00456 D00262 D00531 D00647 D00771 D00448 D00645 D00767 D00646 D00871 D00872 D00737 D00831 D00590 D00655 D00323 D00395 D00288 D00290 D01055".split()]
MAX_PKG_BYTES = 150_000_000
def main():
    os.makedirs(DEST, exist_ok=True)
    report = {"glb": {}, "packages": {}}
    names = [os.path.basename(x["path"]) for x in tree("codepawl/simready-glb", "main", "engine") if x["type"] == "directory"]
    def resolve(base):
        if base in names: return base
        c = sorted(n for n in names if n.startswith(base + "_"))
        return c[0] if c else None
    jobs = []
    for b in GLB_BASES:
        n = resolve(b)
        if not n: report["glb"][b] = "NOT FOUND"; continue
        jobs.append((b, n, f"{HF}/datasets/codepawl/simready-glb/resolve/main/engine/{n}/{n}.glb", os.path.join(DEST, "glb", n + ".glb")))
    for repo, rev, folder in PACKAGES:
        files = [f for f in tree(repo, rev, folder) if f["type"] == "file"]
        total = sum(f.get("size", 0) for f in files)
        if total > MAX_PKG_BYTES:
            files = [f for f in files if not f["path"].lower().endswith((".exr", ".hdr", ".tif", ".tiff"))]
        report["packages"][folder] = {"repo": repo, "rev": rev, "files": len(files), "bytes": total}
        for f in files:
            jobs.append((folder, f["path"], f"{HF}/datasets/{repo}/resolve/{rev}/{f['path']}", os.path.join(DEST, "usd", repo.split('/')[0], f["path"])))
    def dl(job):
        key, name, url, dst = job
        if os.path.exists(dst) and os.path.getsize(dst) > 0: return key, name, "cached"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            data = get(url); open(dst, "wb").write(data); return key, name, len(data)
        except Exception as e:
            return key, name, f"ERROR {e}"
    with cf.ThreadPoolExecutor(8) as ex:
        for key, name, res in ex.map(dl, jobs):
            if key in GLB_BASES: report["glb"][key] = [name, res]
            print(key, name, res, flush=True)
    json.dump(report, open(os.path.join(DEST, "report.json"), "w"), indent=1)
    print("DONE", DEST)
main()
