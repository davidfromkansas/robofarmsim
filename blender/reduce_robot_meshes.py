"""Reduce extracted robot meshes in Blender and write the final robot package.

    python3 blender/reduce_robot_meshes.py <raw_dir> <robot_id> [total_vert_budget]

Reads <raw_dir>/robot.json + raw/*.obj (from tools/usd_robot_extract.py), welds and
decimates every part in Blender, and writes assets/robots/<robot_id>/{robot.json,meshes/*.obj}.
"""
import bpy  # noqa: E402  (must come before bmesh)
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def reduce(src, dst, budget):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=src, forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0004)
    bpy.ops.object.mode_set(mode="OBJECT")
    n0 = len(ob.data.vertices)
    if n0 > budget:
        mod = ob.modifiers.new("dec", "DECIMATE")
        ratio = budget / n0
        for _ in range(6):
            mod.ratio = max(ratio, 0.002)
            ob.update_tag(); bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            n = len(ob.evaluated_get(dg).data.vertices)
            if n <= budget * 1.15:
                break
            ratio *= 0.8 * budget / n
        bpy.ops.object.modifier_apply(modifier="dec")
    me = ob.data
    me.calc_loop_triangles()
    with open(dst, "w") as f:
        for v in me.vertices:
            f.write(f"v {v.co.x:.5f} {v.co.y:.5f} {v.co.z:.5f}\n")
        for t in me.loop_triangles:
            a, b, c = t.vertices
            f.write(f"f {a+1} {b+1} {c+1}\n")
    return len(me.vertices), len(me.loop_triangles)


def main(raw, rid, total=14000):
    spec = json.load(open(os.path.join(raw, "robot.json")))
    out = os.path.join(ROOT, "assets", "robots", rid)
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)
    allv = sum(p["verts"] for b in spec["bodies"] for p in b["parts"]) or 1
    tv = 0
    for b in spec["bodies"]:
        keep = []
        for p in b["parts"]:
            budget = max(60, int(total * p["verts"] / allv))
            v, f = reduce(os.path.join(raw, "raw", p["obj"]), os.path.join(out, "meshes", p["obj"]), budget)
            if f < 4:
                os.remove(os.path.join(out, "meshes", p["obj"])); continue
            p["verts"] = v; p["faces"] = f; tv += v; keep.append(p)
        b["parts"] = keep
    spec["robot_id"] = rid
    json.dump(spec, open(os.path.join(out, "robot.json"), "w"), indent=1)
    print("ok", rid, "verts", tv)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 14000)
