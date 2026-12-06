"""Extract an articulated robot from a SimReady USD package.

Reads rigid bodies, joints and render meshes with pxr and writes
  <out>/robot.json   bodies (parent, rest pose, mass), joints (axis, anchor, range)
  <out>/raw/*.obj    one OBJ per (body, colour) in the body's own frame
Meshes are then reduced in Blender (blender/reduce_robot_meshes.py).

Run:  python3 -I tools/usd_robot_extract.py <robot.usd> <out_dir>
"""
import json, os, sys
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf


def mat_np(m):
    return np.array(m, dtype=float)  # row-vector convention: p' = p @ M


def strip_scale(M):
    M = M.copy()
    for i in range(3):
        n = np.linalg.norm(M[i, :3])
        if n > 0:
            M[i, :3] /= n
    return M


def quat_from_rows(M):
    # M rows are basis vectors (row-vector convention) -> column rotation = M[:3,:3].T
    R = M[:3, :3].T
    q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()
    im = q.GetImaginary()
    return [q.GetReal(), im[0], im[1], im[2]]


def colour_of(prim):
    try:
        m, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    except Exception:
        m = None
    if m:
        for sh in Usd.PrimRange(m.GetPrim()):
            for nm in ("inputs:diffuse_color_constant", "inputs:diffuseColor", "inputs:base_color", "inputs:diffuse_tint"):
                a = sh.GetAttribute(nm)
                if a and a.HasAuthoredValue():
                    v = a.Get()
                    try:
                        return [float(v[0]), float(v[1]), float(v[2])]
                    except Exception:
                        pass
    a = prim.GetAttribute("primvars:displayColor")
    if a and a.HasAuthoredValue():
        v = a.Get()
        if v and len(v):
            return [float(v[0][0]), float(v[0][1]), float(v[0][2])]
    return [0.55, 0.57, 0.6]


def main(src, out):
    os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    st = Usd.Stage.Open(src)
    mpu = UsdGeom.GetStageMetersPerUnit(st) or 1.0
    up = UsdGeom.GetStageUpAxis(st)
    cache = UsdGeom.XformCache()
    rng = lambda: Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies())

    bodies = {}
    for p in rng():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            W = strip_scale(mat_np(cache.GetLocalToWorldTransform(p)))
            W[3, :3] *= mpu
            mass = None
            a = p.GetAttribute("physics:mass")
            if a and a.HasAuthoredValue():
                mass = float(a.Get())
            com = None
            a = p.GetAttribute("physics:centerOfMass")
            if a and a.HasAuthoredValue():
                v = a.Get()
                if all(abs(x) < 1e6 for x in v):
                    com = [float(x) * mpu for x in v]
            bodies[str(p.GetPath())] = dict(name=p.GetName(), W=W, mass=mass, com=com, parent=None, meshes={})

    def body_for(prim):
        q = prim
        while q and q.IsValid() and str(q.GetPath()) != "/":
            if str(q.GetPath()) in bodies:
                return str(q.GetPath())
            q = q.GetParent()
        return None

    joints = []
    for p in rng():
        t = p.GetTypeName()
        if "Joint" not in t:
            continue
        j = UsdPhysics.Joint(p)
        b0 = j.GetBody0Rel().GetTargets(); b1 = j.GetBody1Rel().GetTargets()
        b0 = str(b0[0]) if b0 else None; b1 = str(b1[0]) if b1 else None
        if b0 not in bodies and b0 is not None:
            b0 = body_for(st.GetPrimAtPath(b0))
        if b1 not in bodies and b1 is not None:
            b1 = body_for(st.GetPrimAtPath(b1))
        if b1 is None or b0 == b1:
            continue
        en = p.GetAttribute("physics:jointEnabled")
        if en and en.HasAuthoredValue() and not en.Get():
            continue
        ex = p.GetAttribute("physics:excludeFromArticulation")
        loop = bool(ex.Get()) if ex and ex.HasAuthoredValue() else False
        g = lambda n, d=None: (p.GetAttribute(n).Get() if p.GetAttribute(n) and p.GetAttribute(n).HasAuthoredValue() else d)
        lp1 = g("physics:localPos1", Gf.Vec3f(0)); lr1 = g("physics:localRot1", Gf.Quatf(1))
        ax = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[g("physics:axis", "X")]
        axis = Gf.Rotation(Gf.Quatd(lr1.GetReal(), Gf.Vec3d(*lr1.GetImaginary()))).TransformDir(ax)
        kind = {"PhysicsRevoluteJoint": "hinge", "PhysicsPrismaticJoint": "slide", "PhysicsFixedJoint": "fixed"}.get(t)
        if kind is None:
            continue
        lo, hi = g("physics:lowerLimit"), g("physics:upperLimit")
        if kind == "slide" and lo is not None:
            lo, hi = lo * mpu, hi * mpu
        joints.append(dict(name=p.GetName(), type=kind, parent=b0, child=b1, loop=loop,
                           pos=[float(x) * mpu for x in lp1], axis=[float(x) for x in axis],
                           range=[lo, hi] if lo is not None and hi is not None and abs(lo) < 1e5 else None))

    # tree
    tree = []
    for j in joints:
        if j["loop"]:
            continue
        if bodies[j["child"]]["parent"] is None and j["parent"] != j["child"]:
            bodies[j["child"]]["parent"] = j["parent"] or "__world__"
            bodies[j["child"]]["joint"] = j
            tree.append(j)

    # meshes
    for p in rng():
        if p.GetTypeName() != "Mesh":
            continue
        img = UsdGeom.Imageable(p)
        if img.ComputePurpose() in ("guide", "proxy"):
            continue
        if img.ComputeVisibility() == "invisible":
            continue
        if "collision" in str(p.GetPath()).lower():
            continue
        # render meshes that double as colliders are only used when the body has no pure render mesh
        slot = "fallback" if p.HasAPI(UsdPhysics.CollisionAPI) else "meshes"
        bp = body_for(p)
        if bp is None:
            # some packages keep render meshes in a separate /Geometry/<link>/ scope: match the link by name
            by_name = {b["name"]: k for k, b in bodies.items()}
            q = p.GetParent()
            while q and q.IsValid() and str(q.GetPath()) != "/" and bp is None:
                bp = by_name.get(q.GetName())
                q = q.GetParent()
        if bp is None:
            continue
        m = UsdGeom.Mesh(p)
        pts = m.GetPointsAttr().Get(); cnt = m.GetFaceVertexCountsAttr().Get(); idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt:
            continue
        P = np.c_[np.array(pts, dtype=float), np.ones(len(pts))] @ mat_np(cache.GetLocalToWorldTransform(p))
        P[:, :3] *= mpu
        P = (P @ np.linalg.inv(bodies[bp]["W"]))[:, :3]
        tris = []; k = 0
        for c in cnt:
            for i in range(1, c - 1):
                tris.append((idx[k], idx[k + i], idx[k + i + 1]))
            k += c
        col = tuple(round(x, 3) for x in colour_of(p))
        bodies[bp].setdefault(slot, {}).setdefault(col, []).append((P, np.array(tris, dtype=int)))
    for b in bodies.values():
        if not b["meshes"] and b.get("fallback"):
            b["meshes"] = b["fallback"]

    out_bodies = []
    for path, b in bodies.items():
        par = b["parent"]
        if par in (None, "__world__"):
            pos = b["W"][3, :3].tolist(); quat = quat_from_rows(b["W"]); pname = None
        else:
            rel = b["W"] @ np.linalg.inv(bodies[par]["W"])
            pos = rel[3, :3].tolist(); quat = quat_from_rows(rel); pname = bodies[par]["name"]
        parts = []; lo = np.full(3, 1e9); hi = -lo
        for ci, (col, chunks) in enumerate(b["meshes"].items()):
            fn = f"{b['name']}_c{ci}.obj"
            with open(os.path.join(out, "raw", fn), "w") as f:
                off = 1
                for P, T in chunks:
                    lo = np.minimum(lo, P.min(0)); hi = np.maximum(hi, P.max(0))
                    for v in P:
                        f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
                    for t in T:
                        f.write(f"f {t[0]+off} {t[1]+off} {t[2]+off}\n")
                    off += len(P)
            parts.append(dict(obj=fn, rgb=list(col), verts=int(sum(len(P) for P, _ in chunks))))
        j = b.get("joint")
        out_bodies.append(dict(name=b["name"], parent=pname, pos=pos, quat=quat, mass=b["mass"], com=b["com"],
                               bbox=[lo.tolist(), hi.tolist()] if parts else None, parts=parts,
                               joint=None if not j or j["type"] == "fixed" else dict(name=j["name"], type=j["type"], pos=j["pos"], axis=j["axis"], range=j["range"])))
    json.dump(dict(source=os.path.basename(src), up=up, bodies=out_bodies,
                   loops=[dict(name=j["name"], a=bodies[j["parent"]]["name"] if j["parent"] else None, b=bodies[j["child"]]["name"]) for j in joints if j["loop"]]),
              open(os.path.join(out, "robot.json"), "w"), indent=1)
    print(os.path.basename(src), "up", up, "mpu", mpu, "bodies", len(out_bodies), "joints", sum(1 for b in out_bodies if b["joint"]),
          "verts", sum(p["verts"] for b in out_bodies for p in b["parts"]), "roots", [b["name"] for b in out_bodies if b["parent"] is None])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
