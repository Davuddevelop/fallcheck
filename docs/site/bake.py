# Writes data.js for docs/index.html: the 600 runs of examples/go1/run.py, re-run and checked against the record.
#   python examples/go1/run.py && python docs/site/bake.py fallcheck_out/go1_policy/runs.jsonl docs/site/data.js   (needs trimesh, scipy, networkx)
import base64, json, math, multiprocessing as mp, sys
import mujoco, numpy as np
from fallcheck.config import load_config
from fallcheck.policy import load_policy
from fallcheck.runner import read_runs
from fallcheck.sampling import Conditions
from fallcheck.sim import Env
RUNS, OUT = sys.argv[1], sys.argv[2]
PRE, POST, STRIDE = 0.1, 2.1, 4
BODIES = ["trunk"] + [f"{l}_{p}" for l in ("FR","FL","RR","RL") for p in ("hip","thigh","calf")]
JOINTS = [f"{l}_{p}_joint" for l in ("FR","FL","RR","RL") for p in ("hip","thigh","calf")]
CELL = {"trunk":.034,"hip":.030,"thigh":.026,"thigh_mirror":.026,"calf":.022}
meta, rows = read_runs(RUNS)
S = {}
def init():
    S["env"], S["pol"] = Env(meta["model"], load_config(meta["obs"])), load_policy(meta["policy"])
def one(r):
    e, pol, c = S["env"], S["pol"], Conditions(**r["conditions"])
    obs = e.reset(c, r["seeds"]["sim"]); a = -math.radians(c.slope_deg)
    flat = np.array([math.cos(a/2), 0, math.sin(a/2), 0]); adr = [e.model.joint(j).qposadr[0] for j in JOINTS]
    down, fell, seq, start = None, None, [], max(0, round((c.push_time-PRE)/e.dt)); n = round((PRE+POST)/e.dt)//STRIDE+1; org = None
    for i in range(max(e.n_steps, start+n*STRIDE)):
        if i >= start and (i-start) % STRIDE == 0 and len(seq) < n:
            q = e.data.qpos; b = e.base_qpos; p, w = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(p, q[b:b+3], flat); mujoco.mju_mulQuat(w, flat, q[b+3:b+7])      # drawn on level ground
            org = p[:2].copy() if org is None else org
            if seq and np.dot(w, seq[-1][3:7]) < 0: w = -w
            seq.append([p[0]-org[0], p[1]-org[1], p[2], *w, *[q[k] for k in adr]])
        obs = e.step(np.asarray(pol(obs), dtype=np.float64))
        if fell is None and i < e.n_steps:
            if e.is_down():
                down = i if down is None else down
                if i-down+1 >= e.grace_steps: fell = down
            else: down = None
    t = None if fell is None else (fell+1)*e.dt
    assert (fell is not None) == r["fell"] and (t is None or abs(t-r["fall_time"]) < 1e-9), r["run"]   # the same run as the record
    return seq, None if t is None else round(t-(start*e.dt), 3)
if __name__ == "__main__":
    import trimesh
    with mp.get_context("spawn").Pool(4, init) as pool: res = pool.map(one, rows, chunksize=10)
    P = np.array([s for s, _ in res]); print(P.shape, "falls", sum(t is not None for _, t in res), "max |v|", abs(P).max())
    m = mujoco.MjModel.from_xml_path(meta["model"]); ids = [m.body(b).id for b in BODIES]
    meshes = []
    q = np.round(P/4*32767).astype(np.int16); assert abs(P).max() < 4
    blob = q.tobytes(); blob += b"\0"*(-len(blob) % 8)
    for i in range(m.nmesh):
        nm = m.mesh(i).name; va, vn, fa, fn = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        t = trimesh.Trimesh(m.mesh_vert[va:va+vn], m.mesh_face[fa:fa+fn]); t.merge_vertices()
        cell = CELL[nm]; key = np.floor(np.asarray(t.vertices)/cell).astype(int); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
        v = np.stack([np.bincount(inv, np.asarray(t.vertices)[:, k])/np.bincount(inv) for k in range(3)], 1); f = inv[np.asarray(t.faces)]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; f = f[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]]
        t = trimesh.graph.smooth_shade(trimesh.Trimesh(v, f, process=False), angle=np.radians(50)); v, f = np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint16); n = np.asarray(t.vertex_normals, np.float32)
        meshes.append({"nv": len(v), "nf": len(f), "at": len(blob)}); blob += v.tobytes()+n.tobytes()+f.tobytes(); blob += b"\0"*(-len(blob) % 8); print(nm, len(f))
    parts = [{"mesh": int(m.geom_dataid[g]), "body": ids.index(int(m.geom_bodyid[g])), "pos": m.geom_pos[g].round(6).tolist(), "quat": m.geom_quat[g].round(6).tolist()}
             for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2]
    link = [{"pos": m.body_pos[i].round(6).tolist(), "axis": m.jnt_axis[m.body_jntadr[i]].round(3).tolist()} for i in ids[1:]]
    assert all(abs(m.body_quat[i][0]-1) < 1e-9 for i in ids[1:])
    from fallcheck.stats import wilson_interval
    k = sum(r["fell"] for r in rows); lo, hi = wilson_interval(k, len(rows)); cond = [r["conditions"] for r in rows]
    d = {"n": len(rows), "falls": k, "lo": lo, "hi": hi, "steps": P.shape[1], "dt": STRIDE*0.02, "pre": PRE, "mujoco": meta["mujoco"], "meshes": meshes, "parts": parts, "link": link,
         "fell": [t for _, t in res], "push": [round(c["push_impulse"], 2) for c in cond], "bin4": [min(3, int(c["push_impulse"]//5)) for c in cond], "bin": base64.b64encode(blob).decode()}
    open(OUT, "w").write("window.FC="+json.dumps(d, separators=(",", ":"))+";")
    b = d["bin4"]; print("by push", [(b.count(i), sum(1 for j, x in enumerate(b) if x == i and d["fell"][j] is not None)) for i in range(4)], len(blob))
