"""Replay stored programs in CaP-X and render what they did (supplement and
Figure 4 scene images). Runs INSIDE the cap-x venv, on a GPU runtime:

    cd /content/cap-x && MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENCAP_PREIMPORT_NUMPY=1 \
      uv run --no-sync python /content/OpenCaP/paper/figures/replay_render.py \
      /content/replay_jobs.json /content/renders

Each job is one program on one seeded scene, executed verbatim through
`env.step(code)` -- the same call trial.py makes -- with nothing changed but a
hook on the low-level env's `_record_frame`, which every control step already
calls. The hook logs the gripper position and opening and the object poses; no
pixels are stored during the run. After the run the scene is rendered from a
fixed camera at the start (rendered right after reset) and at the end, and the
gripper path is projected into each image with that camera's own intrinsics,
so the overlay is geometry, not a drawing.

Output per job, in OUT/<name>/:
  start_<cam>.png, end_<cam>.png   renders at RES
  keys_<cam>/NNNN.jpg              optional mid-episode frames (job["keys"])
  path.json                        3-D gripper path, 2-D projection per camera,
                                   gripper opening, events, reward, stderr
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

CAPX = Path(os.environ.get("CAPX_DIR", "/content/cap-x"))
sys.path.insert(0, str(CAPX))
from capx.envs.configs.instantiate import instantiate  # noqa: E402

RES = (1280, 960)

# Named cameras: (position, look-at target, vertical fov). World frame, metres;
# the table top sits near z = 0.8. "{obj}" targets are filled per job.
CAMERAS = {
    "wide": ((0.88, -0.50, 1.50), (-0.02, 0.02, 0.91), 34),
    "close": (None, None, 30),        # set from the target object per job
    "top": ((0.30, 0.00, 1.95), (-0.02, 0.0, 0.82), 38),
}


def look_at(pos, target):
    import mujoco
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q, np.column_stack([x, y, z])


class Cam:
    """Repurpose the model's `frontview` camera; restore it afterwards so the
    program's own observations are never touched."""

    def __init__(self, sim, name="frontview"):
        import mujoco
        self.m = sim.model._model
        self.sim = sim
        self.cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        self.name = name
        self.saved = (self.m.cam_pos[self.cid].copy(), self.m.cam_quat[self.cid].copy(),
                      float(self.m.cam_fovy[self.cid]))

    def set(self, pos, target, fovy):
        q, R = look_at(pos, target)
        self.m.cam_pos[self.cid] = pos
        self.m.cam_quat[self.cid] = q
        self.m.cam_fovy[self.cid] = fovy
        self.sim.forward()
        self.pose = (np.asarray(pos, float), R, float(fovy))

    def restore(self):
        p, q, f = self.saved
        self.m.cam_pos[self.cid], self.m.cam_quat[self.cid], self.m.cam_fovy[self.cid] = p, q, f
        self.sim.forward()

    def render(self):
        w, h = RES
        return self.sim.render(camera_name=self.name, width=w, height=h)[::-1]

    def project(self, pts):
        """World points -> pixel (u, v), v down, matching the flipped render."""
        pos, R, fovy = self.pose
        w, h = RES
        f = (h / 2) / np.tan(np.radians(fovy) / 2)
        pc = (np.asarray(pts, float) - pos) @ R      # camera frame, looks along -z
        z = -pc[:, 2]
        u = w / 2 + f * pc[:, 0] / z
        v = h / 2 - f * pc[:, 1] / z
        return np.stack([u, v], 1).tolist()


def site_id(sim, *needles):
    import mujoco
    m = sim.model._model
    for i in range(m.nsite):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or ""
        if all(k in n for k in needles):
            return i, n
    raise KeyError(needles)


def bodies(sim, words=("cube", "nut", "peg", "spill", "table")):
    import mujoco
    m = sim.model._model
    out = {}
    for i in range(m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        if any(w in n.lower() for w in words):
            out[n] = sim.data.xpos[i].tolist()
    return out


def run_job(job, out):
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((CAPX / job["config"]).read_text())
    env = instantiate(cfg["env"])
    trial = int(job["trial"])
    low = env.low_level_env
    # Low-level envs can be reused across instantiations; detach a hook left by
    # an earlier job before reset calls it against that job's closed simulator.
    low._record_frames = False
    low.__dict__.pop("_record_frame", None)
    env.reset(options={"trial": trial}, seed=trial)
    low = env.low_level_env
    sim = low.robosuite_env.sim
    gsid, gname = site_id(sim, "grip_site")

    # ---- the hook: geometry only, every recorded control step
    log = {"p": [], "g": []}

    robot = low.robosuite_env.robots[0]
    gidx = getattr(robot, "_ref_gripper_joint_pos_indexes", None)
    gidx = gidx.get("right") if isinstance(gidx, dict) else gidx

    def rec():
        log["p"].append(sim.data.site_xpos[gsid].copy().tolist())
        try:
            log["g"].append(float(np.abs(sim.data.qpos[gidx]).sum()))
        except Exception:
            log["g"].append(float("nan"))
        keys = job.get("keys")
        if keys and len(log["p"]) % keys["every"] == 0:
            cam = Cam(sim)
            cam.set(*job["cams"][keys["cam"]])
            img = cam.render()
            cam.restore()
            d = out / f"keys_{keys['cam']}"
            d.mkdir(exist_ok=True)
            Image.fromarray(img).resize((640, 480), Image.LANCZOS).save(
                d / f"{len(log['p']):05d}.jpg", quality=88)

    low._record_frame = rec
    low._record_frames = True

    objs0 = bodies(sim)
    # a camera may aim at an object, named by substring: [offset, "cube", fovy]
    for cname, spec in list(job["cams"].items()):
        if isinstance(spec[1], str):
            hit = [v for k, v in objs0.items() if spec[1] in k.lower()]
            t = np.asarray(hit[0]) + np.asarray(spec[3] if len(spec) > 3 else (0, 0, 0))
            job["cams"][cname] = [(t + np.asarray(spec[0])).tolist(), t.tolist(), spec[2]]
    starts = {}
    for cname, spec in job["cams"].items():
        cam = Cam(sim)
        cam.set(*spec)
        Image.fromarray(cam.render()).save(out / f"start_{cname}.png")
        starts[cname] = cam.pose
        cam.restore()

    code = job["code"] if job.get("code") else env.oracle_code
    t0 = time.time()
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("job timeout")))
    signal.alarm(int(job.get("timeout", 900)))
    try:
        _, reward, term, trunc, info = env.step(code)
        err = info.get("stderr", "")
        done = info.get("task_completed")
    except Exception as e:  # a raising program is a result, not a crash
        reward, done, err = 0.0, False, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)

    res = {"name": job["name"], "trial": trial, "reward": float(reward),
           "task_completed": bool(done) if done is not None else None,
           "stderr": (err or "")[-2000:], "seconds": round(time.time() - t0, 1),
           "grip_site": gname, "path3d": log["p"], "grip": log["g"],
           "objects_start": objs0, "objects_end": bodies(sim), "proj": {}}
    for cname, spec in job["cams"].items():
        cam = Cam(sim)
        cam.set(*spec)
        Image.fromarray(cam.render()).save(out / f"end_{cname}.png")
        res["proj"][cname] = cam.project(log["p"]) if log["p"] else []
        res.setdefault("cam", {})[cname] = {"pos": cam.pose[0].tolist(), "R": cam.pose[1].tolist(),
                                            "fovy": cam.pose[2], "res": list(RES)}
        cam.restore()
    (out / "path.json").write_text(json.dumps(res))
    env.close() if hasattr(env, "close") else None
    return {k: res[k] for k in ("name", "trial", "reward", "task_completed", "seconds")} | {
        "stderr_tail": res["stderr"][-200:], "steps": len(log["p"])}


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    root = Path(sys.argv[2])
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    for job in jobs:
        if only and job["name"] not in only:
            continue
        if (root / job["name"] / "path.json").exists():
            print("skip", job["name"], flush=True)
            continue
        try:
            print(json.dumps(run_job(job, root / job["name"])), flush=True)
        except Exception:
            print("FAILED", job["name"], traceback.format_exc()[-1500:], flush=True)


if __name__ == "__main__":
    main()
