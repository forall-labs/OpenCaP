"""Render the simulator images in Figure 1 (figures/img/*.jpg).

    MUJOCO_GL=cgl python render_tasks.py      # macOS; use egl or osmesa on Linux

  lift/stack/wipe/nut   the four tasks, stock scenes at a seeded reset
  scene_4, scene_5      two more seeded stacking scenes (the "30 scenes" deck)
  success, failure      close-ups of a stacked and a mis-placed red cube

Stock Robosuite scenes with the Panda arm, from one fixed three-quarter camera.
They illustrate the setup; none is a frame from a benchmark episode. For the two
outcomes the arm is driven above the red cube and the cubes are set in place.
Pinned versions, because Robosuite 1.5.2 does
not run on MuJoCo 4 (its joint-type check rejects the new enum):

    pip install robosuite==1.5.2 mujoco==3.3.0
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import robosuite as suite
from PIL import Image

OUT = Path(__file__).resolve().parent / "img"
ENVS = {"lift": "Lift", "stack": "Stack", "wipe": "Wipe", "nut": "NutAssemblySquare"}
CAM_POS = np.array([0.88, -0.50, 1.50])
CAM_TARGET = np.array([-0.02, 0.02, 0.91])
CROP = (70, 20, 850, 580)          # on the 900x700 render
SIZE = (560, 402)
SEED = 3          # object placement and the spill shape are sampled on reset
EXTRA_SEEDS = (4, 5)
CLOSE_CROP = (140, 96, 680, 484)  # on the 800x600 close-up render


def look_at(pos, target):
    """MuJoCo camera quaternion: the camera looks along its own -z, y up."""
    f = target - pos
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


def make(env_name: str, seed: int):
    env = suite.make(env_name, robots="Panda", has_renderer=False,
                     has_offscreen_renderer=True, use_camera_obs=False,
                     ignore_done=True, seed=seed)
    env.reset()
    return env


def set_camera(env, pos, target, fovy=34) -> None:
    m = env.sim.model._model
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "frontview")
    m.cam_pos[cid] = pos
    m.cam_quat[cid] = look_at(pos, target)
    m.cam_fovy[cid] = fovy
    env.sim.forward()  # camera poses are recomputed only on a forward pass


def save(env, name: str, w: int, h: int, crop) -> None:
    img = env.sim.render(width=w, height=h, camera_name="frontview")[::-1]
    (Image.fromarray(img).convert("RGB").crop(crop)
     .resize(SIZE, Image.LANCZOS)
     .save(OUT / f"{name}.jpg", quality=90, optimize=True))
    print("wrote", OUT / f"{name}.jpg")


def place(env, joint: str, xyz) -> None:
    q = env.sim.data.get_joint_qpos(joint).copy()
    q[:3], q[3:] = xyz, [1, 0, 0, 0]
    env.sim.data.set_joint_qpos(joint, q)
    env.sim.data.set_joint_qvel(joint, np.zeros(6))


def move_eef(env, target, steps: int = 120) -> None:
    """Drive the end effector to `target` with the default OSC controller, gripper open."""
    site = env.robots[0].eef_site_id["right"]
    for _ in range(steps):
        a = np.zeros(env.action_dim)
        a[:3] = np.clip((target - env.sim.data.site_xpos[site]) / 0.05, -1, 1)
        a[-1] = -1.0
        env.step(a)


def outcomes() -> None:
    """A stacked red cube (success) and one released beside the green cube."""
    view = CAM_POS - CAM_TARGET
    view /= np.linalg.norm(view)
    for name, offset in (("success", [0, 0, 0.046]), ("failure", [0, 0.075, -0.005])):
        env = make("Stack", SEED)
        green = env.sim.data.get_joint_qpos("cubeB_joint0")[:3].copy()
        red = green + np.array(offset)
        place(env, "cubeA_joint0", red)
        env.sim.forward()
        move_eef(env, red + np.array([0, 0, 0.12]))
        place(env, "cubeA_joint0", red)
        place(env, "cubeB_joint0", green)
        target = green + np.array([0, 0.03, 0.08])
        set_camera(env, target + 0.75 * view, target)
        save(env, name, 800, 600, CLOSE_CROP)
        env.close()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    jobs = [(name, env_name, SEED) for name, env_name in ENVS.items()]
    jobs += [(f"scene_{s}", "Stack", s) for s in EXTRA_SEEDS]
    for name, env_name, seed in jobs:
        env = make(env_name, seed)
        set_camera(env, CAM_POS, CAM_TARGET)
        save(env, name, 900, 700, CROP)
        env.close()
    outcomes()


if __name__ == "__main__":
    main()
