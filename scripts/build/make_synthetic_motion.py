"""Write a hand-made Kimodo-format NPZ (SOMA77) for testing the pipeline
before real motions come back from Vera.

    scripts/tools/run_blender.sh - scripts/build/make_synthetic_motion.py
    -> motions/raw/synthetic/synthetic_wave/synthetic_wave_v00.npz

Motion: left arm down, RIGHT arm raised and waving from the elbow, head
turning, slight hip bob. If the retarget is right, the character waves with
its right hand (screen-left when it faces the camera).
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402

import common  # noqa: E402
import soma  # noqa: E402


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    T, fps = 105, 30
    J = len(soma.NAMES)
    idx = {n: i for i, n in enumerate(soma.NAMES)}
    rest = np.array([soma.TPOSE_M[n] for n in soma.NAMES])
    G = np.zeros((T, J, 3, 3))
    P = np.zeros((T, J, 3))
    for t in range(T):
        s = t / fps
        own = {
            "LeftArm": rz(math.radians(-75)),
            "RightArm": rz(math.radians(-65)),
            "RightForeArm": rz(math.radians(-110 - 25 * math.sin(2 * math.pi * 1.6 * s))),
            "Head": ry(math.radians(20 * math.sin(2 * math.pi * 0.5 * s))),
        }
        for n in soma.NAMES:
            par = soma.PARENT[n]
            G[t, idx[n]] = own.get(n, np.eye(3) if par is None else G[t, idx[par]])
        for n in soma.NAMES:
            par = soma.PARENT[n]
            if par is None:
                P[t, idx[n]] = rest[idx[n]] + np.array([0, 0.012 * math.sin(2 * math.pi * 1.6 * s), 0])
            else:
                P[t, idx[n]] = P[t, idx[par]] + G[t, idx[par]] @ (rest[idx[n]] - rest[idx[par]])
    out = common.p("motions", "raw", "synthetic", "synthetic_wave")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "synthetic_wave_v00.npz",
             posed_joints=P.astype(np.float32), global_rot_mats=G.astype(np.float32),
             foot_contacts=np.ones((T, 4), dtype=np.float32), root_positions=P[:, 0].astype(np.float32),
             joint_names=np.array(soma.NAMES), fps=np.float32(fps),
             neutral_joints=(rest - rest[0]).astype(np.float32),
             prompt=np.array("SYNTHETIC: waves with the right hand"))
    common.log("wrote", out / "synthetic_wave_v00.npz")


main()
