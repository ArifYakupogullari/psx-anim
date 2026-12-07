"""Generate all motions in prompts.yaml with NVIDIA Kimodo (runs inside kimodo.sif).

    python gpu/generate.py --prompts gpu/prompts.yaml --out $STORE/out/<run> [--only id1,id2] [--validate]

Output per motion <id>:
    <out>/<id>/<id>_v00.npz   Kimodo NPZ + extra keys (joint_names, joint_parents,
                              neutral_joints, fps, prompt) so it retargets on its own
    <out>/<id>/<id>_v00.bvh   SOMA77 BVH, standard T-pose rest, cm (if bvh: true)
    <out>/<id>/manifest.json  prompt, seed, frames, model, Kimodo commit, files
and <out>/index.json listing every motion.

NPZ keys from Kimodo: posed_joints [T,77,3] (m), global_rot_mats [T,77,3,3],
local_rot_mats, foot_contacts [T,4], root_positions [T,3], smooth_root_pos,
global_root_heading. Frame: Y up, +Z forward, 30 fps.

--validate only parses the YAML (no torch needed): run it before submitting.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


def load_jobs(path: Path, only: set[str] | None):
    cfg = yaml.safe_load(path.read_text())
    defaults = cfg.get("defaults", {}) or {}
    jobs, seen = [], set()
    for m in cfg.get("motions", []):
        j = {**defaults, **m}
        for k in ("id", "prompt", "duration"):
            if k not in j:
                raise ValueError(f"motion {m} is missing {k!r}")
        if not ID_RE.match(str(j["id"])):
            raise ValueError(f"id {j['id']!r}: use letters, digits, _ and - only")
        if j["id"] in seen:
            raise ValueError(f"duplicate id {j['id']!r}")
        seen.add(j["id"])
        if not 0.5 <= float(j["duration"]) <= 10.0:
            raise ValueError(f"{j['id']}: duration {j['duration']} s outside 0.5-10 s (Kimodo max per prompt: 10 s)")
        j.setdefault("variants", 1)
        j.setdefault("seed", 0)
        j.setdefault("diffusion_steps", 100)
        j.setdefault("bvh", True)
        if only is None or j["id"] in only:
            jobs.append(j)
    return jobs


def cfg_kwargs(j):
    t, w = j.get("cfg_type"), j.get("cfg_weight")
    if t is None and w is None:
        return {}
    if t == "nocfg":
        return {"cfg_type": "nocfg"}
    if isinstance(w, (int, float)):
        return {"cfg_type": t or "regular", "cfg_weight": float(w)}
    return {"cfg_type": t or "separated", "cfg_weight": [float(x) for x in w]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="comma-separated ids")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    jobs = load_jobs(args.prompts, only)
    for j in jobs:
        print(f"  {j['id']:24s} {float(j['duration']):4.1f}s x{j['variants']} seed {j['seed']}  {j['prompt']!r}")
    if args.validate:
        print(f"OK: {len(jobs)} motions")
        return

    import numpy as np
    import torch
    from kimodo import load_model
    from kimodo.exports.bvh import save_motion_bvh
    from kimodo.exports.motion_io import save_kimodo_npz
    from kimodo.skeleton import SOMASkeleton30, global_rots_to_local_rots
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device.startswith("cuda") else "")
    args.out.mkdir(parents=True, exist_ok=True)
    models = {}
    index = []
    t_start = time.time()

    for j in jobs:
        name = j["model"]
        if name not in models:
            t0 = time.time()
            models[name] = load_model(name, device=device, default_family="Kimodo", return_resolved_name=True)
            print(f"loaded {name} -> {models[name][1]} in {time.time() - t0:.0f}s")
        model, resolved = models[name]
        skel = model.skeleton
        skel77 = skel.somaskel77 if isinstance(skel, SOMASkeleton30) else skel
        names = np.array(skel77.bone_order_names)
        parents = skel77.joint_parents.detach().cpu().numpy()
        neutral = skel77.neutral_joints.detach().cpu().numpy() if hasattr(skel77, "neutral_joints") else None

        fps = float(model.fps)
        nframes = int(round(float(j["duration"]) * fps))
        seed_everything(int(j["seed"]))
        t0 = time.time()
        out = model([j["prompt"]], [nframes], constraint_lst=[],
                    num_denoising_steps=int(j["diffusion_steps"]), num_samples=int(j["variants"]),
                    multi_prompt=True, num_transition_frames=5, post_processing=True,
                    return_numpy=True, **cfg_kwargs(j))
        n = int(out["posed_joints"].shape[0])
        d = args.out / j["id"]
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for i in range(n):
            sample = {k: (v[i] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == n else v)
                      for k, v in out.items()}
            stem = f"{j['id']}_v{i:02d}"
            extra = {"joint_names": names, "joint_parents": parents, "fps": np.float32(fps),
                     "prompt": np.array(j["prompt"])}
            if neutral is not None:
                extra["neutral_joints"] = neutral
            save_kimodo_npz(str(d / f"{stem}.npz"), {**sample, **extra})
            files.append(f"{stem}.npz")
            if j.get("bvh", True):
                pos = torch.from_numpy(sample["posed_joints"]).to(device)
                rot = torch.from_numpy(sample["global_rot_mats"]).to(device)
                s77 = skel77.to(device)
                local = global_rots_to_local_rots(rot, s77)
                save_motion_bvh(str(d / f"{stem}.bvh"), local, pos[:, s77.root_idx, :],
                                skeleton=s77, fps=fps, standard_tpose=True)
                files.append(f"{stem}.bvh")
        man = {
            "id": j["id"], "prompt": j["prompt"], "duration_s": float(j["duration"]), "frames": nframes,
            "fps": fps, "variants": n, "seed": int(j["seed"]), "diffusion_steps": int(j["diffusion_steps"]),
            "cfg": cfg_kwargs(j) or "model default", "model": resolved,
            "kimodo_commit": os.environ.get("KIMODO_COMMIT", "unknown"),
            "skeleton": "somaskel77", "frame": "Y up, +Z forward, metres (NPZ); BVH in cm, standard T-pose",
            "files": files, "seconds": round(time.time() - t0, 1),
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
        }
        (d / "manifest.json").write_text(json.dumps(man, indent=2))
        index.append({k: man[k] for k in ("id", "prompt", "frames", "variants", "seed", "files")})
        print(f"done {j['id']}: {n} variants, {nframes} frames, {man['seconds']}s")

    idx_path = args.out / "index.json"
    old = json.loads(idx_path.read_text()) if idx_path.exists() else []
    keep = [m for m in old if m["id"] not in {x["id"] for x in index}]
    idx_path.write_text(json.dumps(keep + index, indent=2))
    print(f"all done in {time.time() - t_start:.0f}s -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
