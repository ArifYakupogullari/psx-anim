"""Shared helpers for every bpy script in this project.

Entry scripts start with:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
    import common

(adjust ``parents[n]`` so it points at scripts/).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIB = ROOT / "scripts" / "lib"


def p(*parts) -> pathlib.Path:
    """Path relative to the project root."""
    return ROOT.joinpath(*parts)


def script_argv() -> list[str]:
    """Arguments after the first '--' (Blender passes everything else to itself)."""
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def parser(description: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=description, prog=pathlib.Path(sys.argv[0]).name)


def parse(ap: argparse.ArgumentParser):
    return ap.parse_args(script_argv())


def log(*args):
    print("[psx]", *args, flush=True)


def reset_scene():
    """Empty the current file completely (objects, meshes, materials, ...)."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)


def save_blend(path, compress=True):
    import bpy
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=compress)
    log("saved", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
