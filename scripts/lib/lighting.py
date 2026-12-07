"""Lighting states for the shared site: day, dawn, night, sunrise, hive.

A state sets the sun, the world (ambient = fog colour), the compositor fog
colour and distances, and switches light groups and emissive lamp materials.
Light objects carry a custom property 'light_group'; lamp materials are named
lamp_<group>. Groups: flood (masts), door (cabin door tubes), interior (office
tube, S7 work lights, Shaft B lamp), container (drone hangar), nav (drone and
crane navigation lights).

    lighting.apply_state(scene, "night", fog=(8, 60))
"""
import re

import bpy

import psx

STATES = {
    #           sun rgb             sun W/m2  sun (elev, azim°: 0=E, 90=N, 270=S) fog/world rgb          world  groups on
    "day":     dict(sun=(0.95, 0.97, 1.0), sun_e=1.5, sun_dir=(50, 250), fog=(0.62, 0.64, 0.67), world=0.85,
                    on={"interior"}),
    "dawn":    dict(sun=(0.75, 0.8, 0.95), sun_e=0.5, sun_dir=(10, 320), fog=(0.46, 0.5, 0.58), world=0.55,
                    on={"flood", "door", "interior", "nav"}),
    "night":   dict(sun=(0.5, 0.6, 1.0), sun_e=0.15, sun_dir=(40, 200), fog=(0.035, 0.05, 0.12), world=0.12,
                    on={"flood", "door", "interior", "container", "nav"}),
    "sunrise": dict(sun=(1.0, 0.62, 0.38), sun_e=2.4, sun_dir=(8, 330), fog=(0.86, 0.64, 0.47), world=0.7,
                    on={"interior"}),
    "hive":    dict(sun=(1.0, 0.6, 0.2), sun_e=0.5, sun_dir=(25, 200), fog=(0.16, 0.10, 0.04), world=0.3,
                    on={"nav"}),
}

LAMP_ON = {"flood": 6.0, "door": 4.0, "interior": 3.0, "container": 5.0, "nav": 8.0}


def sun(scene):
    ob = scene.objects.get("SUN")
    if ob is None:
        ld = bpy.data.lights.new("SUN", "SUN")
        ld.use_shadow = False
        ld.angle = 0.2
        ob = bpy.data.objects.new("SUN", ld)
        scene.collection.objects.link(ob)
    return ob


def set_fog(scene, start=None, end=None, color=None):
    w = scene.world
    if start is not None and end is not None:
        w.mist_settings.start = start
        w.mist_settings.depth = max(0.01, end - start)
        w.mist_settings.falloff = "LINEAR"
    if color is not None:
        lin = (*psx._srgb_to_linear(color), 1.0)
        g = bpy.data.node_groups.get(psx.COMP_GROUP)
        for n in (g.nodes if g else []):
            if n.bl_idname == "CompositorNodeRGB":
                n.outputs[0].default_value = lin
        bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            bg.inputs["Color"].default_value = lin


def apply_state(scene, name="day", fog=None):
    import math
    st = STATES[name]
    s = sun(scene)
    s.data.color = st["sun"]
    s.data.energy = st["sun_e"]
    s.hide_render = st["sun_e"] <= 0
    el, az = (math.radians(v) for v in st["sun_dir"])
    # light points along its -Z; aim it from (azimuth, elevation) toward the ground
    s.rotation_euler = (math.pi / 2 - el, 0.0, az + math.pi / 2)
    set_fog(scene, *(fog or (None, None)), color=st["fog"])
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Strength"].default_value = st["world"]
    on = st["on"]
    for ob in scene.objects:
        g = ob.get("light_group")
        if g and ob.type == "LIGHT":
            ob.hide_render = g not in on
    for m in bpy.data.materials:
        if m.name.startswith("lamp_"):
            g = re.split(r"[._]", m.name[5:])[0]   # lamp_<group>[.variant|_variant]
            strength = LAMP_ON.get(g, 3.0) if g in on else 0.0
            for n in m.node_tree.nodes:
                if n.type == "EMISSION":
                    n.inputs["Strength"].default_value = strength
    scene["light_state"] = name
    return st
