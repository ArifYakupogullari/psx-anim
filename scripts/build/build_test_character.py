"""Build the placeholder test character "testguy" -> characters/testguy.blend.

    scripts/tools/run_blender.sh - scripts/build/build_test_character.py

A PS1-style segmented humanoid: rigid low-poly parts, one bone each, on an
armature whose bones carry the SOMA joint names at SOMA T-pose positions (so
Kimodo motions retarget 1:1). Uses the character helpers for everything a real
character will need: body texture + hi-vis vest painted by vertex group, own
face material with the expression atlas, hard hat attached to the Head bone,
blob shadow. Replace with real characters later; the helpers stay.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import characters  # noqa: E402
import common  # noqa: E402
import faces  # noqa: E402
import soma  # noqa: E402

NAME = "testguy"
TEX = 128          # body texture size (px)
CELL = 32          # atlas cell (px) -> 4x4 cells

SKIN = (0.93, 0.74, 0.58, 1)
SHIRT = (0.36, 0.40, 0.48, 1)
JEANS = (0.20, 0.27, 0.45, 1)
BOOTS = (0.25, 0.16, 0.10, 1)
HAIR = (0.22, 0.14, 0.09, 1)
VEST = (1.00, 0.45, 0.05, 1)       # hi-vis orange
STRIPE = (0.85, 0.87, 0.85, 1)     # retro-reflective tape


def J(name):
    return Vector(soma.to_blender(soma.TPOSE_M[name]))


# --------------------------------------------------------------------------
# Armature
# --------------------------------------------------------------------------

BONES = {   # bone -> tail joint (head = the joint of the same name)
    "Hips": "Spine1", "Spine1": "Spine2", "Spine2": "Chest", "Chest": "Neck1",
    "Neck1": "Neck2", "Neck2": "Head", "Head": "HeadEnd",
    "LeftShoulder": "LeftArm", "LeftArm": "LeftForeArm", "LeftForeArm": "LeftHand", "LeftHand": "LeftHandMiddleEnd",
    "RightShoulder": "RightArm", "RightArm": "RightForeArm", "RightForeArm": "RightHand", "RightHand": "RightHandMiddleEnd",
    "LeftLeg": "LeftShin", "LeftShin": "LeftFoot", "LeftFoot": "LeftToeBase", "LeftToeBase": "LeftToeEnd",
    "RightLeg": "RightShin", "RightShin": "RightFoot", "RightFoot": "RightToeBase", "RightToeBase": "RightToeEnd",
}


def build_armature():
    arm_data = bpy.data.armatures.new(f"{NAME}_rig")
    arm = bpy.data.objects.new(f"{NAME}_rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    for b in soma.BODY:
        bone = eb.new(b)
        bone.head = J(b)
        bone.tail = J(BONES[b])
        bone.roll = 0.0
    for b in soma.BODY:
        par = soma.PARENT[b]
        if par:
            eb[b].parent = eb[par]
            eb[b].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.display_type = "STICK"
    arm["soma_tpose"] = True   # rest pose is the SOMA T-pose: retarget needs no mapping
    return arm


# --------------------------------------------------------------------------
# Segmented mesh
# --------------------------------------------------------------------------

class MeshBuilder:
    def __init__(self):
        self.verts, self.faces, self.uvs, self.groups, self.mats = [], [], [], [], []

    def segment(self, bone, a, b, ra, rb, sides, cell, angle0=None, cap_cell=None):
        """Prism from a to b (radii (rx, ry) at each end), UV-unwrapped
        cylindrically into atlas cell (cx, cy)."""
        a, b = Vector(a), Vector(b)
        axis = (b - a).normalized()
        ref = Vector((1, 0, 0)) if abs(axis.x) < 0.9 else Vector((0, 1, 0))
        u = (ref - ref.dot(axis) * axis).normalized()
        v = axis.cross(u)
        angle0 = math.pi / sides if angle0 is None else angle0
        base = len(self.verts)
        for end, (rx, ry) in ((a, ra), (b, rb)):
            for k in range(sides):
                t = angle0 + 2 * math.pi * k / sides
                self.verts.append(end + u * (rx * math.cos(t)) + v * (ry * math.sin(t)))
                self.groups.append(bone)
        cx, cy = cell
        x0, y0 = cx * CELL / TEX, cy * CELL / TEX
        w = CELL / TEX
        pad = 0.5 / TEX
        for k in range(sides):
            k2 = (k + 1) % sides
            f = (base + k, base + k2, base + sides + k2, base + sides + k)
            uu0, uu1 = x0 + pad + (w - 2 * pad) * k / sides, x0 + pad + (w - 2 * pad) * (k + 1) / sides
            self.faces.append(f)
            self.uvs.append([(uu0, y0 + pad), (uu1, y0 + pad), (uu1, y0 + w - pad), (uu0, y0 + w - pad)])
            self.mats.append(0)
        ccx, ccy = cap_cell or cell
        cu, cv = (ccx + 0.5) * CELL / TEX, (ccy + 0.5) * CELL / TEX
        for ring, rev in ((0, True), (1, False)):
            idx = [base + ring * sides + k for k in range(sides)]
            if rev:
                idx = idx[::-1]
            self.faces.append(tuple(idx))
            self.uvs.append([(cu, cv)] * sides)
            self.mats.append(0)

    def build(self, name):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in self.verts], [], self.faces)
        uvl = me.uv_layers.new(name="UVMap")
        li = 0
        for poly, uvs, m in zip(me.polygons, self.uvs, self.mats):
            poly.material_index = m
            for k, l in enumerate(poly.loop_indices):
                uvl.data[l].uv = uvs[k]
            li += 1
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        for bone in sorted(set(self.groups)):
            vg = ob.vertex_groups.new(name=bone)
            vg.add([i for i, g in enumerate(self.groups) if g == bone], 1.0, "REPLACE")
        return ob


def build_mesh():
    mb = MeshBuilder()
    z = lambda name: J(name).z  # noqa: E731
    # torso (cells row 3)
    mb.segment("Hips", (0, 0.0, 0.84), (0, 0.0, z("Spine1")), (0.17, 0.11), (0.165, 0.11), 8, (0, 3))
    mb.segment("Spine1", (0, 0.0, z("Spine1")), (0, 0.0, z("Spine2")), (0.165, 0.11), (0.17, 0.115), 8, (1, 3))
    mb.segment("Spine2", (0, 0.0, z("Spine2")), (0, 0.0, z("Chest")), (0.17, 0.115), (0.18, 0.12), 8, (2, 3))
    mb.segment("Chest", (0, 0.0, z("Chest")), (0, 0.01, 1.47), (0.18, 0.12), (0.21, 0.11), 8, (3, 3))
    # neck + head (cells row 2)
    mb.segment("Neck1", (0, 0.0, 1.45), (0, 0.0, 1.57), (0.05, 0.05), (0.05, 0.05), 6, (0, 2))
    mb.segment("Head", (0, -0.02, 1.55), (0, -0.02, 1.84), (0.125, 0.13), (0.125, 0.13), 4, (1, 2),
               angle0=math.pi / 4, cap_cell=(2, 2))
    # arms (cells row 1: shirt, row 0 col 3: skin hands)
    for side in ("Left", "Right"):
        s = 1 if side == "Left" else -1
        mb.segment(f"{side}Arm", J(f"{side}Arm") + Vector((-s * 0.03, 0, 0)), J(f"{side}ForeArm"), (0.06, 0.06), (0.048, 0.048), 6, (0, 1))
        mb.segment(f"{side}ForeArm", J(f"{side}ForeArm"), J(f"{side}Hand"), (0.048, 0.048), (0.04, 0.04), 6, (1, 1))
        hand = J(f"{side}Hand")
        mb.segment(f"{side}Hand", hand, hand + Vector((s * 0.16, 0, 0)), (0.05, 0.022), (0.045, 0.018), 4, (3, 0))
        # legs (row 1 cols 2-3 jeans, row 0 boots)
        mb.segment(f"{side}Leg", J(f"{side}Leg") + Vector((0, 0, 0.04)), J(f"{side}Shin"), (0.085, 0.085), (0.06, 0.06), 6, (2, 1))
        mb.segment(f"{side}Shin", J(f"{side}Shin"), J(f"{side}Foot") + Vector((0, 0, 0.02)), (0.06, 0.06), (0.05, 0.05), 6, (3, 1))
        fx = J(f"{side}Foot").x
        tb = J(f"{side}ToeBase")
        mb.segment(f"{side}Foot", (fx, 0.07, 0.045), (fx, tb.y, 0.045), (0.055, 0.045), (0.055, 0.045), 4, (0, 0),
                   angle0=math.pi / 4)
        mb.segment(f"{side}ToeBase", (fx, tb.y, 0.035), (fx, -0.19, 0.035), (0.055, 0.035), (0.05, 0.03), 4, (1, 0),
                   angle0=math.pi / 4)
    return mb.build(f"{NAME}_body")


def paint_body(body):
    img = characters.new_texture(f"{NAME}_body_tex", (TEX, TEX), SKIN)
    groups = {
        SHIRT: ["Spine1", "Spine2", "Chest", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm"],
        JEANS: ["Hips", "LeftLeg", "RightLeg", "LeftShin", "RightShin"],
        BOOTS: ["LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"],
        SKIN: ["Neck1", "Head", "LeftHand", "RightHand"],
    }
    for col, gs in groups.items():
        characters.paint_region(body, img, col, vertex_groups=gs)
    # hair: top cap of the head + back of head above the ears
    characters.paint_region(body, img, HAIR, vertex_groups=["Head"], z_range=(1.70, 2.0))
    # hi-vis vest on the torso, two reflective stripes
    torso = ["Spine1", "Spine2", "Chest"]
    characters.paint_region(body, img, VEST, vertex_groups=torso, z_range=(1.0, 1.46))
    for z0, z1 in ((1.10, 1.135), (1.27, 1.305)):
        characters.paint_region(body, img, STRIPE, vertex_groups=torso, z_range=(z0, z1))
    mat = characters.body_material(f"M_{NAME}_body", img)
    body.data.materials.append(mat)
    return img


def build_hat(arm):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=4, radius=0.15)
    dome = bpy.context.object
    me = dome.data
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -1e-4], context="VERTS")
    bmesh.ops.scale(bm, vec=(0.95, 1.05, 0.85), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.175, depth=0.018, location=(0, -0.02, 0.0))
    brim = bpy.context.object
    bpy.ops.object.select_all(action="DESELECT")
    dome.select_set(True)
    brim.select_set(True)
    bpy.context.view_layer.objects.active = dome
    bpy.ops.object.join()
    hat = dome
    hat.name = f"{NAME}_hardhat"
    img = characters.new_texture("hardhat_tex", (8, 8), (1.0, 0.82, 0.05, 1))
    hat.data.materials.append(characters.body_material("M_hardhat", img))
    # place it on the head in world space, then convert to a bone offset
    hat.matrix_world = Matrix.Translation((0, -0.02, 1.80))
    loc, rot, sc = characters.prop_offset_from_world(hat, arm, "Head")
    characters.attach_prop(hat, arm, "Head", loc, rot, sc)
    return hat


def main():
    common.reset_scene()
    arm = build_armature()
    body = build_mesh()
    body.parent = arm
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    paint_body(body)
    characters.ensure_face_material(body, f"M_{NAME}_face", head_group="Head", forward=(0, -1, 0))
    faces.setup_face(body, NAME)
    build_hat(arm)
    characters.add_blob_shadow(arm, "Hips", radius=0.32)
    col = bpy.data.collections.new(NAME)
    bpy.context.scene.collection.children.link(col)
    for ob in list(bpy.context.scene.collection.objects):
        bpy.context.scene.collection.objects.unlink(ob)
        col.objects.link(ob)
    arm["psx_character"] = NAME
    common.save_blend(common.p("characters", f"{NAME}.blend"))


main()
