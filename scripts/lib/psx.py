"""PS1/PSX look for any Blender scene.

    import psx
    psx.apply(bpy.context.scene, psx.PSXSettings(wobble_px=2.0, fog_end=25))

What it sets up:
  * EEVEE at 480x270, 1 sample (no anti-aliasing), pixel filter 0.
  * Every image texture: interpolation Closest; optional downscale (64/128 px).
  * Flat shading on meshes (optional).
  * "PSX_Wobble" Geometry Nodes modifier on every mesh: vertices snap to the
    screen-pixel grid of the active camera (the PS1 jitter). World-space grid
    snapping as a fallback mode. Stores the "psx_uvw" attribute for affine
    texture warping.
  * Affine (non-perspective-correct) texture mapping (optional).
  * Compositor: distance fog from the mist pass, then the real PS1 4x4 ordered
    dither and quantisation to 5 bits per channel (15-bit colour), done in
    display (sRGB) space.

Everything is idempotent: calling apply() twice replaces, it doesn't stack.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import bpy

WOBBLE_GROUP = "PSX_Wobble"
WOBBLE_MOD = "PSX_Wobble"
COMP_GROUP = "PSX_Compositor"
UVW_ATTR = "psx_uvw"


@dataclass
class PSXSettings:
    # Render
    width: int = 480
    height: int = 270
    fps: int = 30
    shadows: bool = False          # PS1 had none; use characters.add_blob_shadow()
    flat_shading: bool = True
    # Textures
    texture_max_px: int | None = 128   # downscale images larger than this (None = keep)
    # Vertex wobble
    wobble: bool = True
    wobble_mode: str = "SCREEN"    # "SCREEN" (camera pixel grid) or "WORLD"
    wobble_px: float = 2.0         # snap step in output pixels (1 = subtle, 3+ = strong)
    wobble_world_grid: float = 0.02  # metres, for WORLD mode
    # Affine texture warp
    affine: bool = True
    affine_strength: float = 1.0   # 0 = perspective correct, 1 = full PS1 affine
    # Fog (mist pass); distances in metres from the camera
    fog: bool = True
    fog_start: float = 6.0
    fog_end: float = 30.0
    fog_color: tuple = (0.42, 0.45, 0.52)   # display-ish colour, also used as world colour
    fog_strength: float = 1.0
    # Colour depth + dither
    dither: bool = True
    color_bits: int = 5            # 5 = PS1 15-bit colour
    dither_strength: float = 1.0   # 1 = PS1 table (-4..+3 in 8-bit units at 5 bits)
    # Lighting helpers
    world_strength: float = 0.6


# ----------------------------------------------------------------------------
# Render settings
# ----------------------------------------------------------------------------

def setup_render(scene, s: PSXSettings):
    r = scene.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y, r.resolution_percentage = s.width, s.height, 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.fps, r.fps_base = s.fps, 1.0
    r.filter_size = 0.0
    r.film_transparent = False
    r.use_compositing = True
    r.dither_intensity = 0.0      # Blender's own noise dither would blur our 5-bit levels
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    ee = scene.eevee
    ee.taa_render_samples = 1
    ee.taa_samples = 1
    ee.use_shadows = s.shadows
    ee.use_raytracing = False
    ee.use_fast_gi = False
    vs = scene.view_settings
    vs.view_transform = "Standard"
    vs.look = "None"
    vs.exposure, vs.gamma = 0.0, 1.0
    scene.display_settings.display_device = "sRGB"
    scene.sequencer_colorspace_settings.name = "sRGB"


def setup_world(scene, s: PSXSettings):
    w = scene.world or bpy.data.worlds.new("PSX_World")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs[0], out.inputs[0])
    bg.inputs["Color"].default_value = (*_srgb_to_linear(s.fog_color), 1.0)
    bg.inputs["Strength"].default_value = s.world_strength
    # Mist distances
    m = w.mist_settings
    m.start = s.fog_start
    m.depth = max(0.01, s.fog_end - s.fog_start)
    m.falloff = "LINEAR"


# ----------------------------------------------------------------------------
# Textures and shading
# ----------------------------------------------------------------------------

def setup_textures(s: PSXSettings):
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE":
                n.interpolation = "Closest"
    if s.texture_max_px:
        for img in bpy.data.images:
            downscale_image(img, s.texture_max_px)


def downscale_image(img, max_px: int):
    """Scale an image so its longest side is <= max_px (power-of-two friendly).
    Images with the custom property psx_keep_size (e.g. face atlases: N x 64 px
    cells side by side) are left alone."""
    if img.source not in {"FILE", "GENERATED"} or img.size[0] == 0 or img.get("psx_keep_size"):
        return
    w, h = img.size
    if max(w, h) <= max_px:
        return
    k = max_px / max(w, h)
    img.scale(max(1, round(w * k)), max(1, round(h * k)))
    if img.packed_file is None and img.source == "FILE":
        img.pack()   # keep the downscaled pixels inside the .blend


def set_flat_shading(obj):
    me = obj.data
    if hasattr(me, "shade_flat"):
        me.shade_flat()
    else:
        for poly in me.polygons:
            poly.use_smooth = False


# ----------------------------------------------------------------------------
# Vertex wobble (+ affine UV attribute) via Geometry Nodes
# ----------------------------------------------------------------------------

def _gn_group():
    """Build (or rebuild) the PSX_Wobble node group.

    Inputs: Mode Screen (bool), Snap Pixels, Resolution X/Y, World Grid,
            Enable (bool), UV Map (string).
    Screen mode: P_ndc = project(P, Proj @ inv(Cam) @ Self); round xy to the
    pixel grid; unproject with the inverse. Points behind the camera are left.
    Also stores psx_uvw = (u*w, v*w, w) per face corner (w = view depth) so the
    shader can divide back and get affine (screen-linear) UVs.
    """
    old = bpy.data.node_groups.get(WOBBLE_GROUP)
    if old:
        bpy.data.node_groups.remove(old)
    g = bpy.data.node_groups.new(WOBBLE_GROUP, "GeometryNodeTree")
    I = g.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    def inp(name, typ, default=None, mn=None, mx=None):
        sock = I.new_socket(name, in_out="INPUT", socket_type=typ)
        if default is not None:
            sock.default_value = default
        if mn is not None:
            sock.min_value = mn
        if mx is not None:
            sock.max_value = mx
        return sock
    inp("Enable", "NodeSocketBool", True)
    inp("Screen Space", "NodeSocketBool", True)
    inp("Snap Pixels", "NodeSocketFloat", 2.0, 0.01, 64.0)
    inp("Resolution X", "NodeSocketFloat", 480.0, 1.0, 8192.0)
    inp("Resolution Y", "NodeSocketFloat", 270.0, 1.0, 8192.0)
    inp("World Grid", "NodeSocketFloat", 0.02, 0.0001, 10.0)
    inp("UV Map", "NodeSocketString", "UVMap")

    N, L = g.nodes, g.links
    gi = N.new("NodeGroupInput"); gi.location = (-1600, 0)
    go = N.new("NodeGroupOutput"); go.location = (1400, 0)

    def node(t, x, y, **props):
        n = N.new(t); n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def math(op, a, b=None, x=0, y=0):
        n = node("ShaderNodeMath", x, y, operation=op)
        _feed(L, n.inputs[0], a)
        if b is not None:
            _feed(L, n.inputs[1], b)
        return n.outputs[0]

    # Matrices: full = Proj @ inv(CamWorld) @ SelfWorld
    cam = node("GeometryNodeInputActiveCamera", -1400, 400)
    cam_info = node("GeometryNodeObjectInfo", -1200, 400)
    cam_info.transform_space = "ORIGINAL"
    L.new(cam.outputs[0], cam_info.inputs["Object"])
    cinfo = node("GeometryNodeCameraInfo", -1200, 650)
    L.new(cam.outputs[0], cinfo.inputs["Camera"])
    self_obj = node("GeometryNodeSelfObject", -1400, 150)
    self_info = node("GeometryNodeObjectInfo", -1200, 150)
    self_info.transform_space = "ORIGINAL"
    L.new(self_obj.outputs[0], self_info.inputs["Object"])
    inv_cam = node("FunctionNodeInvertMatrix", -1000, 400)
    L.new(cam_info.outputs["Transform"], inv_cam.inputs[0])
    view_obj = node("FunctionNodeMatrixMultiply", -800, 300)   # inv(Cam) @ Self
    L.new(inv_cam.outputs[0], view_obj.inputs[0])
    L.new(self_info.outputs["Transform"], view_obj.inputs[1])
    full = node("FunctionNodeMatrixMultiply", -600, 450)        # Proj @ (...)
    L.new(cinfo.outputs["Projection Matrix"], full.inputs[0])
    L.new(view_obj.outputs[0], full.inputs[1])
    inv_full = node("FunctionNodeInvertMatrix", -400, 450)
    L.new(full.outputs[0], inv_full.inputs[0])

    pos = node("GeometryNodeInputPosition", -1000, -100)

    # Camera-space position (for depth and the in-front test)
    vpos = node("FunctionNodeTransformPoint", -600, 100)
    L.new(pos.outputs[0], vpos.inputs[0]); L.new(view_obj.outputs[0], vpos.inputs[1])
    vsep = node("ShaderNodeSeparateXYZ", -400, 100)
    L.new(vpos.outputs[0], vsep.inputs[0])
    depth = math("MULTIPLY", vsep.outputs["Z"], -1.0, -200, 100)       # w > 0 in front
    in_front = math("GREATER_THAN", depth, 0.05, 0, 100)

    # --- screen-space snap
    ndc = node("FunctionNodeProjectPoint", -400, -100)
    L.new(pos.outputs[0], ndc.inputs[0]); L.new(full.outputs[0], ndc.inputs[1])
    nsep = node("ShaderNodeSeparateXYZ", -200, -100)
    L.new(ndc.outputs[0], nsep.inputs[0])
    # half-res / snap px = grid cells per NDC unit
    hx = math("DIVIDE", (gi, "Resolution X"), 2.0, -200, -350)
    hy = math("DIVIDE", (gi, "Resolution Y"), 2.0, -200, -450)
    kx = math("DIVIDE", hx, (gi, "Snap Pixels"), 0, -350)
    ky = math("DIVIDE", hy, (gi, "Snap Pixels"), 0, -450)
    sx = math("DIVIDE", math("ROUND", math("MULTIPLY", nsep.outputs["X"], kx, 0, -150), None, 200, -150), kx, 400, -150)
    sy = math("DIVIDE", math("ROUND", math("MULTIPLY", nsep.outputs["Y"], ky, 0, -250), None, 200, -250), ky, 400, -250)
    ncomb = node("ShaderNodeCombineXYZ", 600, -200)
    _feed(L, ncomb.inputs[0], sx); _feed(L, ncomb.inputs[1], sy)
    L.new(nsep.outputs["Z"], ncomb.inputs[2])
    unproj = node("FunctionNodeProjectPoint", 800, -200)
    L.new(ncomb.outputs[0], unproj.inputs[0]); L.new(inv_full.outputs[0], unproj.inputs[1])

    # --- world-space snap
    wsnap = node("ShaderNodeVectorMath", 600, -450, operation="SNAP")
    L.new(pos.outputs[0], wsnap.inputs[0])
    gvec = node("ShaderNodeCombineXYZ", 400, -500)
    for i in range(3):
        L.new(gi.outputs["World Grid"], gvec.inputs[i])
    L.new(gvec.outputs[0], wsnap.inputs[1])

    sw = node("GeometryNodeSwitch", 1000, -300, input_type="VECTOR")
    L.new(gi.outputs["Screen Space"], sw.inputs["Switch"])
    L.new(wsnap.outputs[0], sw.inputs["False"])
    L.new(unproj.outputs[0], sw.inputs["True"])

    # selection: enabled AND (world mode OR in front of camera)
    not_screen = node("FunctionNodeBooleanMath", 800, 100, operation="NOT")
    L.new(gi.outputs["Screen Space"], not_screen.inputs[0])
    ok = node("FunctionNodeBooleanMath", 1000, 100, operation="OR")
    L.new(not_screen.outputs[0], ok.inputs[0]); _feed(L, ok.inputs[1], in_front)
    sel = node("FunctionNodeBooleanMath", 1150, 100, operation="AND")
    L.new(gi.outputs["Enable"], sel.inputs[0]); L.new(ok.outputs[0], sel.inputs[1])

    # --- affine UV attribute: (u*w, v*w, w) on face corners, before snapping
    uv = node("GeometryNodeInputNamedAttribute", -200, -700, data_type="FLOAT_VECTOR")
    L.new(gi.outputs["UV Map"], uv.inputs["Name"])
    usep = node("ShaderNodeSeparateXYZ", 0, -700)
    L.new(uv.outputs["Attribute"], usep.inputs[0])
    uw = math("MULTIPLY", usep.outputs["X"], depth, 200, -650)
    vw = math("MULTIPLY", usep.outputs["Y"], depth, 200, -750)
    uvw = node("ShaderNodeCombineXYZ", 400, -700)
    _feed(L, uvw.inputs[0], uw); _feed(L, uvw.inputs[1], vw); _feed(L, uvw.inputs[2], depth)
    store = node("GeometryNodeStoreNamedAttribute", 600, 0, data_type="FLOAT_VECTOR", domain="CORNER")
    store.inputs["Name"].default_value = UVW_ATTR
    L.new(gi.outputs["Geometry"], store.inputs["Geometry"])
    L.new(uvw.outputs[0], store.inputs["Value"])

    setp = node("GeometryNodeSetPosition", 1250, 0)
    L.new(store.outputs[0], setp.inputs["Geometry"])
    L.new(sel.outputs[0], setp.inputs["Selection"])
    L.new(sw.outputs[0], setp.inputs["Position"])
    L.new(setp.outputs[0], go.inputs[0])
    return g


def _feed(links, socket, src):
    """Connect src (socket, (node, output name), or a constant) into socket."""
    if isinstance(src, tuple):
        n, name = src
        links.new(n.outputs[name], socket)
    elif isinstance(src, (int, float)):
        socket.default_value = src
    else:
        links.new(src, socket)


def add_wobble(obj, s: PSXSettings, group=None):
    """Add/refresh the PSX_Wobble modifier as the LAST modifier of obj."""
    group = group or bpy.data.node_groups.get(WOBBLE_GROUP) or _gn_group()
    mod = obj.modifiers.get(WOBBLE_MOD)
    if mod is None:
        mod = obj.modifiers.new(WOBBLE_MOD, "NODES")
    mod.node_group = group
    if obj.modifiers[-1] != mod:   # keep it after Armature etc.
        _move_last(obj, mod)
    if hasattr(mod, "use_pin_to_last"):
        mod.use_pin_to_last = True
    uv_name = obj.data.uv_layers.active.name if obj.data.uv_layers.active else "UVMap"
    vals = {
        "Enable": s.wobble,
        "Screen Space": s.wobble_mode.upper() == "SCREEN",
        "Snap Pixels": float(s.wobble_px),
        "Resolution X": float(s.width),
        "Resolution Y": float(s.height),
        "World Grid": float(s.wobble_world_grid),
        "UV Map": uv_name,
    }
    for name, v in vals.items():
        set_gn_input(mod, name, v)
    obj.update_tag()
    return mod


def set_gn_input(mod, name, value):
    """Set a Geometry Nodes modifier input by its interface name.

    Blender >= 5.2 exposes inputs as mod.properties.inputs.<identifier>.value;
    older versions stored them as ID properties (mod[identifier]).
    """
    for item in mod.node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name:
            if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
                getattr(mod.properties.inputs, item.identifier).value = value
            else:
                mod[item.identifier] = value
            return
    raise KeyError(f"{mod.node_group.name} has no input {name!r}")


def _move_last(obj, mod):
    idx = list(obj.modifiers).index(mod)
    obj.modifiers.move(idx, len(obj.modifiers) - 1)


# ----------------------------------------------------------------------------
# Affine texture mapping in materials
# ----------------------------------------------------------------------------

AFFINE_NODE = "PSX_AffineUV"


def _affine_group():
    g = bpy.data.node_groups.get(AFFINE_NODE)
    if g:
        return g
    g = bpy.data.node_groups.new(AFFINE_NODE, "ShaderNodeTree")
    I = g.interface
    s_in = I.new_socket("UV", in_out="INPUT", socket_type="NodeSocketVector")
    st = I.new_socket("Strength", in_out="INPUT", socket_type="NodeSocketFloat")
    st.default_value, st.min_value, st.max_value = 1.0, 0.0, 1.0
    I.new_socket("Vector", in_out="OUTPUT", socket_type="NodeSocketVector")
    N, L = g.nodes, g.links
    gi = N.new("NodeGroupInput"); gi.location = (-800, 0)
    go = N.new("NodeGroupOutput"); go.location = (600, 0)
    attr = N.new("ShaderNodeAttribute"); attr.location = (-800, -200)
    attr.attribute_type = "GEOMETRY"; attr.attribute_name = UVW_ATTR
    sep = N.new("ShaderNodeSeparateXYZ"); sep.location = (-600, -200)
    L.new(attr.outputs["Vector"], sep.inputs[0])
    du = N.new("ShaderNodeMath"); du.operation = "DIVIDE"; du.location = (-400, -150)
    dv = N.new("ShaderNodeMath"); dv.operation = "DIVIDE"; dv.location = (-400, -300)
    L.new(sep.outputs["X"], du.inputs[0]); L.new(sep.outputs["Z"], du.inputs[1])
    L.new(sep.outputs["Y"], dv.inputs[0]); L.new(sep.outputs["Z"], dv.inputs[1])
    comb = N.new("ShaderNodeCombineXYZ"); comb.location = (-200, -200)
    L.new(du.outputs[0], comb.inputs[0]); L.new(dv.outputs[0], comb.inputs[1])
    # Fall back to the normal UV where the attribute is missing (w = 0)
    has = N.new("ShaderNodeMath"); has.operation = "GREATER_THAN"; has.location = (-200, 100)
    L.new(sep.outputs["Z"], has.inputs[0]); has.inputs[1].default_value = 0.0
    fac = N.new("ShaderNodeMath"); fac.operation = "MULTIPLY"; fac.location = (0, 100)
    L.new(has.outputs[0], fac.inputs[0]); L.new(gi.outputs["Strength"], fac.inputs[1])
    mix = N.new("ShaderNodeMix"); mix.data_type = "VECTOR"; mix.location = (300, 0)
    L.new(fac.outputs[0], mix.inputs[0])
    L.new(gi.outputs["UV"], mix.inputs[4])      # A (vector)
    L.new(comb.outputs[0], mix.inputs[5])       # B (vector)
    L.new(mix.outputs[1], go.inputs[0])
    return g


def make_affine(mat, strength=1.0):
    """Route the UVs of every image texture in mat through PSX_AffineUV.

    Handles: unlinked vector input (implicit UV), UV Map / Texture Coordinate
    UV outputs, and Mapping nodes (the Mapping's input gets patched).
    Non-UV coordinates (Generated, Object, ...) are left alone.
    """
    if not mat or not mat.node_tree:
        return 0
    nt = mat.node_tree
    grp = _affine_group()
    patched = 0
    for tex in [n for n in nt.nodes if n.type == "TEX_IMAGE"]:
        target = tex.inputs["Vector"]
        # walk through a Mapping node
        if target.is_linked and target.links[0].from_node.type == "MAPPING":
            target = target.links[0].from_node.inputs["Vector"]
        src = None
        if target.is_linked:
            ln = target.links[0]
            if ln.from_node.type == "GROUP" and ln.from_node.node_tree == grp:
                ln.from_node.inputs["Strength"].default_value = strength
                patched += 1
                continue
            if ln.from_node.type == "UVMAP" or (ln.from_node.type == "TEX_COORD" and ln.from_socket.name == "UV"):
                src = ln.from_socket
            else:
                continue
        else:
            uvn = nt.nodes.new("ShaderNodeTexCoord")
            uvn.location = (tex.location.x - 500, tex.location.y)
            src = uvn.outputs["UV"]
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = grp
        g.name = g.label = AFFINE_NODE
        g.location = (tex.location.x - 250, tex.location.y - 60)
        g.inputs["Strength"].default_value = strength
        nt.links.new(src, g.inputs["UV"])
        nt.links.new(g.outputs["Vector"], target)
        patched += 1
    return patched


# ----------------------------------------------------------------------------
# Compositor: fog + PS1 dither / 15-bit colour
# ----------------------------------------------------------------------------

def setup_compositor(scene, s: PSXSettings):
    """Fog (linear) -> sRGB -> PS1 ordered dither + quantise -> linear -> out.

    PS1 dither table (8-bit units, added before truncating to 5 bits):
        -4  0 -3  1
         2 -2  3 -1
        -3  1 -4  0
         3 -1  2 -2
    which equals floor(Bayer4/2) - 4 = 4*(x0^y0) + 2*y0 + (x1^y1) - 4,
    with x0/x1 the low two bits of the pixel x coordinate (same for y).
    """
    for vl in scene.view_layers:
        vl.use_pass_mist = s.fog
    old = bpy.data.node_groups.get(COMP_GROUP)
    if old:
        bpy.data.node_groups.remove(old)
    g = bpy.data.node_groups.new(COMP_GROUP, "CompositorNodeTree")
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = g
    N, L = g.nodes, g.links

    def node(t, x, y, **props):
        n = N.new(t); n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def math(op, a, b=None, x=0, y=0, clamp=False):
        n = node("ShaderNodeMath", x, y, operation=op)
        n.use_clamp = clamp
        _feed(L, n.inputs[0], a)
        if b is not None:
            _feed(L, n.inputs[1], b)
        return n.outputs[0]

    rl = node("CompositorNodeRLayers", -1800, 0)
    rl.scene = scene
    out = node("NodeGroupOutput", 1800, 0)
    img = rl.outputs["Image"]

    # --- fog in linear space
    if s.fog and "Mist" in rl.outputs:
        fogc = node("CompositorNodeRGB", -1600, -300)
        fogc.outputs[0].default_value = (*_srgb_to_linear(s.fog_color), 1.0)
        fac = math("MULTIPLY", rl.outputs["Mist"], s.fog_strength, -1600, -150, clamp=True)
        mix = node("ShaderNodeMix", -1400, 0, data_type="RGBA", blend_type="MIX")
        mix.clamp_factor = True
        _feed(L, mix.inputs[0], fac)
        L.new(img, mix.inputs[6])               # A (color)
        L.new(fogc.outputs[0], mix.inputs[7])   # B (color)
        img = mix.outputs[2]

    if s.dither:
        to_srgb = node("CompositorNodeConvertColorSpace", -1200, 0)
        to_srgb.from_color_space = "Linear Rec.709"
        to_srgb.to_color_space = "sRGB Encoded Rec.709" if _has_space(to_srgb, "sRGB Encoded Rec.709") else "sRGB"
        L.new(img, to_srgb.inputs[0])

        coords = node("CompositorNodeImageCoordinates", -1200, -500)
        L.new(img, coords.inputs[0])
        csep = node("ShaderNodeSeparateXYZ", -1000, -500)
        L.new(coords.outputs["Pixel"], csep.inputs[0])
        px = math("FLOOR", csep.outputs["X"], None, -800, -450)
        py = math("FLOOR", csep.outputs["Y"], None, -800, -600)

        def bit(v, k, x, y):   # k-th bit of integer v: floor(v / 2^k) mod 2
            return math("FLOORED_MODULO", math("FLOOR", math("DIVIDE", v, float(2 ** k), x, y), None, x + 100, y), 2.0, x + 200, y)

        x0, x1 = bit(px, 0, -600, -400), bit(px, 1, -600, -500)
        y0, y1 = bit(py, 0, -600, -600), bit(py, 1, -600, -700)
        xor0 = math("FLOORED_MODULO", math("ADD", x0, y0, -300, -450), 2.0, -200, -450)
        xor1 = math("FLOORED_MODULO", math("ADD", x1, y1, -300, -650), 2.0, -200, -650)
        d = math("ADD", math("MULTIPLY", xor0, 4.0, -100, -450),
                 math("ADD", math("MULTIPLY", y0, 2.0, -100, -550), xor1, 0, -600), 100, -500)
        d = math("SUBTRACT", d, 4.0, 200, -500)          # -4 .. +3
        levels = 2 ** int(s.color_bits)
        step = 1.0 / levels                               # 0..1 units per level
        # PS1 table is in 8-bit units for 5-bit output (step = 8/255); scale to our step
        d01 = math("MULTIPLY", d, s.dither_strength * step / 8.0, 400, -500)

        sep = node("CompositorNodeSeparateColor", -900, 0)
        L.new(to_srgb.outputs[0], sep.inputs[0])
        comb = node("CompositorNodeCombineColor", 1000, 0)
        for i, ch in enumerate(("Red", "Green", "Blue")):
            # q = clamp(floor((v + d) * levels) / (levels - 1), 0, 1)
            v = math("ADD", sep.outputs[ch], d01, 600, 200 - i * 150)
            v = math("FLOOR", math("MULTIPLY", v, float(levels), 700, 200 - i * 150), None, 800, 200 - i * 150)
            v = math("DIVIDE", v, float(levels - 1), 900, 200 - i * 150, clamp=True)
            _feed(L, comb.inputs[ch], v)
        L.new(sep.outputs["Alpha"], comb.inputs["Alpha"])
        to_lin = node("CompositorNodeConvertColorSpace", 1300, 0)
        to_lin.from_color_space = to_srgb.to_color_space
        to_lin.to_color_space = "Linear Rec.709"
        L.new(comb.outputs[0], to_lin.inputs[0])
        img = to_lin.outputs[0]

    L.new(img, out.inputs[0])
    return g


def _has_space(node, name):
    return name in {i.identifier for i in node.bl_rna.properties["to_color_space"].enum_items}


def _srgb_to_linear(c):
    def f(x):
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return tuple(f(x) for x in c[:3])


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def apply(scene=None, s: PSXSettings | None = None, objects=None):
    """Apply the whole PSX look to scene (default: current scene)."""
    scene = scene or bpy.context.scene
    s = s or PSXSettings()
    setup_render(scene, s)
    setup_world(scene, s)
    setup_textures(s)
    objs = objects if objects is not None else [o for o in scene.objects if o.type == "MESH"]
    group = _gn_group() if objs else None
    for o in objs:
        if s.flat_shading:
            set_flat_shading(o)
        if not o.get("psx_no_wobble"):
            add_wobble(o, s, group)
        if s.affine:
            for slot in o.material_slots:
                make_affine(slot.material, s.affine_strength)
    setup_compositor(scene, s)
    scene["psx_settings"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.__dict__.items() if v is not None}
    return s
