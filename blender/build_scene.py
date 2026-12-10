"""Photoreal robot cell for the camera end-of-line station (Blender 4.5, Cycles).

    blender -b -P blender/build_scene.py -- still            # hero stills  -> blender/out/still_*.png
    blender -b -P blender/build_scene.py -- anim  [step]     # cell film    -> blender/out/cell.mp4
    blender -b -P blender/build_scene.py -- camviews         # what the module sees (pinhole, undistorted)

The UR5e is the official MuJoCo Menagerie model (meshes, colours); every body follows the per-frame
transforms computed by blender/cell_plan.py, so the film, the camera views and the station plan agree.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ASSETS = HERE / "assets"
PLAN = json.loads((OUT / "plan.json").read_text())
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["still"]
MODE = ARGS[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
TABLE_H = PLAN["table_h"]


# ---------------------------------------------------------------- materials
def mat(name, color, rough=0.5, metal=0.0, coat=0.0, alpha=1.0, transmission=0.0, emission=None, strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Transmission Weight"].default_value = transmission
    if alpha < 1:
        p.inputs["Alpha"].default_value = alpha
    if emission:
        p.inputs["Emission Color"].default_value = (*emission, 1)
        p.inputs["Emission Strength"].default_value = strength
    return m


def noisy(m, scale=80.0, amount=0.15):
    """Break perfect CG surfaces: roughness varies with a fine noise."""
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    r = nt.nodes.new("ShaderNodeMapRange")
    base = p.inputs["Roughness"].default_value
    r.inputs["To Min"].default_value = max(0.0, base - amount)
    r.inputs["To Max"].default_value = min(1.0, base + amount)
    nt.links.new(n.outputs["Fac"], r.inputs["Value"])
    nt.links.new(r.outputs["Result"], p.inputs["Roughness"])
    return m


lin = lambda c: tuple(x ** 2.2 for x in c)   # Menagerie rgba is display-referred
M = {
    "black": mat("ur_black", (0.025, 0.025, 0.026), 0.42, coat=0.2),
    "jointgray": mat("ur_jointgray", lin((0.278, 0.278, 0.278)), 0.38, 0.2),
    "linkgray": noisy(mat("ur_linkgray", lin((0.80, 0.80, 0.80)), 0.32, 0.65), 120, 0.08),
    "urblue": mat("ur_blue", lin((0.49, 0.678, 0.80)), 0.35, coat=0.3),
    "alu": noisy(mat("alu_anodised", (0.62, 0.63, 0.64), 0.38, 1.0), 200, 0.1),
    "alu_dark": noisy(mat("alu_black", (0.03, 0.03, 0.035), 0.45, 0.9), 200, 0.08),
    "steel": mat("steel_powder", (0.10, 0.11, 0.12), 0.55, 0.2),
    "top": noisy(mat("bench_top_esd", (0.13, 0.16, 0.19), 0.7), 40, 0.1),
    "floor": noisy(mat("floor_epoxy", (0.20, 0.21, 0.22), 0.35, coat=0.4), 6, 0.2),
    "pc": mat("polycarbonate", (0.85, 0.9, 0.92), 0.18, transmission=1.0),
    "pa12": noisy(mat("printed_pa12", (0.022, 0.022, 0.024), 0.72), 900, 0.12),
    "pcb": mat("pcb_soldermask", (0.012, 0.03, 0.018), 0.3, coat=0.6),
    "chip": mat("chip", (0.02, 0.02, 0.02), 0.35),
    "gold": mat("gold", (1.0, 0.77, 0.34), 0.25, 1.0),
    "lens_body": mat("lens_body", (0.012, 0.012, 0.013), 0.35, 0.3),
    "glass": mat("lens_glass", (0.6, 0.75, 0.9), 0.0, transmission=1.0, coat=1.0),
    "fpc": mat("fpc_polyimide", (0.55, 0.25, 0.03), 0.35, coat=0.5),
    "led": mat("led_panel", (1, 1, 1), 0.5, emission=(1.0, 0.98, 0.94), strength=9.0),
    "yellow": mat("safety_yellow", (0.9, 0.7, 0.02), 0.5),
    "rubber": mat("rubber", (0.02, 0.02, 0.02), 0.9),
}


def mesh_guard_mat(sx, sy, pitch=0.05):
    """Black welded-mesh guard (50 mm cells, ~4 mm wire): tiled alpha texture on the plane's UVs."""
    m = bpy.data.materials.new("guard_mesh")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.01, 0.01, 0.011, 1)
    p.inputs["Roughness"].default_value = 0.6
    p.inputs["Metallic"].default_value = 0.2
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (sx / pitch, sy / pitch, 1)
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(str(OUT / "mesh_tile.png"))
    tx.extension = "REPEAT"
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Alpha"], p.inputs["Alpha"])
    return m


def box(name, size, loc, material, rot=(0, 0, 0), parent=None, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = 3
    o.data.materials.append(material)
    if parent:
        o.parent = parent
    return o


def cyl(name, r, h, loc, material, rot=(0, 0, 0), parent=None, verts=48, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=loc, rotation=rot, vertices=verts)
    o = bpy.context.object
    o.name = name
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = 2
    bpy.ops.object.shade_smooth()
    o.data.materials.append(material)
    if parent:
        o.parent = parent
    return o


# ---------------------------------------------------------------- the UR5e (official meshes)
MESHES = {
    "base": [("base_0", "black"), ("base_1", "jointgray")],
    "shoulder_link": [("shoulder_0", "urblue"), ("shoulder_1", "black"), ("shoulder_2", "jointgray")],
    "upper_arm_link": [("upperarm_0", "linkgray"), ("upperarm_1", "black"), ("upperarm_2", "jointgray"), ("upperarm_3", "urblue")],
    "forearm_link": [("forearm_0", "urblue"), ("forearm_1", "linkgray"), ("forearm_2", "black"), ("forearm_3", "jointgray")],
    "wrist_1_link": [("wrist1_0", "black"), ("wrist1_1", "urblue"), ("wrist1_2", "jointgray")],
    "wrist_2_link": [("wrist2_0", "black"), ("wrist2_1", "urblue"), ("wrist2_2", "jointgray")],
    "wrist_3_link": [("wrist3", "linkgray")],
}
EMPTIES = {}
for body in PLAN["bodies"]:
    e = bpy.data.objects.new(body, None)
    e.empty_display_size = 0.05
    scene.collection.objects.link(e)
    e.rotation_mode = "QUATERNION"
    EMPTIES[body] = e
    for mesh, m in MESHES.get(body, []):
        bpy.ops.wm.obj_import(filepath=str(ASSETS / "ur5e" / f"{mesh}.obj"), forward_axis="Y", up_axis="Z")
        o = bpy.context.selected_objects[0]
        o.name = f"ur5e_{mesh}"
        o.data.materials.clear()
        o.data.materials.append(M[m])
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
        o.parent = e


# ---------------------------------------------------------------- tool: flange adapter, printed nest, camera module
fl = EMPTIES["flange"]
cyl("iso9409_adapter", 0.0315, 0.010, (0, 0, 0.005), M["alu"], parent=fl, bevel=0.0008)
cyl("nest_column", 0.022, 0.050, (0, 0, 0.035), M["pa12"], parent=fl, bevel=0.002)
box("nest_cradle", (0.056, 0.056, 0.012), (0, 0, 0.066), M["pa12"], parent=fl, bevel=0.002)
for sx in (-1, 1):
    box(f"nest_wall_{sx}", (0.006, 0.056, 0.016), (sx * 0.025, 0, 0.078), M["pa12"], parent=fl, bevel=0.001)
    box(f"pusher_{sx}", (0.004, 0.018, 0.008), (sx * 0.0215, 0, 0.081), M["yellow"], parent=fl, bevel=0.0006)
# module: 38 x 38 mm board, M12 lens holder and lens, IMU next to the sensor; optical centre 92 mm from the flange
box("module_pcb", (0.038, 0.038, 0.0016), (0, 0, 0.0752), M["pcb"], parent=fl, bevel=0.0004)
box("imu_chip", (0.003, 0.003, 0.0009), (0.011, -0.004, 0.0765), M["chip"], parent=fl)
box("fpc_connector", (0.016, 0.005, 0.0022), (0, -0.015, 0.0771), (M["chip"]), parent=fl)
box("fpc", (0.012, 0.0002, 0.06), (0, -0.0185, 0.048), M["fpc"], parent=fl)
for i, (x, y) in enumerate([(-0.016, -0.016), (0.016, -0.016), (-0.016, 0.016), (0.016, 0.016)]):
    cyl(f"pad_{i}", 0.0018, 0.0002, (x, y, 0.0761), M["gold"], parent=fl, verts=16)
box("lens_holder", (0.016, 0.016, 0.009), (0, 0, 0.0805), M["lens_body"], parent=fl, bevel=0.0006)
cyl("lens_barrel", 0.0072, 0.010, (0, 0, 0.087), M["lens_body"], parent=fl, bevel=0.0004)
cyl("lens_ring", 0.0076, 0.0012, (0, 0, 0.0855), M["gold"], parent=fl)
cyl("lens_front", 0.0045, 0.0006, (0, 0, 0.0921), M["glass"], parent=fl)
for i in range(4):
    a = i * math.pi / 2 + math.pi / 4
    cyl(f"screw_{i}", 0.0012, 0.002, (0.0145 * math.cos(a), 0.0145 * math.sin(a), 0.0772), M["steel"], parent=fl, verts=12)


# ---------------------------------------------------------------- bench, target, cell
X0, X1, Y0, Y1 = -0.62, 0.62, -0.42, 1.24
box("bench_top", (X1 - X0, Y1 - Y0, 0.03), ((X0 + X1) / 2, (Y0 + Y1) / 2, TABLE_H - 0.015), M["top"], bevel=0.003)
for x in (X0 + 0.04, X1 - 0.04):
    for y in (Y0 + 0.04, Y1 - 0.04):
        box("leg", (0.06, 0.06, TABLE_H - 0.03), (x, y, (TABLE_H - 0.03) / 2), M["steel"], bevel=0.002)
        cyl("foot", 0.035, 0.02, (x, y, 0.01), M["rubber"])
box("bench_rail_front", (X1 - X0 - 0.1, 0.04, 0.08), ((X0 + X1) / 2, Y0 + 0.04, TABLE_H - 0.07), M["steel"])
box("bench_rail_back", (X1 - X0 - 0.1, 0.04, 0.08), ((X0 + X1) / 2, Y1 - 0.04, TABLE_H - 0.07), M["steel"])
box("bench_shelf", (X1 - X0 - 0.1, Y1 - Y0 - 0.1, 0.02), ((X0 + X1) / 2, (Y0 + Y1) / 2, 0.18), M["steel"])
cyl("robot_plate", 0.11, 0.015, (0, 0, TABLE_H + 0.0075), M["alu"], bevel=0.001)
# ESD tray with the lot waiting: 4 x 5 modules, two pockets already empty
tray = box("esd_tray", (0.30, 0.25, 0.018), (-0.36, 0.05, TABLE_H + 0.009), M["chip"], bevel=0.002)
for i in range(4):
    for j in range(5):
        x, y = -0.36 + (j - 2) * 0.056, 0.05 + (i - 1.5) * 0.056
        box(f"pocket_{i}{j}", (0.044, 0.044, 0.004), (x, y, TABLE_H + 0.017), M["rubber"])
        if i * 5 + j < 2:
            continue
        box(f"m_pcb_{i}{j}", (0.038, 0.038, 0.0016), (x, y, TABLE_H + 0.0198), M["pcb"])
        box(f"m_holder_{i}{j}", (0.016, 0.016, 0.009), (x, y, TABLE_H + 0.0251), M["lens_body"])
        cyl(f"m_lens_{i}{j}", 0.0072, 0.010, (x, y, TABLE_H + 0.0316), M["lens_body"], verts=24)
        cyl(f"m_ring_{i}{j}", 0.0076, 0.0012, (x, y, TABLE_H + 0.030), M["gold"], verts=24)
        cyl(f"m_glass_{i}{j}", 0.0045, 0.0006, (x, y, TABLE_H + 0.0368), M["glass"], verts=24)
        box(f"m_fpc_{i}{j}", (0.012, 0.03, 0.0002), (x, y - 0.03, TABLE_H + 0.0192), M["fpc"])

# target: printed ChArUco on aluminium composite, on a black anodised backplate and post
spec = PLAN["board_spec"]
W = spec["squares_x"] * spec["square_m"] + 2 * spec["margin_m"]
H = spec["squares_y"] * spec["square_m"] + 2 * spec["margin_m"]
Tb = Matrix(PLAN["board"])
centre_b = Vector((spec["squares_x"] * spec["square_m"] / 2, spec["squares_y"] * spec["square_m"] / 2, 0, 1))
c = (Tb @ centre_b).xyz
bpy.ops.mesh.primitive_plane_add(size=1)
tgt = bpy.context.object
tgt.name = "charuco_print"
tgt.scale = (W, H, 1)
bpy.ops.object.transform_apply(scale=True)
# plane in board frame: x right, y down, printed face toward -z_b
tgt.matrix_world = Tb @ Matrix.Translation(centre_b.xyz - Vector((0, 0, 0.0002))) @ Matrix.Rotation(math.pi, 4, "X")
mt = bpy.data.materials.new("charuco_print")
mt.use_nodes = True
tex = mt.node_tree.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(str(OUT / "charuco.png"))
tex.interpolation = "Cubic"
pb = mt.node_tree.nodes["Principled BSDF"]
mt.node_tree.links.new(tex.outputs["Color"], pb.inputs["Base Color"])
pb.inputs["Roughness"].default_value = 0.62      # matte laminate: few reflections
tgt.data.materials.append(mt)
n_b = (Tb.to_3x3() @ Vector((0, 0, 1))).normalized()   # into the board, away from the robot
back = box("target_backplate", (W + 0.03, 0.008, H + 0.03), tuple(c + n_b * 0.005), M["alu_dark"], bevel=0.002)
box("target_post", (0.05, 0.05, c.z - TABLE_H - (H + 0.03) / 2 + 0.02), (c.x, c.y + 0.03, TABLE_H + (c.z - TABLE_H - (H + 0.03) / 2) / 2), M["alu"], bevel=0.002)
box("target_foot", (0.22, 0.16, 0.012), (c.x, c.y + 0.03, TABLE_H + 0.006), M["alu"], bevel=0.002)

# cell: 45 mm aluminium profiles, polycarbonate guards on three sides, LED panel overhead
P = 0.045
HC = 2.15
for x in (X0 - 0.05, X1 + 0.05):
    for y in (Y0 - 0.05, Y1 + 0.05):
        box("post", (P, P, HC), (x, y, HC / 2), M["alu"], bevel=0.003)
for y in (Y0 - 0.05, Y1 + 0.05):
    box("beam_x", (X1 - X0 + 0.1 + P, P, P), ((X0 + X1) / 2, y, HC), M["alu"], bevel=0.003)
for x in (X0 - 0.05, X1 + 0.05):
    box("beam_y", (P, Y1 - Y0 + 0.1, P), (x, (Y0 + Y1) / 2, HC), M["alu"], bevel=0.003)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(x, (Y0 + Y1) / 2, 0.95 + (HC - 0.95) / 2), rotation=(0, math.pi / 2, 0))
    g = bpy.context.object; g.name = "guard_side"; g.scale = (HC - 0.95, Y1 - Y0 + 0.05, 1)
    bpy.ops.object.transform_apply(scale=True)
    g.data.materials.append(mesh_guard_mat(HC - 0.95, Y1 - Y0 + 0.05))
bpy.ops.mesh.primitive_plane_add(size=1, location=((X0 + X1) / 2, Y1 + 0.05, 0.95 + (HC - 0.95) / 2), rotation=(math.pi / 2, 0, 0))
g = bpy.context.object; g.name = "guard_back"; g.scale = (X1 - X0 + 0.05, HC - 0.95, 1)
bpy.ops.object.transform_apply(scale=True)
g.data.materials.append(mesh_guard_mat(X1 - X0 + 0.05, HC - 0.95))
box("led_panel", (0.9, 0.3, 0.02), (0, 0.45, HC - 0.03), M["led"])
box("stack_light_post", (0.02, 0.02, 0.3), (X1 + 0.05, Y0 - 0.05, HC + 0.15), M["alu"])
for i, col in enumerate([(0.05, 0.9, 0.2), (1.0, 0.75, 0.05), (0.9, 0.1, 0.05)]):
    cyl(f"stack_{i}", 0.03, 0.05, (X1 + 0.05, Y0 - 0.05, HC + 0.33 + i * 0.055),
        mat(f"stack_{i}", col, 0.3, emission=col, strength=6.0 if i == 0 else 0.3))

bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
bpy.context.object.data.materials.append(M["floor"])
box("floor_line", (0.08, 6.0, 0.002), (-1.3, 1.0, 0.001), M["yellow"])
box("floor_line2", (5.0, 0.08, 0.002), (0.6, -1.4, 0.001), M["yellow"])


# ---------------------------------------------------------------- light and world
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(str(ASSETS / "hdri" / "aerodynamics_workshop_4k.hdr"))
bg = world.node_tree.nodes["Background"]
bg.inputs["Strength"].default_value = 0.55
world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])


def area(name, loc, rot, size, power, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, "AREA")
    l.shape = "RECTANGLE"
    l.size, l.size_y = size
    l.energy = power
    l.color = color
    o = bpy.data.objects.new(name, l)
    o.location = loc
    o.rotation_euler = rot
    scene.collection.objects.link(o)
    return o


area("led_key", (0, 0.45, HC - 0.06), (0, 0, 0), (0.9, 0.3), 260, (1.0, 0.97, 0.93))
area("fill", (-1.8, -0.6, 2.2), (math.radians(55), 0, math.radians(-60)), (1.5, 1.5), 180, (0.85, 0.9, 1.0))
area("rim", (1.6, 1.8, 2.0), (math.radians(-50), 0, math.radians(140)), (1.0, 1.0), 120, (1.0, 0.92, 0.8))
area("target_soft", (0.0, 0.55, TABLE_H + 1.0), (math.radians(30), 0, 0), (0.6, 0.6), 40)


# ---------------------------------------------------------------- animation from the plan
def set_frame_pose(f):
    f = max(0, min(PLAN["n"] - 1, f))
    for name, Tm in zip(PLAN["bodies"], PLAN["bodies_T"][f]):
        EMPTIES[name].matrix_world = Matrix(Tm)


def frame_handler(sc, *_):
    set_frame_pose(sc.frame_current)


bpy.app.handlers.frame_change_pre.append(frame_handler)


# ---------------------------------------------------------------- render setup
def setup_cycles(samples, w, h):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                break
        except TypeError:
            continue
    for d in prefs.devices:
        d.use = d.type != "CPU"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX" if prefs.compute_device_type == "OPTIX" else "OPENIMAGEDENOISE"
    scene.cycles.use_adaptive_sampling = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = float(__import__("os").environ.get("EXPOSURE", "-1.3"))
    print("cycles device:", prefs.compute_device_type, [d.name for d in prefs.devices if d.use])


def shot_camera(name, loc, target, lens=35, fstop=None, focus=None):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = 36
    o = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(o)
    o.location = loc
    d = Vector(target) - Vector(loc)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = focus or d.length
    return o


def capture_frames():
    return [s for s in PLAN["segments"] if s["type"] == "capture" and "pose_index" in s]


if MODE == "still":
    setup_cycles(256, 1920, 1080)
    caps = capture_frames()
    f = (caps[3]["f0"] + caps[3]["f1"]) // 2
    scene.frame_set(f)
    set_frame_pose(f)
    shots = {
        "wide": shot_camera("cam_wide", (-0.72, -1.05, 1.52), (-0.02, 0.45, 1.1), 24, 9.0),
        "module": shot_camera("cam_module", tuple((Matrix(PLAN["cam"][f]) @ Vector((0.10, -0.05, 0.20, 1))).xyz),
                              tuple((Matrix(PLAN["cam"][f]) @ Vector((0, 0, -0.03, 1))).xyz), 70, 4.0),
        "tray": shot_camera("cam_tray", (-0.20, -0.32, TABLE_H + 0.30), (-0.38, 0.06, TABLE_H + 0.02), 60, 4.0),
        "side": shot_camera("cam_side", (0.35, -1.45, 1.25), (0.0, 0.6, 1.25), 50, 8.0),
    }
    only = ARGS[1:] or list(shots)
    for k in only:
        scene.camera = shots[k]
        scene.render.filepath = str(OUT / f"still_{k}.png")
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "cell.blend"))

elif MODE == "anim":
    step = int(ARGS[1]) if len(ARGS) > 1 else 2
    setup_cycles(int(ARGS[2]) if len(ARGS) > 2 else 48, 1280, 720)
    scene.camera = shot_camera("cam_film", (-0.72, -1.05, 1.52), (-0.02, 0.45, 1.1), 24, 9.0)
    scene.frame_start, scene.frame_end, scene.frame_step = 0, PLAN["n"] - 1, step
    scene.render.fps = PLAN["fps"]
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    (OUT / "film").mkdir(exist_ok=True)
    scene.render.filepath = str(OUT / "film" / "f_")
    bpy.ops.render.render(animation=True)

elif MODE == "camviews":
    # the module's own camera: ideal pinhole with the nominal focal length on a wider canvas;
    # lens distortion and sensor effects are applied afterwards in Python (blender/sensor.py)
    nom = PLAN["nominal"]
    EXT, SS = 1.9, 2                              # canvas: room for the barrel field; 2x supersampling
    w, h = int(nom["width"] * EXT * SS), int(nom["height"] * EXT * SS)
    setup_cycles(int(ARGS[1]) if len(ARGS) > 1 and ARGS[1].isdigit() else 64, w, h)
    scene.view_settings.view_transform = "Standard"   # radiometric: no tone curve, decoded back to linear later
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0              # the lit bench may clip; the target white does not
    scene.cycles.filter_width = 0.7               # Cycles default 1.5 px Blackman-Harris would soften every edge; optics blur comes later
    cd = bpy.data.cameras.new("module_cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36
    cd.lens = nom["fx"] * SS * 36 / w             # fx in canvas pixels = nominal fx x SS
    (OUT / "camviews").mkdir(exist_ok=True)
    (OUT / "camviews" / "canvas.json").write_text(json.dumps({"width": w, "height": h, "fx": nom["fx"] * SS}))
    cd.clip_start = 0.01
    o = bpy.data.objects.new("module_cam", cd)
    scene.collection.objects.link(o)
    scene.camera = o
    flip = Matrix.Rotation(math.pi, 4, "X")       # OpenCV (z forward, y down) -> Blender (-z forward, y up)
    (OUT / "camviews").mkdir(exist_ok=True)
    jobs = []
    for s in PLAN["segments"]:
        if s["type"] == "capture" and "pose_index" in s:
            jobs.append((f"{s['label']}", (s["f0"] + s["f1"]) // 2))
        elif s["type"] == "imu" and "imu" in ARGS:
            for fr in range(s["f0"], s["f1"] + 1):
                jobs.append((f"imu_{fr:05d}", fr))
    for name, fr in jobs:
        scene.frame_set(fr)
        set_frame_pose(fr)
        o.matrix_world = Matrix(PLAN["cam"][fr]) @ flip
        scene.render.filepath = str(OUT / "camviews" / f"{name}.png")
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "BW"
        scene.render.image_settings.color_depth = "16"
        bpy.ops.render.render(write_still=True)
