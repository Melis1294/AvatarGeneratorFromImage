"""Run: blender -b -P blender_avatar.py -- params.json out.glb
Realistic-leaning stylized avatar: natural proportions, UV-projected face texture,
Principled BSDF subsurface scattering + micro-roughness variation, photo-blended face,
full coverage hair cap + strand locks, beard variants, and calm idle motion."""
import bpy, sys, json, math, random

args = sys.argv[sys.argv.index("--") + 1:]
P = json.load(open(args[0]))
OUT = args[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def set_sss(bsdf, weight=0.0, scale=0.015, radius=(0.8, 0.35, 0.18)):
    """Set subsurface scattering safely across Blender 4.x / 5.x socket layouts."""
    for name in ("Subsurface Weight", "Subsurface"):
        if name in bsdf.inputs:
            try:
                bsdf.inputs[name].default_value = weight
            except Exception:
                pass
            break
    if "Subsurface Scale" in bsdf.inputs:
        try:
            bsdf.inputs["Subsurface Scale"].default_value = scale
        except Exception:
            pass
    if "Subsurface Radius" in bsdf.inputs:
        try:
            bsdf.inputs["Subsurface Radius"].default_value = radius
        except Exception:
            pass


def add_micro_roughness(nt, bsdf, base_rough=0.55, spread=0.08, noise_scale=85.0):
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = 0.25
    map_r.inputs["From Max"].default_value = 0.75
    map_r.inputs["To Min"].default_value = max(0.04, base_rough - spread)
    map_r.inputs["To Max"].default_value = min(0.98, base_rough + spread)

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])


def material(name, hx, rough=0.7, sss_weight=0.0, sss_scale=0.015, micro_var=0.06, coat=0.0):
    h = hx.lstrip("#")
    r, g, b = [lin(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1)
    bsdf.inputs["Roughness"].default_value = rough
    if "Coat Weight" in bsdf.inputs and coat > 0:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.12
    if sss_weight > 0:
        set_sss(bsdf, weight=sss_weight, scale=sss_scale)
    if micro_var > 0:
        add_micro_roughness(nt, bsdf, base_rough=rough, spread=micro_var)
    return m


def mix_hex(a, b, k):
    a, b = a.lstrip("#"), b.lstrip("#")
    return "#" + "".join("%02x" % int(int(a[i:i + 2], 16) * (1 - k) + int(b[i:i + 2], 16) * k) for i in (0, 2, 4))


def pivot(name, loc, parent=None):
    o = bpy.data.objects.new(name, None)
    scene.collection.objects.link(o)
    o.location = loc
    o.parent = parent
    return o


def mesh(kind, name, loc, scale, mat, parent, rot=None):
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=0.25, major_segments=48, minor_segments=14)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=28)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    o.location = loc
    if rot:
        o.rotation_euler = rot
    o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = True
    o.parent = parent
    return o


def skin_part(name, nodes, edges, parent, mats, classify=None, levels=2, loc=(0, 0, 0), roots=(0,)):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(n[0], n[1], n[2]) for n in nodes], edges, [])
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    sk = ob.modifiers.new("skin", "SKIN")
    sk.use_smooth_shade = True
    try:
        sk.branch_smoothing = 0.85
    except Exception:
        pass
    sub = ob.modifiers.new("sub", "SUBSURF")
    sub.levels = levels
    sub.render_levels = levels
    layer = me.skin_vertices[0].data
    for i, n in enumerate(nodes):
        layer[i].radius = (n[3], n[4])
    for r in roots:
        layer[r].use_root = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = new
    for m in mats:
        new.materials.append(m)
    for poly in new.polygons:
        poly.use_smooth = True
        poly.material_index = classify(poly.center) if classify else 0
    ob.location = loc
    ob.parent = parent
    return ob


clothing_style = P.get("clothing_style", "casual")
cloth_rough = {"casual": 0.82, "formal": 0.65, "sporty": 0.72}.get(clothing_style, 0.8)

skin = material("skin", P["skin"], rough=0.52, sss_weight=0.14, sss_scale=0.015, micro_var=0.07)
hair = material("hair", P["hair"], rough=0.45, sss_weight=0.04, sss_scale=0.008, micro_var=0.08)
shirt = material("shirt", P["shirt"], rough=cloth_rough, micro_var=0.06)
cuff = material("cuff", mix_hex(P["shirt"], "#000000", 0.20), rough=cloth_rough, micro_var=0.05)
pants = material("pants", P["pants"], rough=cloth_rough, micro_var=0.06)
shoe = material("shoe", P.get("shoes", "#e9e7e2"), rough=0.48, micro_var=0.05)
sole = material("sole", "#8d929c", rough=0.72, micro_var=0.04)
frame = material("frame", "#15151a", rough=0.22, coat=0.4)
sunlens = material("sunlens", "#08080c", rough=0.08, coat=0.7)

B = float(P.get("build", 1.0))
H = float(P.get("height", 1.0))
HIP = 0.72

root = pivot("Avatar", (0, 0, 0))
root.scale = (B, B, H)
hips = pivot("hips", (0, 0, HIP), root)
spine = pivot("spine", (0, 0, 0.05), hips)

# ---------------- torso + neck ----------------
torso_nodes = [
    (0, 0, -0.09, 0.165, 0.105),
    (0, 0, 0.11, 0.145, 0.100),
    (0, 0, 0.31, 0.185, 0.115),
    (0, 0, 0.46, 0.195, 0.112),
    (0, 0, 0.52, 0.058, 0.058),
    (0.220, 0, 0.46, 0.068, 0.068),
    (-0.220, 0, 0.46, 0.068, 0.068),
    (0, 0, 0.67, 0.055, 0.055),
]
torso_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (3, 6), (4, 7)]


def cls_torso(c):
    if c.z > 0.52 and abs(c.x) < 0.085:
        return 0
    return 2 if c.z < 0.03 else 1


skin_part("torso", torso_nodes, torso_edges, spine, [skin, shirt, pants], cls_torso)
mesh("torus", "collar", (0, 0, 0.52), (0.065, 0.065, 0.065), cuff, spine)

# ---------------- legs ----------------
for side, sx in (("L", 1), ("R", -1)):
    leg = pivot(f"leg{side}", (0.092 * sx, 0, 0), hips)
    nodes = [
        (0, 0, 0.03, 0.086, 0.090),
        (0, 0.005, -0.33, 0.062, 0.062),
        (0, 0, -0.655, 0.048, 0.048),
        (0, 0.042, -0.660, 0.052, 0.052),
        (0, -0.155, -0.665, 0.052, 0.062),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (2, 4)]

    def cls_leg(c):
        if c.z < -0.705:
            return 2
        return 1 if c.z < -0.600 else 0

    skin_part(f"leg{side}_mesh", nodes, edges, leg, [pants, shoe, sole], cls_leg)
    mesh("torus", "pant_hem", (0, 0, -0.59), (0.060, 0.060, 0.060), material("hem", mix_hex(P["pants"], "#ffffff", 0.15), cloth_rough, micro_var=0.04), leg)

# ---------------- head + adapted UV face texture (no 3D eyeballs) ----------------
head = pivot("head", (0, 0, 0.62), spine)
HS = float(P.get("head_scale", 1.0))
head.scale = (HS, HS, HS)

face_shape = P.get("face_shape", "oval")
jaw_s = float(P.get("jaw_strength", 1.0))
nose_s = float(P.get("nose_size", 1.0))
eye_sp = float(P.get("eye_spacing", 1.0))

shape_x, shape_y, shape_z = {
    "oval": (0.145, 0.165, 0.195),
    "round": (0.155, 0.160, 0.185),
    "square": (0.152, 0.162, 0.192),
    "heart": (0.150, 0.160, 0.195),
}.get(face_shape, (0.145, 0.165, 0.195))

# Note: mesh() applies object scale (shape_x, shape_y, shape_z), so local vertex coordinates
# on the primitive sphere are in the unit range [-1, 1] centered at (0, 0, 0)!
skull = mesh("sphere", "skull", (0, 0, 0.19), (shape_x, shape_y, shape_z), skin, head)
for v in skull.data.vertices:
    tz = max(0.0, -v.co.z)  # v.co.z is in [-1, 1]
    jaw_taper = 0.15 * (2.0 - jaw_s)
    v.co.x *= max(0.55, 1.0 - jaw_taper * (tz ** 1.3))
    v.co.y *= max(0.62, 1.0 - 0.10 * tz)
    if face_shape == "square" and v.co.z < -0.10 and v.co.y < 0:
        v.co.x *= 1.05
    elif face_shape == "heart" and v.co.z < -0.15:
        v.co.x *= 0.90

# Nose comes from the 2D face texture (no separate 3D nose spheres)

# Ears (no separate 3D eyeballs — eyes come directly from the adapted face texture)
for sx in (1, -1):
    mesh("sphere", "ear", (shape_x * 0.99 * sx, 0.005, 0.195), (0.010, 0.020, 0.030), skin, head)

# Face texture: aligned directly to unit-sphere local coordinates [-1, 1] -> [0, 1]
if P.get("face_image"):
    pm = bpy.data.materials.new("face")
    pm.use_nodes = True
    nt = pm.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.52
    set_sss(bsdf, weight=0.14, scale=0.015)
    add_micro_roughness(nt, bsdf, base_rough=0.52, spread=0.07)

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(P["face_image"])
    tex.extension = "CLIP"

    if P.get("face_mask"):
        mask_tex = nt.nodes.new("ShaderNodeTexImage")
        mask_tex.image = bpy.data.images.load(P["face_mask"])
        mask_tex.extension = "CLIP"
        mix_c = nt.nodes.new("ShaderNodeMix")
        mix_c.data_type = "RGBA"
        mix_c.inputs["A"].default_value = (
            lin(int(P["skin"][1:3], 16) / 255),
            lin(int(P["skin"][3:5], 16) / 255),
            lin(int(P["skin"][5:7], 16) / 255),
            1.0,
        )
        nt.links.new(mask_tex.outputs["Color"], mix_c.inputs["Factor"])
        nt.links.new(tex.outputs["Color"], mix_c.inputs["B"])
        nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    skull.data.materials.append(pm)
    uv = skull.data.uv_layers.active or skull.data.uv_layers.new(name="UV")
    for poly in skull.data.polygons:
        is_front_face = (poly.normal.y < -0.15) and (poly.center.y < 0.0)
        poly.material_index = 1 if is_front_face else 0
        for li in poly.loop_indices:
            v = skull.data.vertices[skull.data.loops[li].vertex_index].co
            # v.x and v.z are in [-1, 1] in local skull coordinates!
            # Scale slightly (0.56) so eyes sit naturally at ~45% from center and full face fills the front
            u = 0.5 + v.x * 0.56
            w = 0.5 + v.z * 0.54
            uv.data[li].uv = (u, w)

# Glasses aligned with painted eyes (z ≈ 0.19 + 0.085 * shape_z ≈ 0.207)
g = P.get("glasses", "none")
if g in ("clear", "sun"):
    eye_z = 0.19 + 0.085 * shape_z
    for sx in (1, -1):
        ex = 0.34 * shape_x * sx * eye_sp
        bpy.ops.mesh.primitive_torus_add(major_radius=0.026, minor_radius=0.0023, major_segments=32, minor_segments=8)
        r = bpy.context.active_object
        r.name = "glasses_ring"
        r.location = (ex, -shape_y * 0.96, eye_z)
        r.rotation_euler = (math.pi / 2, 0, 0)
        r.data.materials.append(frame)
        r.parent = head
        if g == "sun":
            mesh("cyl", "lens", (ex, -shape_y * 0.96, eye_z), (0.025, 0.025, 0.0015), sunlens, head, rot=(math.pi / 2, 0, 0))
        mesh("cyl", "temple", (ex + 0.026 * sx, -0.075, eye_z), (0.0018, 0.0018, 0.078), frame, head, rot=(math.pi / 2, 0, 0))
    mesh("cyl", "glasses_bridge", (0, -shape_y * 0.96, eye_z + 0.004), (0.0022, 0.0022, 0.016 * eye_sp), frame, head, rot=(0, math.pi / 2, 0))

# Contour-hugging beard & moustache
beard_style = P.get("beard_style", "full" if P.get("beard") else "none")
if beard_style != "none":
    beard_nodes, beard_edges, beard_roots = [], [], []

    def add_beard_strip(pts, radii):
        base = len(beard_nodes)
        beard_roots.append(base)
        for i, (bx, by, bz) in enumerate(pts):
            rad = radii[min(i, len(radii) - 1)]
            beard_nodes.append((bx, by, bz, rad, rad * 0.55))
            if i:
                beard_edges.append((base + i - 1, base + i))

    thick = 0.005 if beard_style == "stubble" else 0.014

    if beard_style in ("full", "goatee"):
        chin_pts = [
            (-0.055 * jaw_s, -shape_y * 0.72, 0.115),
            (-0.032 * jaw_s, -shape_y * 0.88, 0.072),
            (0.0, -shape_y * 0.92, 0.052),
            (0.032 * jaw_s, -shape_y * 0.88, 0.072),
            (0.055 * jaw_s, -shape_y * 0.72, 0.115),
        ]
        add_beard_strip(chin_pts, [thick * 0.7, thick, thick * 1.1, thick, thick * 0.7])

    if beard_style == "full":
        for sx in (-1, 1):
            cheek_pts = [
                (sx * shape_x * 0.88, -shape_y * 0.35, 0.195),
                (sx * shape_x * 0.86, -shape_y * 0.58, 0.155),
                (sx * 0.065 * jaw_s, -shape_y * 0.74, 0.112),
                (sx * 0.030 * jaw_s, -shape_y * 0.88, 0.068),
            ]
            add_beard_strip(cheek_pts, [thick * 0.85, thick, thick * 0.95, thick * 0.7])

    if beard_style in ("full", "moustache", "goatee"):
        m_thick = thick * 0.65
        m_pts = [
            (-0.028, -shape_y * 0.93, 0.142),
            (-0.012, -shape_y * 0.98, 0.148),
            (0.0, -shape_y * 0.99, 0.146),
            (0.012, -shape_y * 0.98, 0.148),
            (0.028, -shape_y * 0.93, 0.142),
        ]
        add_beard_strip(m_pts, [m_thick * 0.55, m_thick * 0.85, m_thick * 0.9, m_thick * 0.85, m_thick * 0.55])

    if beard_nodes:
        skin_part("beard_mesh", beard_nodes, beard_edges, head, [hair], None, levels=2, roots=beard_roots)

# ---------------- hair: full crown-closing cap + dense overlapping locks ----------------
style = P.get("hair_style", "short")
htex = P.get("hair_texture", "straight")
if style != "bald":
    # Full scalp cap covering the crown completely (no bald spot at top)
    cap = mesh("sphere", "hair_cap", (0, 0.014, 0.215), (shape_x * 1.035, shape_y * 1.035, shape_z * 0.96), hair, head)
    for v in cap.data.vertices:
        # Carve out the front face opening while keeping the crown, sides, and back covered
        if v.co.y < -0.18 and v.co.z < 0.42:
            v.co.y *= 0.72
            v.co.x *= 0.92
        elif v.co.z < -0.22 and v.co.y < 0.25:
            v.co.y *= 0.80

    nodes, edges, roots = [], [], []
    NL = 36
    rng = random.Random(42)
    wave_amp = {"straight": 0.0, "wavy": 0.008, "curly": 0.014, "coily": 0.018}.get(htex, 0.0)
    wave_freq = {"straight": 0.0, "wavy": 8.0, "curly": 16.0, "coily": 24.0}.get(htex, 0.0)

    for k in range(NL):
        th = 2 * math.pi * k / NL
        sx_, sy_ = math.sin(th), -math.cos(th)
        front = max(0.0, -sy_)
        # Front bangs stop cleanly above the brows (~0.92 rad); sides/back go lower
        phi_end = 0.92 + 0.55 * (1.0 - front)
        if style == "long" and sy_ > -0.15:
            phi_end = 1.92
        pts = []
        steps = 7 if style == "long" else 5
        for idx in range(steps):
            f = idx / max(1, steps - 1)
            # Start right at the crown (phi = 0.03) so there is zero gap at the top
            phi = 0.03 + (phi_end - 0.03) * f
            wobble = wave_amp * math.sin(wave_freq * f + th) * min(1.0, f * 2.5)
            x = (shape_x * 1.045) * math.sin(phi) * sx_ + wobble
            y = 0.008 + (shape_y * 1.045) * math.sin(phi) * sy_
            z = 0.195 + (shape_z * 1.045) * math.cos(phi)
            if style == "long" and sy_ > -0.15 and f > 0.55:
                drop = (f - 0.55) * 0.62
                z -= drop
                y += drop * 0.18
            pts.append([x, y, z])
        base = len(nodes)
        roots.append(base)
        for i, (x, y, z) in enumerate(pts):
            # Fuller thickness near crown/mid-shaft, tapered tips
            rr = max(0.007, (0.022 - 0.0022 * i) * rng.uniform(0.92, 1.08))
            nodes.append((x, y, z, rr, rr * 0.85))
            if i:
                edges.append((base + i - 1, base + i))
    skin_part("hair_locks", nodes, edges, head, [hair], None, levels=2, roots=roots)

# ---------------- arms + hands ----------------
arms = {}
for side, sx in (("L", 1), ("R", -1)):
    arm = pivot(f"arm{side}", (0.220 * sx, 0, 0.46), spine)
    nodes = [
        (0, 0, 0.0, 0.062, 0.062),
        (0, 0.005, -0.28, 0.048, 0.048),
        (0, 0.01, -0.55, 0.036, 0.034),
        (0, 0.012, -0.61, 0.040, 0.024),
    ]
    edges = [(0, 1), (1, 2), (2, 3)]
    for i in range(4):
        fx = -0.024 + 0.016 * i
        ln = 0.056 if i in (1, 2) else 0.048
        a = len(nodes)
        nodes.append((fx, 0.012, -0.65, 0.0095, 0.0095))
        nodes.append((fx, 0.016, -0.65 - ln, 0.0082, 0.0082))
        edges += [(3, a), (a, a + 1)]
    a = len(nodes)
    nodes.append((-sx * 0.038, -0.006, -0.595, 0.011, 0.011))
    nodes.append((-sx * 0.048, -0.024, -0.645, 0.0095, 0.0095))
    edges += [(3, a), (a, a + 1)]

    def cls_arm(c):
        return 1 if c.z > -0.545 else 0

    skin_part(f"arm{side}_mesh", nodes, edges, arm, [skin, shirt], cls_arm)
    mesh("torus", "sleeve_cuff", (0, 0.01, -0.535), (0.041, 0.041, 0.041), cuff, arm)
    arm.rotation_euler[1] = -0.12 * sx
    arms[side] = (arm, sx)

# ---------------- subtle idle animation: 4s @30fps ----------------
scene.render.fps = 30
scene.frame_start, scene.frame_end = 0, 120
T = 120.0


def s(f, mult=1, ph=0):
    return math.sin(2 * math.pi * mult * f / T + ph)


for f in range(0, 121, 10):
    breath = s(f)
    spine.scale = (1 + 0.004 * breath, 1 + 0.007 * breath, 1 + 0.008 * breath)
    spine.rotation_euler = (0.006 * breath, 0, 0.012 * s(f))
    hips.location = (0.002 * s(f), 0, HIP + 0.002 * s(f, 2))
    hips.rotation_euler = (0, 0.006 * s(f), 0)
    head.rotation_euler = (0.015 * s(f, 2, 0.5), 0, 0.05 * s(f))
    for side, (arm, sx) in arms.items():
        arm.rotation_euler = (0.02 * s(f, 1, 0.6 * sx), -0.12 * sx + 0.01 * breath * sx, 0)
        arm.keyframe_insert("rotation_euler", frame=f)
    for o, paths in ((spine, ("scale", "rotation_euler")), (hips, ("location", "rotation_euler")),
                     (head, ("rotation_euler",))):
        for p in paths:
            o.keyframe_insert(p, frame=f)

kw = dict(filepath=OUT, export_format="GLB", export_animations=True)
try:
    bpy.ops.export_scene.gltf(export_animation_mode="ACTIVE_ACTIONS", **kw)
except TypeError:
    bpy.ops.export_scene.gltf(**kw)
print("EXPORTED", OUT)