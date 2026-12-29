#!/usr/bin/env python3
"""Deterministic Space Inspector world generator (Gazebo Fortress, SDF 1.8).

Writes:
  inspector_gazebo/worlds/space_world.sdf
  inspector_gazebo/worlds/damage_manifest.yaml
  inspector_gazebo/models/satellite/{model.sdf,model.config,meshes/,materials/}
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml

PKG = Path(__file__).resolve().parents[1]
T_MIN, T_MAX = 255.0, 410.0          # heat-signature range (K)
T_BUS, T_HULL, T_SUNWING = 295.0, 255.0, 330.0
SUN_DIR = (-0.90, -0.35, -0.25)      # direction the light travels (+X side is lit)
PANEL_RGB = (30, 45, 90)
BUS_RGB = (150, 150, 155)


# ---------------------------------------------------------------- assets
def write_quad(path, size):
    """Textured square in the local YZ plane, normal +X, with UVs."""
    h = size / 2
    path.write_text(
        f"v 0 {-h} {-h}\nv 0 {h} {-h}\nv 0 {h} {h}\nv 0 {-h} {h}\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 1 0 0\n"
        "f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")


def crack_texture(path, rng, base_rgb, px=512):
    img = np.full((px, px, 3), base_rgb[::-1], np.uint8)   # OpenCV is BGR
    start = np.array([px * 0.12, px * rng.uniform(0.35, 0.65)])
    pts = [start]
    for _ in range(14):
        pts.append(np.clip(pts[-1] + [px * 0.055, rng.uniform(-45, 45)], 0, px - 1))
    main = np.array(pts, np.int32)
    cv2.polylines(img, [main], False, (5, 5, 5), 7, cv2.LINE_AA)
    cv2.polylines(img, [main + [0, 5]], False, (215, 215, 215), 2, cv2.LINE_AA)
    for i in (3, 6, 9, 11):                                # side branches
        p = pts[i]
        q = np.clip(p + [rng.uniform(20, 80), rng.choice([-1, 1]) * rng.uniform(40, 110)], 0, px - 1)
        cv2.line(img, p.astype(int).tolist(), q.astype(int).tolist(), (10, 10, 10), 3, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def heat_texture(path, background_k, peak_k, px=256):
    """8-bit grayscale: 0 -> T_MIN, 255 -> T_MAX. Flat-topped hot spot."""
    y, x = np.mgrid[0:px, 0:px]
    r = np.hypot(x - (px - 1) / 2, y - (px - 1) / 2) / px
    weight = np.where(r < 0.08, 1.0, np.exp(-(((r - 0.08) / 0.09) ** 2)))
    temp = background_k + (peak_k - background_k) * weight
    cv2.imwrite(str(path), np.round((temp - T_MIN) / (T_MAX - T_MIN) * 255).astype(np.uint8))


def dent_panel(path, size, thick, depth, radius, n=81):
    """Closed slab, front face at x=+thick/2 pushed inward by a smooth dent."""
    u = np.linspace(-size / 2, size / 2, n)
    yy, zz = np.meshgrid(u, u)
    r = np.hypot(yy, zz)
    dent = np.where(r < radius, depth * np.cos(np.pi * r / (2 * radius)) ** 2, 0.0)
    front = np.c_[(thick / 2 - dent).ravel(), yy.ravel(), zz.ravel()]
    back = np.c_[np.full(n * n, -thick / 2), yy.ravel(), zz.ravel()]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    top = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    faces = [top, top[:, ::-1] + n * n]
    loop = np.r_[idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]]
    nxt = np.roll(loop, -1)
    faces.append(np.c_[loop, loop + n * n, nxt + n * n])
    faces.append(np.c_[loop, nxt + n * n, nxt])
    mesh = trimesh.Trimesh(np.r_[front, back], np.vstack(faces), process=False)
    assert mesh.is_watertight and mesh.volume > 0, "dent mesh is broken"
    mesh.export(path)          # binary STL (flat facet normals)


# ---------------------------------------------------------------- SDF snippets
def thermal(temp):
    return f"""
        <plugin filename="ignition-gazebo-thermal-system" name="ignition::gazebo::systems::Thermal">
          <temperature>{temp}</temperature>
        </plugin>"""


def material(rgb):
    c = " ".join(f"{v / 255:.3f}" for v in rgb) + " 1"
    return f"<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0.3 0.3 0.3 1</specular></material>"


def visual(name, pose, geom, mat, plugin):
    return f"""
      <visual name="{name}">
        <pose>{pose}</pose>
        <geometry>{geom}</geometry>
        {mat}{plugin}
      </visual>"""


def box(name, pose, size, rgb, temp):
    geom = f"<box><size>{size}</size></box>"
    col = f"""
      <collision name="{name}_col"><pose>{pose}</pose><geometry>{geom}</geometry></collision>"""
    return col + visual(name, pose, geom, material(rgb), thermal(temp))


def mesh(uri):
    return f"<mesh><uri>{uri}</uri></mesh>"


def textured(tex):
    return ("<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>"
            f"<pbr><metal><albedo_map>{tex}</albedo_map><metalness>0.1</metalness>"
            "<roughness>0.6</roughness></metal></pbr></material>")


def heat_plugin(tex):
    return f"""
        <plugin filename="ignition-gazebo-thermal-system" name="ignition::gazebo::systems::Thermal">
          <heat_signature>{tex}</heat_signature>
          <min_temp>{T_MIN}</min_temp>
          <max_temp>{T_MAX}</max_temp>
        </plugin>"""


# ---------------------------------------------------------------- build
def build(seed, out):
    rng = np.random.default_rng(seed)
    sat = out / "models" / "satellite"
    meshes, tex = sat / "meshes", sat / "materials" / "textures"
    worlds = out / "worlds"
    for d in (meshes, tex, worlds):
        d.mkdir(parents=True, exist_ok=True)

    def jit(a):
        return round(float(rng.uniform(-a, a)), 3)

    parts, manifest = [], []

    # Structure. Bus 1.6 m cube; wings span y = +/-(1.0 .. 3.4).
    parts.append(box("bus", "0 0 0 0 0 0", "1.6 1.6 1.6", BUS_RGB, T_BUS))
    for side, sgn in (("left", -1), ("right", 1)):
        parts.append(box(f"truss_{side}", f"0 {sgn * 0.9} 0 0 0 0", "0.08 0.2 0.08", (90, 90, 90), T_HULL))
        parts.append(box(f"wing_{side}", f"0 {sgn * 2.2} 0 0 0 0", "0.04 2.4 1.2", PANEL_RGB, T_SUNWING))
        # Thin skin on the shadow face: 268 K behind, 330 K sunlit core.
        parts.append(box(f"wing_{side}_back", f"-0.0225 {sgn * 2.2} 0 0 0 0", "0.005 2.4 1.2", PANEL_RGB, 268.0))
    parts.append(visual("dish", "0 0 0.83 0 0 0",
                        "<cylinder><radius>0.45</radius><length>0.06</length></cylinder>",
                        material((200, 200, 205)), thermal(295.0)))

    # DMG-03: dent panel on the sunlit bus face.
    d_size, d_thick, d_depth, d_rad = 0.8, 0.05, 0.035, 0.16
    dent_panel(meshes / "dent_panel.stl", d_size, d_thick, d_depth, d_rad)
    dy, dz = jit(0.15), jit(0.15)
    dx = 0.8 + d_thick / 2
    parts.append(visual("dent_panel", f"{dx} {dy} {dz} 0 0 0", mesh("meshes/dent_panel.stl"),
                        material((175, 175, 180)), thermal(T_BUS)))
    parts.append(f"""
      <collision name="dent_panel_col"><pose>{dx} {dy} {dz} 0 0 0</pose>
        <geometry><box><size>{d_thick} {d_size} {d_size}</size></box></geometry></collision>""")

    def add(did, kind, xyz, face, size, temp, panel):
        manifest.append({
            "id": did, "type": kind, "panel_id": panel,
            "xyz": [round(float(v), 4) for v in xyz],
            "normal": [float(face), 0.0, 0.0],
            "size_m": size, "temperature_k": temp,
            "sunlit": bool(face > 0),
        })

    # Defect patches sit 3 mm proud of their surface; face = +1 (+X) or -1 (-X).
    def patch(did, kind, panel, surf_x, face, y, z, size, temp, base_k, rgb):
        x = surf_x + face * 0.003
        write_quad(meshes / f"{did}.obj", size)
        pose = f"{x} {y} {z} 0 0 {0 if face > 0 else 3.14159265}"
        albedo = tex / f"{did}_albedo.png"
        if kind == "crack":
            crack_texture(albedo, rng, rgb)
            plugin = thermal(base_k)
        else:
            img = np.full((64, 64, 3), rgb[::-1], np.uint8)
            cv2.circle(img, (32, 32), 6, (20, 30, 45), -1)     # faint scorch mark
            cv2.imwrite(str(albedo), img)
            heat_texture(tex / f"{did}_heat.png", base_k, temp)
            plugin = heat_plugin(f"materials/textures/{did}_heat.png")
        parts.append(visual(did, pose, mesh(f"meshes/{did}.obj"),
                            textured(f"materials/textures/{did}_albedo.png"), plugin))
        add(did, kind, (x, y, z), face, size, temp, panel)

    patch("DMG-01", "hotspot", "wing_right", 0.02, +1, 1.8 + jit(0.2), jit(0.25), 0.5, 395.0, T_SUNWING, PANEL_RGB)
    patch("DMG-02", "crack", "wing_left", 0.02, +1, -1.8 + jit(0.2), jit(0.25), 0.5, T_SUNWING, T_SUNWING, PANEL_RGB)
    add("DMG-03", "dent", (0.8 + d_thick - d_depth, dy, dz), 1, 2 * d_rad, T_BUS, "bus_front")
    patch("DMG-04", "hotspot", "bus_back", -0.8, -1, jit(0.3), jit(0.3), 0.5, 370.0, T_BUS, BUS_RGB)
    patch("DMG-05", "crack", "wing_right", -0.025, -1, 2.5 + jit(0.2), jit(0.25), 0.5, 268.0, 268.0, PANEL_RGB)

    manifest.sort(key=lambda m: m["id"])

    (sat / "model.config").write_text(
        '<?xml version="1.0"?>\n<model><name>satellite</name><version>1.0</version>'
        '<sdf version="1.8">model.sdf</sdf></model>\n')
    (sat / "model.sdf").write_text(f"""<?xml version="1.0"?>
<sdf version="1.8">
  <model name="satellite">
    <static>true</static>
    <link name="body">{''.join(parts)}
    </link>
  </model>
</sdf>
""")

    rad_xyz, comms_xyz = [0.3, -2.9, 0.85], [-6.0, 3.0, 2.0]

    def marker(name, xyz, rgb):
        return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{xyz[0]} {xyz[1]} {xyz[2]} 0 0 0</pose>
      <link name="link">{visual("v", "0 0 0 0 0 0", "<sphere><radius>0.12</radius></sphere>",
                                material(rgb), thermal(T_HULL))}
      </link>
    </model>"""

    system = lambda f, n, body="": (
        f'    <plugin filename="ignition-gazebo-{f}-system" '
        f'name="ignition::gazebo::systems::{n}">{body}</plugin>')
    plugins = "\n".join([
        system("physics", "Physics"),
        system("user-commands", "UserCommands"),
        system("scene-broadcaster", "SceneBroadcaster"),
        system("sensors", "Sensors", "<render_engine>ogre2</render_engine>"),
        system("imu", "Imu"),
        system("apply-link-wrench", "ApplyLinkWrench"),
    ])

    (worlds / "space_world.sdf").write_text(f"""<?xml version="1.0"?>
<sdf version="1.8">
  <world name="space_world">
    <gravity>0 0 0</gravity>
    <physics name="step_2ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
{plugins}
    <atmosphere type="adiabatic">
      <temperature>240</temperature>
      <temperature_gradient>0</temperature_gradient>
    </atmosphere>
    <scene>
      <ambient>0.02 0.02 0.02 1</ambient>
      <background>0 0 0 1</background>
      <grid>false</grid>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>1.0 0.97 0.92 1</diffuse>
      <specular>0.6 0.6 0.6 1</specular>
      <direction>{SUN_DIR[0]} {SUN_DIR[1]} {SUN_DIR[2]}</direction>
    </light>
    <include><uri>model://satellite</uri></include>{marker("rad_source", rad_xyz, (30, 220, 60))}{marker("comms_relay", comms_xyz, (40, 120, 255))}
    <include>
      <uri>model://inspector</uri>
      <pose>4 0 0 0 0 3.14159265</pose>
    </include>
  </world>
</sdf>
""")

    with open(worlds / "damage_manifest.yaml", "w") as f:
        yaml.safe_dump({"seed": seed, "frame": "world", "defects": manifest,
                        "radiation_source": {"xyz": rad_xyz},
                        "comms_relay": {"xyz": comms_xyz}},
                       f, sort_keys=False)
    print(f"seed={seed}: {len(manifest)} defects -> {worlds}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=PKG, help="package root to write into")
    args = ap.parse_args()
    build(args.seed, args.out)
