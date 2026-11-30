#!/usr/bin/env python3
"""
Generate src/mobile_robot/model/test_world.sdf -- the FINAL-TEST world (FINDINGS_fullsys.md W, amended).
Never used in development or calibration.

    python3 tools/gen_test_world.py            # writes the SDF next to the other worlds

House-like building, 22 x 14 m, wooden walls. A ring of corridors runs around a central block of two rooms, so one
loop crosses every terrain:
    south corridor (y 0-4)   straight smooth road x 0.5-7.5, bumpy road x 7.5-12.5 (0.4-1.2 cm blocks),
                             ice block LOW friction mu 0.12
    SE corner                mu 0.2 patch (turning on low friction)
    east area (x 17-22)      sand-like floor: mu 0.35 + fine random grains (Gazebo has no deformable ground)
    north corridor (y 10-14) two 3 deg hills (2.5 m up, 1 m plateau, 2.5 m down), full width:
                             hill 1 (x 11-17) normal grip, mu 0.4 band on its plateau;
                             hill 2 (x 5-11) mu 0.04 band on its downhill side going west (stopped robot slides)
    NW corner                L-shaped ice block MEDIUM friction mu 0.3
    west room (x 0-5)        furniture: table, people figures, cylinders, spheres
    central block            two rooms (door from the south corridor), objects, a mu 0.05 spot
LiDAR range is 2.5 m, so every open area has walls or objects within reach. Static primitive shapes only, contact
friction and rigid geometry only, fixed seeds: the output is identical on every machine.
Spawn (default): x:=2.5 y:=2.0 yaw:=0  (SW corner, facing +x along the south corridor).
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from zupt import paths as _P  # noqa: E402
OUT = os.path.join(_P.MODEL_DIR, "test_world.sdf")

BX, BY = 22.0, 14.0                    # building interior
IX0, IX1, IY0, IY1 = 5.0, 17.0, 4.0, 10.0   # central block (outer faces of its walls)
WALL_T, WALL_H = 0.2, 1.0
DOOR = (10.0, 11.5)                    # door in the block's south wall (x)
PART_X = 11.0                          # partition wall inside the block
PIL_STEP, PIL = 2.5, 0.15              # pilasters on the outer walls
PLAIN_N = (6.0, 12.0)                  # north outer wall: no pilasters for x in 6..12
PATCH_T = 0.002
SLOPE_DEG, SLOPE_RUN, PLAT = 3.0, 2.5, 1.0     # each hill: ramp, plateau, ramp
RISE = SLOPE_RUN * math.tan(math.radians(SLOPE_DEG))
SLIDE_MU, SLIDE_TOP, SLIDE_LEN = 0.04, 0.3, 1.5  # hill 2 downhill band: starts 0.3 m below the top, 1.5 m long
BUMPY = (7.5, 12.5)

COL = {"wall": "0.62 0.42 0.22", "pil": "0.45 0.30 0.15", "bump": "0.50 0.42 0.32", "sand": "0.86 0.76 0.52",
       "ramp": "0.62 0.62 0.62", "mild": "0.55 0.80 0.95", "ice": "0.35 0.65 0.95", "severe": "0.20 0.45 0.85",
       "corner": "0.45 0.70 0.95", "obj": "0.70 0.35 0.20", "metal": "0.35 0.35 0.40", "person": "0.30 0.35 0.55",
       "skin": "0.85 0.70 0.55", "table": "0.55 0.38 0.20", "sphere": "0.80 0.80 0.80"}


def friction_xml(mu):
    return (f"<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>"
            if mu is not None else "")


def geo_box(sx, sy, sz):
    return f"<box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box>"


def model(name, x, y, parts, mu=None, yaw=0.0):
    """parts = [(dx, dy, dz, pitch, geometry_xml, color)] -> one static model."""
    body = "".join(f"""
        <collision name="c{k}"><pose>{dx:.4f} {dy:.4f} {dz:.4f} 0 {pit:.5f} 0</pose><geometry>{g}</geometry>{friction_xml(mu)}</collision>
        <visual name="v{k}"><pose>{dx:.4f} {dy:.4f} {dz:.4f} 0 {pit:.5f} 0</pose><geometry>{g}</geometry>
          <material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>"""
                   for k, (dx, dy, dz, pit, g, c) in enumerate(parts))
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} 0 0 0 {yaw:.5f}</pose>
      <link name="link">{body}
      </link>
    </model>"""


def box(name, x0, x1, y0, y1, h, color, z0=0.0, mu=None, yaw=0.0):
    return model(name, (x0 + x1) / 2, (y0 + y1) / 2,
                 [(0, 0, z0 + h / 2, 0, geo_box(x1 - x0, y1 - y0, h), color)], mu, yaw)


def patch(name, x0, x1, y0, y1, mu, color, yaw=0.0, z0=0.0):
    return box(name, x0, x1, y0, y1, PATCH_T, color, z0=z0, mu=mu, yaw=yaw)


def cyl(name, x, y, r, h, color):
    return model(name, x, y, [(0, 0, h / 2, 0, f"<cylinder><radius>{r:.3f}</radius><length>{h:.3f}</length></cylinder>",
                               color)])


def sphere(name, x, y, r, color):
    return model(name, x, y, [(0, 0, r, 0, f"<sphere><radius>{r:.3f}</radius></sphere>", color)])


def person(name, x, y):
    return model(name, x, y, [(0, 0, 0.55, 0, "<cylinder><radius>0.18</radius><length>1.1</length></cylinder>",
                               COL["person"]),
                              (0, 0, 1.25, 0, "<sphere><radius>0.13</radius></sphere>", COL["skin"])])


def table(name, x, y, yaw=0.0):
    legs = [(sx * 0.5, sy * 0.3, 0.36, 0, geo_box(0.06, 0.06, 0.72), COL["table"]) for sx in (-1, 1) for sy in (-1, 1)]
    return model(name, x, y, legs + [(0, 0, 0.74, 0, geo_box(1.2, 0.8, 0.04), COL["table"])], yaw=yaw)


# ---------------------------------------------------------------- structure
def walls():
    t = WALL_T
    out = [box("outer_s", -t, BX + t, -t, 0, WALL_H, COL["wall"]), box("outer_n", -t, BX + t, BY, BY + t, WALL_H, COL["wall"]),
           box("outer_w", -t, 0, 0, BY, WALL_H, COL["wall"]), box("outer_e", BX, BX + t, 0, BY, WALL_H, COL["wall"])]
    # central block: south wall with a door, north / west / east walls, partition with a gap
    out += [box("blk_s_a", IX0, DOOR[0], IY0, IY0 + t, WALL_H, COL["wall"]),
            box("blk_s_b", DOOR[1], IX1, IY0, IY0 + t, WALL_H, COL["wall"]),
            box("blk_n", IX0, IX1, IY1 - t, IY1, WALL_H, COL["wall"]),
            box("blk_w", IX0, IX0 + t, IY0, IY1, WALL_H, COL["wall"]),
            box("blk_e", IX1 - t, IX1, IY0, IY1, WALL_H, COL["wall"]),
            box("blk_part", PART_X - t / 2, PART_X + t / 2, IY0 + 2.2, IY1 - t, WALL_H, COL["wall"])]
    k = 0
    for x in [PIL_STEP * j for j in range(1, int(BX / PIL_STEP) + 1)]:      # pilasters, outer south / north
        if x >= BX:
            continue
        out.append(box(f"pil_s{k}", x - PIL / 2, x + PIL / 2, 0, PIL, WALL_H, COL["pil"]))
        if not PLAIN_N[0] <= x <= PLAIN_N[1]:
            out.append(box(f"pil_n{k}", x - PIL / 2, x + PIL / 2, BY - PIL, BY, WALL_H, COL["pil"]))
        k += 1
    for y in [PIL_STEP * j for j in range(1, int(BY / PIL_STEP) + 1)]:      # pilasters, outer west / east
        if y < BY:
            out += [box(f"pil_w{k}", 0, PIL, y - PIL / 2, y + PIL / 2, WALL_H, COL["pil"]),
                    box(f"pil_e{k}", BX - PIL, BX, y - PIL / 2, y + PIL / 2, WALL_H, COL["pil"])]
            k += 1
    return out


# ---------------------------------------------------------------- terrain
def bumpy_road(seed=101):
    """South corridor x 7.5-12.5: irregular blocks 0.3-0.6 m, 0.4-1.2 cm high, 3 per step, random lateral position."""
    rng = random.Random(seed)
    x0, x1 = BUMPY
    parts, x = [], x0
    while x < x1 - 0.6:
        sx = rng.uniform(0.3, 0.6)
        for _ in range(3):
            sy, h = rng.uniform(0.3, 0.6), rng.uniform(0.004, 0.012)
            parts.append((x + sx / 2 - (x0 + x1) / 2, rng.uniform(0.6, IY0 - 0.6) - IY0 / 2, h / 2, 0,
                          geo_box(sx, sy, h), COL["bump"]))
        x += sx + rng.uniform(0.1, 0.4)
    return model("bumpy_road", (x0 + x1) / 2, IY0 / 2, parts)


def sand(seed=202):
    """East area x 17-22, y 4-10: mu 0.35 floor + 400 grains 3-8 cm wide, 2-6 mm high (also mu 0.35)."""
    rng = random.Random(seed)
    x0, x1, y0, y1 = IX1, BX, IY0, IY1
    out = [patch("sand_floor", x0, x1, y0, y1, 0.35, COL["sand"])]
    parts = []
    for _ in range(400):
        s, h = rng.uniform(0.03, 0.08), rng.uniform(0.002, 0.006)
        parts.append((rng.uniform(x0 + 0.2, x1 - 0.2) - (x0 + x1) / 2, rng.uniform(y0 + 0.2, y1 - 0.2) - (y0 + y1) / 2,
                      h / 2, 0, geo_box(s, s, h), COL["sand"]))
    out.append(model("sand_grains", (x0 + x1) / 2, (y0 + y1) / 2, parts, mu=0.35))
    return out


def ramp_seg(name, xa, xb, za, zb, y0, y1, mu, color, t=0.1):
    """Tilted slab whose top goes linearly from height za at xa to zb at xb (xa < xb), full width y0..y1."""
    run, rise = xb - xa, zb - za
    beta = -math.atan2(rise, run)                  # SDF pitch: negative raises the +x end
    length = math.hypot(run, rise) + 0.002         # 1 mm overlap at each joint
    xc, zc = (xa + xb) / 2, (za + zb) / 2
    nx, nz = math.sin(beta), math.cos(beta)
    return model(name, xc - nx * t / 2, (y0 + y1) / 2, [(0, 0, zc - nz * t / 2, beta, geo_box(length, y1 - y0, t),
                                                        color)], mu=mu)


def hill(k, x0, slide):
    """Hill from x0 (west foot) to x0 + 2*SLOPE_RUN + PLAT. Going west, the robot climbs the east ramp and descends
    the west ramp; with slide=True the west ramp carries the SLIDE_MU band."""
    y0, y1, g = IY1, BY, (lambda x: RISE * (x - x0) / SLOPE_RUN)
    xw1, xe0, xe1 = x0 + SLOPE_RUN, x0 + SLOPE_RUN + PLAT, x0 + 2 * SLOPE_RUN + PLAT
    out = []
    if slide:
        b1 = xw1 - SLIDE_TOP
        b0 = b1 - SLIDE_LEN
        out += [ramp_seg(f"hill{k}_w_low", x0, b0, 0.0, g(b0), y0, y1, 1.0, COL["ramp"]),
                ramp_seg(f"hill{k}_w_slide_mu004", b0, b1, g(b0), g(b1), y0, y1, SLIDE_MU, COL["ice"]),
                ramp_seg(f"hill{k}_w_top", b1, xw1, g(b1), RISE, y0, y1, 1.0, COL["ramp"])]
    else:
        out.append(ramp_seg(f"hill{k}_w", x0, xw1, 0.0, RISE, y0, y1, 1.0, COL["ramp"]))
    out.append(box(f"hill{k}_plateau", xw1, xe0, y0, y1, RISE, COL["ramp"], mu=1.0))
    out.append(ramp_seg(f"hill{k}_e", xe0, xe1, RISE, 0.0, y0, y1, 1.0, COL["ramp"]))
    if not slide:
        out.append(patch(f"hill{k}_plateau_mu04", xw1 + 0.2, xe0 - 0.2, y0, y1, 0.4, COL["mild"], z0=RISE))
    return out


def slope():
    """North corridor (y 10-14): hill 2 (x 5-11, slide band) and hill 1 (x 11-17, normal grip, mu 0.4 plateau)."""
    return hill(2, IX0, True) + hill(1, IX0 + 2 * SLOPE_RUN + PLAT, False)


def slip():
    return [patch("south_ice_low_mu012", 13.0, 16.0, 1.4, 2.6, 0.12, COL["ice"], yaw=math.radians(30)),
            patch("se_corner_mu02", 17.5, 21.5, 0.5, 3.5, 0.2, COL["corner"]),
            patch("nw_ice_med_a_mu03", 0.5, 4.5, 10.8, 12.0, 0.3, COL["mild"]),
            patch("nw_ice_med_b_mu03", 0.5, 1.7, 12.0, 13.5, 0.3, COL["mild"]),
            patch("room_spot_mu005", 13.2, 14.2, 5.0, 6.0, 0.05, COL["severe"])]


# ---------------------------------------------------------------- objects
def objects(seed=404):
    # west room: furniture along the walls, clear path x 2.0-4.1 from the south to the north corridor
    out = [table("west_table", 1.3, 6.8), person("west_person_a", 1.0, 9.0), person("west_person_b", 4.5, 5.2),
           cyl("west_cyl", 4.5, 8.8, 0.25, 0.8, COL["metal"]), sphere("west_sphere", 1.0, 4.9, 0.3, COL["sphere"]),
           # NE corner
           box("ne_box_a", 19.0, 19.6, 11.8, 12.4, 0.6, COL["obj"]), cyl("ne_cyl", 21.0, 10.8, 0.2, 1.0, COL["metal"]),
           # south corridor, after the patch
           person("south_person", 16.4, 3.2),
           # central rooms
           table("room_w_table", 8.0, 7.4), sphere("room_w_sphere", 6.3, 5.2, 0.25, COL["sphere"]),
           cyl("room_w_cyl", 9.9, 8.8, 0.2, 0.9, COL["metal"]), person("room_e_person", 15.6, 8.6),
           box("room_e_box", 12.2, 12.8, 8.6, 9.2, 0.5, COL["obj"])]
    rng = random.Random(seed)
    for k in range(3):                                   # seeded small boxes in the east room
        x, y = rng.uniform(12.0, 16.2), rng.uniform(6.6, 8.0)
        out.append(box(f"room_e_small{k}", x - 0.2, x + 0.2, y - 0.2, y + 0.2, 0.4, COL["obj"], yaw=rng.uniform(0, 3)))
    return out


def world():
    m = walls() + [bumpy_road()] + sand() + slope() + slip() + objects()
    cx, cy = BX / 2, BY / 2
    floor = f"""
    <model name="floor">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} -0.05 0 0 0</pose>
      <link name="floor_link">
        <collision name="floor_collision"><geometry><box><size>{BX + 4} {BY + 4} 0.1</size></box></geometry></collision>
        <visual name="floor_visual"><geometry><box><size>{BX + 4} {BY + 4} 0.1</size></box></geometry>
          <material><ambient>0.80 0.78 0.72 1</ambient><diffuse>0.80 0.78 0.72 1</diffuse></material></visual>
      </link>
    </model>"""
    return f"""<?xml version="1.0" ?>
<!-- GENERATED by tools/gen_test_world.py (final-test world, FINDINGS W) - edit the generator, not this file. -->
<sdf version="1.6">
  <world name="test_world">
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>
{floor}
{''.join(m)}
  </world>
</sdf>
"""


if __name__ == "__main__":
    with open(OUT, "w") as f:
        f.write(world())
    print(f"wrote {os.path.normpath(OUT)}")
    print(f"building {BX} x {BY} m; hills {SLOPE_DEG} deg, ramps {SLOPE_RUN} m, plateau {PLAT} m, rise {RISE:.3f} m")
    print(f"slide band mu {SLIDE_MU} < tan({SLOPE_DEG} deg) = {math.tan(math.radians(SLOPE_DEG)):.4f}")
    print("spawn: x:=2.5 y:=2.0 yaw:=0 (SW corner, facing +x)")
