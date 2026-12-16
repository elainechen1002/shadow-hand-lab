"""Compose the licensed MuJoCo assets into a pouring scene."""

from copy import deepcopy
from math import atan2, cos, pi, sin, tan
from pathlib import Path
from struct import pack
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
SHADOW = HERE.parent / "vendor" / "shadow_hand"
ASSETS = HERE / "assets"

HAND_BIT, WATER_BIT, BOTTLE_BIT, MUG_BIT = 1, 2, 4, 8
MUG_SCALE = .92
MUG_RADIUS, MUG_FLOOR, MUG_RIM = (dimension * MUG_SCALE for dimension in (.039, .0052, .071))
MUG_VOLUME_ML = pi * MUG_RADIUS**2 * (MUG_RIM - MUG_FLOOR) * 1e6
MUG_CAPACITY = 48  # equal-volume parcels at the rim
BOTTLE_MOUTH, BOTTLE_REST = 0.068, 0.06825
BOTTLE_FLOOR = -.062
BOTTLE_PROFILE = ((BOTTLE_FLOOR, .0285), (.026, .0285), (.048, .011), (BOTTLE_MOUTH, .011))
WATER_COUNT = 50
GRIP_CENTER = (0.129, 0.040, 0.0)  # palm position relative to the bottle center


def xyz(values):
    return " ".join(f"{value:.9g}" for value in values)


def add_shadow_hand(root, rig):
    shadow = ET.parse(SHADOW / "right_hand.xml").getroot()
    root.find("default").extend(deepcopy(list(shadow.find("default"))))
    root.find("asset").extend(deepcopy(list(shadow.find("asset"))))
    for mesh in ("forearm_0.obj", "forearm_1.obj", "forearm_collision.obj"):
        root.find("asset").remove(root.find(f"asset/mesh[@file='{mesh}']"))

    palm = deepcopy(shadow.find(".//body[@name='rh_palm']"))
    palm.set("pos", xyz(GRIP_CENTER))
    palm.set("quat", "0.707106781 0 -0.707106781 0")
    palm.set("childclass", "right_hand")
    ET.SubElement(palm, "geom", {"class": "plastic_visual", "mesh": "wrist", "pos": "0 0 -0.034",
                                "material": "metallic"})
    # The palm and fingers participate in the native friction grip.
    for geom in palm.iter("geom"):
        if geom.get("class") == "mount_collision":
            geom.set("class", "plastic_collision")
        if geom.get("contype") == "3":
            geom.set("contype", str(HAND_BIT))
    rig.append(palm)
    root.append(deepcopy(shadow.find("tendon")))
    root.find("actuator").extend(deepcopy(list(shadow.find("actuator"))))
    root.append(deepcopy(shadow.find("contact")))
    # Adjacent knuckles' existing collision shapes overlap parts of the palm.
    for body in palm.findall("body"):
        ET.SubElement(root.find("contact"), "exclude", body1="rh_palm", body2=body.get("name"))


def add_mug(root, world):
    mug = ET.parse(ASSETS / "mug" / "mug.xml").getroot()
    assets = deepcopy([element for element in mug.find("asset") if element.get("name") != "floor"])
    cup_mesh = next(element for element in assets if element.tag == "mesh")
    cup_mesh.set("scale", xyz([.01 * MUG_SCALE] * 3))
    root.find("asset").extend(assets)
    cup_defaults = deepcopy(mug.find("default/default[@class='collision']"))
    cup_defaults.find("geom").attrib.update({
        "contype": str(MUG_BIT), "conaffinity": str(HAND_BIT | WATER_BIT | BOTTLE_BIT), "condim": "3",
        "friction": "0.18 0.002 0.0001", "solref": "0.006 1",
    })
    root.find("default").append(cup_defaults)
    cup = deepcopy(mug.find("worldbody/body[@name='mug']"))
    cup.find("freejoint").set("name", "mug_free")
    for element in (*cup_defaults.iter("geom"), *cup.iter()):
        for attribute in ("pos", "size"):
            if attribute in element.attrib:
                element.set(attribute, xyz([float(n) * MUG_SCALE for n in element.get(attribute).split()]))
        if "euler" in element.attrib:
            element.set("euler", xyz(np.deg2rad([float(n) for n in element.get("euler").split()])))
    world.append(cup)


def add_bottle(root, world):
    ET.SubElement(root.find("asset"), "mesh", name="waterbottle", file="waterbottle_open.stl")
    bottle = ET.SubElement(world, "body", name="bottle", pos=f"0 0 {BOTTLE_REST}")
    ET.SubElement(bottle, "freejoint", name="bottle_free")
    ET.SubElement(bottle, "inertial", pos="0 0 -0.01", mass=".075", diaginertia=".00013 .00013 .000041")
    ET.SubElement(bottle, "geom", type="mesh", mesh="waterbottle", group="1", mass="0", rgba=".24 .63 .74 .52")
    ET.SubElement(bottle, "geom", name="bottle_grip", type="cylinder", size=".0301 .047", pos="0 0 -.018",
                  group="3", mass="0", contype=str(BOTTLE_BIT), conaffinity=str(HAND_BIT), friction="1.5 .02 .002",
                  priority="1", condim="4", solref=".007 1")
    ET.SubElement(bottle, "geom", name="bottle_foot", type="cylinder", size=".027 .002",
                  pos=f"0 0 {-BOTTLE_REST + .002}", group="3", mass="0", contype=str(BOTTLE_BIT),
                  friction=".9 .003 .0001")
    ET.SubElement(bottle, "geom", type="cylinder", size=".030 .002", pos="0 0 -.064", **{"class": "bottle_wall"})
    # Tangential boxes form overlapping rings, with a tapered shoulder and an open mouth.
    for ring, ((z0, r0), (z1, r1)) in enumerate(zip(BOTTLE_PROFILE, BOTTLE_PROFILE[1:])):
        tilt = atan2(r1 - r0, z1 - z0)
        radius = (r0 + r1) / 2 + .0018 * cos(tilt)
        height = (z0 + z1) / 2 - .0018 * sin(tilt)
        length = ((z1 - z0)**2 + (r1 - r0)**2)**.5
        for index in range(16):
            angle = index * pi / 8
            ET.SubElement(
                bottle, "geom", name=f"bottle_wall_{ring}_{index}", **{"class": "bottle_wall"},
                type="box", pos=xyz((radius * cos(angle), radius * sin(angle), height)),
                quat=xyz((cos(angle / 2) * cos(tilt / 2), -sin(angle / 2) * sin(tilt / 2),
                          cos(angle / 2) * sin(tilt / 2), sin(angle / 2) * cos(tilt / 2))),
                size=xyz((.0018, max(r0, r1) * tan(pi / 16) + .0004, length / 2 + .0005)),
            )
    ET.SubElement(bottle, "site", name="bottle_mouth", pos=f"0 0 {BOTTLE_MOUTH}", size=".004",
                  rgba="1 1 1 0")


def make_model():
    root = ET.fromstring(f"""
    <mujoco model="Shadow Hand | Pick up and pour">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".002" integrator="implicitfast" cone="elliptic" iterations="25"/>
      <visual>
        <quality shadowsize="2048"/>
        <headlight ambient=".28 .28 .28" diffuse=".65 .65 .65" specular=".15 .15 .15"/>
      </visual>
      <statistic center="-.06 0 .14" extent=".5"/>
      <default>
        <geom contype="0" conaffinity="0"/>
        <default class="bottle_wall">
          <geom contype="0" conaffinity="{WATER_BIT}" group="3" mass="0" friction=".045 .001 .0001" solref=".006 1"/>
        </default>
        <default class="water">
          <geom type="sphere" size=".0033" density="1000" contype="{WATER_BIT}" conaffinity="{WATER_BIT}"
            rgba=".21 .69 1 1" friction=".025 .001 .0001" solref=".006 1"/>
          <joint type="slide" damping=".00003"/>
        </default>
      </default>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".20 .27 .32" rgb2=".045 .065 .09"
          width="256" height="1536"/>
      </asset>
      <worldbody>
        <light directional="true" pos="0 -.35 .70" dir="-.3 .4 -1"/>
        <geom name="table" type="plane" size=".6 .45 .03" rgba=".20 .27 .31 1"
          conaffinity="{HAND_BIT | WATER_BIT | BOTTLE_BIT | MUG_BIT}"/>
        <body name="wrist_rig" pos="0 0 .22">
          <inertial pos="0 0 0" mass=".65" diaginertia=".014 .016 .012"/>
          <joint name="rig_x" type="slide" axis="1 0 0" damping="24" range="-.48 .26"/>
          <joint name="rig_y" type="slide" axis="0 1 0" damping="24" range="-.26 .26"/>
          <joint name="rig_z" type="slide" axis="0 0 1" damping="24" range="-.185 .23"/>
          <joint name="rig_tilt" axis="0 -1 0" damping="1.9" range="-.10 2.90"/>
        </body>
      </worldbody>
      <actuator>
        <position name="move_x" joint="rig_x" kp="950" forcerange="-100 100" ctrlrange="-.48 .26"/>
        <position name="move_y" joint="rig_y" kp="950" forcerange="-100 100" ctrlrange="-.26 .26"/>
        <position name="move_z" joint="rig_z" kp="950" forcerange="-100 100" ctrlrange="-.185 .23"/>
        <position name="tilt" joint="rig_tilt" kp="85" forcerange="-22 22" ctrlrange="-.10 2.90"/>
      </actuator>
    </mujoco>
    """)
    world = root.find("worldbody")
    add_shadow_hand(root, world.find("body[@name='wrist_rig']"))
    add_bottle(root, world)
    add_mug(root, world)
    for index in range(WATER_COUNT):
        drop = ET.SubElement(world, "body", name=f"drop_{index:02d}", childclass="water")
        for coordinate, axis in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
            ET.SubElement(drop, "joint", name=f"drop_{index:02d}_{coordinate}", axis=axis)
        ET.SubElement(drop, "geom")

    files = {asset.name: asset.read_bytes() for asset in (SHADOW / "assets").glob("*.obj")}
    for path in (ASSETS / "mug" / "mug.obj", ASSETS / "mug" / "mug.png"):
        files[path.name] = path.read_bytes()
    files["waterbottle_open.stl"] = open_bottle_mesh((ASSETS / "bottle" / "waterbottle.stl").read_bytes())
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)


def open_bottle_mesh(mesh):
    """Remove the flat cap from the supplied visual STL. Collision walls are separate."""
    triangle = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    faces = np.frombuffer(mesh, dtype=triangle, offset=84)
    is_cap = (faces["vertices"][:, :, 2].min(axis=1) > .067) & (faces["normal"][:, 2] > .95)
    faces = faces[~is_cap]
    return mesh[:80] + pack("<I", len(faces)) + faces.tobytes()
