"""Assemble the vendored Shadow Hand and a fixed touchscreen."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from shadow_controller import FINGER_JOINTS


FINGERS = ("index", "middle", "ring", "little")
DIGITS = ("FF", "MF", "RF", "LF")
LANE_X = np.array((.033, .011, -.011, -.033))
LANE_WIDTH = .022
COLORS = ((.21, .79, .98), (.29, .92, .67), (1., .68, .29), (.92, .49, .81))
MOBILE_LANE_COUNT = 5
SLIDE_JOINT = "rh_rhythm_slide"
SLIDE_ACTUATOR = "rh_rhythm_slide_position"
SLIDE_POSITIONS = (LANE_WIDTH / 2, -LANE_WIDTH / 2)
SLIDE_LIMIT = .017


def lane_colors(lane_count):
    return COLORS if lane_count == len(COLORS) else (*COLORS, (.72, .67, 1.))


PANEL_FRONT, PANEL_BACK = -.228, -.128
PANEL_BIT = 2
DT = .001
WRIST_JOINT = "rh_rhythm_wrist_pitch"
WRIST_LIMIT = np.deg2rad(5.)
ACTUATORS = tuple(f"rh_A_{digit}J{joint}" for digit in DIGITS for joint in (4, 3, 0))
VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "shadow_hand"


def box(parent, name, position, size, color, **attributes):
    values = {key: " ".join(map(str, vector)) for key, vector in
              (("pos", position), ("size", size), ("rgba", color))}
    return ET.SubElement(parent, "geom", name=name, type="box", **values, **attributes)


def make_model(lane_count=4):
    if lane_count not in (len(FINGERS), MOBILE_LANE_COUNT):
        raise ValueError("The touchscreen supports four or five lanes.")
    mobile = lane_count == MOBILE_LANE_COUNT
    root = ET.parse(VENDOR / "right_hand.xml").getroot()
    root.set("model", "Touch Circuit")
    ET.SubElement(root, "compiler", angle="radian", meshdir=str(VENDOR / "assets"), autolimits="true")
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicitfast", cone="elliptic")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient=".35 .38 .42", diffuse=".62 .65 .69", specular=".22 .24 .28")
    ET.SubElement(visual, "global", offwidth="1000", offheight="800")
    world = root.find("worldbody")
    forearm = world.find("body")
    forearm.set("quat", ".5 .5 .5 -.5")
    forearm.set("pos", "0 .24701 .065")
    palm = forearm.find(".//body[@name='rh_palm']")
    controlled = {name for finger in FINGERS for name in FINGER_JOINTS[finger]} - {"rh_LFJ5"}
    for body in forearm.iter("body"):
        for joint in body.findall("joint"):
            if joint.get("name") not in controlled:
                body.remove(joint)
        if body.get("name") in {"rh_thbase", "rh_thproximal", "rh_thhub", "rh_thmiddle", "rh_thdistal"}:
            for geom in body.findall("geom"):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
    ET.SubElement(root.find("contact"), "exclude", body1="rh_lfmetacarpal", body2="rh_lfknuckle")
    wrist = forearm.find("body[@name='rh_wrist']")
    # Spring preload balances the hand's weight around its neutral pitch.
    ET.SubElement(wrist, "joint", name=WRIST_JOINT, type="hinge", axis="1 0 0",
                  range=f"{-WRIST_LIMIT} {WRIST_LIMIT}", limited="true",
                  stiffness="150", springref="-.00523333", damping="2.4", frictionloss="0",
                  solreflimit=".004 1")
    actuator_group = root.find("actuator")
    for actuator in list(actuator_group):
        if actuator.get("name") not in ACTUATORS:
            actuator_group.remove(actuator)
        else:
            actuator.set("kp", "8")
            actuator.set("kv", ".065")
    if mobile:
        # A world-aligned carriage keeps the original forearm and passive wrist geometry.
        carriage = ET.SubElement(world, "body", name="rh_rhythm_carriage")
        ET.SubElement(carriage, "inertial", pos="0 .24701 .065", mass=".12", diaginertia=".00015 .00015 .00015")
        ET.SubElement(carriage, "joint", name=SLIDE_JOINT, type="slide", axis="1 0 0",
                      range=f"{-SLIDE_LIMIT} {SLIDE_LIMIT}", damping="1")
        world.remove(forearm)
        carriage.append(forearm)
        ET.SubElement(actuator_group, "position", name=SLIDE_ACTUATOR, joint=SLIDE_JOINT,
                      kp="6100", kv="250", ctrlrange=f"{min(SLIDE_POSITIONS)} {max(SLIDE_POSITIONS)}",
                      forcerange="-100 100")
    for digit, finger, color in zip(DIGITS, FINGERS, COLORS):
        distal = palm.find(f".//body[@name='rh_{digit.lower()}distal']")
        material = f"rhythm_{finger}"
        ET.SubElement(root.find("asset"), "material", name=material, specular=".30",
                      rgba=" ".join(map(str, (*color, 1.))))
        distal.find("geom[@class='plastic_visual']").set("material", material)
        distal.find(f"geom[@name='{finger}_tip']").set("condim", "3")
        ET.SubElement(distal, "site", name=f"{finger}_pad", pos="0 -.006 .024", size=".002", group="4")
    root.find("asset/material[@name='black']").set("rgba", ".27 .31 .37 1")
    root.find("asset/material[@name='gray']").set("rgba", ".45 .51 .60 1")
    ET.SubElement(world, "light", pos="-.18 -.18 .45", dir=".25 .25 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -.023", size=".9 .9 .01",
                  rgba=".07 .09 .13 1", contype="0", conaffinity="0")
    center = (PANEL_FRONT + PANEL_BACK) / 2
    half = (PANEL_BACK - PANEL_FRONT) / 2
    half_width = lane_count * LANE_WIDTH / 2
    box(world, "panel_shell", (0, center, -.009), (half_width + .005, half + .005, .007), (.11, .15, .21, 1),
        contype="0", conaffinity="0")
    box(world, "touchscreen", (0, center, -.001), (half_width, half, .001), (.10, .14, .20, 1),
        contype="0", conaffinity=str(PANEL_BIT), condim="3", friction=".23 .01 .0001",
        solref=".011 1", solimp=".80 .95 .001")
    centers = LANE_X if not mobile else half_width - (np.arange(lane_count) + .5) * LANE_WIDTH
    for lane, (x, color) in enumerate(zip(centers, lane_colors(lane_count), strict=True)):
        box(world, f"lane_{lane}", (x, center, .0001), (.0103, half - .001, .0001),
            (*(channel * .23 for channel in color), 1), contype="0", conaffinity="0")
        box(world, f"lane_mark_{lane}", (x, -.173, .0003), (.0085, .0006, .0001),
            (*color, 1), contype="0", conaffinity="0")
    camera_position = np.array((.160, -.300, .355))
    camera_target = np.array((0., -.068, .025))
    normal = camera_position - camera_target
    normal /= np.linalg.norm(normal)
    right = np.cross((0., 0., 1.), normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal, right)
    ET.SubElement(world, "camera", name="rhythm", pos=" ".join(map(str, camera_position)),
                  xyaxes=" ".join(map(str, (*right, *up))), fovy="45")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
