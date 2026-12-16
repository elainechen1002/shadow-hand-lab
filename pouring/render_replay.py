"""Render a recorded SPH pour as a cutaway MP4 with its measured mug volume."""

import argparse
from pathlib import Path

import numpy as np

from .fixed_replay import BOTTLE_OUTSIDE, END, FPS, MUG_OUTSIDE, MUG_RADIUS, MUG_RIM
from .model import MUG_VOLUME_ML


SIZE = (960, 832)
FLOOR_Y = 664
PAPER, INK, MUTED, BLUE = "#f9faf8", "#14272d", "#4f686d", "#006e92"
OUTLINE, GLASS = "#4b757d", "#e8f3f3"
MUG_CONTOUR = np.array([
    (-MUG_OUTSIDE[0][1], 0, 0), (-MUG_OUTSIDE[1][1], MUG_RIM, 0),
    (MUG_OUTSIDE[1][1], MUG_RIM, 0), (MUG_OUTSIDE[0][1], 0, 0),
])
BOTTLE_SIDES = [np.array([(sign * radius, height, 0) for height, radius in BOTTLE_OUTSIDE])
                for sign in (-1, 1)]
RING_ANGLE = np.linspace(0, 2*np.pi, 60)


def project(points):
    x, y, z = points.T
    return np.column_stack((650 + 2540 * (x + 0.045 * z), FLOOR_Y - 2430 * (y - 0.18 * z)))


def points(xy):
    return [tuple(pixel) for pixel in xy]


def fonts():
    from PIL import ImageFont

    supplemental = Path("/System/Library/Fonts/Supplemental")

    def get(size, bold=False):
        filename = "Arial Bold.ttf" if bold else "Arial.ttf"
        try:
            return ImageFont.truetype(str(supplemental / filename), size)
        except OSError:
            return ImageFont.load_default(size=size)

    return get(34, True), get(17), get(23, True), get(17, True), get(13)


def build_frame(index, replay, typography):
    from PIL import Image, ImageDraw

    title, label, metric, strong, small = typography
    time = replay["time"][index]
    positions = replay["positions"][index]
    volume = replay["volume_ml"][index]
    rotation, origin = replay["rotation"][index], replay["origin"][index]

    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "Fixed pour replay", font=title, fill=INK)
    draw.text((50, 76), "Scripted bottle motion  ·  single-phase water solver  ·  2× slow", font=label, fill=MUTED)
    draw.line((48, 111, 912, 111), fill="#d2dcda")
    for x, name, amount in zip((50, 320, 590), ("Bottle", "Mug", "Outside vessels"), volume):
        draw.text((x, 129), name, font=label, fill=MUTED)
        draw.text((x, 151), f"{amount:.1f} mL", font=metric, fill=BLUE if name == "Mug" else INK)
    draw.text((910, 137), f"{time:.2f} s", font=strong, anchor="ra", fill=INK)
    draw.text((910, 161), f"{np.rad2deg(replay['angle'][index]):.0f}° tilt", font=label, anchor="ra", fill=MUTED)

    draw.rectangle((48, FLOOR_Y, 912, FLOOR_Y + 19), fill="#edf0e8")
    draw.line((48, FLOOR_Y, 912, FLOOR_Y), fill="#9baaa3")
    bottle = [points(project(side @ rotation.T + origin)) for side in BOTTLE_SIDES]
    cup = points(project(MUG_CONTOUR))
    draw.polygon(bottle[0] + bottle[1][::-1], fill=GLASS)
    draw.polygon(cup, fill=GLASS)

    depth_order = np.argsort(positions[:, 2])
    xy = project(positions[depth_order])
    depth = np.clip((positions[depth_order, 2] + 0.035) / 0.07, 0, 1)
    for (x, y), z in zip(xy, depth):
        if 48 < x < 912 and 186 < y < FLOOR_Y + 2:
            radius = 2.7 + 1.1 * z
            color = (int(18 + 33*(1-z)), int(113 + 43*(1-z)), int(154 + 37*(1-z)))
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)

    for side in bottle:
        draw.line(side, fill=OUTLINE, width=2, joint="curve")
    draw.line((bottle[0][0], bottle[1][0]), fill=OUTLINE, width=2)
    draw.line(cup, fill=OUTLINE, width=2, joint="curve")
    for radius, height, rot, offset in (
        (BOTTLE_OUTSIDE[-1][1], BOTTLE_OUTSIDE[-1][0], rotation, origin),
        (MUG_OUTSIDE[1][1], MUG_RIM, np.eye(3), np.zeros(3)),
    ):
        ring = np.column_stack((radius * np.cos(RING_ANGLE), np.full(len(RING_ANGLE), height),
                                radius * np.sin(RING_ANGLE)))
        draw.line(points(project(ring @ rot.T + offset)), fill=OUTLINE, width=2)

    draw.text((49, FLOOR_Y + 39), "Mug volume over time", font=strong, fill=INK)
    left, right, top, bottom = 50, 910, FLOOR_Y + 72, FLOOR_Y + 132
    target = MUG_VOLUME_ML / 2
    vertical_range = max(target * 1.25, np.max(replay["volume_ml"][:, 1]) * 1.08)
    target_y = bottom - (bottom - top) * target / vertical_range
    draw.line((left, bottom, right, bottom), fill="#9baaa3")
    draw.line((left, target_y, right, target_y), fill="#bfcac4")
    draw.text((right, target_y - 3), f"Half mug  {target:.0f} mL", font=small, fill=MUTED, anchor="rb")
    graph_t = left + (right-left) * replay["time"][:index+1] / END
    graph_y = bottom - (bottom-top) * replay["volume_ml"][:index+1, 1] / vertical_range
    draw.line(points(np.column_stack((graph_t, graph_y))), fill=BLUE, width=3)
    x, y = graph_t[-1], graph_y[-1]
    draw.ellipse((x-4, y-4, x+4, y+4), fill=BLUE)
    draw.text((left, bottom + 10), "0 s", font=small, fill=MUTED)
    draw.text((right, bottom + 10), f"{END:g} s simulated", font=small, fill=MUTED, anchor="ra")
    return image


def main():
    from imageio_ffmpeg import write_frames

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Recording from pouring.fixed_replay")
    parser.add_argument("video", type=Path, help="Output MP4")
    parser.add_argument("--still", type=Path, help="Also save a still of the stream")
    args = parser.parse_args()

    with np.load(args.trace) as archive:
        replay = {key: archive[key] for key in ("time", "positions", "volume_ml", "rotation", "origin", "angle")}
    typography = fonts()
    still_index = int(np.argmin(abs(replay["time"] - 2.18)))
    encoder = write_frames(str(args.video), SIZE, fps=FPS / 2, codec="libx264", macro_block_size=2,
                           output_params=["-movflags", "+faststart"])
    encoder.send(None)
    try:
        for i in range(len(replay["time"])):
            image = build_frame(i, replay, typography)
            encoder.send(image.tobytes())
            if args.still is not None and i == still_index:
                image.save(args.still)
    finally:
        encoder.close()


if __name__ == "__main__":
    main()
