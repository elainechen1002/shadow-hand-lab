"""Play a Touch Circuit chart in a MuJoCo window or verify it headlessly."""

import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np

from .charts import STAGES, generated_chart
from .dynamics import Dynamics, Factors
from .experiments.challenge_charts import CHALLENGE_FAMILIES, challenge_chart
from .experiments.holdout_charts import HOLDOUT_FAMILIES, holdout_chart
from .experiments.stress_charts import STRESS_FAMILIES, stress_chart
from .judge import OPEN, TRACKING
from .model import COLORS, FINGERS
from .play import Game, FingerPolicy, SCRIPT_WEIGHTS
from .train import load_policy


WIDTH, HEIGHT = 1180, 740
HAND_RECT = (26, 125, 674, 444)
LANE_TOP, HIT_LINE = 169, 593
LANE_X, LANE_W = 747, 98
SECONDS_VISIBLE = 1.60
INK, MUTED, PAPER = "#e7eff8", "#a8b9cc", "#0c121d"
SURFACE, BORDER = "#121e2d", "#25384b"


def lane_left(lane):
    return LANE_X + (len(FINGERS) - 1 - lane) * LANE_W


def typeface(size, bold=False):
    from PIL import ImageFont

    filename = "Arial Bold.ttf" if bold else "Arial.ttf"
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{filename}", size)
    except OSError:
        return ImageFont.load_default(size=size)


class Hud:
    def __init__(self):
        self.fonts = {size: typeface(size) for size in (13, 14, 16, 18)}
        self.bold = {size: typeface(size, True) for size in (14, 17, 20, 24, 34)}
        self.colors = [tuple(round(channel * 255) for channel in color) for color in COLORS]

    def paint(self, game, controller, speed, status):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
        draw = ImageDraw.Draw(image)
        time = game.time
        score = game.judge.score
        chart = game.chart
        active = set(game.lanes)
        draw.text((26, 24), "Touch Circuit", font=self.bold[34], fill=INK)
        tempo = f"  ·  {chart.bpm} BPM" if chart.bpm else ""
        draw.text((28, 71), f"{chart.name}{tempo}", font=self.fonts[16], fill=MUTED)
        draw.text((1154, 39), f"{controller}  ·  {speed:g}×", font=self.bold[17], fill=INK, anchor="ra")
        draw.text((1154, 70), f"{status}  ·  {time:.2f} s", font=self.fonts[16], fill=MUTED, anchor="ra")
        draw.line((26, 105, 1154, 105), fill=BORDER)

        hx, hy, hw, hh = HAND_RECT
        draw.rounded_rectangle((hx-1, hy-1, hx+hw+1, hy+hh+1), 4, outline=BORDER, fill=SURFACE)
        labels = ("Hits", "Misses", "Extra touches", "Timing MAE", "Broken holds")
        mae = "—" if score.mae_ms is None else f"{score.mae_ms:.1f} ms"
        values = (score.hits, score.misses, score.extras, mae, score.broken_holds)
        draw.rounded_rectangle((26, 587, 700, 670), 9, outline=BORDER, fill=SURFACE)
        for index, (label, value) in enumerate(zip(labels, values)):
            x = 43 + index * 133
            draw.text((x, 601), label, font=self.fonts[14], fill=MUTED)
            draw.text((x, 627), str(value), font=self.bold[24], fill=INK)

        draw.rounded_rectangle((728, 124, 1154, 670), 9, outline=BORDER, fill=SURFACE)
        for lane, (finger, color) in enumerate(zip(FINGERS, self.colors)):
            x = lane_left(lane)
            fill = tuple(int(channel*.30 + 12) for channel in color) if lane in active else "#0d1724"
            draw.rounded_rectangle((x, LANE_TOP, x+LANE_W-6, 637), 5, fill=fill, outline=BORDER)
            draw.text((x+(LANE_W-6)/2, 145), finger.title(), font=self.bold[14], fill=color, anchor="mt")

        for index, note in enumerate(chart.notes):
            state = game.judge.states[index]
            if state not in (OPEN, TRACKING):
                continue
            y = HIT_LINE - (note.time - time) * (HIT_LINE - LANE_TOP) / SECONDS_VISIBLE
            tail_y = y - note.duration * (HIT_LINE - LANE_TOP) / SECONDS_VISIBLE
            x = lane_left(note.lane)
            color = self.colors[note.lane]
            if note.kind == "hold" and tail_y < HIT_LINE + 18 and y >= LANE_TOP:
                lower = HIT_LINE + 3 if state == TRACKING else min(HIT_LINE + 18, y)
                upper = max(LANE_TOP, tail_y)
                if lower > upper:
                    draw.rounded_rectangle((x+15, upper, x+LANE_W-21, lower), 5,
                                           fill=tuple(int(c*.45) for c in color), outline=color, width=2)
            if LANE_TOP + 7 <= y <= HIT_LINE + 17 and state == OPEN:
                draw.rounded_rectangle((x+9, y-7, x+LANE_W-15, y+7), 5, fill=color)
                if note.kind == "flick":
                    center = x + (LANE_W-6) / 2
                    direction = note.direction
                    draw.polygon(((center-8, y+direction*4), (center+8, y+direction*4),
                                  (center, y-direction*5)), fill=PAPER)

        for lane, color in enumerate(self.colors):
            x = lane_left(lane)
            draw.rounded_rectangle((x+3, HIT_LINE-10, x+LANE_W-9, HIT_LINE+9), 5,
                                   fill=color if lane in active else None, outline=color, width=2)
            draw.text((x+(LANE_W-6)/2, 618), "Contact" if lane in active else "—",
                      font=self.fonts[13], fill=color if lane in active else MUTED, anchor="mm")
        draw.text((747, 647), f"Failed flicks  {score.failed_flicks}", font=self.fonts[13], fill=MUTED)
        draw.text((26, 699), "R  Replay       Space  Pause       Esc  Close", font=self.fonts[14], fill=MUTED)
        draw.text((1154, 699), "Tap  ·  Hold  ·  Flick ↑ toward palm, ↓ away", font=self.fonts[14],
                  fill=MUTED, anchor="ra")
        return image


def run_window(game, controller, label, args):
    import glfw
    from PIL import Image

    if not glfw.init():
        raise RuntimeError("GLFW could not open a display. Use --headless for a terminal replay.")
    try:
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        if args.snapshot:
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(WIDTH, HEIGHT, "Touch Circuit", None, None)
        if not window:
            raise RuntimeError("GLFW could not create the game window.")
        glfw.make_context_current(window)
        glfw.swap_interval(0 if args.snapshot else 1)
        model = game.model
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        scene = mujoco.MjvScene(model, maxgeom=500)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera("rhythm").id
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        option.sitegroup[:] = 0
        display = mujoco.MjData(model)
        hud = Hud()
        base_colors = [model.geom(f"lane_{lane}").rgba.copy() for lane in range(4)]
        chart = game.chart
        paused, replay = False, False

        def on_key(_, key, __, action, ___):
            nonlocal paused, replay
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key == glfw.KEY_SPACE:
                paused = not paused
            elif key == glfw.KEY_R:
                replay = True

        glfw.set_key_callback(window, on_key)
        start = monotonic()
        offset = -.55
        finished = None
        while not glfw.window_should_close(window):
            now = monotonic()
            if replay:
                game.reset(chart)
                replay, paused = False, False
                offset, start, finished = -.25, now, None
            if paused:
                offset, start = game.time, now
            desired = args.at if args.snapshot else offset + (now - start) * args.speed
            while game.time < desired and not game.done and not paused:
                game.step(controller)
            if game.done and finished is None:
                finished = now
                print(json.dumps(game.judge.score.record()), flush=True)
            status = "Complete" if game.done else ("Paused" if paused else ("Ready" if desired < 0 else "Playing"))
            for lane, (color, initial) in enumerate(zip(COLORS, base_colors)):
                model.geom(f"lane_{lane}").rgba[:] = (*(value * .74 for value in color), 1) if lane in game.lanes else initial
            display.qpos[:] = game.data.qpos
            display.qvel[:] = game.data.qvel
            mujoco.mj_forward(model, display)
            mujoco.mjv_updateScene(model, display, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)

            width, height = glfw.get_framebuffer_size(window)
            screen = mujoco.MjrRect(0, 0, width, height)
            overlay = hud.paint(game, label, args.speed, status)
            if (width, height) != overlay.size:
                overlay = overlay.resize((width, height), Image.Resampling.BILINEAR)
            pixels = np.asarray(overlay).astype(np.uint8, copy=False)
            mujoco.mjr_drawPixels(np.ascontiguousarray(pixels[::-1]).ravel(), None, screen, context)
            x, y, w, h = HAND_RECT
            viewport = mujoco.MjrRect(round(x * width / WIDTH), round((HEIGHT-y-h) * height / HEIGHT),
                                      round(w * width / WIDTH), round(h * height / HEIGHT))
            mujoco.mjr_render(viewport, scene, context)
            if args.snapshot:
                rgb = np.empty((height, width, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(rgb, None, screen, context)
                frame = Image.fromarray(rgb[::-1])
                frame.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(args.snapshot)
                break
            glfw.swap_buffers(window)
            glfw.poll_events()
            if args.once and finished is not None and now - finished > .75:
                break
        context.free()
        glfw.destroy_window(window)
    finally:
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", choices=(*STAGES, "generated", *STRESS_FAMILIES, *CHALLENGE_FAMILIES, *HOLDOUT_FAMILIES),
                        default="signature")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bpm", type=int, default=145)
    parser.add_argument("--seed", type=int, default=917401)
    parser.add_argument("--phrases", type=int)
    parser.add_argument("--friction-factor", type=float, default=1.)
    parser.add_argument("--wrist-stiffness-factor", type=float, default=1.)
    parser.add_argument("--timestep-ms", type=float, help="Physics timestep for replay, in milliseconds")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--at", type=float, default=1.097)
    args = parser.parse_args()
    if not .10 <= args.speed <= 4 or not 60 <= args.bpm <= 220 or not np.isfinite(args.at) or args.at < 0:
        parser.error("Use speed .1–4×, tempo 60–220 BPM, and a nonnegative snapshot time.")
    if args.seed < 0 or args.phrases is not None and args.phrases < 1:
        parser.error("Use a nonnegative seed and at least one phrase.")
    try:
        factors = Factors(args.friction_factor, args.wrist_stiffness_factor,
                          timestep_s=None if args.timestep_ms is None else args.timestep_ms / 1000.)
    except ValueError as error:
        parser.error(str(error))
    rng = np.random.default_rng(args.seed)
    if args.chart in STAGES:
        chart = STAGES[args.chart]
    elif args.chart == "generated":
        chart = generated_chart(rng, args.bpm, phrases=args.phrases or 5)
    elif args.chart in CHALLENGE_FAMILIES:
        chart = challenge_chart(rng, args.bpm, args.chart, args.phrases or 5)
    elif args.chart in HOLDOUT_FAMILIES:
        chart = holdout_chart(rng, args.bpm, args.chart, args.phrases or 4)
    else:
        chart = stress_chart(rng, args.bpm, args.chart, args.phrases or 4)
    policy = load_policy(args.checkpoint) if args.checkpoint else FingerPolicy(SCRIPT_WEIGHTS)
    game = Game()
    Dynamics(game).apply(factors)
    if args.headless:
        judge = game.run(chart, policy)
        print(chart.name, json.dumps(judge.score.record()))
        return
    game.reset(chart)
    run_window(game, policy, "Checkpoint" if args.checkpoint else "Scripted", args)


if __name__ == "__main__":
    main()
