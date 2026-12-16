# Touch Circuit

The Shadow Hand plays four lanes on a fixed touchscreen. The hand reuses the repository's Menagerie meshes, distal collision shapes, finger joints, and coupled tendons. The forearm stays mounted and the wrist pitches passively within ±5° joint limits with a return spring and damping. The thumb and little-finger metacarpal stay parked. The policy drives 12 finger actuator targets and compensates for wrist pitch through proximal finger flexion.

## Run locally

Use the project's Python 3.12 virtual environment and install the root `requirements.txt`. The desktop demo opens a MuJoCo and GLFW window. Press **R** to replay, **Space** to pause, or **Esc** to close.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rhythm.demo --chart signature --speed 0.5
.venv/bin/python -m rhythm.demo --chart signature --checkpoint rhythm/checkpoint_trained.json
.venv/bin/python -m rhythm.demo --chart generated --bpm 185 --checkpoint rhythm/checkpoint_trained.json
```

Use `--chart basics` for single taps and chords and `--chart flicks` for both flick directions. `--headless` works with either controller and prints the final score without opening a window. Playback speed affects wall-clock playback only.

## Trained coordination checkpoint

The [trained checkpoint](checkpoint_trained.json) combines policy search on composed charts with finger-only coordination for same-direction flick pairs. It scored 272/272 on the initial benchmark and 4/4 on the signature with 3.75 ms mean timing error. Disabling panel contact scored 0/4. A matched check reproduced the experimental controller's complete results on 144 chart trials from three training seeds.

```sh
.venv/bin/python -m rhythm.demo --chart parallel_flicks --bpm 185 --seed 12998500 --checkpoint rhythm/checkpoint_trained.json
.venv/bin/python -m rhythm.evaluate --checkpoint rhythm/checkpoint_trained.json --per-tempo 4
```

The original [benchmark checkpoint](checkpoint.json) and the earlier [composed checkpoint](checkpoint_composed.json) are available for comparison. See the [recorded metrics](experiments/results_summary.json) and [experiment notes](experiments/NOTES.md) for the charts, seeds, and mechanics settings. The local `experiments/runs` directory holds full traces, optimizer states, and saved sources. Use `python -m rhythm.experiments.resume` with a saved source directory when continuing a run after the code has changed.

The [precision checkpoint](checkpoint_precision.json) uses a more open initial away-flick pose. At a 0.25 ms physics step it recovered all five misses on this replay. The controller still updates every 4 ms.

```sh
.venv/bin/python -m rhythm.demo --chart flick_repeats --bpm 185 --seed 16938500 --timestep-ms .25 --checkpoint rhythm/checkpoint_precision.json
```

## Composed charts checkpoint

The [composed checkpoint](checkpoint_composed.json) plays short-offset opposite flicks and uses active finger retraction after a completed gesture. Wrist-rate feedback also helps sustain holds when other fingers move. The controller still drives only the finger joints. The [experiment notes](experiments/NOTES.md) cover matched comparisons across three training seeds and changes in panel friction and passive wrist stiffness.

```sh
.venv/bin/python -m rhythm.demo --chart signature --checkpoint rhythm/checkpoint_composed.json
.venv/bin/python -m rhythm.demo --chart staggered_flicks --bpm 185 --seed 8548500 --checkpoint rhythm/checkpoint_composed.json
.venv/bin/python -m rhythm.demo --chart flick_repeats --bpm 185 --seed 7368501 --friction-factor 1.25 --wrist-stiffness-factor 1.25 --checkpoint rhythm/checkpoint_composed.json
```

Use `--seed` and `--phrases` to reproduce a generated stress chart. A separate tabulation of `no onset`, `contact lost`, and `timed out` distinguishes missed flicks in evaluation. The signature itself checks a continuous index hold, the middle and ring chord, and a second ring contact after it has lifted.

## Mixed-trained checkpoint

The [mixed-trained checkpoint](checkpoint_mixed.json) uses contact and wrist feedback to coordinate overlapping holds, opposed flicks, and fast repeats. During a flick, it measures fingertip displacement along the panel and returns the finger after enough travel. Training used separate ordinary and stress charts.

```sh
.venv/bin/python -m rhythm.demo --chart signature --checkpoint rhythm/checkpoint_mixed.json
.venv/bin/python -m rhythm.demo --chart generated --bpm 185 --checkpoint rhythm/checkpoint_mixed.json
```

Three independent training seeds played the same fresh charts at 100, 145, and 185 BPM. The fixed profile uses the original learned weights and adds feedback for overlapping notes.

| Chart family | Original hits | Fixed profile | Mixed training hits | Mixed timing MAE |
| --- | ---: | ---: | ---: | ---: |
| Standard | 3247/3405 | 3398/3405 | 3400/3405 | 2.81 ms |
| Opposed flicks | 671/1260 | 1247/1260 | 1258/1260 | 5.32 ms |
| Holds with flicks | 817/1260 | 1257/1260 | 1260/1260 | 3.96 ms |
| Repeated flicks | 713/1260 | 1190/1260 | 1211/1260 | 5.43 ms |

Mixed training reduced extra touches from 32 to 15 and broken holds from seven to two compared with the fixed profile. On a separate repeat chart bank, the packaged checkpoint's repeat feedback raised the three-seed score from 2,079/2,160 to 2,112/2,160. Extra touches and toward flick losses both fell from 14 to zero. The remaining 48 away timeouts came from one seed at 185 BPM. Every signature and contact-disabled control passed. The [fixed-profile checkpoint](checkpoint_coordination.json) and [experiment notes](experiments/NOTES.md) include the steps to reproduce the comparisons.

## Original checkpoint verification

```sh
.venv/bin/python -m rhythm.evaluate --script-only
.venv/bin/python -m rhythm.train --seed 41 --iterations 7 --population 12 --cases 3
.venv/bin/python -m rhythm.evaluate --checkpoint rhythm/checkpoint.json --per-tempo 4
```

## Contact and training

- A touch starts on a loaded distal-mesh collision with the touchscreen. Its contact position determines the lane. The same fingertip must leave the panel before it can register another touch. Touches are sampled every 1 ms of simulation time, with controller updates every 4 ms.
- The hit window is ±45 ms. A hold scores only when the initiating fingertip stays in contact in its lane through the end. A flick needs at least 7 mm of signed fingertip displacement along the panel within 145 ms, with uninterrupted contact in the lane. Timing error is the difference between the note time and the first contact time. The HUD shows the mean unsigned error for successful notes.
- The 200 ms chart lookahead, joint positions and velocities, and fingertip contacts feed a structured policy. Cross-entropy reinforcement learning adjusts its approach lead, tap dwell, state feedback, and flick sweep rate from episode returns. The zero-weight baseline uses the same motion primitives. Training started with tap, chord, repeat, and hold phrases, then added flicks. The chosen checkpoint came from separate validation charts. The held-out charts use distinct random seeds and BPMs.

## Measured results

| Scripted stage | Hits | Misses | Extra touches | Broken holds | Timing MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| First Contact | 8/8 | 0 | 0 | 0 | 1.88 ms |
| Held Line | 4/4 | 0 | 0 | 0 | 2.75 ms |
| Switchback | 8/8 | 0 | 0 | 0 | 3.88 ms |

Both basic chords had 0 ms between fingertip contacts at 1 ms measurement resolution. In Held Line, the index stayed down for 938 ms, and the ring was off the panel for 246 ms before its second tap. Wrist pitch ranged from about −3.21° to neutral across the scripted charts. With panel contact disabled the same controller scored 0/4. Additional controls verified that a held contact could not score a second tap, early release broke a hold, and an opposite-direction movement failed a flick.

The checkpoint trained with the compliant wrist for 332 rollouts including selection. Validation reward per note rose from 1.653 for the zero-weight policy to 1.842. The checkpoint scored 4/4 on Held Line with 0.75 ms timing MAE. On four unseen charts at each tempo:

| Tempo | Trained hits | Misses | Extra touches | Broken holds | Failed flicks | Timing MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 BPM | 86/89 | 3 | 1 | 0 | 3 | 1.55 ms |
| 145 BPM | 84/87 | 3 | 2 | 0 | 3 | 3.04 ms |
| 185 BPM | 94/96 | 2 | 1 | 0 | 2 | 2.68 ms |

The checkpoint hit 264/272 notes. The zero-weight policy hit 257/272 and the calibrated script hit 260/272. The checkpoint reduced the timing error at every tempo compared with both. Its missed notes were four away flicks that timed out and four toward flicks that lost contact. [Recorded checks and comparisons](results.json) · [Training record and checkpoint](checkpoint.json)
