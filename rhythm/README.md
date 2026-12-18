# Touch Circuit

The Shadow Hand plays five tiles on a fixed touchscreen by sliding its forearm sideways. Two side positions each cover four adjacent tiles. At midline the hand spreads its fingers to play chords that use both outer tiles. The three midline poses and two side poses cover every four-tile combination. The hand reuses the repository's Menagerie meshes, distal collision shapes, finger joints, and coupled tendons. The wrist pitches passively within ±5° joint limits with a return spring and damping. The policy drives the lateral slide and 12 finger actuators. Four-lane charts use the original fixed mount.

## Run locally

Use the project's Python 3.12 virtual environment and install the root `requirements.txt`. The desktop demo opens a MuJoCo and GLFW window. Press **R** to replay, **Space** to pause, or **Esc** to close. [Watch the recorded replay](preview.mp4).

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rhythm.demo
.venv/bin/python -m rhythm.demo --chart five-lane --bpm 185 --seed 77
.venv/bin/python -m rhythm.demo --chart relay --bpm 185 --seed 81
.venv/bin/python -m rhythm.demo --chart sprint --bpm 185 --seed 7628504
.venv/bin/python -m rhythm.demo --chart spread --speed 0.5
.venv/bin/python -m rhythm.demo --chart quartets --speed 0.5
.venv/bin/python -m rhythm.demo --chart span --speed 0.5
.venv/bin/python -m rhythm.demo --chart transfer --bpm 185 --seed 14058300
.venv/bin/python -m rhythm.demo --chart bridge --speed 0.5
.venv/bin/python -m rhythm.demo --chart counterstep --bpm 145 --seed 31974500
.venv/bin/python -m rhythm.demo --chart medley --bpm 145 --seed 34014541
```

### Five-lane training and verification

The default **Crossfade** chart uses all five tiles, with chords, a hold, repeated taps, and flicks. The packaged [moving-hand checkpoint](checkpoint_mobile.json) hit 15/15. With the slide parked it hit 12/15 and could no longer reach Tile 1. With panel contact disabled it continued moving and scored 0/15.

On 168 fresh charts at 100, 145, and 185 BPM, the updated checkpoint scored 4,877/4,878 nominal, 4,876/4,878 with higher friction and a softer wrist, and 4,878/4,878 when that condition ran at a 0.25 ms physics step. The hand hit all 432 fast transfer notes in each setting, with zero broken holds across the full bank. The audit of the earlier release found that training reduced mean timing error from 3.915 ms to 2.083 ms using the same motion rules, with four fewer nominal hits than scripted finger weights. [Follow-up results](experiments/mobile_followup_results.json) · [Earlier audit](experiments/mobile_results.json)

Cross-entropy reinforcement learning tuned the finger and slide timing. The controller uses fresh contact to prepare the next move and short chart lookahead to select a side or midline stance. The release uses seed 41989 from the varied-physics-step runs. Held Reach verifies continuous outer-tile holds while other fingers tap and repeat. Four Across verifies all five four-tile combinations. [Experiment notes](experiments/NOTES.md)

### Paired outer flicks

**Pulse Bridge** moves the hand to midline to swipe on both outer tiles in the same phrase, sometimes while another finger holds. The demo scores 12/13 with no extra touches and zero hits with contact disabled. Across 30 fresh Bridge charts, the moving-hand and contact feedback hit 598/642 nominal, 579/642 under grippy/soft physics, and 532/642 at a 0.25 ms timestep in that condition. The earlier release hit 378, 377, and 367. Most remaining fine-step misses are away flicks that time out. Use `--chart bridge-mix` for a generated chart using the same checkpoint. [Bridge replay](bridge-preview.mp4) · [Bridge results](experiments/mobile_bridge_results.json)

### Repeated reversals and continuous play

**Counterstep** asks one finger to reverse flick direction twice before the hand moves across the panel again. The controller estimates whether the current swipe can finish before the next press and retracts when it needs time for a fresh touch. Across 32 new Counterstep charts per physics setting, the repeat recovery scored 810/892 nominal, 756/892 grippy/soft, and 716/892 at a 0.25 ms step under grippy/soft physics. The earlier Bridge checkpoint scored 812, 720, and 642. The recorded 145 BPM replay hit 28/29 with no extra touches. [Counterstep replay](counterstep-preview.mp4) · [Counterstep results](experiments/mobile_counterstep_results.json)

The current Counterstep checkpoint shortens the outward swipe. In a separate four-family holdout it gained 12 hits across four physics settings and reduced extra touches from 134 to 117. The optional precision checkpoint also delays the approach when the measured wrist is already pitched down. At 0.25 ms it landed 705/792 notes versus 693/792 before these adjustments, with away timeouts falling from 46 to 24. Mean timing error rose from 4.72 to 5.10 ms in that condition. [Away-flick results](experiments/mobile_away_results.json)

```sh
.venv/bin/python -m rhythm.demo --chart counterstep --bpm 145 --seed 31974500 --timestep-ms .25 --checkpoint rhythm/checkpoint_counterstep_precision.json
```

**Circuit Set** plays nine chart families back to back with changing tempos and a single hand and scoring session. Its mount-randomized checkpoint completed the documented 37.52-second replay with 326/330 hits, 64 carriage crossings, and no extra touches or broken holds. Disabling fingertip contact scored zero on the same replay. Use `--chart medley` to play it. [Sustained-play and training results](experiments/mobile_counterstep_results.json)

```sh
.venv/bin/python -m rhythm.mobile_evaluate --checkpoint rhythm/checkpoint_mobile.json --seed 19012700 --per-tempo 8 --perturb --mechanics rhythm/experiments/mobile_contact_mechanics.json --sprint --wide --quartets --span --transfer
.venv/bin/python -m rhythm.train --suite mobile --seed 24509 --iterations 8 --population 12 --cases 10 --tempos 106 126 156 174 196 --profile rhythm/experiments/mobile_profile.json --motion-bounds rhythm/experiments/mobile_motion_bounds.json --domain rhythm/experiments/training_domain_randomized.json --warm-start rhythm/checkpoint_precision.json --state rhythm/experiments/runs/mobile-retrain/search_state.json --output rhythm/experiments/runs/mobile-retrain/checkpoint.json
```

### Four-lane replays

```sh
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
