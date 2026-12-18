# Flick experiments

The demo uses `rhythm/checkpoint_mixed.json`. It scored 4/4 on Held Line and 272/272 on the initial benchmark. Its mixed training and repeat feedback were validated on separate charts at 100, 145 and 185 BPM. Keep `rhythm/checkpoint.json` as the frozen baseline. The latest sections below give the faster-training comparison and the commands to reproduce each result.

```sh
.venv/bin/python -m rhythm.demo --chart signature --checkpoint rhythm/checkpoint_mixed.json
```

The saved `rhythm/checkpoint.json` reproduced 4/4 on the signature (0.75 ms mean absolute timing error) and 264/272 on 12 evaluation charts. `baseline.log` includes the contact-disabled, lift, hold, and opposite-direction controls. `baseline_flick_trace.json` stores the checkpoint digest, resolved BPM and seed for each chart, and 1 ms samples for each missed flick.

All four away misses stayed in contact until the 145 ms deadline and reached only 5.63–6.81 mm of the needed 7 mm. They made initial contact about 10–13 ms early and reached wrist pitches from −2.19° to −2.90° at timeout. All four toward misses started within 2.32 ms of the note and lost contact 32–39 ms later, after 1.33–1.94 mm of maximum in-contact travel. These traces distinguish the failure modes without proving wrist motion caused either one.

## Commands

```sh
.venv/bin/python -m rhythm.evaluate > rhythm/experiments/baseline.log
.venv/bin/python -m rhythm.flick_trace --output rhythm/experiments/baseline_flick_trace.json
.venv/bin/python -m rhythm.experiments.paired_flick_probe
```

The paired probe varies one motion setting at a time on the original charts. Use its results for diagnosis only. Next, validate a selected motion on new training seeds, then check fresh placement-independent rhythm charts at 100, 145 and 185 BPM. Keep the original checkpoint for comparison.

### Paired probe completed

A 70 ms toward sweep raised the original matched-chart score from 264/272 to 268/272, with zero toward misses and four away misses. An 82 ms sweep tied, so the shorter correction was selected before testing fresh charts. Changing the away sweep duration or distal end target did not improve the original score. The 1.83 rad away preparation traded one flick miss for another note failure, so it was not selected.

### Fresh validation started

The fixed 70 ms minimum toward sweep is paired with the learned sweep for the saved checkpoint and independent training seeds 137 and 509. Each seed uses the normal seven-iteration trainer. The fresh chart seeds are 741000 through 741007 (100 BPM), 741450 through 741457 (145 BPM), and 741850 through 741857 (185 BPM). Each completed seed checkpoint and matched result is saved atomically. The command skips completed entries when resumed.

```sh
.venv/bin/python -u -m rhythm.experiments.validate_toward
```

### Fresh validation completed

On 24 fresh charts across three checkpoints, the 70 ms minimum moved hits from 1581/1629 to 1589/1629. The saved checkpoint changed 524 → 532, seed 137 changed 529 → 530, and seed 509 changed 528 → 527. All three candidate signature runs scored 4/4, and all three contact-disabled controls scored zero. See `toward_validation.json` for per-tempo timing, extra touches, and directional failures. The one-note regression at seed 509 leaves the minimum a candidate. The shipped checkpoint remains the reference.

The fresh toward candidate reduced toward failures 11 → 2 and extra touches 25 → 11. Away timeouts stayed at 31, and broken holds increased 2 → 3. Timing MAE was effectively unchanged (2.953 → 2.950 ms).

### Away start-pose diagnostic

The next matched probe varies the initial curled contact pose for away flicks while holding toward commands and scoring constant. The default motion and checkpoint are unchanged. Resume with `.venv/bin/python -m rhythm.experiments.paired_flick_probe --away-start`. Each arm is saved to `away_start_probe.json`.

### Away probe completed

An initial distal tendon target of 1.25 rad fixed all four away timeouts on the original charts, moving 264/272 → 268/272 with all four toward failures still present. Initial proximal targets had no measurable effect on that test set. Keep this candidate separate from the 70 ms toward sweep until both are tested in a paired ablation on new charts across all three saved checkpoints.

Resume by running `.venv/bin/python -m rhythm.experiments.paired_flick_probe --away-start` to confirm the ten saved arms, then lock 1.25 rad and compare baseline, toward-only, away-only, and combined variants using new chart seeds at all three tempos. The latest validated improvement and its extra broken hold are recorded above.

### Four-way flick ablation started

The best candidate so far is the 70 ms toward minimum, validated across three checkpoints with 1589/1629 hits and one additional broken hold. Freeze 1.25 rad for the away candidate and pair all four profiles on 48 fresh six-phrase charts across 100, 145, and 185 BPM. The config lists chart seeds and checkpoints. The report saves each matched chart as it completes. Confidence intervals resample charts by tempo and keep each chart's three checkpoints together.

```sh
.venv/bin/python -u -m rhythm.experiments.paired --config rhythm/experiments/flick_ablation_config.json --out rhythm/experiments/runs/flick-ablation --workers 4
```

### Four-way ablation completed

On 48 new charts across three checkpoint seeds, hits were 3803/3942 for baseline, 3827 for toward-only, 3896 for away-only, and 3920 for combined. The combined effect was +2.97 percentage points with a tempo-stratified, paired chart-bootstrap 95% interval of +2.19 to +3.78 points. Extra touches fell 54 → 3 and failed flicks 135 → 18. Combined timing MAE was 3.451 ms versus 3.113 ms, and broken holds rose 2 → 3. The extra hold failure occurred on seed 509, chart seed 794510 at 145 BPM. Contact and signature controls passed for every arm.

The original eight misses and the combined replay are saved in `baseline_contact_audit.json` and `combined_contact_audit.json`. Fixed-palm displacement shows that the wrist contribution at peak travel helped all four original away misses by 1.93–2.68 mm. The fingers supplied only 3.50–4.13 mm. The toward losses occurred at 9.5–14.1 N peak loaded contact and about 1.33–1.94 mm of realized travel. The combined controller recovered all eight chart notes. These absolute forces belong to the simulator.

### Multi-seed profile training started

The combined fixed profile is the current best on the unseen ablation charts. Preserve it as a control. Train seeds 41, 137, and 509 on the same stage schedule and random streams as their original versions, with the away start at 1.25 rad and a learnable 70–82 ms toward sweep. The trainer saves its search state after every iteration.

```sh
for training_seed in 41 137 509; do
  run="rhythm/experiments/runs/flick-train-$training_seed"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.train --seed "$training_seed" --profile rhythm/experiments/flick_training_profile.json --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
done
```

### Training completed and independent retraining validation started

Seeds 41, 137 and 509 completed 332, 324 and 316 rollouts respectively. Their validation returns per note were 1.959, 1.946 and 1.929. All three completed the signature 4/4 with 0.50–0.75 ms timing MAE. Their learned toward durations fell between 76.6 and 78.1 ms. Checkpoints, optimizer/RNG states, and logs are stored in the three `runs/flick-train-*` directories.

The combined fixed profile is still the best verified candidate (3920/3942). Pair the original, fixed-profile, and newly trained checkpoints on 36 other fresh charts. The report includes matched timing changes on notes hit by both policies.

```sh
.venv/bin/python -u -m rhythm.experiments.paired --config rhythm/experiments/flick_retraining_validation_config.json --out rhythm/experiments/runs/flick-retraining-validation --workers 4
```

### Independent retraining validation completed

On 36 additional fresh charts and three training seeds, the original scored 2844/2940, fixed motion scored 2928, and retraining scored 2926. Fixed motion recovered 84 hits with the same five broken holds as the original and six rather than 46 extras. Retraining had one more broken hold, nine extras, and lower timing MAE (3.176 ms vs 3.466 ms). Comparing only notes hit by both controllers, timing MAE changed by −0.024 ms for fixed motion and −0.243 ms for retraining. The fixed profile remains the best verified for hit rate and hold preservation.

All seven remaining fixed-profile flick misses in this test occurred at 185 BPM. Across the three checkpoints the away timeouts were concentrated on the same two chart seeds, 1661500 and 1661501. The residual traces are in `residual_flick_audit.json`. The extra broken hold in the earlier ablation was a 1 ms contact loss on the little finger, 19 ms after the second fingertip of a chord landed.

### Directional refinement started

The fixed profile is the reference (2928/2940). Compare individual changes to away prep, initial pose, endpoint, delay and release, plus a slower toward sweep and two stronger hold commands. The manifest uses 18 development charts and four previously diagnosed charts. These results select candidates. Additional untouched charts will test the selection.

```sh
.venv/bin/python -u -m rhythm.experiments.paired --config rhythm/experiments/flick_refinement_config.json --out rhythm/experiments/runs/flick-refinement --workers 5
```

### Directional refinement completed and independent confirmation started

On the development charts, dropping the away initial tendon target from 1.25 to 1.16 rad scored 1729/1734 versus 1722/1734. It recovered all six away timeouts and the one broken hold in the fixed reference, with five versus six extra touches. The shorter away wait and more extended endpoint did not recover those timeouts. Stronger hold offsets removed the one observed broken hold and added other contact errors. The existing 1.25 rad fixed profile remains the best independently verified controller.

Freeze the 1.16 rad variant and compare it with the original and 1.25 rad controller on 48 new ordinary charts. Separately test simultaneous opposed flicks, held notes during flicks, and repeated flicks using three fixed stress families. Each config resolves the seeds at every tempo.

```sh
for family in standard opposed_flicks hold_with_flicks flick_repeats; do
  run="rhythm/experiments/runs/flick-confirm-$family"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/flick_confirmation_$family.json" --out "$run" --workers 4 | tee -a "$run/run.log"
done
```

### Pose confirmation completed and shared-wrist coordination experiments started

With the 1.16 rad away start, the controller hit 3884/3894 on 48 new ordinary charts. The 1.25 rad controller hit 3879 and the original hit 3712. The refined controller kept two broken holds, the same as the original, and reduced extra touches from 80 to four. Its gains over the original have a +3.39 to +5.50 percentage-point paired interval. On the engineered stress families, the refined controller hit 1009/1260 simultaneous opposite-direction flick charts, 1049/1260 hold-with-flick charts, and 1044/1260 repeat-flick charts. Hold-with-flick trials exposed 193 broken holds vs 101 for the original. The repeat family still missed 84 away flick onsets.

Use the refined profile as the reference for three paired development probes. Change finger timing for simultaneous opposite flicks, add a wrist-angle, wrist-velocity or scheduled hold compensation, and test release after measured progress. The release controller tracks actual continuous pad travel without reading the judge. The panel, wrist, judge and timing windows stay the same.

```sh
for family in opposed_flicks hold_with_flicks flick_repeats; do
  run="rhythm/experiments/runs/stress-control-$family"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/stress_control_development_$family.json" --out "$run" --workers 5 | tee -a "$run/run.log"
done
```

### Coordination development completed and contact stabilization started

On the developed repeat-flick charts, releasing after measured 7 mm travel raised hits from 1044 to 1193 of 1260, restored all 84 missed away onsets, and lowered extra touches 62 → 4. The longer 7.3 and 7.8 mm delays trailed the 7 mm version. On held-flick charts, a 0.10 rad preload raised hits 1049 → 1201 and lowered hold breaks 193 → 1, while costing 35 toward flicks. On opposed flicks, staggering schedules gave at best 1033/1260 hits at the cost of more extra touches, or 1021/1260 with fewer extras and higher onset error. No stagger was selected.

An event audit sorted all 79 hold breaks from the saved checkpoint into the vicinity of an away flick. The 10th, 50th and 90th percentiles were −4.8, +2.0 and +12.0 ms from the nearest away chart onset. Use that evidence to shorten the hold pulse and aim it only at away starts. For opposed flicks, compare support driven by measured wrist position, measured wrist velocity, and fixed finger flexion. The selected contact-release mode remains a candidate until combined and fresh checks.

```sh
.venv/bin/python -m rhythm.experiments.audit_hold_breaks --config rhythm/experiments/stress_control_development_hold_with_flicks.json --out rhythm/experiments/hold_stress_break_context.json
for family in hold_with_flicks opposed_flicks; do
  run="rhythm/experiments/runs/stress-contact-$family"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/stress_contact_development_$family.json" --out "$run" --workers 5 | tee -a "$run/run.log"
done
```

### Wrist stiffness diagnostic started

Replay the saved refined controller on previously evaluated hold/flick and opposed-flick charts while changing only passive wrist stiffness and damping. Spring preload torque remains the same at neutral. This is a mechanical counterfactual for contact coupling. The configured wrist and checkpoint in the game are unchanged.

```sh
.venv/bin/python -u -m rhythm.experiments.wrist_coupling
```

### Contact stabilization and wrist-stiffness experiments completed

On opposed flicks, compensating the toward finger for wrist pitch under a simultaneous away flick raised hits 1009 → 1230 of 1260 and lowered extras 557 → 72 at gain 3.2. Velocity feedback alone did not recover the lost flicks. The short away-only hold pulse with contact-triggered release improved held-flick hits 1049 → 1204 and reduced breaks 193 → 55. The longest pulse preserved more holds and interrupted more toward flicks.

The stiffness counterfactual supports the shared-wrist explanation. At the same seed and motion parameters, raising stiffness 2.5× lifted held-flick hits from 337/420 to 420/420. Raising it 6× reduced the largest opposed-flick pitch excursion from 4.13° to 0.69° and increased hits from 336/420 to 417/420. This is a diagnostic result. The refinement retains the nominal passive wrist.

### Coordination refinement started

Test more precise pulse tails and wrist gains, individually and with measured-travel release. Standard development charts now also test positive timing shifts for isolated away flicks. On the earlier fresh standard set, the away onset median was about 15 ms early across tempos, with checkpoint medians from 11.9 to 26.7 ms early. This timing probe will leave simultaneous opposite-direction scheduling alone.

```sh
for family in standard hold_with_flicks opposed_flicks; do
  run="rhythm/experiments/runs/coordination-refinement-$family"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/coordination_refinement_$family.json" --out "$run" --workers 5 | tee -a "$run/run.log"
done
```

### Coordination refinement completed and combined confirmation started

The 120 ms away-only hold preload with contact-triggered release scored 1258/1260 on the held-flick development suite, with one broken hold and two extras. A 3.6 wrist-angle gain for toward fingers during simultaneous opposite flicks plus measured-travel release scored 1245/1260 in that family, with 15 extras. The maximum negative wrist pitch there was −3.96°, within the existing joint limits. In ordinary development charts, an 8 ms isolated away delay retained 1729/1734 and reduced timing MAE from 4.426 to 3.932 ms. Larger delays cost notes.

Freeze the three coordination changes and test them together, with and without the 8 ms delay, on new standard and stress charts. Use the original and the previously confirmed refined profile as controls, with the same three training checkpoints. The original checkpoint remains the reference. The currently strongest independently validated ordinary score remains 3884/3894.

```sh
for family in standard opposed_flicks hold_with_flicks flick_repeats; do
  run="rhythm/experiments/runs/coordinated-confirm-$family"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/coordinated_confirmation_$family.json" --out "$run" --workers 5 | tee -a "$run/run.log"
done
```

### Combined controller confirmed

The timed coordination profile is now packaged as `rhythm/checkpoint_coordination.json` using the original seed-41 weights and a version-2 motion profile. The original `rhythm/checkpoint.json` is still the frozen comparison.

| Fresh chart family | Original hits | Coordinated with timing shift | Extra touches | Broken holds |
| --- | ---: | ---: | ---: | ---: |
| Standard | 4672/4863 | 4858/4863 | 86 → 6 | 4 → 3 |
| Simultaneous opposite flicks | 869/1620 | 1605/1620 | 1604 → 15 | 0 → 0 |
| Holds with flicks | 1027/1620 | 1614/1620 | 475 → 6 | 141 → 3 |
| Repeated flicks | 907/1620 | 1525/1620 | 384 → 15 | 0 → 0 |

The 8 ms delay cost one hit each on standard and repeated charts versus the same coordination controller with no delay. It improved timing across all four families, including 3.402 → 3.032 ms on standard and 8.636 → 6.324 ms on repeated charts, and reduced stress hold breaks from four to three. Nominal five-degree wrist limits held in the confirmed controller trials. All matched signature and contact-disabled checks passed. Per-tempo and per-checkpoint reports are in `runs/coordinated-confirm-*`.

```sh
.venv/bin/python -m rhythm.demo --chart signature --checkpoint rhythm/checkpoint_coordination.json
.venv/bin/python -m rhythm.demo --chart generated --bpm 185 --checkpoint rhythm/checkpoint_coordination.json
```

### Physics robustness started

The current packaged coordination checkpoint is the reference candidate. Compare it with the original on matched seeds under ±25% fingertip/screen sliding friction and ±20–25% passive wrist stiffness, plus two joint perturbation corners. The script records the actual effective friction seen at a MuJoCo fingertip-panel contact and saves each completed factor. This is simulation sensitivity evaluation, with the nominal scene left intact.

```sh
.venv/bin/python -u -m rhythm.experiments.physics_robustness --checkpoint rhythm/checkpoint_coordination.json --out rhythm/experiments/runs/physics-robustness/results.json
```

### Mixed-pattern training started

The packaged coordination checkpoint is the current best verified controller. The mixed curriculum retains the original tap/hold stages and samples ordinary, opposed, held-flick, and repeated-flick charts in the final stage. Train three seeds from their original learned weights while keeping the validated mechanics. Mixed checkpoint selection requires a clean 4/4 signature. A termination after the first saved iteration reproduced the same search and final parameters as uninterrupted training in the resume smoke test.

```sh
for seed in 41 137 509; do
  run="rhythm/experiments/runs/mixed-train-$seed"
  start="rhythm/experiments/checkpoint-seed-$seed.json"
  if [ "$seed" = 41 ]; then start=rhythm/checkpoint.json; fi
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.train --seed "$seed" --iterations 8 --population 12 --cases 8 --suite mixed --profile rhythm/experiments/coordinated_timed_profile.json --warm-start "$start" --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
done
```

### Physics robustness completed

On the matched 743-note set the coordinated checkpoint scored 733 nominal, 742 at 0.75× fingertip friction, 692 at 1.25× friction, 695 at 0.80× wrist stiffness, and 743 at 1.25× wrist stiffness. The two interaction corners scored 731 and 713. It beat the original across every factor. The worst isolated cases were high friction and a softer wrist, mostly on stress charts. The solver returned sliding coefficients 0.75, 1.0 and 1.25 at loaded contacts. The perturbation scales both fingertip and panel sliding coefficients, since equal-priority contacts take the higher value. [MuJoCo contact parameter rules](https://mujoco.readthedocs.io/en/3.1.6/modeling.html#contact-parameters)

### Mixed checkpoint confirmation protocol

After all mixed training seeds complete, compare each result with its original weights and the fixed-motion coordination profile on untouched charts. The profiles and seeds are pinned across all four families. Use the trained profiles only if this comparison supports their benefit, and preserve the fixed checkpoint as a fallback.

```sh
for family in standard opposed_flicks hold_with_flicks flick_repeats; do
  run="rhythm/experiments/runs/mixed-confirm-$family"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/mixed_confirmation_$family.json" --out "$run" --workers 5 | tee -a "$run/run.log"
done
```

### Away load-relief probe started

The packaged coordination checkpoint remains the strongest verified controller, including 733/743 at nominal and 692/743 at higher friction in the matched physics set. The new probe tests whether reducing the force command after a loaded away contact recovers high-friction flicks, using measured normal load only. It leaves the judge and nominal checkpoint alone. No condition is revealed to the controller.

```sh
.venv/bin/python -u -m rhythm.experiments.away_load_relief
```

### Mixed training completed and fresh validation started

Seed 41 ran 903 episodes and improved validation return per note 1.904 → 1.947. Seeds 137 and 509 each ran 886 episodes, improving 1.697 → 1.851 and 1.927 → 1.944. The earlier fixed candidate remains the best independently verified controller. The new warm-start checkpoints will now be tested against the fixed candidate and original weights on the new locked chart bank.

### Mixed training confirmed on fresh charts

| Family | Original hits | Fixed coordination hits | Mixed-trained hits | Fixed → mixed mean error |
| --- | ---: | ---: | ---: | ---: |
| Standard | 3247/3405 | 3398/3405 | 3400/3405 | 3.045 → 2.806 ms |
| Opposed flicks | 671/1260 | 1247/1260 | 1258/1260 | 7.323 → 5.318 ms |
| Holds with flicks | 817/1260 | 1257/1260 | 1260/1260 | 5.349 → 3.958 ms |
| Repeated flicks | 713/1260 | 1190/1260 | 1211/1260 | 6.422 → 5.434 ms |
| Total | 5448/7185 | 7092/7185 | 7129/7185 | |

Extra touches were 1,974 → 32 → 15 and broken holds were 100 → 7 → 2. The mixed policy scored 2390/2394 at 100 BPM, 2402/2406 at 145, and 2337/2385 at 185. Seeds 41, 137 and 509 scored 2385, 2361 and 2383 of 2395, versus 2368, 2341 and 2383 for their fixed-profile counterparts. Signature and contact-disabled gates passed on every seed. Seed 41 is the leading demo candidate. Remaining repeated-flick errors include 39 away timeouts and 10 toward contact losses. Two other toward flicks lost contact on opposed charts. Reports in `runs/mixed-confirm-*` contain the chart seed banks, per-tempo and per-seed breakdowns, checksums, and timings.

### Load-relief development sweep completed

A gain of 0.003 rad/N brought the fixed seed-41 controller from 692 to 706 hits on the 743-note high-friction set, with extra touches 35 → 25 and broken holds 1 → 0. At nominal friction it went from 733 to 738 hits and 10 → 7 extra touches. The largest gain of 0.0045 recovered all opposed flicks at high friction and reduced repeated-flick hits at nominal friction. This was a development sweep, so the reflex is retained only as an experiment.

### Mixed checkpoint physics comparison started

Run the same matched nominal and perturbed mechanics bank for all mixed seeds. The original seed-41 checkpoint remains the reference inside each report. Compare against the saved fixed seed-41 report for the effect of training on that seed. Reports save each completed factor so rerunning the same command resumes.

```sh
for seed in 41 137 509; do
  .venv/bin/python -u -m rhythm.experiments.physics_robustness --checkpoint "rhythm/experiments/runs/mixed-train-$seed/checkpoint.json" --out "rhythm/experiments/runs/physics-robustness-mixed-$seed/results.json"
done
```

### Residual repeat-flick trace started

The latest mixed confirmation missed 49 repeated flicks. Re-simulate every failed trial, preserve full per-substep traces, and bin by note position in the five-note phrase and tempo. The audit resumes after the last saved trial.

```sh
.venv/bin/python -u -m rhythm.experiments.audit_mixed_repeats
```

### Mixed checkpoint robustness completed

Each row contains 743 matched notes. The seed-41 mixed checkpoint is at least as accurate as fixed coordination at every perturbation tested. It scored 740 nominal, 718 with higher friction, and 729 with a softer wrist. Seed 509 was stronger on the two worst perturbations, while seed 41 led on the nominal bank and training confirmation. Keep seed 41 for the local demo.

| Factor | Original 41 | Fixed 41 | Mixed 41 | Mixed 137 | Mixed 509 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 490 | 733 | 740 | 724 | 738 |
| Lower friction | 587 | 742 | 742 | 740 | 739 |
| Higher friction | 475 | 692 | 718 | 714 | 724 |
| Softer wrist | 425 | 695 | 729 | 709 | 735 |
| Firmer wrist | 522 | 743 | 743 | 731 | 738 |
| Slick and soft | 556 | 731 | 737 | 737 | 718 |
| Grippy and firm | 499 | 713 | 722 | 715 | 730 |

### Repeated away sweep timing probe started

The audit recovered all 49 missed repeat flicks. The last away gesture in an away–toward–away sequence accounted for all 39 timeouts, 35 of them at 185 BPM. Median travel was 6.14 mm with continuous contact. The 10 toward misses lost contact after 32–34 ms. Shorten the away sweep's wait only after a same-finger toward flick within 210 ms. Compare 41, 37, and 33 ms against the original 45 ms on new development charts. The currently verified best remains mixed seed 41.

```sh
.venv/bin/python -u -m rhythm.experiments.paired --config rhythm/experiments/repeat_wait_development.json --out rhythm/experiments/runs/repeat-wait-development --workers 6
```

### Repeat timing confirmation started

At 45, 41, 37, and 33 ms the matched repeat set scored 1040, 1045, 1051, and 1050 of 1080. The 37 ms setting reduced away timeouts from 32 to 22 and extra touches from eight to seven, with 0.001 ms added to overall mean timing error. Lock 37 ms for fresh validation across all four families. The packaged mixed checkpoint is the verified reference. Headless signature and Switchback scored 4/4 and 8/8 with no extras or broken holds.

```sh
for family in standard opposed_flicks hold_with_flicks flick_repeats; do
  run="rhythm/experiments/runs/repeat-wait-confirm-$family"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/repeat_wait_confirmation_$family.json" --out "$run" --workers 6
done
```

### Repeat timing confirmation completed

The 37 ms setting raised the repeated-flick score from 1380 to 1396 of 1440 on a new bank. Away timeouts fell 51 → 32, toward losses rose 9 → 12, and extra touches rose 9 → 12. Timing MAE was 5.294 ms for each. Seed results were 472 → 471, 442 → 445, and 466 → 480 of 480. At 185 BPM the aggregate improved 423 → 436 of 480. The standard, opposed, and held-flick families had identical scores and timings, and all physical controls passed. Keep the packaged seed-41 checkpoint while testing the lifted-contact regression.

### Repeat toward support probe started

The repeat-toward failures correlate with low normal load before takeoff. After a recently completed opposite-direction approach, add a small proximal command only once the toward fingertip actually contacts its lane near the note time. Compare this change at fixed earlier away timing against the earlier-away-only arm. Keep the unmodified mixed checkpoint in the paired development comparison.

```sh
.venv/bin/python -u -m rhythm.experiments.paired --config rhythm/experiments/repeat_toward_development.json --out rhythm/experiments/runs/repeat-toward-development --workers 6
```

### Repeat support confirmation started

The development bank scored 1378/1440 for the verified mixed reference, 1395 with earlier away alone, then 1408, 1406, and 1404 with 0.015, 0.030, and 0.045 rad added to loaded toward flexion. Every pressure arm reduced 15 toward contact losses to zero and produced zero extra touches. At 0.015 rad, away timeouts increased from 30 to 32 relative to earlier away alone. Freeze 0.015 rad. Compare both individual changes against their combination on fresh charts across all three seeds.

```sh
for family in standard opposed_flicks hold_with_flicks flick_repeats; do
  run="rhythm/experiments/runs/repeat-support-confirm-$family"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/repeat_support_confirmation_$family.json" --out "$run" --workers 6
done
```

### Repeat support independently confirmed

| Repeat family | Hits | Away timeouts | Toward losses | Extras | Timing MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed reference | 2079/2160 | 67 | 14 | 14 | 5.271 ms |
| Earlier away | 2102/2160 | 44 | 14 | 15 | 5.263 ms |
| Toward support | 2083/2160 | 77 | 0 | 0 | 5.279 ms |
| Combined | 2112/2160 | 48 | 0 | 0 | 5.271 ms |

At 100, 145, and 185 BPM the combined arm scored 720, 720, and 672 of 720. Seeds 41, 137, and 509 scored 720, 672, and 720 of 720. Every remaining repeat miss was an away timeout from seed 137 at 185 BPM. The combined arm matched the mixed reference exactly on 4,842 notes across non-repeat families, including two standard and two overlapped broken holds. Every signature and contact-disabled control passed. The demo checkpoint `rhythm/checkpoint_mixed.json` uses seed 41 and both settings. Its unmodified mixed training output is preserved under `runs/mixed-train-41/checkpoint.json`.

### Final demo profile physics comparison started

Compare the packaged checkpoint against the existing seven-cell mechanics bank. This is a paired follow-up using the same physics chart seeds and the same MuJoCo perturbations. Compare it with the prior seed-41 package in `runs/physics-robustness-mixed-41/results.json` to isolate repeat feedback.

```sh
.venv/bin/python -u -m rhythm.experiments.physics_robustness --checkpoint rhythm/checkpoint_mixed.json --out rhythm/experiments/runs/physics-robustness-repeat-feedback/results.json
```

### Faster mixed training started

The verified demo is `rhythm/checkpoint_mixed.json`. It scored 4/4 on Held Line at 0.75 ms mean timing error and 24/24 on the default 185 BPM practice chart at 1.968 ms, with zero extras or broken holds. The remaining fast-repeat failures cluster in checkpoint seed 137. The original training tempos topped out at 156 BPM. Warm-start the three verified mixed checkpoints using the final repeat-feedback settings and add training exposure above 156 BPM, while leaving 100, 145 and 185 BPM out of training. Use fresh chart seeds for any adoption decision.

```sh
for seed in 41 137 509; do
  run="rhythm/experiments/runs/fast-train-$seed"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.train --seed "$((63000+seed))" --iterations 5 --population 8 --cases 8 --suite mixed --tempos 106 156 174 196 --profile rhythm/experiments/repeat_supported_profile.json --warm-start "rhythm/experiments/runs/mixed-train-$seed/checkpoint.json" --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
done
```

### Final demo physics comparison completed

| Factor | Original | Mixed before repeat feedback | Packaged demo |
| --- | ---: | ---: | ---: |
| Nominal | 490 | 740 | 742 |
| Lower friction | 587 | 742 | 740 |
| Higher friction | 475 | 718 | 726 |
| Softer wrist | 425 | 729 | 732 |
| Firmer wrist | 522 | 743 | 743 |
| Slick and soft | 556 | 737 | 736 |
| Grippy and firm | 499 | 722 | 724 |

Each cell has 743 matched notes. Repeat feedback improved the higher-friction score and cost two hits at lower friction, one at the slick/soft corner. At the latter corner extra touches rose 10 → 13 and broken holds 3 → 4. On nominal mechanics extra touches fell 6 → 4 and broken holds stayed zero. The scoring and nominal mechanics were identical across runs.

### Faster training confirmation protocol

The final demo checkpoint remains the best verified model. Compare faster-trained weights with their starting mixed weights using identical repeat feedback on every arm. First run the repeat bank, then standard, opposed and held-flick banks. No evaluation tempo was included in the fast training tempo list. Exact seeds are in each manifest.

```sh
for family in flick_repeats standard opposed_flicks hold_with_flicks; do
  run="rhythm/experiments/runs/fast-confirm-$family"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/fast_confirmation_$family.json" --out "$run" --workers 6
done
```

### Faster training completed and independent confirmation running

The faster curriculum completed 421, 438 and 438 rollouts for warm starts 41, 137 and 509. Validation reward per note rose 1.910 → 1.923, 1.714 → 1.903 and 1.934 → 1.941. Those training-selection results do not determine which checkpoint ships. Run the four frozen confirmation manifests above as the next independent check.

### Packaged checkpoint on the initial benchmark

The packaged controller hit 272/272 on the chart bank used to diagnose the original 264/272 result. At 100, 145 and 185 BPM it scored 89/89, 87/87 and 96/96 with timing MAE of 1.629, 2.208 and 2.256 ms. It recorded zero failed flicks, extra touches, or broken holds. This is a matched diagnostic replay of a known chart bank. The later confirmation banks provide independent evidence.

```sh
.venv/bin/python -m rhythm.evaluate --checkpoint rhythm/checkpoint_mixed.json --per-tempo 4 --output rhythm/experiments/runs/packaged-baseline-replay/score.json
```

### Faster seed-41 physics confirmation started

Faster training improved the untouched repeat bank from 2112/2160 to 2159/2160 and eliminated both opposed misses. In the standard bank it added two broken holds from seed 137. Compare the faster seed-41 checkpoint with the packaged seed-41 checkpoint on the matched mechanics bank before changing the demo. The current package remains independently verified.

```sh
.venv/bin/python -u -m rhythm.experiments.physics_robustness --checkpoint rhythm/experiments/runs/fast-train-41/checkpoint.json --out rhythm/experiments/runs/physics-robustness-fast-41/results.json
```

### Faster training confirmation completed

| Family | Warm-start hits | Faster training hits | Extras | Broken holds | Timing MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 1936/1938 | 1934/1938 | 2 → 4 | 2 → 4 | 2.744 → 2.402 ms |
| Opposed flicks | 1438/1440 | 1440/1440 | 2 → 0 | 0 → 0 | 5.333 → 4.430 ms |
| Holds with flicks | 1438/1440 | 1436/1440 | 2 → 5 | 2 → 3 | 3.950 → 2.990 ms |
| Repeated flicks | 2112/2160 | 2159/2160 | 1 → 1 | 0 → 0 | 5.338 → 4.009 ms |

All signature and contact-disabled controls passed. Faster training recovered 47 of seed 137's 48 away timeouts on this repeat bank, with the remaining timeout at 185 BPM. All three new checkpoints beat their own warm start on repeat timing. Standard and overlapped hold regressions justify preserving the packaged demo. The reports retain both the per-tempo results and the per-seed breakdown for every family.

### Faster seed-41 physics confirmation completed

Faster seed 41 tied the packaged controller on all four fresh nominal chart families, hitting all 2,326 notes. On the matched physics bank it scored 741, 741, 720, 730, 743, 734 and 724 out of 743. The package scored 742, 740, 726, 732, 743, 736 and 724, respectively. Faster training added a nominal broken hold and a high-friction broken hold. Keep `rhythm/checkpoint_mixed.json` as the local demo. The new checkpoints and optimizer states remain available under `runs/fast-train-*`.

### Residual and stopping point

The only fast-trained repeat failure was a little-finger away flick with seed 137, chart seed 5718511 at 185 BPM. The pad stayed down, traveled 6.990 mm by the 145 ms deadline, and crossed 7 mm at the next 1 ms sample. This validates the deadline without changing the judge. Use the saved `runs/fast-residual/trace.json` command and trace for follow-up. The verified demo, training state, and comparison reports are saved locally, with no evaluation runs pending.

## Additional coordination and robustness experiments

The packaged mixed controller remains the reference, with 272/272 on the initial benchmark and a clean 4/4 signature. The faster search recovered the remaining 185 BPM repeat errors on seed 137 but introduced hold breaks. Replay both arms on every matched nominal trial with a broken hold before changing its commands.

```sh
.venv/bin/python -u -m rhythm.experiments.audit_matched_holds --arms warm fast --report rhythm/experiments/runs/fast-confirm-standard/report.json --report rhythm/experiments/runs/fast-confirm-hold_with_flicks/report.json --out rhythm/experiments/runs/hold-regression-audit/traces.json
```

### Evidence from broken holds

There are two disturbances in the reproduced nominal regressions. Six broken-hold events across the two arms occurred 25–38 ms after taps, usually near an index or little-finger load dip. The other five events occurred 5–11 ms from an away flick. At the exact lost sample the holding finger's normal load was zero and wrist pitch was moving away from the panel. Loaded contact returned shortly afterward. These event counts include cases reproduced by both arms.

### Hold support development started

The reference is the existing mixed checkpoint. Test added flexion proportional to measured wrist velocity during a hold, with motion gain 0.025, 0.050 and 0.080 s. Include constant additional flexion and added away preload as separate comparators. The charts mix the recorded regressions with fresh development phrases. Faster-trained checkpoints are compared on the same charts.

```sh
for family in standard hold_with_flicks; do
  run="rhythm/experiments/runs/hold-support-development-$family"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/hold_support_development_$family.json" --out "$run" --workers 6
done
```

### Hold support development completed and fresh confirmation started

Across 3,786 development notes and three faster-trained checkpoints, the reference lost 19 holds and produced 20 extra touches. Raising constant hold flexion from 0.085 to 0.110 rad recovered all 19 and left four extras. A 0.050 s wrist-rate coefficient recovered 18 and left one extra. A larger 0.080 s gain also recovered 18, slightly improving hold-with-flick timing and slightly worsening standard timing. Freeze 0.050 s and 0.110 rad as separate candidates. Validate against the warm-start controllers and faster-trained controllers on fresh charts across all four families. These commands resume per chart.

```sh
for family in standard hold_with_flicks opposed_flicks flick_repeats; do
  run="rhythm/experiments/runs/hold-support-confirm-$family"
  .venv/bin/python -u -m rhythm.experiments.paired --config "rhythm/experiments/hold_support_confirmation_$family.json" --out "$run" --workers 6
done
```

### Hold support confirmed and matched mechanics sweep started

The wrist-rate correction had zero broken holds across all three faster-trained seeds on 9,225 fresh notes. It scored 9,223/9,225 with three extra touches, versus 9,216 hits, ten extras and seven broken holds for faster training alone. Constant flexion tied by hits and broken holds and had six extras. Rate support reduced standard mean timing error from 2.480 to 2.476 ms and hold-with-flick error from 3.116 to 3.071 ms. Every signature and contact-disabled control passed. The existing packaged controller remains the demo until the mechanics comparison.

The fresh mechanics bank crosses four chart families, 100, 145 and 185 BPM, three training seeds, and nine fingertip friction and passive wrist stiffness settings. It includes slick/firm and grippy/soft cases, omitted from the previous physics bank. The same charts run on the packaged weights, faster training, and faster training with either support correction. The output records the actual loaded sliding coefficient and scores under each setting. Each completed chart is appended to the resume journal.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/hold_support_mechanics.json --out rhythm/experiments/runs/hold-support-mechanics --workers 7
```

### Hold support mechanics comparison completed

Across 18,900 notes and nine mechanics settings, the warm-start references scored 18,520, faster training scored 18,584, wrist-rate support scored 18,618, and constant support scored 18,597. The rate arm had six broken holds and 185 extras, versus 18 and 234 for faster training alone. Constant support had one broken hold and 216 extras. Under nominal mechanics the rate arm scored 2,100/2,100 with no extras or broken holds. Its paired improvement over the packaged weights across settings was +0.26 to +0.82 percentage points at 95% confidence. Grippy and firm remained worse than the packaged weights (2,037 versus 2,051 of 2,100). Among the nine conditions, rate support was weakest in grippy and soft at 1,994/2,100.

### Controlled mechanics training started

The packaged checkpoint remains the stable demo and wrist-rate support is the stronger training reference. Train three seed-matched pairs from the rate-supported faster weights. The control fits nominal physics. The experiment samples sliding friction 0.78–1.22 and wrist stiffness 0.82–1.21, with one third of rollouts at the nominal setting. Both arms use identical training charts, search seeds, motion profile, and an identical factor-sampled selection bank. Each arm gets nine iterations, twelve candidates, and twelve charts per iteration. Training tempos leave 100, 145, and 185 BPM unseen. The state saves the sampled factors, effective configuration, original sources, RNG, and search progress.

```sh
for arm in nominal randomized; do
  for seed in 41 137 509; do
    run="rhythm/experiments/runs/mechanics-train-$arm-$seed"
    mkdir -p "$run"
    .venv/bin/python -u -m rhythm.train --seed "$((270000+seed))" --iterations 9 --population 12 --cases 12 --suite mixed --tempos 110 156 174 196 --domain "rhythm/experiments/training_domain_$arm.json" --profile rhythm/experiments/hold_supported_profile.json --warm-start "rhythm/experiments/runs/fast-train-$seed/checkpoint.json" --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
  done
done
```

### Unseen combinations baseline started

A separate chart bank tests interactions absent from the four training families. It pairs offset opposite flicks, two held fingers during simultaneous flicks, variable-repeat spacings, and four-note chords with a subsequent hold and repeated tap. Compare all three packaged, faster, and rate-supported starting checkpoints. Chart seeds and note timings are independent of the current policy. Use these results as diagnostics for the next coordination changes.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/composition_development.json --out rhythm/experiments/runs/composition-development --workers 4
```

### Mechanics training confirmation protocol

The nine physics settings were established before training. The new confirmation reuses those factor values, adds two interpolated combinations, and draws fresh charts for all settings. It compares the trained nominal and randomized arms against the same rate-supported warm weights, with three seed-matched replicates. Adoption requires evidence beyond selection-bank reward, including nominal hold behavior and performance in the grippy corners.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/mechanics_training_confirmation.json --out rhythm/experiments/runs/mechanics-training-confirm --workers 8
```

### Contact-onset audit started

Grip and wrist stiffness hurt rapid alternating flicks most often. In the grippy/firm case at 185 BPM, chart 7368501 contains three away and three toward flicks without recognized onset. Replay the same chart at nominal friction, high friction, and two stiffness settings. Record loaded contact and finger action at 1 ms resolution around missing onsets to distinguish continuous contact from a fingertip that never reached the panel.

```sh
for pair in 1/1 1.25/1 1.25/0.8 1.25/1.25; do
  friction="${pair%/*}"
  wrist="${pair#*/}"
  .venv/bin/python -m rhythm.flick_trace --checkpoint rhythm/experiments/runs/fast-train-41/checkpoint.json --profile '{"hold_velocity_gain_s":0.05}' --family flick_repeats --phrases 4 --case 185 7368501 --friction-factor "$friction" --wrist-stiffness-factor "$wrist" --output "rhythm/experiments/runs/contact-onset-audit/f-${friction}-w-${wrist}.json"
done
```

### Wider chart interactions and contact-onset audit completed

On the new composed charts, the rate-supported checkpoints eliminated all six broken holds after four-note chords and reduced double-held breaks from 19 to three. They still missed 405 toward flicks on staggered charts and 216 on double-held charts. The three detailed staggered cases reproduced 15/15 toward misses, all losing contact after 12–43 ms with less than 2.2 mm of travel. The current controller applies wrist compensation to opposite flicks within 4 ms, while the new charts offset their timing by 8–34 ms.

The loaded-onset audit found continuous contact across every sample in the ±45 ms hit windows of all 12 no-onset failures across the three high-friction replays. The preceding away note could score, but commanding the standard rest angle left the finger loaded at approximately 30 N. The same chart scored 20/20 at nominal. The domain-training resume check terminated a run after its first iteration and reproduced the exact learned parameters, factor draws, and validation scores after 65 rollouts.

### Two independent controller development sweeps started

Keep the rate-supported faster checkpoints as the references. Widen the timing window for wrist support during opposed toward flicks while keeping the original 4 ms threshold for timing shifts. Independently, try a lower proximal target after a flick reaches 7 mm while its fingertip remains in contact. Judge hits, fresh lifts, and all existing physical controls remain in force. The trial journals and manifests save the seeds, factors, and exact commands.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/staggered_flick_development.json --out rhythm/experiments/runs/staggered-flick-development --workers 4
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/flick_retraction_development.json --out rhythm/experiments/runs/flick-retraction-development --workers 4
```

### Mechanics training completed and independent factor confirmation started

Nominal and randomized training completed 1,495 rollouts each at seed 41 and 1,545 each at seeds 137 and 509. Selection mean reward per note for nominal versus randomized was 1.909 versus 1.896 for seed 41, 1.858 versus 1.873 for seed 137, and 1.930 versus 1.932 for seed 509. Both arms used identical validation factor draws for each seed. The nominal arm and randomized arm led different seeds, so retain all six weights and evaluate against the same rate-supported warm starts on the frozen bring-up bank. The command is above under the confirmation protocol.

### Wider wrist support and active retraction development completed

A 36 ms support window improved staggered charts from 900/1,125 to 1,018/1,125 and reduced extra touches 584 → 132. A 48 ms window tied for the tested timing range. The simultaneous double-hold family was identical since its pair already fell inside the old window.

Retraction to 0 rad after measured travel restored all 35 away and all 35 toward onsets on the high-friction repeat bank. Hits changed 2,674 → 2,744 of 2,880 and timing error 4.075 → 3.973 ms, with the same extras and no broken holds. The grippy/firm case improved most, 654 → 697 of 720. A negative target tied and the more neutral 0.10 rad target missed one extra note. Choose 0 rad to test on new charts.

### Controller refinements confirmation started

Use three independent rate-supported checkpoints and a fresh bank of eight chart families under four mechanics settings. Compare the two individual changes and their combination against the unmodified warm reference. The chart bank includes the original families and the four new coordination tests. The existing packaged checkpoint remains available throughout this experiment.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/controller_refinements_confirmation.json --out rhythm/experiments/runs/controller-refinements-confirm --workers 6
```

### Residual wrist support probe started

After applying the 36 ms window, all six residual losses in the sampled staggered charts were toward-first gestures. Median contact lasted 37 ms and achieved 1.51 mm, with wrist pitch about −0.04° at onset. In the sampled double-hold cases, thirteen simultaneous toward notes lifted at 40 ms median, achieving 3.47 mm as the wrist moved from −1.66° to −3.41°. These cases could need either static support when wrist pitch is still small or extra flexion under negative wrist velocity. Compare those supports separately with release and timing held fixed.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/toward_pressure_development.json --out rhythm/experiments/runs/toward-pressure-development --workers 5
```

### Mechanics randomization, controller refinements, and pressure results

The independent mechanics bank evaluated 31,053 notes. Warm-start weights scored 30,620, nominal search scored 30,637, and randomized search scored 30,684. Randomization reduced timing MAE 3.414 → 2.894 ms and extra touches 407 → 382 compared with the warm start. Its largest gain was under grippy/soft mechanics, 2,685 → 2,741 of 2,823 with three versus one broken hold. Slick and slick/soft lost ten hits apiece. Seed 137 gained 90 hits and seed 41 lost 31. These results support continuing to use randomized training as an experiment while retaining the demo and per-seed results.

On 21,876 fresh notes, widened wrist support and retraction increased hits from 20,409 to 20,679 across all three seeds and lowered extra touches 2,802 → 1,479. The paired chart-bootstrap improvement was +0.61 to +1.97 points. Mean timing error improved 3.339 → 3.322 ms. Standard, wide-chord and ordinary opposed charts were unchanged. Retraction lost nine hits in double-held charts and added one broken hold, even though repeated flicks gained 60 hits. Greater constant flexion or wrist-rate assistance during opposed toward flicks performed worse overall. It frequently broke one of the held notes under grippy/soft mechanics, so those pressure changes remain experimental.

### Stagger timing and retraction dwell experiments started

Wait briefly before a toward stroke when the away starts later, or when two other fingers are holding. Evaluate these situations separately. In a second experiment, retract only if the pad is still in contact for an additional 8, 16, or 24 ms after reaching the real 7 mm travel. Compare the changes with the combined controller. Use distinct development charts and test grippy corners. Timing error and actual contact continuity remain part of the evaluation.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/toward_timing_development.json --out rhythm/experiments/runs/toward-timing-development --workers 5
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/retraction_dwell_development.json --out rhythm/experiments/runs/retraction-dwell-development --workers 5
```

### Composed replay checkpoint

The seed-41 faster checkpoint with wrist-rate support, wider opposed support, and active retraction is saved as `rhythm/checkpoint_composed.json`. It scored 272/272 on the initial benchmark and 4/4 on the signature. On chart 7368501, grippy/firm repeat score improved from 12/20 to 19/20. Staggered chart 8548500 at 185 BPM scored 24/25. On the nominal composition bank the wrist pitch limit reached −5.008° in both reference and candidate. Its soft stop is unchanged.

```sh
.venv/bin/python -m rhythm.demo --chart signature --checkpoint rhythm/checkpoint_composed.json
.venv/bin/python -m rhythm.demo --chart staggered_flicks --bpm 185 --seed 8548500 --checkpoint rhythm/checkpoint_composed.json
.venv/bin/python -m rhythm.demo --chart flick_repeats --bpm 185 --seed 7368501 --friction-factor 1.25 --wrist-stiffness-factor 1.25 --checkpoint rhythm/checkpoint_composed.json
```

### Selective timing confirmation started

In development, applying 24 ms extra delay to the earlier toward stroke improved staggered hits 1,587 → 1,669 and extras 350 → 191. On two-held charts, 16 ms preserved 1,719 hits with broken holds 13 → 3 and extras 646 → 389. A 24 ms delay in the same double-hold case added more hits and more breaks, so keep 16 ms. Added retraction dwell lost hits at 8, 16, and 24 ms. Test whether excluding vigorous retraction while two other scheduled holds remain active protects those charts. Pair both changes and their combination on new charts and keep hold integrity, timing, and extra touches in the comparison.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/selective_coordination_confirmation.json --out rhythm/experiments/runs/selective-coordination-confirm --workers 7
```

### Selective timing confirmed

The timing-only arm scored 20,944/21,888 versus 20,767 for the composed reference. Extra touches fell 1,334 → 771 and broken holds fell 14 → 6. Timing MAE increased 3.373 → 3.533 ms. Staggered hits rose 2,409 → 2,565 and double-held hits 2,753 → 2,774. The gains were concentrated in seeds 41 and 509. Seed 137 lost 62 hits. Suppressing retraction during two holds on its own lost ten hits and broke three more holds. The practical seed-41 demo uses the verified timings and retains active retraction. Its earlier version can be reconstructed from `controller_refinements_confirmation.json`.

### Composed curriculum and learned motion search started

Warm starts use the three faster-trained weights with the verified timing profile. Both arms train on the same composition curriculum, randomized mechanics, seeds, and compute. The motion-search arm also learns eight bounded settings for away approach and sweep timing, wrist and hold support, and toward coordination. The control keeps those settings fixed and trains the existing ten timing weights. Each arm gets nine iterations, sixteen candidates, and sixteen charts per iteration. Stage three samples the four original and four composed families equally. The independent confirmation will use new charts and mechanics settings.

```sh
for arm in fixed learned; do
  for seed in 41 137 509; do
    run="rhythm/experiments/runs/composed-train-$arm-$seed"
    mkdir -p "$run"
    motion_args=()
    if [ "$arm" = learned ]; then motion_args=(--motion-bounds rhythm/experiments/composed_motion_bounds.json); fi
    .venv/bin/python -u -m rhythm.train --seed "$((350000+seed))" --iterations 9 --population 16 --cases 16 --suite composed --tempos 110 128 156 174 196 --domain rhythm/experiments/training_domain_randomized.json --profile rhythm/experiments/composed_training_profile.json --warm-start "rhythm/experiments/runs/fast-train-$seed/checkpoint.json" --state "$run/search_state.json" --output "$run/checkpoint.json" "${motion_args[@]}" | tee -a "$run/train.log"
  done
done
```

### Measured away load experiment started

The remaining repeat misses with retraction are mostly loaded away gestures that run out of travel, particularly at high friction. The earlier load-relief probe improved a small high-friction bank. Test it again on the current composed controller across three seeds, low and nominal friction, and two high-friction conditions. It uses only the pad's measured normal force after a valid onset, reducing proximal flexion by a capped amount. No friction setting or score is passed to the controller.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/away_load_composed_development.json --out rhythm/experiments/runs/away-load-composed-development --workers 4
```

### Load feedback comparison completed

The unconditioned normal-load reflex traded cases across friction settings. At a gain of 0.003 rad/N, hits improved 2,446 → 2,491 on grippy mechanics and 2,207 → 2,310 on grippy/soft. Nominal hits fell 2,565 → 2,485, slick hits fell 2,585 → 2,464, and overall extras rose 962 → 1,215. Keep the current demo free of that reflex. The comparison remains available by checkpoint and chart family.

### Motion feedback development started

Two responses will be compared when the pad falls behind its measured slide trajectory. One reduces normal load only during a lagging away gesture. The other uses the hand model's fingertip Jacobian to correct along-panel travel while minimizing the vertical correction. Both act on the same proximal finger and coupled tendon commands, require actual fingertip contact to activate, and use a bounded adjustment. They receive no mechanical condition or judge outcome.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/slide_feedback_development.json --out rhythm/experiments/runs/slide-feedback-development --workers 5
```

The mechanics evaluator's resume check terminated a trial bank after its first saved chart, simulated a partially written journal record, and reproduced all 16 charts and the aggregate report byte-for-byte after resuming. The verification is in `runs/mechanics-bank-resume-check/verified.json`.

### Independent chart structures baseline started

The composition curriculum trains eight families. Two further families are held out entirely. One samples variable-length holds, singles, chords and flicks on a randomized grid, respecting each finger's available time. The other pairs simultaneous same-direction flicks while a different finger holds. Evaluate the previous mixed weights and current composed checkpoints under nominal and grippy/soft mechanics. Include 215 BPM as a separate extrapolation check beyond the requested 100, 145, and 185 BPM.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/structural_holdout_baseline.json --out rhythm/experiments/runs/structural-holdout-baseline --workers 4
```

### Composed training confirmation protocol

Freeze fresh seeds for all eight original and composed families and both independent structures. Compare each seed with its timing-refined warm start. Include difficult mechanical conditions from earlier experiments and keep the two additional 215 BPM bins separate in the per-tempo metrics. Both trained arms use the same sampled charts and condition values. Results from the training selection bank will be recorded separately.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/composed_training_confirmation.json --out rhythm/experiments/runs/composed-training-confirm --workers 8
```

### Composed training completed

Fixed versus learned motion selection reward per note was 1.826 versus 1.859 at seed 41, 1.818 versus 1.801 at seed 137, and 1.857 versus 1.853 at seed 509. Their warm-start values were 1.739, 1.715, and 1.853. The six files record 2,567–2,633 rollouts each. The independent confirmation is running with the frozen manifest above.

### Independent structures exposed same-direction coupling

On the entirely held-out chart structures the composed controllers gained 65 hits (5,069 → 5,134 of 5,964), cut broken holds 160 → 95, and reduced timing MAE 4.229 → 3.688 ms. Simultaneous same-direction flicks still caused 182 toward contact losses, 79 away timeouts, and 83 broken holds. The grippy/soft case had 542 misses across both families. The nominal case had 288. The first replay examples are in `runs/parallel-flick-audit`.

### Same-direction flick development started

Matched traces show that same-direction toward attempts lift after 34–35 ms with about 1.3 mm travel. Same-direction away attempts drive the wrist near its −5° limit and can release prematurely or continue through the 145 ms timeout. Broken holds cluster around the double-away onset. Test symmetric motion staggering while keeping the chart times fixed, and compare it with wrist support applied only to loaded toward gestures that share a timestamp.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/parallel_flick_development.json --out rhythm/experiments/runs/parallel-flick-development --workers 5
```

For a saved mechanics run whose source has since changed, use the source snapshot. This launches the previous code in a temporary package while preserving the current workspace files and trial journal. The exact-result resume check passed with this command after the evaluator had changed.

```sh
run="rhythm/experiments/runs/composed-training-confirm"
.venv/bin/python -m rhythm.experiments.resume "$run/source" rhythm.experiments.mechanics_bank -- --config rhythm/experiments/composed_training_confirmation.json --out "$run" --workers 8
```

### Conservative finalist selection started

The recent timing and randomized training runs helped some seeds and regressed others. Reuse the saved motion-search finalists and select on a separate development bank. Require a clean physical signature and at least the warm start's nominal hits with no additional nominal broken holds. Choose the eligible policy with the highest worst-condition return per note, using mean return to break ties. Use the existing reward function and fresh charts under nominal, slick, grippy/soft, and grippy/firm mechanics. This bank is for selection only. A different bank will evaluate any selected checkpoint.

```sh
run="rhythm/experiments/runs/composed-rerank"
.venv/bin/python -m rhythm.experiments.rerank_policies prepare --config rhythm/experiments/composed_rerank_config.json --out "$run"
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config "$run/bank.json" --out "$run/trials" --workers 6
.venv/bin/python -m rhythm.experiments.rerank_policies choose --bank "$run/trials" --out "$run"
```

### Composed training confirmation completed

Across 62,226 matched notes and six mechanics settings, the timing-refined warm starts scored 59,138, fixed-motion composed training scored 59,696, and learned-motion training scored 59,719. Fixed training reduced extras 3,251 → 2,335 and broken holds 221 → 191, with timing MAE 3.354 → 3.470 ms. Learned motion had 2,462 extras, 226 broken holds, and 4.009 ms MAE. Fixed training improved all six mechanics settings in aggregate. It gained 330 and 295 hits for seeds 41 and 137, while seed 509 lost 67. At 215 BPM, fixed training hit 4,004/4,374 versus 3,969 for the warm starts, with 41 rather than 54 broken holds. Its paired chart-bootstrap gain was +0.70 to +1.10 percentage points.

### Direction-specific same-direction coordination started

The prior 24 ms symmetric stagger eliminated 69 broken holds on paired-flick development charts and raised hits 1,680 → 1,771 of 1,944. Toward wrist support alone raised hits to 1,761 and still broke 65 holds. Both controls address different failure modes. Test a combination that reserves wrist support for toward pairs and staggers only away pairs, with an arm that staggers only while another finger must hold. Compare 24 and 31 ms on new charts using the composed fixed-motion training outputs. The original judge keeps the exact chart timings.

The lag-based load and tangential feedback probes were approximately neutral overall. Tangential feedback at gain 0.7 changed extra touches 542 → 534 with the same 5,470/6,075 hits and one broken hold. The unconditioned load arm lost 132 hits. Neither is enabled in the replay.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/parallel_direction_confirmation.json --out rhythm/experiments/runs/parallel-direction-confirm --workers 5
```

### Independent actuator and control-rate sensitivity started

Prior evaluations perturb friction and passive wrist stiffness. This trial independently scales the finger actuator gain by 0.82 or 1.18, then varies the interval between finger commands from 4 ms to 3 or 6 ms. The physical integrator and judge continue at 1 ms. Include two combined conditions and restore model values from the original every trial. Compare the composed warm and fixed-motion trained checkpoints with fresh seeds at all three requested tempos. The report records the actual control interval and actuator gains.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/control_sensitivity.json --out rhythm/experiments/runs/control-sensitivity --workers 6
```

### Finer physics step verification started

Run the same nominal and grippy/soft charts with 1.0, 0.5, and 0.25 ms physics steps where specified. Keep the controller at 4 ms and the scoring deadline at 145 ms of simulation time. This isolates simulation resolution from chart timing. Compare hits, directional failures, extra touches and broken holds across three seeds.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/substep_confirmation.json --out rhythm/experiments/runs/substep-confirm --workers 5
```

### Direction-specific coordination verified

Across 11,868 fresh notes, applying wrist support to same-direction toward pairs and staggering away pairs by ±24 ms during a hold raised hits 10,921 → 11,072. Extra touches fell 924 → 621 and broken holds fell 111 → 21. Mean timing error rose 4.055 → 4.660 ms. The broader 31 ms variant hit five fewer notes and broke one more hold. Save the winning 24 ms profile in the normal checkpoint format and compare it directly with the tested wrapper using identical charts, physics, and training seeds.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/delivery_equivalence.json --out rhythm/experiments/runs/delivery-equivalence --workers 5
```

### Conservative selection confirmation started

The worst-case return selector chose a different saved finalist for seeds 41 and 137 and kept the warm start for seed 509. The matched comparison with the warm, fixed, and learned weights uses new chart seeds and an interpolated mechanics condition.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/conservative_selection_confirmation.json --out rhythm/experiments/runs/conservative-selection-confirm --workers 7
```

### Control-rate and physics resolution results

Fixed-motion training improved hits in each of seven actuator and command-rate perturbations. For example, at 6 ms between commands it scored 2,212/2,271, up from 2,173. Under firmer fingers it scored 2,162 versus 2,128. Its softer fingers still broke 21 holds in 2,271 notes.

The finer-step test exposed a more consequential failure. At 1.0, 0.5 and 0.25 ms physics steps the trained arm hit 1,964, 1,935 and 1,893 out of 2,037. Away timeouts rose 5 → 54 → 103, while toward losses fell 37 → 5 → 1. On three reproduced repeat charts, the score changed 60/60 → 54/60 → 47/60. Median away travel fell from 7.037 to 6.936 mm and at the finest step 13 away notes reached the deadline in continuous contact. Median finger travel decreased while the palm contribution remained similar. The recorded peak normal load increased. The controller update interval remained 4 ms.

### Substep-aware training started

Run two paired motion searches from the fixed composed weights. Both search four bounded away-sweep parameters, train on the same charts, and randomize friction and wrist stiffness. The experimental arm also sees 0.5 ms physics steps among its training samples. The reference trains at 1.0 ms. Both select on the same mixed-resolution mechanics bank. The quarter-millisecond step remains untouched during training and selection for an independent transfer test.

```sh
for arm in nominal variable; do
  for seed in 41 137 509; do
    run="rhythm/experiments/runs/substep-train-$arm-$seed"
    mkdir -p "$run"
    .venv/bin/python -u -m rhythm.train --seed "$((410000+seed))" --iterations 7 --population 12 --cases 16 --suite composed --tempos 110 130 156 174 196 --domain "rhythm/experiments/training_substeps_$arm.json" --profile rhythm/experiments/substep_training_profile.json --motion-bounds rhythm/experiments/substep_motion_bounds.json --warm-start "rhythm/experiments/runs/composed-train-fixed-$seed/checkpoint.json" --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
  done
done
```

### Away sweep range development started

Compare a faster start to the away sweep, two extended end poses, and a slightly more open initial contact. This is a short fixed-motion comparison on independent repeated charts at three resolutions plus a grippy/soft condition. The trained checkpoint, nominal signature, and score thresholds remain the comparison controls. Check whether a simple motion change recovers the finer-step timeout before choosing another training change.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/substep_sweep_development.json --out rhythm/experiments/runs/substep-sweep-development --workers 5
```

### Packaged controller equivalence and conservative selection results

The normal checkpoint and the experimental wrapper produced identical trial records on all 144 paired cases. The seed-41 portable checkpoint is `rhythm/checkpoint_trained.json`. Its original benchmark score was 272/272, its signature played 4/4 at 3.75 ms mean timing error, and its contact-off replay scored 0/4. The 185 BPM parallel case scored 22/24 with zero extra touches or broken holds.

On the new conservative-selection test the warm, fixed, learned, and reranked controllers hit 21,999, 22,225, 22,289, and 22,210 of 23,910. The rerank recovered hits versus the warm starts but had 13 more broken holds than fixed training and 68 more extra touches. Fixed training is the current replay. Learned and reranked checkpoints remain saved as experimental alternatives.

### Away sweep range development completed

At 0.25 ms physics resolution, the 1.10 rad starting tendon target raised the repeated-flick result from 923/1,080 to 1,080/1,080 and removed all 150 away timeouts. At 0.5 ms the score rose from 985 to 1,080. The same setting improved nominal hits 1,065 → 1,076 and grippy/soft hits 993 → 1,038. Earlier sweep timing helped less, and extending the end pose had little effect. These tests used fresh repeats but were limited to two chart families.

### Initial away pose confirmation started

Freeze the 1.10 rad pose and compare it with earlier sweep timing and their combination on a fresh chart bank across three seeds. Include normal and finer physics steps, high-friction conditions and a slick control. Verify ordinary patterns and multi-finger holds as well as repeats. The current packaged checkpoint stays available as the reference.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/away_pose_confirmation.json --out rhythm/experiments/runs/away-pose-confirm --workers 6
```

### Fixed mount clearance comparison started

Shift the fixed forearm by ±0.75 mm relative to the panel to test sensitivity to scene calibration. A direct check at reset measured the exact shift at all four fingertip sites and verified return to the original position. The forearm has no added joint and the policy receives no height setting. Compare the current initial away pose and the shorter curl with three independent checkpoints, and include high-friction cases.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/mount_height_sensitivity.json --out rhythm/experiments/runs/mount-height-sensitivity --workers 5
```

### Learning contribution ablation started

Compare the trained seed checkpoints with zero weights, the calibrated scripted weights, and the original learned weights under the same new fixed coordination commands. This separates the contribution of the learned timing and feedback from active retraction and paired-flick scheduling. Compare fresh ordinary and composed charts at 100, 145, and 185 BPM under nominal, grippy/soft and quarter-step conditions. The script and untrained arms use the same contact judge and finger actuators.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/learning_ablation_config.json --out rhythm/experiments/runs/learning-ablation/trials --workers 5
```

A clean archive of the pushed checkpoint reproduced the 4/4 signature and 22/24 parallel chart using the existing project Python environment.

### Initial away pose confirmed and finer-step training completed

The 1.10 rad start improved 12,133 → 12,539 of 13,125 hits on the independent pose bank, with extra touches 391 → 346 and mean timing error 4.470 → 4.435 ms. Broken holds rose 47 → 56. At 0.25 ms the score rose 2,386 → 2,520 of 2,625 and all 156 away timeouts cleared. Under a combination of 0.25 ms, high friction, and a soft wrist, away timeouts fell 230 → 131. The mount-height bank gained 166 hits with two added broken holds. Each seed improved in aggregate. Most additional broken holds were in paths with a hold and flick together, so keep both poses for the next comparison.

The two finer-step training arms completed 1,574–1,640 rollouts per seed. Variable-step selection reward was 1.832, 1.828, and 1.859 for seeds 41, 137, and 509, versus 1.819, 1.824, and 1.855 with nominal steps. Compare both against the motion-only fix and the current trained replay on independent chart seeds. The 0.25 ms conditions are unseen in training and checkpoint selection.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/substep_training_confirmation.json --out rhythm/experiments/runs/substep-training-confirm --workers 7
```

### Hold-sensitive away pose development started

The shorter away curl recovered 406 hits, with nine additional broken holds. Test a different initial curl only when another finger is scheduled to hold. Keep the 1.10 rad pose on ordinary reversals and separate flicks. Test 1.12, 1.14, and 1.16 rad during overlapping holds, with the same mechanics and scoring. Compare the hit and broken-hold tradeoff on fresh charts across three seeds.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/held_away_pose_development.json --out rhythm/experiments/runs/held-away-pose-development --workers 5
```

### Learned timing ablation completed

With the same advanced motion settings, calibrated scripted weights scored 5,994/6,786 and trained weights scored 6,054/6,786. Timing MAE fell 8.086 → 4.600 ms and broken holds 30 → 21, with extras 291 → 312. The zero-weight and original trained weights scored 5,937 and 5,925. This separates the contribution of training from the manually designed coordination commands.

### Contact solver sensitivity started

The pose correction addresses the observed step-size sensitivity. Check if it also generalizes across Newton, conjugate gradient, and projected Gauss–Seidel, with a separate Newton iteration cap and one finer-step CG condition. The score and nominal model stay unchanged. Track solver warnings, configured iterations and measured contact results. These solver cases are validation settings, not inputs to the controller.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/contact_solver_sensitivity.json --out rhythm/experiments/runs/contact-solver-sensitivity --workers 5
```

### Feedback-advanced away sweep started

Across two exact fast-repeat charts, median travel after 20 ms of contact was 2.27 mm nominal, 2.56 mm slick, and 1.31 mm under fine-step grippy/soft physics. Loads at that moment were broadly similar. Use the early fingertip displacement itself to choose a faster sweep only when the loaded pad moves slowly. The early sample is taken 20 ms after physical onset and stays fixed for that contact. Test 1.5 and 1.8 mm thresholds and advances of 8 and 12 ms. Physics conditions and judge state are unavailable to the controller.

The contact-solver comparison independently improved 5,516 → 5,623 hits out of 5,760 with the 1.10 rad curl and the same ten broken holds. Newton, its four-iteration cap, CG, and PGS were within one note of each other at 1 ms in these cases. The larger loss was the finer CG step, where the pose fix recovered 53 hits. No solver warning was recorded.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/early_slide_adaptation_development.json --out rhythm/experiments/runs/early-slide-adaptation-development --workers 5
```

### Hold-sensitive away pose confirmation started

The global 1.10 rad curl added 328 hits and 26 broken holds on the held-pose development bank. Retaining 1.16 rad during overlaps added 95 hits and preserved the original 29 broken holds. A 1.14 rad overlap pose added 192 hits and ten broken holds. Lock these three choices for independent validation. The physical signature gate, contact-off control, and time-based flick rules remain unchanged.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/held_away_pose_confirmation.json --out rhythm/experiments/runs/held-away-pose-confirm --workers 6
```

### Early-displacement controller confirmation started

In development, advancing the sweep by 12 ms after less than 1.5 mm of real travel at the 20 ms sample recovered 17 notes, all in the quarter-step grippy/soft condition. Extras and broken holds were unchanged. It left the nominal, isolated quarter-step, and slick scores unchanged. Freeze this threshold and compare it with the global shorter pose, the hold-preserving pose, and the packaged reference on fresh standard, repeat, and overlapping charts. For the feedback arm, skip the advance during overlapping holds so that its hold-specific pose remains the only change there.

```sh
.venv/bin/python -u -m rhythm.experiments.mechanics_bank --config rhythm/experiments/measured_slide_confirmation.json --out rhythm/experiments/runs/measured-slide-confirm --workers 6
```

### Finer-step and hold-preserving pose results

In the independent finer-step training test, fixed starting weights hit 10,394/11,325, nominal-resolution training hit 10,485, and variable-resolution training hit 10,519. The motion-only 1.10 rad change reached 10,837, with 194 extra touches and 40 broken holds versus 287 extra touches and 32 broken holds for the reference. Quarter-step hits rose 2,042 → 2,189. On the hold-focused confirmation, the global pose reached 5,945/6,336 versus 5,597 for the reference, with fewer broken holds (33 → 28). Nominal hits in that bank fell by six. The 1.14 rad overlap-specific alternative reached 5,835 with the same 28 broken holds and ten fewer nominal misses than the global pose.

The optional `rhythm/checkpoint_precision.json` uses the validated 1.10 rad global start. It keeps 272/272 on the initial chart bank and raises the reproducible quarter-step 185 BPM repeat replay from 15/20 to 20/20. Keep `rhythm/checkpoint_trained.json` for the nominal replay. Across physics steps of 1.0, 0.5, and 0.25 ms, physical controls accepted only fresh taps, broke early-released holds, and rejected reverse-direction flicks. The candidate signature scored 4/4 with the ring fully clear for about 241 ms between taps. The scripted Switchback scored 8/8, 7/8, and 6/8 as the step decreased, and the refined controller scored 8/8 at each resolution.

### Precision checkpoint selected

On the last independent bank, the earlier controller scored 5,181/5,697, the globally shorter pose scored 5,409, the hold-specific pose scored 5,301 and its feedback variant scored 5,317. The global pose reduced extras 47 → 46 and broken holds 12 → 11. At 0.25 ms with grippy/soft mechanics it scored 1,748/1,899 versus 1,638, with five versus six broken holds. Its nominal timing MAE rose from 3.947 to 4.140 ms on that bank. The delay feedback helped its own narrow control but did not beat the global pose. Keep the global pose in the precision replay and preserve the earlier trained checkpoint and all tested variants.

The precision replay scored 20/20 at 185 BPM and 0.25 ms on chart 16938500, with zero extra touches and broken holds. The earlier trained checkpoint scored 15/20. The signature and physical controls passed at all three resolutions, and the original judge and scene XML assembly are unchanged.

## Five-lane moving-hand training

Crossfade uses five physical tiles. The four fingertips share a translating forearm carriage. Its two targets are ±11 mm from center, so each stance covers four adjacent tiles. The visible chart and finger state choose when to shift. Fingertips lift before the slide command and the controller waits for measured position and speed before pressing again. The wrist pitch is passive.

The warm-start controller scored 15/15 on Crossfade. Train three independent searches from the earlier finger weights. Cross-entropy policy search learns ten finger timing and feedback weights along with four movement settings. Each candidate runs actual contact-scored episodes. The chart generator varies lane transitions, chords, taps, holds, and both flick directions. Physics sampling varies friction and passive wrist stiffness on some training trials.

```sh
for seed in 24041 24137 24509; do
  run="rhythm/experiments/runs/mobile-train-$seed"
  mkdir -p "$run"
  .venv/bin/python -u -m rhythm.train --suite mobile --seed "$seed" --iterations 8 --population 12 --cases 10 --tempos 106 126 156 174 196 --profile rhythm/experiments/mobile_profile.json --motion-bounds rhythm/experiments/mobile_motion_bounds.json --domain rhythm/experiments/training_domain_randomized.json --warm-start rhythm/checkpoint_precision.json --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
done
```

### Five-lane held-out evaluation started

Training completed 1,148, 1,190, and 1,127 rollouts for seeds 24041, 24137, and 24509. Crossfade was an eligibility gate during checkpoint selection. Evaluate on new seeds for the familiar mix and an independent Outer Relay chart generator. Compare both against the calibrated script and the original finger-policy warm start, and check whether a parked slide or disabled contact prevents outer-tile scoring. The high-friction soft-wrist condition is held out.

```sh
.venv/bin/python -u -m rhythm.mobile_evaluate --checkpoint rhythm/experiments/runs/mobile-train-24041/checkpoint.json --checkpoint rhythm/experiments/runs/mobile-train-24137/checkpoint.json --checkpoint rhythm/experiments/runs/mobile-train-24509/checkpoint.json --per-tempo 8 --perturb --output rhythm/experiments/runs/mobile-first-confirm/results.json
```

### Five-lane confirmation completed

The validation-selected seed 24509 scored 931/932 on nominal charts and 928/932 under higher friction and softer wrist mechanics. Timing MAE was 2.020 and 2.201 ms, with four and seven extra touches and zero broken holds. The warm start scored 928 and 929 with 2.853 and 3.033 ms timing error. The selected controller completed 220 measured carriage crossings per condition, and no shift command began with a loaded fingertip. The other two training seeds scored 929 and 931 under nominal conditions, and 921 and 927 under the perturbation. All three reached every tile on Crossfade, hit 15/15, scored 12/15 with the slide parked, and scored 0/15 with contact disabled. The original four-lane control checks passed.

### Rapid shift baseline

The first packaged policy hit 18/18 on consecutive opposite-edge taps spaced at 140 ms. At 130 ms it hit 17/18, and at 120 ms it hit 10/18. At 110 ms it recovered 16/18 with 23.4 ms mean timing error, which shows the failure depends on control phase as well as the average movement time. Use this sweep to guide a closer look at how long the controller waits after a successful tap.

### Fast alternating tiles development

Edge Sprint alternates the outer tiles with irregular spacing and occasional chords. In a simple 130 ms alternating chart, release after measured tap contact recovered two hits and cut timing MAE from 13.3 to 3.5 ms. Extending very late taps recovered some shorter cases but increased the error on successful hits. Compare these two controller changes individually and together on fresh charts in the mix, relay, and sprint families. The carriage still waits until all fingertips are clear.

```sh
run="rhythm/experiments/runs/mobile-sprint-probe"
.venv/bin/python -u -m rhythm.mobile_evaluate --checkpoint rhythm/checkpoint_mobile.json --checkpoint "$run/release.json" --checkpoint "$run/late.json" --checkpoint "$run/combined.json" --seed 5518210 --per-tempo 6 --perturb --sprint --output "$run/results.json"
```

### Contact-triggered release comparison and sprint training

On the development charts, the first five-lane release hit 460/477 sprint notes under nominal physics and 452/477 when friction was high and the wrist was softer. Shifting once the controller detects a fresh tap improved both to 477/477 and reduced mean sprint timing error by 2.08 and 1.79 ms, respectively. The ordinary patterns retained the same hit and hold scores. Late recovery alone was slower. Keep the simpler contact-triggered release as the reference for a paired curriculum test.

Run six matched searches. Each pair starts from identical finger and carriage settings and selects on the same sprint-inclusive chart bank. Only one arm receives fast sprint charts during training. Both use identical episode budgets and the same training tempo list. The training charts use their own random streams so the policy search gets the same sequence of Gaussian draws in both arms.

```sh
for arm in mix sprint; do
  for seed in 31141 31237 31509; do
    run="rhythm/experiments/runs/mobile-curriculum-$arm-$seed"
    mkdir -p "$run"
    flag=--mobile-validation-sprints
    if [ "$arm" = sprint ]; then flag=--mobile-sprints; fi
    .venv/bin/python -u -m rhythm.train --suite mobile "$flag" --seed "$seed" --iterations 8 --population 14 --cases 12 --tempos 112 130 157 176 196 216 --profile rhythm/experiments/mobile_sprint_profile.json --motion-bounds rhythm/experiments/mobile_sprint_bounds.json --domain rhythm/experiments/training_domain_randomized.json --warm-start rhythm/checkpoint_mobile.json --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
  done
done
```

### Paired sprint curriculum confirmation started

All six searches completed their eight iterations. Three sprint-trained checkpoints improved validation reward per note by 0.020, 0.009 and 0.006. Their mixed-chart counterparts improved by 0.020, 0.001 and 0.000. Compare all six with the unchanged contact-triggered reference on independent chart seeds, the same physics conditions, and the same signature checks. The evaluation resumes after the last completed chart and uses a snapshot of its source. The smoke test resumed with two workers and reproduced the original report byte for byte.

```sh
run=rhythm/experiments/runs/mobile-curriculum-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-sprint-probe/release.json \
  --checkpoint rhythm/experiments/runs/mobile-curriculum-mix-31141/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-curriculum-mix-31237/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-curriculum-mix-31509/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-curriculum-sprint-31141/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-curriculum-sprint-31237/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-curriculum-sprint-31509/checkpoint.json \
  --seed 6627500 --per-tempo 8 --perturb --sprint --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Sprint curriculum result and wide-chord confirmation started

The contact-triggered reference hit 1,582/1,583 nominal and 1,576/1,583 perturbed. The best sprint-trained seed 31509 hit 1,583 and 1,575. It traded one fewer nominal miss for one more perturbed miss and five more aggregate extras. The other two sprint-trained seeds scored fewer total hits than the reference. Keep the trained seed 24509 with contact-triggered release as the default. The starting warm weights and older release remain available.

On a prototype 14-note chart, stepping toward midline and spreading the fingers hit 14/14 versus the earlier 11/14. Each edge had its own real fingertip contact. Compare on fresh, randomized Wide Step charts with releases from short holds, different approach sides, and variable chord spacing. Other chart families act as a preservation check. The paired trial counts both complete outer chords and the separation between fresh contact onsets.

```sh
run=rhythm/experiments/runs/mobile-wide-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-sprint-probe/release.json \
  --checkpoint "$run/spread.json" --seed 7541300 --per-tempo 8 \
  --perturb --wide --sprint --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Moving-hand mechanics bank started

The Wide Step bank scored 2,356/2,357 nominal and 2,350/2,357 with higher friction and a softer wrist. The previous routing scored 2,180 and 2,172. Scoring on ordinary charts is independent of the center stance. Check whether the same routing works with shorter physics steps, lower friction, and a 0.75 mm mount-height offset in each direction. The mechanics vary in matched conditions and the controller sees only measured state.

```sh
run=rhythm/experiments/runs/mobile-mechanics-scan
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-sprint-probe/release.json \
  --checkpoint rhythm/experiments/runs/mobile-wide-confirm/spread.json \
  --seed 8182300 --per-tempo 4 --sprint --wide \
  --mechanics rhythm/experiments/mobile_mechanics.json --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Wide Step and moving-hand mechanics results

Before adding the final standalone Tile 3 tap, the Wide Step replay went from 11/14 to 14/14. All three outer tap pairs landed within 1 ms. Independently, the randomized Wide Step family went from 621/797 to 797/797 nominal and 619/797 to 797/797 under higher friction and a softer wrist. The 120 pairs per condition all used two distinct fresh fingertip contacts. Their maximum onset separation was 6 ms nominal and 8 ms perturbed. Other chart families scored identically with and without the spreading stance. With the new final Tile 3 tap, the default Wide Step replay hit 15/15 and returned to a side stance after the last outer chord. The default Crossfade still hit 15/15 with 1.4 ms mean timing error.

On 48 new charts, the packaged control hit 1,175/1,175 at 1.0, 0.5, and 0.25 ms physics steps and under the low-friction stiff-wrist condition. Combining the quarter step with high friction and low wrist stiffness reduced it to 1,169/1,175. Raising the mount 0.75 mm scored 1,172 and lowering it 0.75 mm scored 1,173. There were zero broken holds across all seven conditions. The fixed-step controller updated every 4 ms in each case. See `mobile_results.json` for per-condition and per-tempo counts.

### Four-note chord confirmation started

Both inner fingers can reach Tile 3 from midline when the hand spreads. Select which one reaches the center from the other lanes in the chord, and change layouts only after the earlier contacts clear. The first trial improved from 22/24 to 24/24 on Four Across and from 54/60 to 60/60 on a new 185 BPM chart, with the same gains at higher friction and lower wrist stiffness. The matched bank varies all five possible four-tile combinations and the timing between them. The generator never asks one finger to make two simultaneous fresh contacts.

```sh
run=rhythm/experiments/runs/mobile-quartet-probe
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-wide-confirm/spread.json \
  --checkpoint "$run/center.json" --seed 9213400 --per-tempo 8 \
  --perturb --sprint --wide --quartets --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Quartet confirmation and contact-loss development

Four Across scored 24/24, with each four-note chord within 1 ms, and 0/24 with fingertip contact disabled. On 24 fresh quartet charts, every note landed (1,440/1,440) under both nominal and grippy/soft physics. The earlier layout hit 1,296 and completed 216 of 360 quartets in both conditions. With the new layout all 360 quartets completed in each condition, and no shift command started with a loaded finger. The mix, relay, sprint, and wide chart scores stayed identical. Across all 120 chart variants, the candidate hit 3,780/3,784 nominal and 3,776/3,784 perturbed.

An index toward flick on seed 9398407 made contact 4.62 ms early. It lost contact after 47 ms with 2.44 mm of travel nominal and after 77 ms with 6.99 mm perturbed. A quarter-step away flick on seed 8327303 remained loaded through the 145 ms limit but traveled only 6.62 mm. An alternating sprint on seed 11398403 missed a chord after arriving late, beginning to press about 20 ms after the note and lifting before its fingertips landed. Traces include each tip's position and normal force, contact lane, wrist pitch, carriage position and velocity, and actuator targets.

```sh
run=rhythm/experiments/runs/mobile-contact-traces
.venv/bin/python -m rhythm.experiments.mobile_trace --family mobile_chart --bpm 185 --seed 9398407 --checkpoint rhythm/experiments/runs/mobile-quartet-probe/center.json --out "$run/toward-nominal"
.venv/bin/python -m rhythm.experiments.mobile_trace --family mobile_chart --bpm 145 --seed 8327303 --friction 1.25 --wrist-stiffness .8 --timestep-ms .25 --checkpoint rhythm/experiments/runs/mobile-quartet-probe/center.json --out "$run/away-fine"
.venv/bin/python -m rhythm.experiments.mobile_trace --family sprint_chart --bpm 185 --seed 11398403 --checkpoint rhythm/experiments/runs/mobile-quartet-probe/center.json --out "$run/sprint-nominal"
```

On the 389-note bank formed from reproducible failures, the reference scored 366 with 21 extras. Adding .038 rad of gradual proximal flexion once a real toward contact is established raised hits to 371 and reduced extras to 11. Permitting the fingers to descend at up to 0.19 m/s horizontal carriage speed once the carriage was within 4 mm raised hits to 374 and reduced extras to 16. Lengthening late tap commands alone gave 373 and 21. The existing early-away feedback did not improve this bank. Test pressure support, relaxed carriage settling, and their combination on separate fresh charts before selecting either change.

```sh
candidates=rhythm/experiments/runs/mobile-contact-candidates
run=rhythm/experiments/runs/mobile-contact-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$candidates/baseline.json" --checkpoint "$candidates/pressure_38.json" \
  --checkpoint "$candidates/faster_settle.json" --checkpoint "$candidates/pressure_and_settle.json" \
  --seed 10585100 --per-tempo 8 --perturb --sprint --wide \
  --mechanics rhythm/experiments/mobile_contact_mechanics.json --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Independent contact improvement and mechanics training started

With the same chart seeds, the previous layout and controller hit 2,356/2,359 nominal, 2,341/2,359 grippy/soft, and 2,347/2,359 in grippy/soft quarter-step physics. Applying both gradual toward contact pressure and the wider carriage-settling window raised these to 2,358, 2,349, and 2,350. In aggregate it gained 13 hits, reduced extras from 19 to 16, and broke zero holds in both arms. Each individual change improved some conditions. The combined arm was strongest across all three. The grouping of quarters and the fingertip-only judge were held fixed.

Start paired searches from the combined controller. Both sample the same mixture of five-lane, sprint, and relay charts, with the same friction and stiffness randomness and identical validation at three resolutions. Only one arm varies the training physics step. The search learns finger weights and carriage timing plus toward pressure and the away-flick initial tendon pose. It selects on validation and must still pass the full contact-scored Crossfade.

```sh
for mode in fixed varied; do
  for seed in 41621 41717 41989; do
    run="rhythm/experiments/runs/mobile-robust-$mode-$seed"
    mkdir -p "$run"
    .venv/bin/python -u -m rhythm.train --suite mobile --mobile-sprints --mobile-relays \
      --seed "$seed" --iterations 7 --population 12 --cases 12 --tempos 104 126 154 174 198 216 \
      --profile rhythm/experiments/mobile_robust_profile.json --motion-bounds rhythm/experiments/mobile_robust_bounds.json \
      --domain "rhythm/experiments/mobile_robust_domain_$mode.json" \
      --warm-start rhythm/experiments/runs/mobile-contact-candidates/pressure_and_settle.json \
      --state "$run/search_state.json" --output "$run/checkpoint.json" | tee -a "$run/train.log"
  done
done
```

To resume a specific interrupted search after changing code, use `.venv/bin/python -m rhythm.experiments.resume "$run/source" rhythm.train` with that run's training arguments. Seed order, champion candidates and optimizer statistics are loaded from `search_state.json`.

### Across-panel hold confirmation started

A hold on one outer tile and notes on its opposite can use the same midline stance. The controller chooses the spread pose from the visible overlap before making the hold contact. The first attempt broke holds when sustained contact pushed the abduction angle away from its no-load target. The angle is now checked only during the initial transition, before a finger needs to hold. Held Reach then scored 15/15 from nominal through grippy/soft quarter-step physics, with no extras or broken holds. On three development seeds per tempo it improved from 177/249 to 249/249 in both nominal and grippy/soft physics. Compare on independent hold-span charts with staggered and simultaneous contacts as well as the earlier chart families.

```sh
run=rhythm/experiments/runs/mobile-span-probe
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-contact-candidates/pressure_and_settle.json \
  --checkpoint "$run/hold.json" --seed 11649300 --per-tempo 8 \
  --perturb --sprint --wide --quartets --span --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Paired mechanics-training confirmation started

All six runs reached their seven iterations with 1,182–1,207 simulations each. At identical validation settings the fixed-step search improved reward per note by 0.016, 0.003 and 0.007. The varied-step search improved by 0.016, 0.003 and 0.004. Compare all six on fresh charts with the combined pressure and settling reference. The target test includes nominal, grippy/soft, and grippy/soft quarter-step conditions.

```sh
run=rhythm/experiments/runs/mobile-robust-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-contact-candidates/pressure_and_settle.json \
  --checkpoint rhythm/experiments/runs/mobile-robust-fixed-41621/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-robust-fixed-41717/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-robust-fixed-41989/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-robust-varied-41621/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-robust-varied-41717/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-robust-varied-41989/checkpoint.json \
  --seed 12760700 --per-tempo 8 --perturb --sprint \
  --mechanics rhythm/experiments/mobile_contact_mechanics.json --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Across-panel hold result and quick-transfer confirmation started

Held Reach scored 15/15 with physical contacts and 0/15 with contact disabled. The new layout hit 655/655 in each setting on the randomized hold family, against 469/655 in each with the earlier policy. The rest of the bank produced 4,459/4,460 nominal and 4,455/4,460 grippy/soft for the held-reach controller, with no broken holds.

Outer tiles can also exchange notes too quickly for the hand to slide just after a hold ends. Test using a 650 ms lookahead for stance selection while keeping the 280 ms lookahead for the finger controller. In twelve development charts the no-buffer control scored 189/216 with nine extras in each physics condition. Treating a transfer with up to a 75 ms gap as an overlap scored 216/216 with zero extras in both. Buffers at 115 and 155 ms performed worse. Freeze 75 ms for the independent check.

```sh
run=rhythm/experiments/runs/mobile-transfer-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-span-probe/hold.json \
  --checkpoint rhythm/experiments/runs/mobile-transfer-probe/transfer_75.json \
  --seed 13873300 --per-tempo 8 --perturb --sprint --wide --quartets --span --transfer \
  --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Independent transfer and mechanics-training results

On Quick Release, the 75 ms transfer buffer raised nominal hits from 368/432 to 423/432 and grippy/soft hits from 365/432 to 420/432. In both settings extra touches on these charts dropped from 23 to zero and no holds broke. The earlier chart families kept their hit counts. Across all seven families the buffered controller reached 4,875/4,884 nominal and 4,869/4,884 grippy/soft.

The grippy/soft mechanics-training results averaged across three seeds were 1,564.0/1,573 for fixed training and 1,566.3/1,573 for varied training. Quarter-step grippy/soft results averaged 1,565.7 and 1,566.7, respectively. The best varied seed, 41989, hit 1,573, 1,567 and 1,568 across the three conditions. The pressure-and-settling reference scored 1,573, 1,564 and 1,566. All six training runs preserved Crossfade. Replaying a completed search from the recorded state and the consolidated source snapshot reproduced the checkpoint parameters and validation records exactly.

### Policy integration confirmation started

Compose the two strongest varied-step checkpoints with the identical hold and transfer routing. The control is the successful transfer controller with the original trained weights. All three passed Crossfade (15/15), Wide Step (15/15), Held Reach (15/15), and Four Across (24/24) before starting fresh evaluation at 100, 145 and 185 BPM.

```sh
run=rhythm/experiments/runs/mobile-policy-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/held_transfer.json" --checkpoint "$run/varied_41717.json" --checkpoint "$run/varied_41989.json" \
  --seed 14980500 --per-tempo 6 --perturb --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --sprint --wide --quartets --span --transfer --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Final policy selected and independent audit started

The integrated seed 41989 hit 3,648/3,650 nominal, 3,642/3,650 under grippy/soft physics, and 3,646/3,650 under grippy/soft quarter-step physics. The matched reference with the earlier weights hit 3,645, 3,639, and 3,644. Seed 41989 gained eight total hits, with nine extra touches versus eight and no broken holds in either. It now supplies the default weights. The only added controller settings after training are the tested outer hold and transfer routing.

The final audit freezes those weights before using another seed bank. Compare with the original script, the earlier warm start, and the script's finger weights using the exact same motion settings and route planner. This distinguishes what the reinforcement learning contributed from the midline layout, release feedback, and other choreography.

```sh
run=rhythm/experiments/runs/mobile-release-audit
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-policy-confirm/varied_41989.json \
  --seed 15791800 --per-tempo 8 --perturb --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --sprint --wide --quartets --span --transfer --motion-matched-script --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Away-flick preparation confirmation started

Three grippy/soft misses were finger contacts made during the preparation pose, roughly 100 ms before the note, rather than carriage tracking errors. They stayed loaded through the hit window and the judge correctly rejected that contact. Reduce proximal preparation flexion from 0.04 to 0 rad so the fingertip clears the panel until the timed descent. The isolated change recovered all three notes and removed the early touches at both 1.0 and 0.25 ms. It also scored 348/348 on the fresh development mix at each tested setting. Freeze the simpler pose change for a paired check on the same independent audit charts. The hit windows and physical contact rules stay the same.

```sh
run=rhythm/experiments/runs/mobile-away-final
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-away-prep/flexion_+0.000.json \
  --seed 15791800 --per-tempo 8 --perturb --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --sprint --wide --quartets --span --transfer --motion-matched-script --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Mobility tempo envelope started

The benchmark tempos stop at 185 BPM. Measure the two release profiles at 195, 210 and 220 BPM using all seven chart families and a separate seed stream. This checks the remaining limits of reach and timing at the fastest playable tempos without changing the benchmark's scoring or the main checkpoint selection.

```sh
run=rhythm/experiments/runs/mobile-tempo-envelope
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-policy-confirm/varied_41989.json \
  --checkpoint rhythm/experiments/runs/mobile-away-prep/flexion_+0.000.json \
  --seed 16802100 --tempos 195 210 220 --per-tempo 5 --sprint --wide --quartets --span --transfer \
  --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Physical replay and tempo checks

All four desktop demo charts passed with the release policy at nominal 1.0 ms, nominal 0.5 ms, and grippy/soft 0.25 ms physics. The repeated little finger in Crossfade stays completely clear of the panel for 109 ms before making a fresh tap. Held Reach includes overlapping physical index and little finger holds. Contact-disabled trials scored zero on each chart. Specific fingers, completed hold durations, and passive wrist angles are saved in `mobile_signatures.json`.

The nominal tempo envelope was 1,031/1,033 at 195 BPM, 1,012/1,013 at 210 BPM, and 1,029/1,029 at 220 BPM. The three misses were taps. There were no extra touches, broken holds, or failed flicks in the 105-chart envelope. The 220 BPM bank has a different chart seed and mix of spaces between notes, so these scores do not imply failures decline as tempo rises.

On a fresh clone, the consolidated source snapshot for the mechanics runs is `rhythm/experiments/runs/mobile-robust-shared-source`. It works with each saved state and the corresponding command above. The actual desktop replay is available at `rhythm/preview.mp4`.

### Release audit completed

Seed 41989 with the hold and transfer routing hit 4,876/4,881 nominal, 4,870/4,881 grippy/soft, and 4,878/4,881 grippy/soft at 0.25 ms. Mean timing error was 2.083, 2.183, and 1.988 ms, respectively. The motion-matched scripted weights hit 4,880, 4,875, and 4,878 and had mean timing error of 3.915, 3.848, and 3.600 ms. Thus learned weights improved timing, whereas the scripted weights recovered nine additional notes across these three settings. Both finished with 25 extras and zero broken holds. The trained policy made 1,133 measured carriage crossings in each condition and started none with a loaded fingertip. Resuming the audit from its journal and saved source reproduced its report byte for byte.

The alternate away pose removed both premature-contact misses and one extra touch overall, but introduced two nominal misses from contact loss. Both poses hit 14,624/14,643 in aggregate. The default keeps the pose with the better nominal score. The alternative, its development sweep, and the measured fine-step improvement are saved for future work. The earlier four-lane benchmark independently reproduced 264/272 and its contact-gated signature.

The reference demo replay, measured results, and training configurations are checked in. The benchmark can recreate the case and seed list directly from the documented command. The original and resumed reports, substep force traces, and journals are stored in the local experiment run directories.

## Follow-up on the released five-tile policy

### Baseline reproduction and contact traces started

Freeze `dc1e0ad` and the packaged 41989 checkpoint as the comparative baseline. Its matched release audit had 19 misses in 14,643 note opportunities with 25 extra touches and zero broken holds. The remaining misses cluster around short hold-to-tap transfers, toward flick contact loss, and away flick preparation that starts contact too early. Trace the failing releases at the original physics settings before trying a change. Subsequent comparisons use the same chart seeds and a fresh holdout of each affected family.

```sh
run=rhythm/experiments/runs/mobile-followup-traces
.venv/bin/python -m rhythm.experiments.mobile_trace --family transfer_chart --bpm 100 --seed 21891805 --out "$run/hold-nominal"
.venv/bin/python -m rhythm.experiments.mobile_trace --family transfer_chart --bpm 185 --seed 21976801 --friction 1.25 --wrist-stiffness .8 --out "$run/transfer-grippy"
.venv/bin/python -m rhythm.experiments.mobile_trace --family relay_chart --bpm 145 --seed 16936800 --friction 1.25 --wrist-stiffness .8 --out "$run/toward-grippy"
.venv/bin/python -m rhythm.experiments.mobile_trace --family mobile_chart --bpm 185 --seed 15976802 --friction 1.25 --wrist-stiffness .8 --out "$run/away-grippy"
```

### Hold routing and early away preparation probes started

A 559 ms hold at 100 BPM received its midline command just 16 ms before the note. Its opposite tap was beyond the 650 ms routing preview early in the approach. At 185 BPM, 79–86 ms transfers exceeded the 75 ms buffer. The side changes started roughly 70 ms before the next tap, and several fingers started pressing near or after the note. Compare additional routing preview, wider preparation for those transfers, and preserving an already reachable hold when the desired layout appears late. Also test a measured away-preparation recovery by lifting only after a real early contact, leaving successful approaches alone. The full contact judge stays fixed.

```sh
run=rhythm/experiments/runs/mobile-followup-routing
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/baseline.json" --checkpoint "$run/preview.json" --checkpoint "$run/buffer.json" \
  --checkpoint "$run/both.json" --checkpoint "$run/protected.json" --checkpoint "$run/away.json" \
  --cases rhythm/experiments/mobile_followup_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --wide --quartets --span --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Routing result and toward contact ablation started

The baseline reproduced all matching release-audit measurements. Across the 54 paired development cases, combining 900 ms routing preview and a 105 ms transfer buffer recovered 11 notes, reduced extra touches by three, and held every transfer note under all three settings. Either change alone left misses. A separate safeguard against starting an already reachable hold from a new pose late was redundant on these cases. The away preparation contact feedback recovered both reproducible premature misses without changing nominal score.

Several toward flicks touched on time but detached before reaching 7 mm. On seed 16936800 the little finger made contact 2.04 ms early and lost it at 6.45 mm. The learned contact feedback subtracts flexion from the loaded finger, while the matching scripted weights retain their before-contact angle. Compare partial and complete attenuation of that feedback only after a toward contact. Compare the earlier higher-pressure ramp and changing only the toward lead to the script's value. The matched cases include fast transfers, holds, and four-note chords to check preservation.

```sh
run=rhythm/experiments/runs/mobile-followup-toward
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/same.json" --checkpoint "$run/half.json" --checkpoint "$run/omit.json" \
  --checkpoint "$run/firmer.json" --checkpoint "$run/later.json" --checkpoint "$run/omit_later.json" \
  --cases rhythm/experiments/mobile_followup_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --wide --quartets --span --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Independent route confirmation started

Freeze the selected routing settings before comparing on fresh charts against the release and the identical routing with measured away preparation recovery. The bank includes all seven chart families at 100, 145 and 185 BPM and both benchmark timestep resolutions.

```sh
run=rhythm/experiments/runs/mobile-followup-route-confirm
profiles=rhythm/experiments/runs/mobile-followup-routing
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$profiles/baseline.json" --checkpoint "$profiles/both.json" --checkpoint "$profiles/both_and_away.json" \
  --seed 19012700 --per-tempo 8 --perturb --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --sprint --wide --quartets --span --transfer --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Pulse Bridge development started

The prior chart set used a wider reach for tap chords and overlapping outer holds. Pulse Bridge introduces simultaneous and slightly staggered outer flicks, sometimes while an inner finger holds. A new optional midline rule sees both close outer notes before starting either contact and respects an inner hold when selecting the layout. The prototype showed that the pads can make both actual flick movements. Several toward combinations still lost contact, so this bank tests the original timing, a later toward lead, relaxed learned force reduction after contact, more pressure, and a shorter toward sweep. Chart spacing, score windows and wrist limits remain fixed.

```sh
run=rhythm/experiments/runs/mobile-bridge-development
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/side.json" --checkpoint "$run/midline.json" --checkpoint "$run/later.json" \
  --checkpoint "$run/loaded.json" --checkpoint "$run/firmer.json" --checkpoint "$run/shorter.json" \
  --cases rhythm/experiments/mobile_bridge_development_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --bridge --span --quartets --perturb --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Pulse Bridge contact feedback probes started

The midline rule alone raised nominal Bridge hits from 149/258 to 216/258 but produced 83 extra touches. Tracking real contact transitions on seed 21178001 showed that the judge had already finished a toward flick after loss, while the controller kept pushing the pad back onto the panel. These repeated invalid contacts accounted for all 17 extras in the selected replay. The loss traces also showed that the loaded pad drifted laterally outward. The little finger moved from roughly 42 to 56 mm from midline before contact loss. A lateral deviation of that size reaches the touchscreen edge.

Test retracting after a real release whose onset belonged to the current flick, even if contact briefly returned between two control updates. Separately test proprioceptive feedback that resists outward abduction during a loaded outer toward flick. Both decisions use joint and contact observations. This bank checks the two effects independently and together.

```sh
run=rhythm/experiments/runs/mobile-bridge-feedback
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/retract.json" --checkpoint "$run/abduction_06.json" \
  --checkpoint "$run/abduction_12.json" --checkpoint "$run/abduction_20.json" --checkpoint "$run/combined.json" \
  --cases rhythm/experiments/mobile_bridge_development_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --bridge --span --quartets --perturb --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Routing release and Pulse Bridge feedback result

The independent run hit all 432 fast transfer notes in each setting, against 424, 416 and 428 from the previous release. The full seven-family results were 4,877/4,878 at nominal physics, 4,876/4,878 with higher friction and softer wrist, and 4,878/4,878 when that condition ran at a 0.25 ms step. The last hit came from measured away preparation feedback. The new profile keeps trained seed 41989 and adds the confirmed routing and preparation settings. The starting release checkpoint is preserved with the routing profiles.

In the toward single-flick development bank, changing only the toward approach lead to the scripted value recovered five hits and removed 15 extra touches in aggregate. The Bridge family showed a different pattern. Shorter and/or firmer toward commands had mixed results, and increasing active abduction resistance recovered at most a few notes. After-contact retraction improved nominal Bridge hits from 220 to 224 and reduced extras from 70 to 41. Extras fell from 91 to 46 under grippy/soft physics and from 44 to 32 at a 0.25 ms step. Tests of offsetting the initial outer toward landing slightly toward the tile center are in progress. Pulse Bridge remains an experimental chart at this point.

### Paired Pulse Bridge training started

Moving the initial toward landing inward by 0.062 rad gave the swipe room before the panel edge. On the small Bridge pose development bank, the inward start gained six hits nominal and two grippy/soft, with zero broken holds. Starting the toward sweep at 25 ms made this bank worse. Freeze the 45 ms starting sweep and the retraction after a physical release, then allow bounded policy search to tune them and the contact support.

Three seed pairs start from the same 41989 weights with the inward start. Each pair gets the same number of rollouts and validates on the same mixes, including the paired flick charts. The control arm trains on the existing mixed families. The curriculum adds Bridge episodes in two of six case positions in stage 3. Both vary friction, wrist stiffness, and physics resolution. The 0.25 ms condition remains independently held out.

```sh
for arm in control curriculum; do
  for seed in 52201 52337 52589; do
    run="rhythm/experiments/runs/mobile-bridge-train-$arm-$seed"
    mkdir -p "$run"
    .venv/bin/python -u -m rhythm.train --suite mobile --seed "$seed" --iterations 9 --population 11 --cases 12 \
      --tempos 106 130 155 172 195 214 --mobile-mix "rhythm/experiments/mobile_bridge_training_$arm.json" \
      --profile rhythm/experiments/mobile_bridge_training_profile.json \
      --motion-bounds rhythm/experiments/mobile_bridge_training_bounds.json \
      --domain rhythm/experiments/mobile_bridge_training_domain.json \
      --warm-start rhythm/experiments/runs/mobile-bridge-pose/inset_62_wait_45.json \
      --output "$run/checkpoint.json" --state "$run/search_state.json" | tee -a "$run/train.log"
  done
done
```

The current main checkpoint remains the independently verified routing release. If source changes before this search finishes, resume from `$run/source` with the same module and training command.

### Loaded-pad feedback experiment started

The Bridge traces showed the pad rising 3–5 mm from its lowest position during the rolling sweep, before some contacts dropped. A separate experiment compares raising proximal flexion only when the loaded sensor's normal force falls below a target, based on the observed upward pad motion, and using both signals. The change begins at least 16 ms after actual contact, with a bounded additive command. Nearness to a scoring threshold or a judge outcome supplies no controller input. The six training searches continue from their earlier source snapshot without this experimental change.

```sh
run=rhythm/experiments/runs/mobile-bridge-tactile
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/force_10.json" --checkpoint "$run/force_15.json" \
  --checkpoint "$run/rise_12.json" --checkpoint "$run/rise_24.json" --checkpoint "$run/both.json" \
  --cases rhythm/experiments/mobile_bridge_development_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --bridge --perturb --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Toward force feedback result and paired timing probe started

The 10 N force reference recovered 3, 11, and 2 Bridge notes in the three development settings and reduced extras from 24 to 21 nominal and from 54 to 45 at high friction. The pad-height-only feedback changed fewer outcomes. Lock the simpler force feedback for the next probe. The paired routing comparison across 168 distinct chart seeds was +29 hits with the settings in the pushed release. A bootstrap that keeps repeat physics trials together estimates the hit-rate difference at +0.198 percentage points, with a central 95% interval of +0.076 to +0.359.

The original four-lane controller already supports small timing offsets between flick fingers. Test those offsets with the moving-hand layout. Check advancing either member of simultaneous opposite-direction pairs, staggering simultaneous toward pairs, and widening wrist support for short nonzero gaps. The simulation judge still judges original chart times.

```sh
run=rhythm/experiments/runs/mobile-bridge-phase
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/support_window.json" --checkpoint "$run/soft_support.json" \
  --checkpoint "$run/toward_first.json" --checkpoint "$run/away_first.json" --checkpoint "$run/parallel.json" \
  --checkpoint "$run/early_and_parallel.json" --cases rhythm/experiments/mobile_bridge_development_cases.json \
  --mechanics rhythm/experiments/mobile_contact_mechanics.json --bridge --perturb --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Hardware-envelope diagnostic started

Friction and wrist stiffness cover only part of the simulator's variation. Test separately raising or lowering the mount, scaling finger actuator gains, and changing how often the controller reads the physics. Chart seeds and the simulator step are matched across conditions. These are fresh diagnostics for choosing the next training experiment. The game and scoring rules remain the same.

```sh
run=rhythm/experiments/runs/mobile-followup-mechanics
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-followup-routing/both_and_away.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-pose/inset_62_wait_45.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-tactile/force_10.json \
  --cases rhythm/experiments/mobile_followup_mechanics_cases.json --mechanics rhythm/experiments/mobile_followup_mechanics.json \
  --bridge --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Pulse Bridge curriculum confirmation started

All six searches finished. Validation reward per note improved by 0.000, 0.013, and 0.020 in the control arm and by 0.000, 0.016, and 0.027 in the Bridge curriculum arm. Compare all six and their shared starting weights on fresh matched charts. Pulse Bridge has greater representation so its per-direction failure differences can be measured, with the other seven families included as preservation controls.

```sh
run=rhythm/experiments/runs/mobile-bridge-train-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-bridge-pose/inset_62_wait_45.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-train-control-52201/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-train-control-52337/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-train-control-52589/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-train-curriculum-52201/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-train-curriculum-52337/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-train-curriculum-52589/checkpoint.json \
  --cases rhythm/experiments/mobile_bridge_training_holdout_cases.json \
  --mechanics rhythm/experiments/mobile_contact_mechanics.json --bridge --span --wide --quartets \
  --perturb --workers 7 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Hardware diagnostics and measured clearance compensation started

The prior Bridge force controller hit 117/128 on nominal Bridge patterns. Raising the mount 1.25 mm dropped that to 111/128, while lowering it raised the score to 121/128. A 0.75 mm height increase combined with high friction and a soft wrist gave 109/128 with one broken hold. Changing finger actuator strength or update rate had much smaller hit-count effects. Check whether the hand can compensate using its measured starting fingertip height. The controller compares that measurement with the nominal rest pose and adjusts the flexion of active fingers. The randomization input itself is unavailable to the policy.

```sh
run=rhythm/experiments/runs/mobile-clearance-development
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/gain_8.json" --checkpoint "$run/gain_13.json" --checkpoint "$run/gain_19.json" \
  --cases rhythm/experiments/mobile_clearance_development_cases.json --mechanics rhythm/experiments/mobile_followup_mechanics.json \
  --bridge --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Flick roll result and late-away motion experiment started

Advancing the toward end flexion to 0.54 rad and reducing terminal tendon curl to 1.28 rad raised scores from 130, 125 and 120 out of 144 to 137, 132 and 124. Extras fell from 49 to 21 in total. The tests changing only the opposing timing window were smaller and inconsistent. At quarter step most remaining away timeouts stayed loaded until the scoring deadline and traveled about 6.18–6.90 mm. Compare fixed extension with progress-based extra extension, pressure relief, and the combined response. The adaptive arms only correct lag behind measured outward displacement late in a physical swipe.

```sh
run=rhythm/experiments/runs/mobile-bridge-away-progress
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/static.json" --checkpoint "$run/extend.json" \
  --checkpoint "$run/unload.json" --checkpoint "$run/combined.json" --checkpoint "$run/larger.json" \
  --cases rhythm/experiments/mobile_bridge_development_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --bridge --perturb --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Held-out curriculum result and Bridge integration confirmation started

The best trained seed, 52589, gained 14 hits over the same starting weights in the 96-chart held-out bank. Its Bridge scores were 448, 444, and 413 out of 518, against 445, 443, and 403. Two paired seeds were tied with the warm start or gave up some hits. The comparison does not establish that the curriculum improves every seed. The main gain was at 0.25 ms. Select 52589 for a new comparison of the role of training, force feedback, and the new roll pose on independent chart seeds. Keep the ordinary release as the control for changes outside Bridge.

```sh
run=rhythm/experiments/runs/mobile-bridge-integrated
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-followup-routing/both_and_away.json \
  --checkpoint "$run/trained.json" --checkpoint "$run/force.json" --checkpoint "$run/roll.json" \
  --checkpoint rhythm/experiments/runs/mobile-bridge-roll/flex_54_curl_128.json \
  --cases rhythm/experiments/mobile_bridge_integrated_cases.json \
  --mechanics rhythm/experiments/mobile_contact_mechanics.json --bridge --span --quartets --wide \
  --perturb --workers 7 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Bridge integration and flick-progress training started

The integrated 52589 controller with force and the new toward roll hit 595, 578 and 542 out of 642 Bridge notes. The previous published checkpoint scored 378, 377 and 367. With the same force and roll changes, the earlier 41989 weights hit 598, 579 and 532, with a total of 165 extras against 216 for seed 52589. For now the 41989 combination scores better on the game reward. Both cleared existing signature charts. On the new paired-flick fixture, the previous release scored 8/13 and both combinations scored 12/13 with no extras. All hits disappeared with physical contact turned off. The next run will use the cleaner 41989 combination as the common warm start.

Shortfalls below 7 mm provide a physical signal about why a flick failed. Compare a positive training term proportional to measured signed swipe progress with the existing game reward, using three paired seeds. Genuine successful flicks still score only when contact lasts until 7 mm of travel, and both arms select checkpoints on the original unshaped reward. Both see identical mixes and mechanics distributions, including 0.25 ms physics.

```sh
for arm in reward progress; do
  for seed in 61137 61367 61813; do
    run="rhythm/experiments/runs/mobile-progress-$arm-$seed"
    mkdir -p "$run"
    weight=0
    if [ "$arm" = progress ]; then weight=.65; fi
    .venv/bin/python -u -m rhythm.train --suite mobile --seed "$seed" --iterations 8 --population 12 --cases 12 \
      --tempos 106 130 155 172 195 214 --mobile-mix rhythm/experiments/mobile_progress_mix.json \
      --flick-training-progress "$weight" --profile rhythm/experiments/mobile_progress_profile.json \
      --motion-bounds rhythm/experiments/mobile_progress_bounds.json --domain rhythm/experiments/mobile_progress_domain.json \
      --warm-start rhythm/experiments/runs/mobile-bridge-roll/flex_54_curl_128.json \
      --output "$run/checkpoint.json" --state "$run/search_state.json" | tee -a "$run/train.log"
  done
done
```

### Independent rapid repeat stress bank started

Counterstep asks one finger to flick three times in alternating directions, sometimes during a hold, before a different side of the panel is needed. These patterns are absent from the latest training mixes. Both the normal release and the Pulse Bridge policies see the same fresh chart seeds up to 214 BPM. This isolates fresh-contact repeat performance from the multi-finger patterns used for training.

```sh
run=rhythm/experiments/runs/mobile-counterstep-first
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/checkpoint_mobile.json --checkpoint rhythm/experiments/runs/mobile-bridge-roll/flex_54_curl_128.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-integrated/roll.json \
  --cases rhythm/experiments/mobile_counterstep_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Independent measured clearance comparison started

Unconditional clearance compensation recovered at most two raised-mount hits in the small development test and lost three to four hits where the mount was lowered. It removed one broken hold on the grippy raised-mount condition. Test the same modest gain and a stronger gain only when the observed starting hand is farther above the panel. The calibrated Bridge controller is the reference, and the fresh bank includes repeated reversals as well as Bridge and ordinary moving patterns.

```sh
run=rhythm/experiments/runs/mobile-clearance-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/linear_8.json" --checkpoint "$run/raised_8.json" \
  --checkpoint "$run/raised_19.json" --cases rhythm/experiments/mobile_clearance_holdout_cases.json \
  --mechanics rhythm/experiments/mobile_followup_mechanics.json --bridge --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Counterstep contact planning development started

On the first 24-chart Counterstep bank, the Bridge checkpoint scored 603/665 nominal, 544/665 grippy/soft, and 484/665 grippy/soft at quarter step. The routine checkpoint scored 540, 491, and 476 respectively. The largest remaining groups were away timeouts and toward notes without a fresh onset. On seed 27951401 the 117 ms reversal followed an away swipe that traveled 6.48 mm then remained continuously loaded through the next note's hit window. Several neighboring taps failed while wrist pitch was around minus four degrees even though the control commanded the expected tap.

Probe giving a repeat time to lift when the ongoing contact's travel suggests it cannot finish before the next press. The next press waits for observed clearance. Separately probe a bounded extra press on a clearly unloaded tap that is late under strong wrist deflection. Both only change actuators. The same physical scorer still requires a new contact and uninterrupted travel.

```sh
run=rhythm/experiments/runs/mobile-counterstep-developed
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/lift_16.json" --checkpoint "$run/lift_28.json" \
  --checkpoint "$run/lift_43.json" --checkpoint "$run/tap_press.json" --checkpoint "$run/combined.json" \
  --cases rhythm/experiments/mobile_counterstep_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --bridge --span --quartets --workers 5 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Independent flick-progress audit started

The game-reward arm's validation reward per note reached 1.868, 1.835 and 1.907. The progress arm reached 1.868, 1.825 and 1.907. Exact duplicates in weights and motion are evaluated once, with the seed-to-policy mapping in `mobile_progress_checkpoints.json`. The next audit uses new Bridge and Counterstep charts at 100, 145 and 185 BPM and preserves ordinary mix, relay, span and transfer patterns.

```sh
run=rhythm/experiments/runs/mobile-progress-confirm
.venv/bin/python - <<'PY'
import json
import subprocess
import sys
from pathlib import Path
paths = json.loads(Path("rhythm/experiments/mobile_progress_checkpoints.json").read_text())["checkpoints"]
args = [sys.executable, "-u", "-m", "rhythm.mobile_evaluate"]
for path in paths:
    args.extend(("--checkpoint", path))
args.extend(("--cases", "rhythm/experiments/mobile_progress_holdout_cases.json",
             "--mechanics", "rhythm/experiments/mobile_contact_mechanics.json", "--perturb",
             "--bridge", "--span", "--quartets", "--wide", "--workers", "7", "--output",
             "rhythm/experiments/runs/mobile-progress-confirm/results.json"))
subprocess.run(args, check=True)
PY
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Counterstep training and mount randomization comparison started

The progress-reward follow-up selected identical policies in two seed pairs. The third shaped policy matched the warm start across the held-out bank while the game-reward policy gained four hits. Neither treatment established a reliable improvement. Keep the game reward for the final training round.

The shorter 16 ms lift lead and 25 ms transition estimate with tap assistance kept the same 197/220 nominal hits on the reserve development subset and increased scores from 179 to 189 and from 156 to 177 in the two perturbed settings. Use those settings as the common warm start for three paired searches on Counterstep, Bridge, and ordinary charts. Only the training mount-height distribution changes between arms. Validation applies the same mount-height distribution in both arms, and chart seeds and all other physics draws are paired.

```sh
for arm in fixed height; do
  for seed in 72139 72541 72973; do
    run="rhythm/experiments/runs/mobile-counterstep-train-$arm-$seed"
    mkdir -p "$run"
    .venv/bin/python -u -m rhythm.train --suite mobile --seed "$seed" --iterations 7 --population 10 --cases 12 \
      --tempos 106 130 155 172 195 214 --mobile-mix rhythm/experiments/mobile_counterstep_training_mix.json \
      --profile rhythm/experiments/mobile_counterstep_training_profile.json \
      --motion-bounds rhythm/experiments/mobile_counterstep_training_bounds.json \
      --domain "rhythm/experiments/mobile_counterstep_domain_$arm.json" \
      --warm-start rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json \
      --output "$run/checkpoint.json" --state "$run/search_state.json" | tee -a "$run/train.log"
  done
done
```

### Fresh fast-repeat confirmation started

Compare the shorter re-press reserve on fresh charts with the existing Bridge release, a longer reserve, and the late tap assistance alone. This bank holds its mechanics settings and explicit seed list fixed. Both Bridge and Counterstep are included alongside the ordinary moving formats. The largest unresolved group in the development cases is now away contact loss during a short reversal.

```sh
run=rhythm/experiments/runs/mobile-counterstep-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-bridge-roll/flex_54_curl_128.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-developed/combined.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-developed/tap_press.json \
  --cases rhythm/experiments/mobile_counterstep_holdout_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --bridge --span --quartets --perturb --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Solver and tangent feedback checks started

Probe the selected repeat controller under Newton, CG, and PGS and with a smaller CG physics step. Match seeds and control rate, and record any simulator warnings. A secondary comparison reuses the existing tangent feedback for measured slow away swipes. The helper now maps each loaded physical fingertip to the contacted tile in five-lane play and passes through the carriage command. Its correction uses the simulated fingertip Jacobian to move along the panel while minimizing changes in normal penetration.

```sh
run=rhythm/experiments/runs/mobile-solver-envelope
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json \
  --away-tangent-gain .7 --away-tangent-gain 1.25 --cases rhythm/experiments/mobile_solver_cases.json \
  --mechanics rhythm/experiments/mobile_solver_envelope.json --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Sustained play and resume checks started

Circuit Set combines all nine chart families at changing tempos in one run. The hand, contact history, and controller continue across section boundaries. Evaluate three fixed seeds under nominal, grippy/soft, and quarter-step physics. Compare the published transfer and Bridge policies with the repeat recovery on the same full charts.

An interrupted replay was stopped after three of 12 matched charts. Resuming from its manifest produced the same report byte for byte as a separate uninterrupted replay. This checks an actual partial journal in addition to the earlier completed-report replay.

```sh
run=rhythm/experiments/runs/mobile-medley-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-followup-routing/both_and_away.json \
  --checkpoint rhythm/experiments/runs/mobile-bridge-roll/flex_54_curl_128.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json \
  --cases rhythm/experiments/mobile_medley_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Mount training held-out comparison started

The seven-iteration searches all finished. The fixed-height validation gains were +0.027, +0.011, and +0.015 reward per note. The varied-height gains were +0.038, +0.005, and +0.014. Compare all six against the repeat-recovery warm start on unseen combinations of chart seeds, nominal mechanics, changed contact properties, finer timesteps, and mount shifts outside the training height range. This is the last planned training comparison in this session.

```sh
run=rhythm/experiments/runs/mobile-counterstep-train-confirm
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-fixed-72139/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-fixed-72541/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-fixed-72973/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-height-72139/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-height-72541/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-height-72973/checkpoint.json \
  --cases rhythm/experiments/mobile_counterstep_training_holdout_cases.json \
  --mechanics rhythm/experiments/mobile_counterstep_training_mechanics.json --perturb --bridge --span --quartets --wide \
  --workers 7 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Counterstep released

Fresh Counterstep charts scored 810, 756, and 716 out of 892 with the selected repeat controller. The preceding Bridge model scored 812, 720, and 642. Across the 96-chart matched bank including the other families, the repeat controller gained 108 hits. The paired chart bootstrap places the hit-rate improvement between +0.764 and +2.073 percentage points. Neither policy broke a hold in this bank.

The 145 BPM replay uses seed 31974500 and scores 28/29 without extra touches or broken holds. The selected checkpoint and clip are in the project. The transfer and Bridge checkpoints remain available. Progress-reward training has a common saved source snapshot at `rhythm/experiments/runs/mobile-progress-shared-source`.

### Motion-matched audit of the released repeat policy started

Give the deterministic finger weights the same stance selection, repeat release, and force feedback used by the released checkpoint. This preserves the distinction between the improvements due to control design and those due to learned timing and feedback weights. Use fresh Counterstep, Bridge, and transfer seeds.

```sh
run=rhythm/experiments/runs/mobile-counterstep-script
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json --motion-matched-script \
  --cases rhythm/experiments/mobile_counterstep_script_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --bridge --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Sustained release check after the mount comparison

Mount variation did not consistently improve all three training seeds. The strongest varied seed, 72139, gained nine hits over the warm start across 4,692 opportunities, and the raised-mount score increased from 724 to 738 out of 782. It reduced effective extra touches from 205 to 184 and broken holds from three to one. Its matched chart bootstrap crosses zero overall. The other varied seeds gained four and lost 37 hits. Run a small independent continuous-play check with the strongest raised-mount policy, the best fixed-mount policy, and the warm start before making a release decision. Keep all six learned weights and their optimizer states.

```sh
run=rhythm/experiments/runs/mobile-medley-final
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-reserve/lift_16_switch_25.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-fixed-72541/checkpoint.json \
  --checkpoint rhythm/experiments/runs/mobile-counterstep-train-height-72139/checkpoint.json \
  --cases rhythm/experiments/mobile_medley_final_cases.json --mechanics rhythm/experiments/mobile_counterstep_training_mechanics.json \
  --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Final release and training comparison

The 72139 mount-randomized checkpoint scored 642/651 nominal on two continuous sets, 634/651 with the mount raised, and 621/651 under grippy/soft quarter-step physics. The repeat-recovery reference scored 637, 631, and 623 respectively. The mount-randomized policy reduced mean timing error in all three settings. Ship it for Circuit Set and keep the stronger verified repeat checkpoint for Counterstep. On the standard 37.52-second Circuit Set replay the selected checkpoint scored 326/330, made 64 measured carriage crossings, and started none with a loaded fingertip. With fingertip contact disabled on that set, the controller still moved and scored zero.

Across 54 fresh Counterstep, Bridge, and transfer trials, the trained repeat controller scored 385/408 nominal compared with 384/408 from the same motion settings with scripted finger weights. Mean timing error fell from 8.263 to 4.548 ms. Under grippy/soft mechanics it scored 375 versus 370. At quarter step the script landed 13 more notes, while the trained timing stayed lower at 4.320 versus 7.653 ms. The main residual failure is lost or insufficient travel during fast away flicks.

The solver check produced 476–478 hits out of 505 under all five configurations, with no MuJoCo warnings. Reusing the tangential feedback did not consistently improve that bank, so the release uses the existing feedback. The mount-randomized training resume reproduced the complete checkpoint weights and validation data exactly from the saved state. All six seed checkpoints and their common source are recorded in `rhythm/experiments/runs/mobile-counterstep-shared-source`. Hand-height training varied only the mount draws. The paired validation draws and the training draws for friction, stiffness, and timestep matched exactly.

## Follow-up on away flicks at finer timesteps

### Directional timing ablation started

Freeze the published Counterstep checkpoint from `8eea8ba`. On the archived motion-matched bank at 0.25 ms, the trained weights missed 28 away flicks by timeout and 18 by lost contact. The scripted weights missed two by timeout and 36 by lost contact. Compare the away approach lead and tendon sweep rate from those weights separately and together, with a middle sweep rate and the original trainable contact response as controls. Replay the same cases in each arm. The game requires the same 7 mm of physical travel and fresh contact.

```sh
run=rhythm/experiments/runs/mobile-away-ablation
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/later_lead.json" --checkpoint "$run/faster_sweep.json" \
  --checkpoint "$run/later_and_faster.json" --checkpoint "$run/neutral_feedback.json" --checkpoint "$run/moderate_sweep.json" \
  --cases rhythm/experiments/mobile_counterstep_script_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --bridge --span --quartets --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Measured wrist pitch approach experiment started

Delaying every away approach recovered seven hits at 0.25 ms but lost two nominal and four grippy/soft hits. Faster tendon movement alone gained two fine-step hits and removed a broken hold. In the affected Bridge traces most of the rescued fine-step notes began with the wrist already pitched down by 1.3–2.3 degrees. Several losses occurred near a neutral wrist. Test delaying the approach only for an observed downward pitch, sampled once about 26 ms before each note. The offset is latched through the approach so the finger's own motion cannot change the decision. The rule uses the same sensor observations at every resolution. Use the ablation cases for threshold selection and freeze one candidate for evaluation on fresh seeds.

```sh
run=rhythm/experiments/runs/mobile-away-wrist
ablation=rhythm/experiments/runs/mobile-away-ablation
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$ablation/reference.json" --checkpoint "$ablation/faster_sweep.json" \
  --checkpoint "$run/pitch_06.json" --checkpoint "$run/pitch_10.json" \
  --checkpoint "$run/pitch_15.json" --checkpoint "$run/short_delay.json" --checkpoint "$run/pitch_and_sweep.json" \
  --cases rhythm/experiments/mobile_counterstep_script_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --bridge --span --quartets --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Independent away-flick confirmation started

The one-degree pitch trigger plus the shorter sweep scored 387, 376, and 364 out of 408 in development, versus 385, 375, and 351 for the released weights. Fine-step away timeouts fell from 28 to nine, with no broken hold in the combined arm. Its nominal timing MAE increased from 4.55 to 5.26 ms. Compare the two changes and their combination on separate chart seeds. Include the raised grippy/soft setup to check whether the same sensed pitch is informative on a different mount height.

```sh
run=rhythm/experiments/runs/mobile-away-holdout
ablation=rhythm/experiments/runs/mobile-away-ablation
wrist=rhythm/experiments/runs/mobile-away-wrist
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$ablation/reference.json" --checkpoint "$ablation/faster_sweep.json" \
  --checkpoint "$wrist/pitch_10.json" --checkpoint "$wrist/pitch_and_sweep.json" \
  --cases rhythm/experiments/mobile_away_holdout_cases.json --mechanics rhythm/experiments/mobile_away_holdout_mechanics.json \
  --perturb --bridge --span --quartets --workers 6 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Continuous-set preservation trial started

Apply the frozen combined variant to the separate Circuit Set checkpoint and replay the established long-chart seed list. This checks shared-state behavior during continuous play and whether the change transfers between the two sets of learned weights. The nominal replay was identical before and after a fine-step trial when the same controller object was reused, confirming that the approach latches reset between episodes.

```sh
run=rhythm/experiments/runs/mobile-away-medley
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint "$run/reference.json" --checkpoint "$run/candidate.json" \
  --cases rhythm/experiments/mobile_medley_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --perturb --workers 4 --output "$run/results.json"
.venv/bin/python -m rhythm.experiments.resume "$run/results.manifest.json"
```

### Away-flick release decision

The shorter sweep gained 12 hits across 36 held-out chart seeds repeated under four conditions. It reduced game-counted extras from 134 to 117 and recorded no broken holds. The new default uses this change. The combined pitch rule and shorter sweep gained 23 hits. Its paired chart bootstrap interval was +0.295 to +1.179 percentage points. At 0.25 ms it raised hits from 693 to 705 out of 792, and away timeouts fell from 46 to 24. It also increased mean timing error from 4.72 to 5.10 ms, added six extra touches at that step size, and broke one hold in the raised grippy/soft setup. The combined policy ships as an explicit precision option with the full tradeoff recorded.

The continuous-set trial gained four nominal and two fine-step hits and lost two grippy/soft hits with the combined option. Across the three conditions it added twelve extra touches. Circuit Set uses the original continuous-play checkpoint. Source and score controls for both variants are saved, including repeat reuse and contact-off checks. The default Counterstep demo reproduced 28/29 at 145 BPM with zero extras and broken holds.

### High-tempo release check started

The selection bank used 100–185 BPM. Before stopping, compare the previous, shipped, and optional precision profiles on fresh Bridge and Counterstep seeds at 195, 210, and 220 BPM. This is a stress check, with no further selection or training on those seeds.

```sh
run=rhythm/experiments/runs/mobile-away-fast
.venv/bin/python -u -m rhythm.mobile_evaluate \
  --checkpoint rhythm/experiments/runs/mobile-away-ablation/reference.json \
  --checkpoint rhythm/checkpoint_counterstep.json --checkpoint rhythm/checkpoint_counterstep_precision.json \
  --cases rhythm/experiments/mobile_away_fast_cases.json --mechanics rhythm/experiments/mobile_contact_mechanics.json \
  --workers 4 --output "$run/results.json"
```

### High-tempo release check completed

Across the 195, 210, and 220 BPM bank, the shipped checkpoint and previous release each hit 266/295 nominal. At 0.25 ms under grippy/soft mechanics they hit 240 and 238. The shipped controller had zero broken holds in both settings. The optional precision profile hit 263 and 241, with one broken hold at the finer step. Very fast reversals remain the main limitation.
