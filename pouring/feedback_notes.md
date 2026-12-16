# Scale-feedback pouring

The controller follows the existing approach and pickup, then uses the mug's measured weight to regulate the pour. It can target 25%, 50%, or 75% of the mug. It begins returning the bottle upright before the requested fill, weighs what settled, and makes a smaller finishing pour if needed. Cross-entropy search tunes the bulk tilt, the two stopping predictions, and the finishing angle.

## Watch the flow-change trial

On macOS, `.venv/bin/mjpython -m pouring.demo --feedback` opens the slower-flow trial. Press **R** to replay, **F** to switch to faster flow at the same positions, or **N** for new positions. The terminal reports the scale reading when each finishing pour starts.

## Reproduce the benchmark

```sh
.venv/bin/python -m pouring.train_feedback
.venv/bin/python -m pouring.evaluate_feedback
```

The evaluator writes a JSON report and a CSV trace. With Matplotlib installed, `python -m pouring.plot_feedback` renders the trace as a PNG.

The training command runs five independent seeds. It selects the default checkpoint using a separate set of draws from the training distribution. The benchmark uses 60 held-out scenarios per seed, balanced across the three targets. It also runs nine trials per factor in a separate sensitivity sweep. A successful trial lifts the bottle, returns it upright, spills nothing, and ends within five percentage points of the target. Two parcels correspond to 4.17 percentage points in this model.

A virtual load cell measures the vertical contact force supporting the mug on the table. The controller uses the tared, filtered signal with sampled delay and noise. It temporarily rejects readings when the hand or bottle touches the mug. The adaptive trials use a closer-range bottle pose estimate during descent, a stronger grip, and more vertical clearance over the mug. The pose estimates come from simulation with injected errors. Water still uses the tilt-driven reservoir and MuJoCo parcels.

The combined test varies the two object positions, initial volume, bottle mass, grip friction, bottle and mug pose errors, scale delay and noise, and flow before and after a mid-pour change. The held-out ranges include 39–50 starting parcels, flow multipliers of 0.61–1.39, bottle mass at 82–118% of nominal, grip friction at 78–122%, and scale delays of 20–100 ms.

The previous-policy baseline uses the saved release cutoff and its original motion for the same requested targets. The scale ablation keeps each new policy and its motion, and feeds it a scale reading prerecorded on a nominal pour for that target. The paired trace gives the selected policy the same start, target, and sensor noise with opposite flow changes.

## First run and changes

The first selected policy passed 49 of 60 held-out trials (81.7%). It passed 21 of 60 (35.0%) with the prerecorded scale reading. The pose-estimate sweep passed 6 of 9 trials. All three failures in that sweep included a dropped bottle. Some combined trials also recorded false weight increases when the bottle or hand pressed on the mug.

The close-range estimate, higher clearance, contact rejection, and upright correction eliminated drops in the next 60 held-out trials. The next independently selected learned parameters passed 54 of 60 (90.0%) on fresh placements, with six overfills and zero spills or drops. The controller then switched to gentler finishing pours and accepted the settled reading once it entered the target band. Both changes were tested on a new held-out seed.

## Final benchmark

The five training seeds used 834 episodes in total, including checkpoint selection. The final held-out seed was 44117. Each policy ran the same 60 scenarios, with 20 each at the 25%, 50%, and 75% targets.

| Policy | Successful trials |
| --- | ---: |
| Previous release-count policy | 43/60 (71.7%) |
| Selected policy with a prerecorded scale trace | 31/60 (51.7%) |
| Selected policy with live scale feedback | 60/60 (100.0%) |
| Live scale feedback across five training seeds | 297/300 (99.0%) |

Four training seeds passed all 60 trials. Seed 379 passed 57 of 60. The between-seed sample standard deviation was 2.2 percentage points. The selected policy had zero spills and zero drops, with a mean absolute fill error of 2.12 percentage points. Its mean trial time was 8.88 seconds.

The one-factor sweep passed 89 of 90 trials. The exception was a dropped bottle during the bottle-pose stress test, which perturbs the approach estimate by 2 mm per axis before close-range refinement.

The paired 50% trial changed the flow at 4.04 seconds. The faster flow finished at 45.8% after one pour. The slower flow triggered two finishing pours and ended at 47.9%. Both were inside tolerance and had zero spills. [Paired trace plot](feedback_trace.png) · [Trace data](feedback_trace.csv) · [Benchmark results](feedback_results.json) · [Trained policies](feedback_policy.json)
