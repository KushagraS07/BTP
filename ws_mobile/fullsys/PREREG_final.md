# Pre-registration — final test of the reliability-aware adaptive EKF9 (full system)

Author: the author (BTP thesis). Written 2026-11-26, BEFORE any method, baseline or statistic was computed on the
final-test sessions. Frozen by the git commit that adds this file (commit hash and time are the freeze record).
Background and every earlier decision: `FINDINGS_fullsys.md` (sections F0 … RT, C0b, C1/C1b, E, FR, W, RT).
Only data-quality checks have been run on the final sessions (section 3); no filter has been run on them.

## 1. Hypothesis and claim
**H1 (primary).** On sensor-fault runs in an unseen world, the proposed filter (**hybrid**) has a lower position RMSE
than each of four baselines: fixed-noise EKF9 (**fixed**), χ² innovation gating (**chi2**), Sage–Husa adaptive R
(**sage_husa**), and Li et al.-style motion-state constraint scheduling (**li**).
**No-harm check.** On clean runs hybrid is not worse than fixed (reported with CI; not part of the primary family).
Everything else (section 6) is secondary and descriptive.

## 2. Methods (all frozen; nothing is tuned on the final data)
- **hybrid** = EKF9 + LiDAR scan matching + 5c two-pass segments + learned reliability r (LSTM, update skipped at
  r < 0.5, R = R₀/(r+ε)) + χ² innovation gate (odometry + gyro, 99 %) + learned P_slip on Q_ω / NHC / ZUPT-ZARU
  (threshold 0.5, k_w_slip 50) + stale-scan check.
- **Baselines** on the same EKF9 + LiDAR + 5c infrastructure: fixed (r = 1); chi2 (gate 95 %, frozen in C1b);
  sage_husa (b = 0.98); li (classifier ZUPT P_s ≥ 0.7, NHC schedule P_t 0.6).
- **Ablations** (one part removed from hybrid): −reliability, −P_slip, −χ², −stale check, −5c, −LiDAR.
- **Models:** FINAL models trained on dev sessions D1–D14 only (val D1, seed 42): rel_FINAL.pt `b3f92253c929fc98`,
  slip_FINAL.pt `cf5c9f1a3c4ce53b`, li_FINAL.pt `be5e5e6c5464628b`.
- **Parameters:** `results/fullsys_calibration_choice.json` `f4384806ccc9ed5f` (calibration C1 / C1b on C1–C3).
- **Code (sha256, first 16 hex):** final_eval.py `39e28f38c6cb1413`, final_stats.py `e21e49122ced3607`,
  run_final.sh `8205c68c6e287643`, stats.py `f9e0b39e78e49776`, cal_eval.py `a826bd884bf384b9`, baselines.py
  `6afa0be18ab94d76`, li_baseline.py `80ed228f012865f2`, closed_loop.py `125c502b03dd5473`, faults.py
  `ff785a65afa137a7`, unseen_faults.py `2bf8ce3998f33f88`, e_build.py `bf85f34542ca5bf7`, lidar_faults.py
  `093be55d7fed7476`, build_dataset.py `35b639c9522bdbb8`, features.py `754c4bc018171ff0`,
  tools/fs_check.py `e70cba0dd1702cdd`. Seed 42 for everything; bootstrap seed 0.

## 3. Data (final-test sessions)
- **World:** `test_world.sdf` sha256 `7079e7e6e058c6bc` (W amendment 3; generator gen_test_world.py
  `8907931e7c03f91f`). Never used in development or calibration.
- **Sessions:** 16, one per route R01–R16 (route list v1.1), role test, all recorded on one laptop (laptop B):

| R01 20261113_182812 | R02 20261112_200642 | R03 20261112_201746 | R04 20261113_184354 |
|---|---|---|---|
| **R05** 20261113_190634 | **R06** 20261112_202826 | **R07** 20261112_203718 | **R08** 20261113_192245 |
| **R09** 20261113_193110 | **R10** 20261112_204446 | **R11** 20261113_193839 | **R12** 20261112_205237 |
| **R13** 20261113_194655 | **R14** 20261112_211327 | **R15** 20261112_212143 | **R16** 20261113_195538 |

- Raw files: 336 (16 × 21), sha256 list `test_raw_laptopB.sha256`; archive final16.tgz `652816bfc7b8cff4`.
- **Quality checks done (only these):** fs_check `--world test` on the processing machine: 16/16 KEEP (IMU 1000 Hz,
  odometry 50 Hz, IMU missing 0.0 %, 7–13 flat start/stop events, worst 0.016 m/s); durations 73–106 s.
  One failed take (R14 20261112_210022, driver bug) is excluded and logged.
- **Inclusion is final:** all 16 sessions are analysed; no session is removed after this freeze.

## 4. Fault sets (offline, injected identically for every method)
- **main** = clean + 26 F7 faults per session (gyro z and wheel odometry: noise 1/3/6/12, bias 1/3/6, drift
  1/3/6 × signal std; dropout 5/15/35 %; onset uniform 20–60 % of the session, seeded by fault name; to the end).
  → 16 clean + 416 fault runs. Primary methods + 6 ablations.
- **sigma** = the same 26 faults scaled by sensor σ (A1). **end** = the 26 faults ending after 15 s (R2; also RMSE
  after the fault). **lidar** = 15 LiDAR faults + 9 LiDAR/odom/IMU overlaps (L). **unseen** = 18 fault kinds never
  used in training (E: odom zero / scale / spike, gyro scale / saturation / spike).

## 5. Primary analysis (`final_stats.py`, method A2)
- Metric: position RMSE over the whole run (start pose known, no alignment).
- Effect: q = median over runs of RMSE_hybrid / RMSE_X − 1. 95 % CI: cluster bootstrap over the 16 sessions
  (10 000 resamples, seed 0, percentile). Test: exact two-sided Wilcoxon signed-rank over the 16 per-session median
  log ratios.
- **Primary family:** main set, fault runs, hybrid vs fixed / chi2 / sage_husa / li — 4 tests, Holm correction.
- **Decision rule per comparison:** CONFIRMED if q < 0 AND CI upper bound < 0 AND Holm-adjusted p < 0.05;
  otherwise NOT CONFIRMED. H1 is supported in full only if all four are CONFIRMED; each verdict is reported as is.
- **No-harm:** main clean runs, hybrid vs fixed: q, CI, sessions better /16 (descriptive).

## 6. Secondary analyses (descriptive: q, CI, unadjusted p; no claims beyond description)
hybrid vs baselines on main clean runs; ablations (main fault and clean runs); sigma, end (whole run and after the
fault), lidar (LiDAR faults, overlaps), unseen (all and per fault kind); metrics max / final error, heading RMSE,
RPE 5 s, divergence share (max error > 2 m), NEES share inside the χ²(3) 95 % band, share of skipped updates.
Per-laptop analysis (RT amendment) is dropped — all sessions come from one laptop.

## 7. Planned figures and tables (`final_figures.py`, written after the run; plots only these outputs)
- T1 primary table (q, CI, sessions better, p, p_Holm, verdict). T2 mean / median metrics by method and set.
- F1 test world map with the 16 ground-truth paths and terrain zones.
- F2 primary forest plot: q with 95 % CI, hybrid vs each baseline (main faults; clean shown separately).
- F3 RMSE by method per sensor × fault type (main set, log scale). F4 median RMSE vs severity.
- F5 per-session clean RMSE by method (no-harm). F6 ablation forest plot (main faults and clean).
- F7 secondary forest plot: sigma, end (whole / after fault), lidar, overlap, unseen per kind.
- F8 consistency: NEES share inside the 95 % band and divergence share by method.
- F9 example trajectory, chosen now: **R05 (slide band), clean run and gyro-z bias medium (×3 std)** — ground truth,
  fixed, chi2, hybrid. final_eval does not save trajectories, so this one session is re-run with the frozen code
  only to save them (no new numbers enter any table).

## 8. Execution and deviations
- Processing machine: the development VM (same environment as development and calibration — results/env_vm.txt),
  so the T3 reproduction check planned for a NEW machine is not needed. Command: `bash learning/run_final.sh 3`
  (logs commit, uncommitted-file count and checksums of the session list, models and frozen JSON first).
- Technical failures: a run that crashes is re-run once unchanged; if it fails again it is reported and removed for
  ALL methods (paired). No other exclusion.
- **Deviations from the route plan (RT), all decided/known before any analysis:** (1) all 16 sessions on laptop B
  (planned 8 + 8); (2) routes driven by a scripted driver (`drive_route.py`: key-press style, one cmd_vel per change,
  0.5 / 0.666 m/s, ±1.0 rad/s; ground truth used by the driver only to decide when to stop / turn / correct, never by
  any filter) instead of manual teleop; (3) laptop B's recording check (C1 route, KEEP, gyro still mean −0.00003 vs
  VM −0.00037 rad/s) was done after the final sessions, not before; (4) laptop B ran ROS 2 Jazzy in Docker
  (osrf/ros:jazzy-desktop-full); (5) per-laptop analysis dropped.
- Any change after this freeze is logged as an amendment with date and reason, and results are reported both ways.
