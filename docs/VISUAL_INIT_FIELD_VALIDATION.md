# Visual Tractor Initialization – Field Validation Procedure

Purpose: measure the real error of the experimental visual initial position. Until trials below are completed, **no
accuracy figure may be claimed** (neither the papers' numbers nor any other).

## Setup
1. Install the APK built from this repo with the ONNX detector asset (`android/app/src/main/assets/models/tractor_best.onnx`,
   exported by `scripts/inspect_tractor_detector.py --export-onnx`) **and** note whether the detector was fine-tuned.
2. Put the tractor on open, level, visible ground. Mark the **ground-contact point nearest the camera** (the point under
   the nearest wheel/body edge that appears at the bottom of the box) with a stake. Record its reference coordinates
   with the best available means: RTK/survey GNSS, or a surveyed offset from known landmarks. Note the reference method
   and its own uncertainty. (Using the phone's GPS as reference is not independent.)
3. Measure the camera height with a tape from the ground at the tractor to the phone lens when held in the normal
   posture. Enter it in the app (no default exists).
4. Calibrate the compass (figure-8) away from the tractor and steel structures until the app shows accuracy ≥ 2/3.

## Trials
Per trial: stand at one of {5, 10, 20, 30, 40} m (laser/tape distance to the stake) and one of three viewing angles
(front, side, rear-quarter), hold the phone steady (≈ 3 s) with the tractor near the image centre, wait for a green
`VALID_EXPERIMENTAL` box, and read the displayed lat/lon (do **not** press Confirm unless testing the map flow).
Repeat ≥ 5 times per (distance, angle) from re-positioned stands. Include deliberate negative trials (tractor partially
out of frame, phone pointed near horizon, compass uncalibrated, indoors GPS) and confirm they are rejected with the right
status.

## Record (CSV, one row per trial)
`trial_id, date_time, lighting (sun/overcast/backlit/dusk), distance_true_m, view_angle, camera_height_m, phone_model,
gps_accuracy_m, gps_age_ms, compass_accuracy_level, heading_accuracy_deg, detector_name, detector_score, status,
est_lat, est_lon, est_range_m, est_bearing_deg, ref_lat, ref_lon, range_error_m, bearing_error_deg, position_error_m,
terrain_slope_estimate, notes`

Compute: `position_error_m` via haversine (`GeoEnu.haversineM`), `range_error_m = est_range − true range`, and for each
(distance, angle) bin the mean, median, 95th percentile and worst case. Also compute the baseline "phone GPS error" and
the fraction of trials rejected per status.

## Acceptance (to be set by the team before testing; suggested)
* No `VALID_EXPERIMENTAL` result has position error greater than the team's tolerance (e.g. 10 m) in any bin that
  the UI presents as acceptable; otherwise lower `maxRangeM` / tighten gating.
* Only after ≥ 30 trials per bin can an empirical error radius (e.g. 95th percentile) be shown in the UI, and it must be
  labelled with the conditions it was measured in.

## Detector evaluation (separate)
Collect and label ≥ 200 ground-level phone photos of the actual vehicle (2–40 m, varied light/background/occlusion,
plus negative images). Report precision/recall/mAP50 at the deployed threshold and the bottom-edge error of boxes versus
the true wheel-ground contact in pixels. The currently supplied weights failed informal checks (see research note §3).
