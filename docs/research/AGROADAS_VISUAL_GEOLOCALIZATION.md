# AgroADAS Visual Tractor Geolocalization (Experimental)

Status: **implemented and unit-tested; NOT physically verified.** No on-device camera inference, no field accuracy
measurement and no ground-level detector validation has been performed. Nothing in this note claims the accuracy
reported by either paper for AgroADAS.

Code: `android/app/src/main/java/com/agroadas/controller/visualinit/` (geometry in `VisualGeolocator.kt`,
decoder/consistency/session in `VisualInitSupport.kt`, Android glue in `VisualInitActivity.kt`,
`OnnxTractorDetector.kt`). Tests: `android/app/src/test/.../visualinit/VisualGeolocatorTest.kt`.
Field procedure: `docs/VISUAL_INIT_FIELD_VALIDATION.md`.

## 1. Papers (both PDFs were present and readable)

Cited as **[Lee22]** = Lee et al., *Distant object localization with a single image obtained from a smartphone in an
urban environment*, Int. J. Applied Earth Observation and Geoinformation 111 (2022) 102820
(`docs/research/1-s2.0-S156984322200022X-main.pdf`), and **[Han26]** = Han et al., *Real-Time GPS Coordinate Estimation
of an Object Using a Monocular Camera*, J. Electrical and Computer Engineering 2026, 5386020
(`docs/research/Journal of Electrical and Computer Engineering - 2026 - Han - ...pdf`).
(`docs/research/Article20.pdf` was not part of the task and was not used.) Both papers are copyrighted; only
equations and short facts are paraphrased here.

### 1.1 [Lee22] – smartphone image + GNSS + IMU + monocular depth
Pipeline: Mask R-CNN gives an object's bounding-box centre; AdaBins (KITTI-pretrained) gives a per-pixel *relative*
depth; the pixel is turned into a viewing ray with the camera model; the ray is rotated with the phone attitude into
ECEF and added to the phone GNSS position.

* Sec. 2.2, Eqs. (1)-(2): collinearity equations relating image point, interior orientation (f, x_p, y_p, distortion)
  and exterior orientation (position, pitch/roll/yaw). Eq. (3) (radial k1..k3, tangential p1, p2 distortion; the paper
  re-uses "(3)" for the local vector).
* Sec. 2.3.1: local pixel vector v = (x − x_p, y − y_p, −f); Eq. (4) scales it to the depth magnitude,
  V_local = d · v/‖v‖.
* Sec. 2.3.2, Eq. (5): quaternion rotation of V_local into ECEF using the IMU attitude and the latitude/longitude
  rotation; Eq. (6): P_target = P_phone + V_ECEF.
* Assumptions: principal point at the image centre, zero distortion, f and pixel size from a per-model table (Table 1),
  perspective centre = GNSS position, azimuth referenced to magnetic north (declination ignored).
* Reported (Galaxy S9, 70 objects): mean absolute error 4.118 m; phone GNSS error averaged 2.817 m (Table 4); depth
  error ≈ 3.65 m with large outliers; recommended range ≤ 80 m; keep the target near the image centre.

**What we take:** ray construction, full-attitude rotation, "phone position + vector" structure, the recommendation to
avoid image edges. **What we reject:** AdaBins depth. It is relative/learned depth tuned to KITTI driving scenes, not a
calibrated metric distance, and our task forbids treating relative depth as metric.

### 1.2 [Han26] – monocular ground-plane back-projection of the foot point
Pipeline: YOLOv8n person box → bottom of the box (foot point) → back-projection to a flat ground plane using a
calibrated camera of known height and pitch → local metres → ENU → latitude/longitude using the camera heading.

* Sec. 3.2, Eqs. (1)-(3): `x = K [R|t] X_W`, `K = [[fx s cx],[0 fy cy],[0 0 1]]`; Eqs. (4)-(7) rotation composition;
  Eq. (8) `t = −R C` with camera at height h. Calibration: Zhang checkerboard (Eq. 32 example K for 640×480).
* Sec. 3.3, Eqs. (9)-(13): pitch from the vertical FOV geometry; yaw and roll assumed 0.
* Sec. 3.5, Eqs. (14)-(18): `X_W = R⁻¹(X_C − t)`; `x_C = (u−cx)/fx · z_C`, `y_C = (v−cy)/fy · z_C`;
  Eq. (17) solves `z_C` from the ground-plane condition `y_W = 0`; Eq. (18) `d = √(x_W² + z_W²)`.
* Sec. 3.6, Eqs. (19)-(25): rotate by camera heading ψ to N/E; Eqs. (20)-(21) distance s and bearing B; Eqs. (22)-(23)
  lat/lon increments; Eqs. (24)-(25) WGS84 meridian/prime-vertical radii. Eqs. (30)-(31) haversine for evaluation.
* Reported: distance MAE 2.02 m / MAPE 5.87 % over 4.5–52 m; < 40 m MAE 0.95 m; > 40 m MAPE ≈ 19 %; static
  geolocation error mean 2.60 m (Table 10) growing with distance; dynamic error 0.94–10.6 m dominated by azimuth error.
  Ground truth was taken with the same class of GNSS receiver, so it is not survey-grade.
* Assumptions: flat ground, known fixed camera height, rigid mount, roll ≈ 0, azimuth from a sensor, object's
  ground-contact point visible; the paper itself restricts use to < 40 m and notes object-size methods need known
  dimensions and suffer from foreshortening.
* **Errata found while implementing (verified by the unit tests):** Eqs. (22)-(23) print `sin B` for the latitude
  increment and `cos B` for longitude, which is inconsistent with `B = atan(|E/N|)` (north = cos). We implement
  `dN = s cos B`, `dE = s sin B`, `dlat = dN/R_lat`, `dlon = dE/(R_lon cos lat)`, and use `atan2` instead of `|E/N|`
  to keep the quadrant. Equation numbers around (26)-(27) in the PDF are off by one.

### 1.3 Method actually implemented
**[Han26] ground-plane back-projection (Sec. 3.5, Eqs. 14-18) with the [Lee22] full-attitude ray/rotation structure
(Sec. 2.3, Eqs. 4-6, ENU instead of ECEF).** The relative-depth step of [Lee22] is *not* implemented. Han's yaw-only
rotation is replaced by the full Android rotation-vector matrix.

## 2. Equations and coordinate systems used

| Frame | Axes |
|---|---|
| Native image | u right, v down, pixels of the buffer the detector saw |
| Camera (native) | x right, y down, z forward (OpenCV) |
| Upright camera | native camera rotated clockwise by `SENSOR_ORIENTATION` S about z |
| Device (Android) | x right, y toward top of phone, z out of screen; back camera looks along −z |
| World (Android rotation vector) | X east, Y **magnetic** north, Z up; `v_world = R v_device` |
| ENU | world rotated about Z by the magnetic declination D (east-positive) |

1. Pixel → ray: `r_cam = ((u−cx)/fx, (v−cy)/fy, 1)`. Distortion is **not** modelled (see limitations).
2. Native → upright (clockwise by S, y-down): `x' = x cosS − y sinS`, `y' = x sinS + y cosS`.
3. Upright camera → device (back camera): `(x_d, y_d, z_d) = (x', −y', −z')`.
4. Device → world: `v_w = R · v_d` (`SensorManager.getRotationMatrixFromVector`).
5. World → ENU: `E = Xw cosD + Yw sinD`, `N = −Xw sinD + Yw cosD`, `U = Zw`.
6. Ground intersection (level ground, camera height h, camera ray `d = (E,N,U)/‖·‖`, `U < 0`): `t = h/(−U)`;
   depression `β = atan2(−U, √(E²+N²))`; horizontal range `ρ = h / tan β` (equivalent to [Han26] Eq. 17 for a level
   plane); east/north offsets `ρ·E/√(E²+N²)`, `ρ·N/√(E²+N²)`; bearing `atan2(E, N)`.
7. ENU → WGS84: `dlat = dN/R_lat`, `dlon = dE/(R_lon cos lat)`, `R_lat = a(1−e²)/(1−e² sin²lat)^{3/2}`,
   `R_lon = a/√(1−e² sin²lat)` ([Han26] Eqs. 24-25, with the Eq. 22-23 correction above).
8. Sensitivities (not errors): `∂ρ/∂β = h / sin²β` (m per radian; reported per degree) and lateral shift `ρ·π/180` per
   degree of heading error.

Ground-contact pixel: bottom-centre of the **upright** box (for a native buffer rotated by S this is the bottom/right/
top/left edge for S = 0/90/180/270). For an obliquely viewed tractor this is the nearest visible ground contact of the
body, **not the tractor's centre**; bounding-box width is never used to infer range.

## 3. Detector evaluation (`models/tractor/best.pt`)

Script: `scripts/inspect_tractor_detector.py` (run in the project Docker image; Ultralytics installed into a throw-away
`/tmp` directory, no image/host change).

* Checkpoint: Ultralytics 8.4.99, base `yolo11n.pt`, 100 epochs, imgsz 640, trained on Roboflow set
  "Object-Detection(Tractor+-hay)-1". Task `detect`, **names `{0: haybale, 1: tractor}`** (tractor = class index 1).
  Output tensor `(1, 6, 8400)` = cx, cy, w, h (letterboxed 640 px), then 2 class scores. Preprocessing: RGB, letterbox
  centre/grey-114, /255. 2.58 M parameters, 5.2 MB.
* **License:** checkpoint is stamped AGPL-3.0 (Ultralytics). The training dataset licence is not recorded in the
  checkpoint and was not verified. AGPL-3.0 obligations must be reviewed before distributing an app containing it.
* Export: ONNX (opset 12) loads in onnxruntime; output shape identical, max |Δ| vs PyTorch on random input
  5.8e-4. TFLite/NCNN export was not attempted. Android runtime: none existed (only play-services maps/location);
  ONNX Runtime (`onnxruntime-android 1.18.0`) and CameraX were added.
* Inference on the only images available in the repository (`IP Zone/`, `datasets/sample/`; no ground-level photos of a
  tractor taken by a person on foot exist in the repository):

| Image | Result |
|---|---|
| Real ground-level photo, tractor ≈ 100 px wide in a field (`1783710118904.jpg`) | **no detection at conf ≥ 0.10** (missed) |
| Satellite view with coverage overlay (`1783710118966.jpg`) | tractor 0.49, box = whole image (false positive) |
| Engineering blueprint renders (`12 iun. 2026 *.png`) | 4-5 "tractor" boxes at 0.33–0.80 on diagrams, text blocks and part drawings |
| AI-generated tractor renders (`ChatGPT Image *.png`) | boxes 0.6–0.89 spanning most of the image |
| Hand drawing of the AgroADAS vehicle (`Mircea_Tractoras.jpg`) | tractor 0.74, loose box |
| Side-view concept image (`MiniElectricAutonomousTractor.jpg`) | tractor 0.63 plus 0.33 whole-image box, haybale false positives |

**Verdict: unsuitable as a validated ground-level detector.** It missed the single real ground-level image, fires on
non-tractor content with high confidence, and its boxes are often nearly the whole frame, which would put the
"ground-contact" point at the image edge. The training set is not documented as ground-level imagery of an
electric AgroADAS vehicle (a small custom robot tractor looks unlike the agricultural tractors in a generic dataset).
No quantitative mAP could be computed because no labelled ground-level evaluation set exists.
I did **not** substitute another model. Minimal proposal: collect ~200–500 phone photos of the real AgroADAS vehicle at
2–40 m from standing height (varied light, angles, partial occlusion), label them (tractor only), and fine-tune
`yolo11n.pt` (or this checkpoint) for a short run; re-evaluate with the Section 6 protocol. The detector sits behind
the `TractorDetector` interface and the Android app reports "model not installed" unless the ONNX asset is supplied,
so the unvalidated model is never silently active.

## 4. Required inputs and calibration

* Phone location + accuracy + monotonic timestamp (Fused Location). Rejected if missing, accuracy > 15 m, or older than
  10 s (`GPS_INVALID` / `GPS_STALE`).
* Rotation-vector matrix + `SENSOR_STATUS_ACCURACY` + heading accuracy (values[4]) + timestamp. Rejected if older than
  500 ms, accuracy level < 2, heading accuracy > 15°, non-orthonormal matrix, or no declination
  (`GeomagneticField` from the fix) – `ORIENTATION_UNRELIABLE`.
* Camera intrinsics: `LENS_INTRINSIC_CALIBRATION` scaled to the buffer **only if the buffer has the array's aspect ratio**
  (else the principal point would shift → rejected); fallback FOV model from focal length and sensor size flagged
  as approximate; else `INSUFFICIENT_CALIBRATION`. `SENSOR_ORIENTATION` and the image dimensions are mandatory.
* Camera height above the tractor's ground level, **entered by the user** (0.3–3 m). There is no default.
* Not required: tractor dimensions (only the ground-contact point is used).

## 5. Assumptions: which hold for phone → tractor

| Assumption | Status |
|---|---|
| Flat ground between camera and tractor | Not guaranteed on farm land; error ≈ slope × range; user must verify |
| Known camera height | Hand-held ≈ 1.2–1.6 m, user-estimated; error scales ρ nearly proportionally |
| Visible ground-contact point | Often violated by grass, crops, implements, partial occlusion; clipped boxes are rejected |
| Camera pitch/heading accurate | Tilt is good (gravity), heading relies on magnetometer near a steel tractor – a **significant** error source; mitigated only by accuracy gating, not eliminated |
| Phone GPS = camera position | ±3–10 m typical, adds directly to the estimate; offset between GPS antenna and lens ignored |
| Detector box bottom = ground contact | Unvalidated; boxes may be loose |
| Range < 40 m | Enforced; also rejects rays < 3° below horizon |
| Pinhole without distortion | Violated slightly toward the edges; keep the tractor near the image centre |

The result is therefore a **position hypothesis with sensitivities** (`rangeSensitivityMPerDeg`,
`lateralSensitivityMPerDeg`), not a statistical error radius: no defensible error model or experimental calibration
exists yet. The only measured quantities displayed are GPS accuracy as reported by Android and the sensor accuracy flags.

## 6. Validation plan
See `docs/VISUAL_INIT_FIELD_VALIDATION.md`. In short: surveyed/known reference tractor positions, multiple distances
(5–40 m) and viewing angles, record GPS accuracy, compass accuracy, lighting and error (`haversine`) per trial, compare
against the phone GPS baseline, fit the empirical error distribution before any radius is shown to users.
Unit-level validation (done): synthetic round-trip over sensor orientations {0,90,180,270}, azimuths, roll,
declinations; rejection paths; session/staleness; unchanged preflight.

## 7. Multi-frame refinement
`ObservationConsistency` (≥ 3 valid frames of the last 5 agreeing within 3 m) gates the **Confirm** button. It does not
estimate depth and does not claim improved accuracy; camera motion between frames would be needed for any
triangulation and is not implemented. Note frames share the same GPS fix and heading bias, so agreement is a
consistency check, not an accuracy proof.

## 8. Integration and safety
* The estimate lives in a phone-side `VisualInitSession` (not in `TelemetrySnapshot`/`LocalizationTelemetry`). It is
  **never read by `PreflightGate`**, is not sent over TCP, and no motor/command path exists in the feature.
  `PreflightGate`, STOP latch, `RELATIVE_POSE_2D` requirement, obstacle-map and approach-distance checks are unchanged
  (regression test `confirmedVisualInitDoesNotChangePreflightOrBypassStopLatch`).
* A confirmed position is labelled "Confirmed initial position (one-shot, not a tracked pose)". It becomes
  "POTENTIALLY STALE" if the robot state is ACTIVE, the robot-reported pose moves > 0.5 m, or 5 minutes elapse; the map
  marker turns orange. The robot's own marker is unaffected and a separate violet marker is used.
* The marker is only created after the user presses **Confirm** on a fresh (< 1.5 s) `VALID_EXPERIMENTAL` result;
  rejected results never carry coordinates.
* Only the Google Maps view draws the marker; the offline local-grid fallback does not.

## 9. Limitations (summary)
Detector unvalidated on ground-level imagery and missing from the repo assets; no device test; no field accuracy data;
magnetic heading near steel is unreliable; flat-ground and camera-height assumptions; lens distortion ignored; ground
contact ≠ tractor centre; GPS error passes straight through; AGPL licence review pending; time alignment between image
and sensors uses analysis-callback time (not the exposure timestamp); portrait orientation only.
