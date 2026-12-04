# AgroADAS Communication Protocols (v1.0)

## 1. Android Application ↔ C++ Core Protocol (`v1.0`)

Transport: Line-delimited UTF-8 JSON over TCP (`build/agroadas_robot_server` ↔ Android `TcpRobotClient`), default port `8765` configured in `config/network.json`.

### 1.1 Android → C++ Core Commands

Every command MUST include `"protocol_version": "1.0"`, `"command"`, and `"timestamp_ms"`.

| Command | Extra Fields | Behavior |
|---|---|---|
| `HEARTBEAT` | — | Refreshes operator communication watchdog |
| `STOP` | — | High-priority immediate STOP; latches `STOPPED_LATCHED` |
| `START_FOLLOW_ME` | — | Enters Follow Me (waits for explicit activation hand gesture) |
| `START_COVERAGE` | `"task"` (`PLOWING`\|`MOWING`\|`SNOW_REMOVAL`), `"work_area": [[x,y], ...]` | Plans & starts coverage task if metric scale & matching tool are verified |
| `PAUSE` | — | Pauses active task and stops motion/tool |
| `RESUME` | — | Resumes paused task if no STOP/fault is latched |
| `CANCEL` | — | Cancels active task and returns to `IDLE` |
| `AUTHORIZED_RESTART` | `"auth_key"` | Clears latched STOP/fault only if key matches and all preflight checks pass |
| `CAPTURE_IMAGE` | `"request_id"` (alphanumeric/`_`/`-`, 1..64 chars) | Triggers `scripts/capture.py --once --no-startup-delay --skip-daylight-check --output-dir <dir>` asynchronously without blocking telemetry or safety STOP |
| `FETCH_IMAGE` | `"request_id"` | Retrieves the captured image for a previously succeeded `request_id` (tracked in bounded server registry; max 4 MiB; base64-encoded) |
| `START_RECORDING` | `"request_id"` (alphanumeric/`_`/`-`, 1..64 chars) | Starts continuous Raspberry Pi video recording via `scripts/capture.py --record-video --no-startup-delay --skip-daylight-check --output-dir <dir>` (default `data/captures/`) without blocking telemetry or safety STOP |
| `STOP_RECORDING` | `"request_id"` | Stops the active video recording cleanly (`SIGTERM` + flush, `SIGKILL` fallback), verifies a non-empty video file exists on the Raspberry Pi, and emits `recording_result` |

Example:
```json
{"protocol_version":"1.0","command":"START_COVERAGE","task":"MOWING","timestamp_ms":1700000000,"work_area":[[0.0,0.0],[5.0,0.0],[5.0,4.0],[0.0,4.0]]}
```

### 1.2 C++ Core → Android Capture & Image Retrieval Frames

1. Immediate acknowledgement to `CAPTURE_IMAGE`:
```json
{"protocol_version":"1.0","type":"ack","command":"CAPTURE_IMAGE","request_id":"cap_1","status":"ACCEPTED","ok":true,"error":"","timestamp_ms":1700000010}
```
(If another capture is already running, replies `type: "error"`, `status: "REJECTED"`, `ok: false`.)

2. Asynchronous completion result once `capture.py` exits (or times out):
```json
{"protocol_version":"1.0","type":"capture_result","request_id":"cap_1","status":"SUCCEEDED","ok":true,"image_path":"20260727_140000.jpg","exit_code":0,"error":"","timestamp_ms":1700001200}
```
(`status` is `"SUCCEEDED"`, `"FAILED"`, or `"TIMEOUT"`.)

3. Response to `FETCH_IMAGE`:
```json
{"protocol_version":"1.0","type":"image_data","request_id":"cap_1","status":"IMAGE_RETRIEVED","ok":true,"image_path":"20260727_140000.jpg","mime_type":"image/jpeg","size_bytes":24512,"image_base64":"...","error":"","timestamp_ms":1700001250}
```

### 1.2b C++ Core → Android Video Recording Frames (`START_RECORDING` / `STOP_RECORDING`)

1. Immediate acknowledgement to `START_RECORDING`:
```json
{"protocol_version":"1.0","type":"ack","command":"START_RECORDING","request_id":"rec_1","status":"RECORDING_STARTED","ok":true,"error":"","timestamp_ms":1700000100}
```
(If a recording is already active or the script cannot be launched, replies `type: "error"`, `status: "REJECTED"` or `"FAILED"`, `ok: false`.)

2. Immediate acknowledgement to `STOP_RECORDING`:
```json
{"protocol_version":"1.0","type":"ack","command":"STOP_RECORDING","request_id":"rec_1","status":"STOPPING","ok":true,"error":"","timestamp_ms":1700005100}
```

3. Asynchronous completion result once the recording process terminates and the server verifies a non-empty file on disk (`data/captures/`):
```json
{"protocol_version":"1.0","type":"recording_result","request_id":"rec_1","status":"RECORDING_SAVED","ok":true,"filename":"20260727_140500_rec_1.mp4","video_path":"data/captures/20260727_140500_rec_1.mp4","storage_location":"raspberry_pi","duration_s":5.0,"size_bytes":184320,"exit_code":0,"error":"","timestamp_ms":1700005200}
```
(`status` is `"RECORDING_SAVED"` only when the process exited cleanly and `stat(video_path)` confirms a regular, non-empty file; otherwise `"RECORDING_FAILED"` with `ok: false` and a descriptive `error`.)

### 1.3 C++ Core → Android Telemetry

Published at 10 Hz (with additive `localization` object for RSSI/localization diagnostics):
```json
{
  "protocol_version": "1.0",
  "timestamp_ms": 3750,
  "task": "MOWING",
  "state": "ACTIVE",
  "pose": {"x": 0.498, "y": 0.042, "yaw": 1.530, "scale_mode": "METRIC", "valid": true},
  "localization": {
    "source": "WIFI_RSSI",
    "status": "RELATIVE_DISTANCE_ONLY",
    "valid": true,
    "fresh": true,
    "age_ms": 120,
    "calibrated": true,
    "has_distance": true,
    "distance_m": 4.200,
    "distance_uncertainty_m": 0.850,
    "has_pose_2d": false,
    "confidence": 0.780,
    "filtered_rssi_dbm": -57.400,
    "sample_count": 7,
    "interface": "wlan0",
    "reason": "Valid scalar RSSI distance only; 2D robot pose/bearing not observable from single RSSI link"
  },
  "velocity": {"linear_mps": 0.500, "angular_radps": 0.000},
  "tool": {"type": "MOWER", "state": "ACTIVE"},
  "battery": {"percent": 86.0, "voltage_v": 24.6, "valid": true},
  "safety": {"stop_latched": false, "fault_active": false, "stop_source": "NONE", "fault_code": "NONE", "detail": ""},
  "work_progress": {"percent": 18.5, "completed_waypoints": 5, "total_waypoints": 27},
  "obstacles": [{"x": 2.4, "y": 1.1, "r": 0.35}]
}
```

Localization statuses (`localization.status`) are never conflated:
- `DISCONNECTED` — no active robot link.
- `UNAVAILABLE` — connected, no usable RSSI samples available.
- `UNCERTAIN` — RSSI samples are stale, noisy, uncalibrated, or inconsistent.
- `RELATIVE_DISTANCE_ONLY` — calibrated scalar phone-to-robot distance + uncertainty only (`has_pose_2d: false`).
- `RELATIVE_POSE_2D` — valid 2D relative pose supported by multi-observation geometry.

---

## 2. C++ Core ↔ Microcontroller Protocol (`v1`)

Transport: UART / USB-CDC serial at `115200 8N1`, NMEA-style XOR-checksummed ASCII frames.

Format:
```
$AGRO,v1,<seq>,<linear_mmps>,<angular_mradps>,<tool_id>,<tool_engage>,<estop>*<XOR_HEX>\n
```

- `<XOR_HEX>`: 2-digit uppercase hex XOR over all bytes strictly between `$` and `*`.
- `<tool_id>`: `0=NONE, 1=PLOW, 2=MOWER, 3=SNOW_PLOW`.
- `<estop>`: `1` forces immediate zero PWM and tool relay cut-off on the MCU.
- Watchdog: If no valid checksummed frame arrives within `400 ms`, the MCU independently enters safe stop.
