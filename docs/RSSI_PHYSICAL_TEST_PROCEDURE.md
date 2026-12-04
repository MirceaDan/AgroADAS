# AgroADAS — Physical Raspberry Pi Wi-Fi RSSI Localization Test Procedure

This procedure prepares and validates the AgroADAS Wi-Fi RSSI relative localization module, preflight safety gate, and STOP override on a physical Raspberry Pi and Android phone **without requiring GNSS hardware on the tractor and without energizing tractor motors or plough actuators**.

## Hardware & Radio Architecture

- **Selected radio interface:** Onboard Raspberry Pi Wi-Fi (`wlan0`), read directly on Linux via `/proc/net/wireless` with `iw dev wlan0 link` fallback (`core/src/rssi_localizer.cpp` and `localization/rssi_ranging/source.py`).
- **Why server-side Raspberry Pi Wi-Fi RSSI:**
  - Uses existing Wi-Fi infrastructure (no extra antennas, no GNSS/RTK hardware on the tractor).
  - Avoids Android 10–14 platform restrictions and throttling on `WifiManager.startScan()` and `ACCESS_FINE_LOCATION` / `NEARBY_WIFI_DEVICES` background Wi-Fi scanning.
  - Publishes structured, timestamped RSSI telemetry directly over the existing AgroADAS TCP Protocol v1.0 (`localization` JSON object).
- **What a single Wi-Fi RSSI link can and cannot establish:**
  - **Can establish (after calibration):** Coarse scalar phone-to-robot proximity distance (`RELATIVE_DISTANCE_ONLY`) plus propagated uncertainty (`±m`).
  - **Cannot establish:** A unique 2D robot position, bearing, or geographic GPS coordinate (`has_pose_2d` remains `false`).

## Step-by-Step Physical Test Procedure

### 1. Identify the Supported Radio Interface on the Raspberry Pi
```bash
iw dev
cat /proc/net/wireless
```
Confirm the active wireless interface name (typically `wlan0`) and verify the Raspberry Pi is connected to the Android phone's Wi-Fi hotspot (or both share the same local Wi-Fi AP).

### 2. Verify Live RSSI Collection (No Motors Required)
```bash
iw dev wlan0 link
python3 -c "from localization.rssi_ranging.source import LinuxIwRssiSource; print(LinuxIwRssiSource('wlan0').read())"
```
Confirm `available=True` and a realistic negative dBm value (e.g., `-40` to `-85 dBm`).

### 3. Android Permissions & Platform Notes
- Grant **Fine Location** (`ACCESS_FINE_LOCATION`) and enable Android **Location Services (GPS)** for phone map context (separate from robot localization).
- Keep the phone connected to the same local Wi-Fi network or hotspot as the Raspberry Pi.
- Local TCP robot communication (`port 8765`) does **not** require internet connectivity.

### 4. Establish the Android-to-Raspberry Pi TCP Connection
Start the C++ robot server on the Raspberry Pi with RSSI preflight enabled (motor/tool controllers remain simulated; no physical actuation occurs):
```bash
./build/agroadas_robot_server \
  --host 0.0.0.0 \
  --port 8765 \
  --tool plow \
  --rssi-interface wlan0 \
  --require-rssi-preflight \
  --max-approach-m 10.0
```
In the Android app **Settings** tab, enter the Raspberry Pi's LAN IP (e.g., `192.168.4.1` or hotspot client IP), port `8765`, and tap **Connect TCP**.

### 5. Collect Timestamped RSSI Samples at Known Distances
Measure ground-truth distances with a tape measure at `1 m`, `2 m`, `5 m`, `10 m`, and `15 m` (stationary Raspberry Pi, no tractor motion). At each distance, record ~30 samples:
```bash
python3 -m localization.rssi_ranging.evaluate collect \
  --interface wlan0 \
  --distance-m 2.0 \
  --count 30 \
  --interval-s 0.5 \
  --orientation front_los \
  --environment outdoor_garden \
  --output data/rssi_calibration_log.jsonl
```

### 6. Repeat Across Orientations & Realistic Obstructions
Repeat Step 5 with:
- Operator holding phone facing toward and away from the Raspberry Pi (`orientation=body_blocked`).
- Tractor chassis / foliage between phone and Raspberry Pi (`environment=foliage_obstructed`).

Fit the site-specific log-distance path-loss model:
```bash
python3 -m localization.rssi_ranging.evaluate fit \
  --input data/rssi_calibration_log.jsonl \
  --output config/rssi_calibration.json
```
Restart `agroadas_robot_server` with `--rssi-calibration config/rssi_calibration.json`.

### 7. Inspect Filtering, Estimated Distance, Uncertainty & Validity
In the Android app **Settings / Telemetry** panel, observe:
- `Link: TCP Connected | Loc: WIFI_RSSI (RELATIVE_DISTANCE_ONLY)`
- `RSSI: Fresh (<ms>) | Dist: ~X.Xm (±Y.Ym) | Conf: ZZ% | 2D Pose: Unavailable`
- Verify that moving the phone smoothly updates the filtered distance without jumping wildly on single-sample multipath spikes, and that disconnecting Wi-Fi transitions freshness to `STALE` / `ROBOT DISCONNECTED`.

### 8. Test the 10-Metre Configurable Threshold
1. Draw and confirm a valid work area polygon on the Map tab.
2. Walk > 10 m away from the work area (or move the phone/Pi beyond 10 m) and tap **Start** (Ploughing).
3. Verify the app rejects work start and displays `ROBOT OUTSIDE WORK ZONE` with the estimated distance and uncertainty.

### 9. Verify Movement Rejection Without Valid 2D Localization
1. Even when connected and within 10 m on a single Wi-Fi RSSI link (`RELATIVE_DISTANCE_ONLY`, `has_pose_2d = false`), tap **Start** (Ploughing).
2. Verify both the Android preflight gate and `--require-rssi-preflight` on the server reject autonomous work start with `TRANSIT PATH NOT AVAILABLE` (never inventing a 2D pose or teleporting the robot to the work area).
3. Disconnect Wi-Fi and verify `ROBOT DISCONNECTED` is displayed and movement commands are rejected; reconnecting must **not** auto-resume movement.

### 10. Verify IMMEDIATE STOP Override
1. Tap **IMMEDIATE STOP** from any screen or state.
2. Verify `STOP LATCHED` appears immediately, `START` / `RESUME` remain blocked, and clearing requires explicit **Authorized Restart** (`AGROADAS_AUTHORIZED_RESET`).
