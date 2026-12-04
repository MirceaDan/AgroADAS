"""Simulated end-to-end TCP integration tests for the real C++ agroadas_robot_server.

NOTE: These tests exercise the real C++ TCP server (`build/agroadas_robot_server`),
TaskManager, SafetySupervisor, CoveragePlanner, and Protocol v1.0 over localhost TCP,
with simulated vehicle/tool controllers and a simulated Android client (no physical
Raspberry Pi, MCU, or Android device hardware).
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_BIN = REPO_ROOT / "build" / "agroadas_robot_server"


class SimulatedAndroidTcpClient:
    """Line-delimited JSON TCP client matching android/.../ProtocolModels.kt & TcpRobotClient.kt."""

    def __init__(self, host: str, port: int, timeout: float = 3.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.file = self.sock.makefile("r", encoding="utf-8", newline="\n")

    def send(self, payload: Dict) -> None:
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        self.sock.sendall(raw)

    def send_raw(self, text: str) -> None:
        self.sock.sendall((text + "\n").encode("utf-8"))

    def recv_json(self, timeout: float = 3.0) -> Dict:
        self.sock.settimeout(timeout)
        line = self.file.readline()
        if not line:
            raise ConnectionError("Server closed connection")
        return json.loads(line)

    def wait_for_telemetry(self, predicate, timeout: float = 3.0) -> Dict:
        deadline = time.monotonic() + timeout
        last: Optional[Dict] = None
        while time.monotonic() < deadline:
            msg = self.recv_json(timeout=max(0.2, deadline - time.monotonic()))
            if "pose" in msg:
                last = msg
                if predicate(msg):
                    return msg
        raise AssertionError(f"Telemetry predicate not met before timeout; last={last}")

    def send_and_expect_ack(self, payload: Dict, timeout: float = 3.0) -> Dict:
        self.send(payload)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.recv_json(timeout=max(0.2, deadline - time.monotonic()))
            if msg.get("type") in ("ack", "error"):
                return msg
        raise AssertionError(f"No ack/error received for {payload}")

    def close(self) -> None:
        try:
            self.file.close()
        finally:
            self.sock.close()


def _start_server(extra_args: Optional[List[str]] = None):
    if not SERVER_BIN.is_file():
        pytest.skip(f"Server binary not built at {SERVER_BIN}; run `make all` first")

    cmd = [str(SERVER_BIN), "--host", "127.0.0.1", "--port", "0", "--tool", "mower"]
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 5.0
    bound_port = None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("READY port="):
            bound_port = int(line.strip().split("=", 1)[1])
            break
    if bound_port is None:
        proc.terminate()
        stderr = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"Server did not become READY. stderr={stderr}")
    return proc, bound_port


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)


def test_simulated_android_end_to_end_session():
    proc, port = _start_server(["--comms-timeout", "800"])
    client = None
    try:
        # 1. Successful connection & 2. Telemetry reception
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        tel = client.wait_for_telemetry(lambda m: m["protocol_version"] == "1.0")
        assert tel["state"] == "IDLE"
        assert tel["pose"]["scale_mode"] == "METRIC"
        assert tel["battery"]["valid"] is True

        # 3. Task command handling (FOLLOW_ME -> PAUSE -> RESUME -> CANCEL)
        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "START_FOLLOW_ME", "timestamp_ms": 1000}
        )
        assert ack["ok"] is True
        tel = client.wait_for_telemetry(lambda m: m["task"] == "FOLLOW_ME" and m["state"] == "ACTIVE")
        assert tel["task"] == "FOLLOW_ME"

        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "PAUSE", "timestamp_ms": 1100}
        )
        assert ack["ok"] is True
        client.wait_for_telemetry(lambda m: m["state"] == "PAUSED")

        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "RESUME", "timestamp_ms": 1200}
        )
        assert ack["ok"] is True
        client.wait_for_telemetry(lambda m: m["state"] == "ACTIVE")

        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "CANCEL", "timestamp_ms": 1300}
        )
        assert ack["ok"] is True
        client.wait_for_telemetry(lambda m: m["state"] == "IDLE" and m["task"] == "NONE")

        # 4. Work-area message handling (START_COVERAGE MOWING)
        ack = client.send_and_expect_ack(
            {
                "protocol_version": "1.0",
                "command": "START_COVERAGE",
                "task": "MOWING",
                "timestamp_ms": 1400,
                "work_area": [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]],
            }
        )
        assert ack["ok"] is True
        tel = client.wait_for_telemetry(
            lambda m: m["task"] == "MOWING" and m["work_progress"]["total_waypoints"] > 0
        )
        assert len(tel["planned_route"]) == tel["work_progress"]["total_waypoints"]

        # 5. High-priority STOP handling & authorized restart gating
        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "STOP", "timestamp_ms": 1500}
        )
        assert ack["ok"] is True
        tel = client.wait_for_telemetry(lambda m: m["safety"]["stop_latched"] is True)
        assert tel["state"] == "STOPPED_LATCHED"
        assert tel["safety"]["stop_source"] == "ANDROID_STOP"

        # New tasks must be rejected while STOP is latched
        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "START_FOLLOW_ME", "timestamp_ms": 1600}
        )
        assert ack["ok"] is False

        # Wait for simulated mower 300ms spin-down, keep comms alive with HEARTBEAT
        time.sleep(0.45)
        client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "HEARTBEAT", "timestamp_ms": 2050}
        )

        # Wrong auth key must be rejected
        ack = client.send_and_expect_ack(
            {
                "protocol_version": "1.0",
                "command": "AUTHORIZED_RESTART",
                "auth_key": "WRONG_KEY",
                "timestamp_ms": 2100,
            }
        )
        assert ack["ok"] is False

        # Valid auth key clears latch
        ack = client.send_and_expect_ack(
            {
                "protocol_version": "1.0",
                "command": "AUTHORIZED_RESTART",
                "auth_key": "AGROADAS_AUTHORIZED_RESET",
                "timestamp_ms": 2200,
            }
        )
        assert ack["ok"] is True
        client.wait_for_telemetry(lambda m: m["safety"]["stop_latched"] is False and m["state"] == "IDLE")

        # 7. Rejection of invalid or unsupported commands (without crashing server)
        client.send_raw("not valid json")
        deadline = time.monotonic() + 2.0
        err_msg = None
        while time.monotonic() < deadline:
            msg = client.recv_json()
            if msg.get("type") == "error":
                err_msg = msg
                break
        assert err_msg is not None and err_msg["ok"] is False

        ack = client.send_and_expect_ack(
            {"protocol_version": "9.9", "command": "HEARTBEAT", "timestamp_ms": 2300}
        )
        assert ack["ok"] is False
        assert "protocol_version" in ack["error"]

        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "FLY_TO_MOON", "timestamp_ms": 2400}
        )
        assert ack["ok"] is False
        assert "Unknown command" in ack["error"]

        # 6. Connection loss triggers COMMS_TIMEOUT safe stop; reconnection recovers cleanly
        ack = client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "START_FOLLOW_ME", "timestamp_ms": 2500}
        )
        assert ack["ok"] is True
        client.close()
        client = None

        # Wait longer than comms_timeout (800ms) for watchdog to latch COMMS_TIMEOUT
        time.sleep(1.1)

        # Reconnect new simulated Android client
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        tel = client.wait_for_telemetry(lambda m: m["safety"]["stop_latched"] is True)
        assert tel["safety"]["fault_code"] == "COMMS_TIMEOUT"

        # Recover with HEARTBEAT + AUTHORIZED_RESTART
        client.send_and_expect_ack(
            {"protocol_version": "1.0", "command": "HEARTBEAT", "timestamp_ms": 3700}
        )
        ack = client.send_and_expect_ack(
            {
                "protocol_version": "1.0",
                "command": "AUTHORIZED_RESTART",
                "auth_key": "AGROADAS_AUTHORIZED_RESET",
                "timestamp_ms": 3750,
            }
        )
        assert ack["ok"] is True
        client.wait_for_telemetry(lambda m: m["state"] == "IDLE" and m["safety"]["stop_latched"] is False)
    finally:
        if client is not None:
            client.close()
        _stop_server(proc)


def _wait_for_message(client: SimulatedAndroidTcpClient, msg_type: str, request_id: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        msg = client.recv_json(timeout=max(0.2, deadline - time.monotonic()))
        if msg.get("type") == msg_type and msg.get("request_id") == request_id:
            return msg
    raise TimeoutError(f"Timed out waiting for {msg_type} for {request_id}")


def test_capture_image_success_retrieval_duplicate_safety_and_errors(tmp_path):
    import base64

    # 1. Mock script: sleeps 0.35s, writes a JPEG-like payload, prints CAPTURED_PATH=...
    ok_script = tmp_path / "mock_capture_ok.py"
    ok_script.write_text(
        "import argparse, os, time\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--once', action='store_true')\n"
        "p.add_argument('--no-startup-delay', action='store_true')\n"
        "p.add_argument('--skip-daylight-check', action='store_true')\n"
        "p.add_argument('--output-dir', default='.')\n"
        "a = p.parse_args()\n"
        "time.sleep(0.35)\n"
        "os.makedirs(a.output_dir, exist_ok=True)\n"
        "out = os.path.join(a.output_dir, 'test_capture.jpg')\n"
        "open(out, 'wb').write(b'\\xff\\xd8\\xff\\xe0FAKEJPEG\\xff\\xd9')\n"
        "print(f'CAPTURED_PATH={out}', flush=True)\n"
    )
    out_dir = tmp_path / "out"

    proc, port = _start_server(
        [
            "--comms-timeout",
            "1500",
            "--capture-script",
            str(ok_script),
            "--capture-dir",
            str(out_dir),
            "--capture-timeout-ms",
            "4000",
        ]
    )
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            client.wait_for_telemetry(lambda m: m["protocol_version"] == "1.0")

            # Invalid request_id rejected
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "CAPTURE_IMAGE", "request_id": "bad;id", "timestamp_ms": 100}
            )
            assert ack["ok"] is False

            # Valid capture request accepted
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "CAPTURE_IMAGE", "request_id": "req-001", "timestamp_ms": 101}
            )
            assert ack["ok"] is True
            assert ack["status"] == "ACCEPTED"
            assert ack["request_id"] == "req-001"

            # Duplicate request while capture is running must be rejected
            dup_ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "CAPTURE_IMAGE", "request_id": "req-002", "timestamp_ms": 102}
            )
            assert dup_ack["ok"] is False
            assert "in progress" in dup_ack["error"].lower()

            # Safety STOP must still respond immediately while capture is running
            stop_ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "STOP", "timestamp_ms": 103}
            )
            assert stop_ack["ok"] is True

            # Capture still finishes and emits capture_result
            result = _wait_for_message(client, "capture_result", "req-001")
            assert result["ok"] is True
            assert result["status"] == "SUCCEEDED"
            assert result["exit_code"] == 0
            assert result["image_path"].endswith("test_capture.jpg")
            assert Path(result["image_path"]).is_file()

            # Image retrieval over TCP via FETCH_IMAGE returns exact bytes
            client.send(
                {"protocol_version": "1.0", "command": "FETCH_IMAGE", "request_id": "req-001", "timestamp_ms": 104}
            )
            img_msg = _wait_for_message(client, "image_data", "req-001")
            assert img_msg["ok"] is True
            assert img_msg["status"] == "IMAGE_RETRIEVED"
            assert img_msg["mime_type"] == "image/jpeg"
            assert base64.b64decode(img_msg["image_base64"]) == b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"

            # Unknown request_id returns clean failure without exposing arbitrary files
            client.send(
                {"protocol_version": "1.0", "command": "FETCH_IMAGE", "request_id": "unknown-req", "timestamp_ms": 105}
            )
            miss_msg = _wait_for_message(client, "image_data", "unknown-req")
            assert miss_msg["ok"] is False
            assert miss_msg["status"] == "FAILED"
        finally:
            client.close()
    finally:
        _stop_server(proc)

    # 2. Failing script -> FAILED capture_result
    fail_script = tmp_path / "mock_capture_fail.py"
    fail_script.write_text("import sys\nprint('Camera not found', file=sys.stderr)\nsys.exit(2)\n")
    proc, port = _start_server(["--capture-script", str(fail_script), "--capture-dir", str(out_dir)])
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "CAPTURE_IMAGE", "request_id": "req-fail", "timestamp_ms": 200}
            )
            assert ack["ok"] is True
            res = _wait_for_message(client, "capture_result", "req-fail")
            assert res["ok"] is False
            assert res["status"] == "FAILED"
            assert res["exit_code"] == 2
            assert "Camera not found" in res["error"]
        finally:
            client.close()
    finally:
        _stop_server(proc)

    # 3. Timeout script -> TIMEOUT capture_result
    slow_script = tmp_path / "mock_capture_slow.py"
    slow_script.write_text("import time\ntime.sleep(5)\n")
    proc, port = _start_server(
        ["--capture-script", str(slow_script), "--capture-dir", str(out_dir), "--capture-timeout-ms", "400"]
    )
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "CAPTURE_IMAGE", "request_id": "req-to", "timestamp_ms": 300}
            )
            assert ack["ok"] is True
            res = _wait_for_message(client, "capture_result", "req-to", timeout=3.0)
            assert res["ok"] is False
            assert res["status"] == "TIMEOUT"
        finally:
            client.close()
    finally:
        _stop_server(proc)

    # 4. Missing script -> immediate REJECTED error ack
    proc, port = _start_server(
        ["--capture-script", str(tmp_path / "does_not_exist.py"), "--capture-dir", str(out_dir)]
    )
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "CAPTURE_IMAGE", "request_id": "req-miss", "timestamp_ms": 400}
            )
            assert ack["ok"] is False
            assert "not found" in ack["error"].lower()
        finally:
            client.close()
    finally:
        _stop_server(proc)


def test_video_recording_start_stop_safety_and_failure_modes(tmp_path):
    # 1. Mock recording script: waits for SIGTERM, writes non-empty mp4, prints RECORDING_PATH & DURATION
    rec_script = tmp_path / "mock_record_ok.py"
    rec_script.write_text(
        "import argparse, os, signal, time\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--record-video', action='store_true')\n"
        "p.add_argument('--output-dir', default='.')\n"
        "a = p.parse_args()\n"
        "stop = {'v': False}\n"
        "signal.signal(signal.SIGTERM, lambda s, f: stop.__setitem__('v', True))\n"
        "os.makedirs(a.output_dir, exist_ok=True)\n"
        "out = os.path.join(a.output_dir, 'recording_20261204_120000.mp4')\n"
        "print(f'RECORDING_STARTED={out}', flush=True)\n"
        "t0 = time.monotonic()\n"
        "while not stop['v']:\n"
        "    time.sleep(0.05)\n"
        "with open(out, 'wb') as fh:\n"
        "    fh.write(b'FAKE_MP4_STREAM_DATA_123456')\n"
        "dur = max(0.05, time.monotonic() - t0)\n"
        "print(f'RECORDING_PATH={out}', flush=True)\n"
        "print(f'RECORDING_DURATION_S={dur:.2f}', flush=True)\n"
    )
    out_dir = tmp_path / "data" / "captures"

    proc, port = _start_server(
        [
            "--comms-timeout",
            "1500",
            "--capture-script",
            str(rec_script),
            "--capture-dir",
            str(out_dir),
        ]
    )
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            client.wait_for_telemetry(lambda m: m["protocol_version"] == "1.0")

            # STOP_RECORDING when idle must fail cleanly
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "STOP_RECORDING", "request_id": "rec-none", "timestamp_ms": 100}
            )
            assert ack["ok"] is False

            # Start recording
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "START_RECORDING", "request_id": "rec-001", "timestamp_ms": 110}
            )
            assert ack["ok"] is True
            assert ack["status"] == "RECORDING_STARTED"
            assert ack["request_id"] == "rec-001"

            # Duplicate start rejected
            dup_ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "START_RECORDING", "request_id": "rec-002", "timestamp_ms": 120}
            )
            assert dup_ack["ok"] is False
            assert "already in progress" in dup_ack["error"].lower()

            # Safety STOP still responds immediately while recording is active
            stop_ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "STOP", "timestamp_ms": 130}
            )
            assert stop_ack["ok"] is True
            tel = client.wait_for_telemetry(lambda m: m["safety"]["stop_latched"] is True)
            assert tel["state"] == "STOPPED_LATCHED"

            time.sleep(0.25)

            # Stop recording -> saves valid video file and reports metadata
            stop_rec_ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "STOP_RECORDING", "request_id": "rec-001", "timestamp_ms": 400}
            )
            assert stop_rec_ack["ok"] is True
            assert stop_rec_ack["status"] == "STOPPING"

            res = _wait_for_message(client, "recording_result", "rec-001")
            assert res["ok"] is True
            assert res["status"] == "RECORDING_SAVED"
            assert res["filename"] == "recording_20261204_120000.mp4"
            assert res["storage_location"] == "raspberry_pi"
            assert res["size_bytes"] > 0
            assert res["duration_s"] >= 0.05
            assert Path(res["video_path"]).is_file()
        finally:
            client.close()
    finally:
        _stop_server(proc)

    # 2. Script exiting 0 WITHOUT creating a valid non-empty file must NOT falsely report success
    empty_script = tmp_path / "mock_record_empty.py"
    empty_script.write_text(
        "import argparse\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--record-video', action='store_true')\n"
        "p.add_argument('--output-dir', default='.')\n"
        "p.parse_args()\n"
        "print('RECORDING_PATH=/tmp/nonexistent_agroadas_video.mp4', flush=True)\n"
    )
    proc, port = _start_server(["--capture-script", str(empty_script), "--capture-dir", str(out_dir)])
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "START_RECORDING", "request_id": "rec-empty", "timestamp_ms": 500}
            )
            assert ack["ok"] is True
            res = _wait_for_message(client, "recording_result", "rec-empty")
            assert res["ok"] is False
            assert res["status"] == "RECORDING_FAILED"
        finally:
            client.close()
    finally:
        _stop_server(proc)

    # 3. Camera unavailable error -> RECORDING_FAILED with stderr reason
    fail_script = tmp_path / "mock_record_fail.py"
    fail_script.write_text("import sys\nprint('Camera unavailable: picamera2 missing', file=sys.stderr)\nsys.exit(2)\n")
    proc, port = _start_server(["--capture-script", str(fail_script), "--capture-dir", str(out_dir)])
    try:
        client = SimulatedAndroidTcpClient("127.0.0.1", port)
        try:
            ack = client.send_and_expect_ack(
                {"protocol_version": "1.0", "command": "START_RECORDING", "request_id": "rec-fail", "timestamp_ms": 600}
            )
            assert ack["ok"] is True
            res = _wait_for_message(client, "recording_result", "rec-fail")
            assert res["ok"] is False
            assert res["status"] == "RECORDING_FAILED"
            assert "picamera2 missing" in res["error"]
        finally:
            client.close()
    finally:
        _stop_server(proc)

