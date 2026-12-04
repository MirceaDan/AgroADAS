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
