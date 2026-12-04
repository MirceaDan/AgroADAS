"""Linux / Raspberry Pi Wi-Fi RSSI acquisition interface.

Never fabricates RSSI readings when Wi-Fi hardware, driver support, or hotspot
association is unavailable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import re
import subprocess
import time
from typing import Optional

from .models import RssiReading


class RssiSource(ABC):
    """Hardware-independent interface for sampling connected Wi-Fi RSSI."""

    @abstractmethod
    def read(self) -> RssiReading:
        raise NotImplementedError


def parse_iw_link_output(output: str, interface: str, timestamp_s: Optional[float] = None) -> RssiReading:
    """Parse stdout of `iw dev <iface> link` into an RssiReading."""
    ts = time.time() if timestamp_s is None else timestamp_s
    if not output or "Not connected." in output:
        return RssiReading(
            timestamp_s=ts,
            rssi_dbm=None,
            interface=interface,
            available=False,
            source="iw",
            error="Wi-Fi interface is not connected to an access point/hotspot",
        )

    sig_match = re.search(r"signal:\s*(-?\d+(?:\.\d+)?)\s*dBm", output)
    if not sig_match:
        return RssiReading(
            timestamp_s=ts,
            rssi_dbm=None,
            interface=interface,
            available=False,
            source="iw",
            error="RSSI signal field absent in `iw dev link` output",
        )

    bssid_match = re.search(r"Connected to\s+([0-9a-fA-F:]{17})", output)
    ssid_match = re.search(r"SSID:\s*(.+)", output)
    freq_match = re.search(r"freq:\s*(\d+)", output)
    tx_match = re.search(r"tx bitrate:\s*(\d+(?:\.\d+)?)\s*MBit/s", output)

    return RssiReading(
        timestamp_s=ts,
        rssi_dbm=float(sig_match.group(1)),
        interface=interface,
        available=True,
        ssid=ssid_match.group(1).strip() if ssid_match else "",
        bssid=bssid_match.group(1).lower() if bssid_match else "",
        frequency_mhz=int(freq_match.group(1)) if freq_match else None,
        tx_bitrate_mbps=float(tx_match.group(1)) if tx_match else None,
        source="iw",
    )


def parse_proc_net_wireless(content: str, interface: str, timestamp_s: Optional[float] = None) -> RssiReading:
    """Parse `/proc/net/wireless` for a fallback dBm level if `iw` is unavailable."""
    ts = time.time() if timestamp_s is None else timestamp_s
    for line in content.splitlines():
        if ":" not in line:
            continue
        iface_part, rest = line.split(":", 1)
        if iface_part.strip() != interface:
            continue
        cols = rest.split()
        if len(cols) >= 3:
            level_raw = cols[2].rstrip(".")
            try:
                level = float(level_raw)
            except ValueError:
                break
            # Drivers report negative dBm directly or 0..255 offset (-256)
            rssi_dbm = level if level < 0 else (level - 256.0 if level > 0 else None)
            if rssi_dbm is None:
                return RssiReading(
                    timestamp_s=ts,
                    rssi_dbm=None,
                    interface=interface,
                    available=False,
                    source="/proc/net/wireless",
                    error="Driver reported zero/invalid signal level in /proc/net/wireless",
                )
            return RssiReading(
                timestamp_s=ts,
                rssi_dbm=rssi_dbm,
                interface=interface,
                available=True,
                source="/proc/net/wireless",
            )

    return RssiReading(
        timestamp_s=ts,
        rssi_dbm=None,
        interface=interface,
        available=False,
        source="/proc/net/wireless",
        error=f"Interface {interface!r} not found in /proc/net/wireless",
    )


class LinuxIwRssiSource(RssiSource):
    """Reads actual Wi-Fi RSSI on Raspberry Pi OS / Linux via `iw` or `/proc/net/wireless`."""

    def __init__(self, interface: str = "wlan0", timeout_s: float = 2.0) -> None:
        self._interface = interface
        self._timeout_s = timeout_s

    @property
    def interface(self) -> str:
        return self._interface

    def read(self) -> RssiReading:
        ts = time.time()
        try:
            proc = subprocess.run(
                ["iw", "dev", self._interface, "link"],
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
            if proc.returncode == 0:
                return parse_iw_link_output(proc.stdout, self._interface, ts)
            iw_err = (proc.stderr or proc.stdout).strip() or f"iw exited with code {proc.returncode}"
        except FileNotFoundError:
            iw_err = "`iw` command not installed"
        except subprocess.TimeoutExpired:
            iw_err = "`iw` command timed out"
        except OSError as exc:
            iw_err = str(exc)

        proc_wireless = Path("/proc/net/wireless")
        if proc_wireless.is_file():
            try:
                reading = parse_proc_net_wireless(proc_wireless.read_text(encoding="utf-8"), self._interface, ts)
                if reading.available:
                    return reading
            except OSError:
                pass

        return RssiReading(
            timestamp_s=ts,
            rssi_dbm=None,
            interface=self._interface,
            available=False,
            source="linux_wifi",
            error=f"RSSI unavailable on {self._interface}: {iw_err}",
        )
