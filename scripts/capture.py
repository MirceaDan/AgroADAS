#!/usr/bin/env python3
import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import time
import cv2
import numpy as np


def default_captures_dir() -> str:
    """Resolve <AgroADAS_project_root>/data/captures explicitly relative to this script."""
    repo_root = Path(__file__).resolve().parent.parent
    return str(repo_root / "data" / "captures")


def is_daylight(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    median = np.median(gray)
    return median > 20, median


def get_today_dir():
    return datetime.now().strftime("%d-%m-%Y")


def save_frame_atomic(frame, save_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    day_dir = os.path.join(save_dir, get_today_dir())
    os.makedirs(day_dir, exist_ok=True)
    filename = os.path.join(day_dir, f"capture_{timestamp}.jpg")

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")

    # Atomic write so truncated JPEGs never appear on disk
    tmp = filename + ".tmp"
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, filename)
    return filename


def record_video_picamera2(output_dir: str, max_duration_s: float = 0.0) -> int:
    """Record continuous video via Picamera2 until SIGTERM/SIGINT (or max_duration_s)."""
    try:
        from picamera2 import Picamera2
        from picamera2.encoders import H264Encoder
        from picamera2.outputs import FfmpegOutput, FileOutput
    except ImportError as exc:
        print(f"Camera video recording unavailable: picamera2 not installed ({exc})", file=sys.stderr)
        return 2

    os.makedirs(output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    mp4_path = os.path.join(output_dir, f"recording_{stamp}.mp4")
    h264_path = os.path.join(output_dir, f"recording_{stamp}.h264")

    stop_requested = {"flag": False}

    def _handle_stop(_signum, _frame):
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    picam2 = None
    output_path = mp4_path
    start_monotonic = time.monotonic()
    try:
        picam2 = Picamera2()
        video_config = picam2.create_video_configuration(main={"size": (1280, 720)})
        picam2.configure(video_config)
        encoder = H264Encoder(bitrate=6_000_000)

        try:
            output = FfmpegOutput(mp4_path)
            output_path = mp4_path
        except Exception:
            output = FileOutput(h264_path)
            output_path = h264_path

        picam2.start_recording(encoder, output)
        start_monotonic = time.monotonic()
        print(f"RECORDING_STARTED={output_path}", flush=True)

        while not stop_requested["flag"]:
            if max_duration_s > 0.0 and (time.monotonic() - start_monotonic) >= max_duration_s:
                break
            time.sleep(0.1)

        picam2.stop_recording()
    except Exception as exc:
        print(f"Camera video recording failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if picam2 is not None:
            try:
                picam2.close()
            except Exception:
                pass

    duration_s = max(0.0, time.monotonic() - start_monotonic)
    if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
        print(f"Recording failed: output video file missing or empty ({output_path})", file=sys.stderr)
        return 4

    print(f"RECORDING_PATH={output_path}", flush=True)
    print(f"RECORDING_DURATION_S={duration_s:.2f}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description="AgroADAS Raspberry Pi Camera Capture & Video Recording")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Capture a single image, print CAPTURED_PATH=<path>, and exit",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record continuous video until SIGTERM/SIGINT, save to output-dir, and print RECORDING_PATH=<path>",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=0.0,
        help="Optional maximum recording duration in seconds (0 = until stopped)",
    )
    parser.add_argument(
        "--output-dir",
        default=default_captures_dir(),
        help="Base directory for captured images/videos (default: <project_root>/data/captures)",
    )
    parser.add_argument(
        "--no-startup-delay",
        action="store_true",
        help="Skip initial 5-second startup sleep",
    )
    parser.add_argument(
        "--skip-daylight-check",
        action="store_true",
        help="Capture regardless of ambient brightness",
    )
    args = parser.parse_args()

    if args.record_video:
        return record_video_picamera2(args.output_dir, max_duration_s=args.max_duration_s)

    try:
        from picamera2 import Picamera2
    except ImportError as exc:
        print(f"Camera capture unavailable: picamera2 not installed ({exc})", file=sys.stderr)
        return 2

    if not args.no_startup_delay:
        time.sleep(5)

    os.makedirs(args.output_dir, exist_ok=True)

    picam2 = None
    try:
        picam2 = Picamera2()
        config = picam2.create_still_configuration()
        picam2.configure(config)
        picam2.start()

        if args.once:
            frame = picam2.capture_array("main")
            if not args.skip_daylight_check:
                daylight, avg = is_daylight(frame)
                if not daylight:
                    print(f"Low light detected (median={avg:.1f}), aborting capture", file=sys.stderr)
                    return 3
            filename = save_frame_atomic(frame, args.output_dir)
            print(f"CAPTURED_PATH={filename}", flush=True)
            return 0

        print("Camera pornită, captură 1 imagine/secunda...")
        while True:
            frame = picam2.capture_array("main")
            daylight, avg = is_daylight(frame)
            print(f"Daylight: {daylight} avg pixel density {avg}")

            if daylight or args.skip_daylight_check:
                try:
                    filename = save_frame_atomic(frame, args.output_dir)
                    print(f"Salvat: {filename}")
                except RuntimeError:
                    print("Encoding failed, skipping frame")
                time.sleep(1)
            else:
                print("Low light detected, sleeping for 10 secs...")
                time.sleep(10)
    except KeyboardInterrupt:
        print("Oprire script...")
        return 0
    except Exception as exc:
        print(f"Camera capture failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if picam2 is not None:
            try:
                picam2.stop()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())