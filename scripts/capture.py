#!/usr/bin/env python3
import argparse
from datetime import datetime
import os
import sys
import time
import cv2
import numpy as np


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


def main():
    parser = argparse.ArgumentParser(description="AgroADAS Raspberry Pi Camera Capture")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Capture a single image, print CAPTURED_PATH=<path>, and exit",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/mircea/Desktop/AgroADAS/images",
        help="Base directory for captured images",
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