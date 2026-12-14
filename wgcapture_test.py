"""Test Windows Graphics Capture for a non-minimized Minecraft/Cristalix window.

This test captures the target HWND directly, so another app may cover it.
It is NOT expected to work while the target window is minimized.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture a Minecraft window using Windows Graphics Capture (WGC)."
    )
    parser.add_argument("--window-title", default="Minecraft", help="Window title substring")
    parser.add_argument("--out-dir", default="wgcapture_test", help="Output directory")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between frames")
    parser.add_argument("--timeout", type=float, default=8.0, help="Capture timeout in seconds")
    args = parser.parse_args()

    if sys.platform != "win32":
        print("ERROR: Windows Graphics Capture is available only on Windows.")
        return 2

    try:
        from wgcapture import Capturer
    except ImportError:
        print("Missing dependency. Install it in the PyCharm terminal:")
        print("    python -m pip install wgcapture")
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Searching for window containing title: {args.window_title!r}")
    print("IMPORTANT: keep Minecraft RESTORED (not minimized). It may be covered by another app.")

    try:
        with Capturer(args.window_title, cursor=False, border=False) as capture:
            print("WGC capture session opened.")
            frames: list[np.ndarray] = []

            for index in range(2):
                if index == 0:
                    frame = capture.grab(timeout=args.timeout, format="bgra")
                else:
                    print(f"Waiting {args.delay:.1f}s for game to advance...")
                    time.sleep(args.delay)
                    frame = capture.grab(
                        timeout=args.timeout,
                        new_frame=True,
                        format="bgra",
                    )

                if frame is None or frame.size == 0:
                    print(f"ERROR: frame {index + 1} is empty.")
                    return 1

                if frame.ndim != 3 or frame.shape[2] != 4:
                    print(f"ERROR: unexpected frame shape: {frame.shape}")
                    return 1

                path = out_dir / f"wgc_frame_{index + 1}.png"
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                if not cv2.imwrite(str(path), bgr):
                    print(f"ERROR: could not write {path}")
                    return 1

                frames.append(frame.copy())
                print(f"Saved: {path.resolve()} ({frame.shape[1]}x{frame.shape[0]})")

            diff = cv2.absdiff(frames[0], frames[1])
            changed_pixels = int(np.count_nonzero(np.max(diff[:, :, :3], axis=2) > 3))
            total_pixels = int(diff.shape[0] * diff.shape[1])
            changed_pct = 100.0 * changed_pixels / max(total_pixels, 1)
            print(f"Changed pixels between frames: {changed_pixels}/{total_pixels} ({changed_pct:.3f}%)")

            if changed_pixels == 0:
                print("WARNING: both frames are identical. Verify that the game is actively changing.")
            else:
                print("OK: WGC returned changing frames. Window-based capture is viable while RESTORED/covered.")

            print("This test does not verify background keyboard input.")
            return 0

    except Exception as exc:  # Keep diagnostic output useful for native WGC errors.
        message = str(exc)
        print(f"WGC CAPTURE FAILED: {type(exc).__name__}: {message}")
        if "minimiz" in message.lower():
            print("The target is minimized. Restore it; WGC does not provide usable frames for this minimized window.")
        else:
            print("Check the title, Windows version, display session, and whether the target window is open.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
