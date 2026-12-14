"""Optional OCR for the in-game score and cleared-line counter.

Requires the Python package pytesseract and the Tesseract OCR executable.
Without them, the bot still works and simply leaves score-delta fields blank.
"""
from __future__ import annotations

import os
import re

import cv2

from vision import ROI, _clip_roi


def read_integer(frame, roi: ROI | None) -> int | None:
    if roi is None:
        return None
    try:
        import pytesseract
    except Exception:
        return None

    command = os.environ.get("TESSERACT_CMD")
    if command:
        pytesseract.pytesseract.tesseract_cmd = command
    crop = _clip_roi(frame, roi)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    # The game's digit glyphs are light on a dark background.
    _, binary = cv2.threshold(enlarged, 90, 255, cv2.THRESH_BINARY)
    try:
        text = pytesseract.image_to_string(
            binary,
            config="--psm 7 -c tessedit_char_whitelist=0123456789",
        )
    except Exception:
        return None
    digits = "".join(re.findall(r"\d", text))
    return int(digits) if digits else None
