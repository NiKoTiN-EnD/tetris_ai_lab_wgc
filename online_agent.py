"""Closed-loop screen-based Tetris agent with MSS or WGC capture.

The WGC + PostMessage mode can observe/control a restored window that is covered
by other applications. A minimized window is not supported by WGC. Background
WM_KEY* delivery is game-dependent and must be tested before using --execute.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import traceback
import unicodedata
from datetime import datetime
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tetris_core import (WIDTH, HEIGHT, ROTATIONS, best_move, best_reachable_move,
                          can_reach_position, Move, drop_and_lock, score_for_placement)
from vision import load_config, draw_debug, ROI, ActivePiece, BoardObservation, observe_frame
from input_controller import (
    InputController,
    WindowMessageInputController,
    focus_game_window,
)
from capture_backend import MSSFrameSource, WGCFrameSource
from score_ocr import read_integer
from score_model import AdaptiveScoreModel


def grab_frame(source, *, fresh: bool = False, timeout: float = 2.0) -> np.ndarray:
    return source.grab(fresh=fresh, timeout=timeout)


def append_diagnostic_log(path, event: str, details: dict) -> None:
    """Append one structured, UTF-8 diagnostic record without interrupting play."""
    try:
        target = Path(path).expanduser()
        if target.parent != Path("."):
            target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event": str(event),
            "details": details,
        }
        with target.open("a", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, default=str)
            stream.write("\n")
            stream.flush()
    except Exception as exc:
        print(f"Не удалось записать диагностику в {path}: {type(exc).__name__}: {exc}")


def _diagnostic_board_rows(board) -> list[str] | None:
    if board is None:
        return None
    try:
        array = np.asarray(board, dtype=np.uint8)
        return [
            "".join("1" if int(value) else "0" for value in row)
            for row in array
        ]
    except Exception:
        return None


def _append_movement_trace(path, trace: dict, event: str, details: dict) -> None:
    """Persist retry telemetry and a compact image contact sheet only on abnormal moves."""
    payload = dict(details)
    payload["attempts"] = list(trace.get("attempts", []))
    payload["frame_samples"] = list(trace.get("samples", []))
    frame_items = list(trace.get("_frames", []))[-12:]
    if frame_items:
        try:
            log_target = Path(path).expanduser()
            frame_dir = log_target.parent / f"{log_target.stem}_frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
            tile_width, tile_height = 640, 390
            tiles = []
            for metadata, source_frame in frame_items:
                if not isinstance(source_frame, np.ndarray) or source_frame.size == 0:
                    continue
                height, width = source_frame.shape[:2]
                scale = min(tile_width / max(1, width), 350 / max(1, height), 1.0)
                new_width = max(1, int(round(width * scale)))
                new_height = max(1, int(round(height * scale)))
                resized = cv2.resize(source_frame, (new_width, new_height),
                                     interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
                tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
                label = (
                    f"a{metadata.get('attempt', '?')} {metadata.get('phase', '?')} "
                    f"f{metadata.get('frame_index', '?')} "
                    f"x{metadata.get('x', '?')} y{metadata.get('y', '?')} "
                    f"r{metadata.get('rotation', '?')} "
                    f"{metadata.get('elapsed_ms', 0):.0f}ms"
                )
                cv2.putText(tile, label[:92], (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            0.52, (235, 235, 235), 1, cv2.LINE_AA)
                x_offset = max(0, (tile_width - new_width) // 2)
                y_offset = 32 + max(0, (350 - new_height) // 2)
                tile[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
                tiles.append(tile)
            if tiles:
                columns = 2
                rows = (len(tiles) + columns - 1) // columns
                sheet = np.zeros((rows * tile_height, columns * tile_width, 3), dtype=np.uint8)
                for index, tile in enumerate(tiles):
                    row, column = divmod(index, columns)
                    y0, x0 = row * tile_height, column * tile_width
                    sheet[y0:y0 + tile_height, x0:x0 + tile_width] = tile
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                frame_path = frame_dir / f"{stamp}_{event}.jpg"
                if cv2.imwrite(str(frame_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    payload["frame_file"] = str(frame_path)
                else:
                    payload["frame_save_error"] = "cv2.imwrite вернул False"
        except Exception as exc:
            payload["frame_save_error"] = f"{type(exc).__name__}: {exc}"
    append_diagnostic_log(path, event, payload)


def _ocr_terminal_text(image: np.ndarray) -> str:
    """Best-effort OCR used only while waiting for an end/new-record screen."""
    try:
        import pytesseract
    except Exception:
        return ""
    command = os.environ.get("TESSERACT_CMD")
    if command:
        pytesseract.pytesseract.tesseract_cmd = command
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return ""

    try:
        if image.ndim == 3:
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        enlarged = cv2.resize(
            gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC
        )
        _, binary = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for language in ("rus+eng", "eng", "rus"):
            try:
                text = pytesseract.image_to_string(
                    binary, lang=language, config="--psm 11"
                )
                if text and text.strip():
                    return unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
            except Exception:
                continue
    except Exception:
        return ""
    return ""


# Cropped grayscale title template from the Cristalix Game Over screen. The
# blue "Ещё раз" button is detected separately; both signals are required.
_GAME_OVER_TITLE_TEMPLATE_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAS4AAAAqCAAAAAAozek9AAAXu0lEQVRoBbXBiZdc5Xng4d/7bffeWrq0qwRCYBDGGB88TiZnnGREd0sImyxntsxf6gUsRAw2duKxE8dGCyDE0i11C6ml3qrqrt/3TkuFLfpgc06O8fPIGOWLKV8uAygPKfsJX0yYU/4wA2jiz0LGKMmwTzJ8hvLlMoDykLKf8MWEOeUPM4Am/ixkzKTfOjfJmwAIMO23zk3yJgACKF8uYT9lP+E/R9nPMKfMKV8eGaMavRXbdoCwR6O3YtsOEED5cgn7KfsJ/znKfoY5ZU758sg4RrHREh0KAimKjZboUBBA+XIJ+yn7CfsJn6c8pOxnmFPmlC+PjEmmuwMMe4AAaro7wLAHCKB8uYT9lP2E/YTPUx5S9jPMKXPKl0fGWI1r0XOst9kODOA0rkXPsd5mOzCA8MWUPyPBJAMk/ijl84Q55U8nPCRjrMqKQQ/1OpdPAaeyYtBDvc7lU0D4YsqfkWCSARJ/lPJ5wpzypxMekjFWZcWofqWzsfKAU1kxql/pbKw8IHwx5c9IMAigPCCAAomHlM8T5pQ/nfCQjLEqK007/PZBNlbZ41RWmnb47YNsrLJH+GKqIHwpkuH3kmGPGoMAygMCaLQk9igIoDyQDA8JcwoqfJ4CwgOK8FmKsI/wkIyxKittYNlIvDqz+NoXN4DvhrVD79aAMNea4c6xlZGveUgmReOEB46ujHzNXCvDHcMfduTjA65mrpPhjgGOrIz8jce3kwOOrIz8jce3kwNsO7w7BEVBymFKgGkW7h3oapS5Ix8fcDee2I6Hb/dmg6pfWkCAIx8fcDee2I5W4MjKyNfMlTLYdcCRlZG7+fh28swdWRn5G49vJwccWRn5mrnWDHYsczLGqqy0gWUj8Wo1Lmtv/PXW67l7fXu1A+FTUthuJ1dJPGScbVRAgDJXicxJYVLLHzYtkumYk55JLTDLVfIKDDDLVfIKDCQ8REVRCMnmFUQ8EqcH72WAANMimbyCGLUXyYsdQIBpkUxegQCzXCUy1xU2RqDMVfIKLHOzXCWvwACzXCUyJ4WNHXMyxqqstIFlI/FqPez6dacfOscynbnieCjryjisRA2/Z0Q7rwlEwFeiFhAgi2UK/GG+ErXMZamMGeArUc1AFVwlqhkkhX4FAkqC4W6Ze6CowGwNOgUE8JWoZojd9gvdpBnyKV+apBloAl+JWuZsKmMOhEpUA6A84CtRzSAp+ErUMZfFMmXMyRirstIGli3xqsrwHdvUC53Ts6a0r2aA8Ckj42KiqxkPGTjkQI1Ab6KrGZ8SHkmQBBA+K5neRFczPiU8kkD7E13VgidqoJjoqhY8UQHVQH/5CHsUJNonIlAO0q+OaTpYAAL0JrqqBV+Z+uy6tDIOzBXTtKo5T5ZAb6KrgblozDH29Ka6qj0erwEF+hNd1YInKqA30dWMTwmPKHMyxqqstIFlmzXvhN18NZpoO69nY5dfNCqtY046e6gphh92btbjUyrVo9PHt5NV2BrPVlPBZADMejxW0Z8a5oS56aDx5aC8lwy1ANZypJgUSpWtNTmnylxjXnILONbY6A+U3ICUVCGG+FTKtw+VNrwHeuDIva4vgKnCWpPx+J1QfCiZjvub7UAAU4W1JuOJe72uPjZjvfVUAgThmJsU6iq/3uScyjbjsAakCutNwWP5VjfcPTH7qHNUDujy9oiT4Y4HZIxVWWkDy6nYXamcrHVeG2d5MXbFha7LlU9VBSfaUFwnCoLwgMZTRY0SYbTtV6HdXUAx6sZ1ITEBAghzol3Wbo9uA5M+IHCic6EzVbgJ+ljMt/Chuc3ucFwenSbN6tvQ1n32TN1Tvobk3XWrHPGdLWrAVGFNiCc7697PqR4Jre3VgKnCmpBOpv5OcqH5BJj2ANF0RFzoXOXXBD3ZdWJEwVRh3dKeTJ11bjusZTB1QBbTYVsYjYCMsSorbWBZZwsf7KZ6gnROhZdiV7yaTDcdMdf62VeTmHclVxHmKm8faXKIgOJX6TrngMbL0ZAqrAEBhAdSFFfP8nw18HuDXsKYKqy5rnt+qzoA7G62nlE7xBvZ2YSkCJhkHi9zqLx738MTteuqHJAqrEvqvjlN6cqwnn0DF8sCMFVYkxSf32RnmDO5CyoKCBxwSYyr/Lpt4/NTp00CTBXWbRuf3/WpjeLXaJK3gAqDA1qrsSBjrMpKG1iWMrwpKoOFVFzHcC61vQvQ/c0QEGA6CBNN8V9IvNwxN834gSnk8QY0mcw17cIJA2hIF6OR4woIIHxK2g1gnJrRiRxQqS5kmj9qqnCzaocvNu3oVeAwvfKZFLILCX100lvoHQJMrW+Z1vzXdR+uifCNU+bOCnukCutlu3DWt/XPUXlJ2Fi1gKnCWtkunE2B1xQWinY0zoGO6k2jvROuCjerdniu8tPNHcBUYX3WLZxt/Gzzjs1c147GHsgoX/fCIwmQMVZlJfr0NzbYV3U2OkosrjunZ1Pbey06XRxsp17DfYE0iD9UlaXBdtfvgGpof6CeJ/1m7GUbB+ows39ZITQh/nOT6fHQqUkKAgh7pL2lnpOmyk5awGbdhWrAGBuuqY8vNcG+YqM55Ptbz0sd3kQ54erekzUwquKbkurTM1+8bw0vxj7/xp6uDOtZHZaaA/VFtfzjJ0X6tx6wmy+sxCo/kzyvZzP/ZBfkKQukkp/NehzrV34l2vSdndxcjkBR+TVpwpJv5bLZOVq70v6lAh3V657q6cG9ri9jrMqKofzvCzvhX7ZGMtaUX8eznNriYhf0hWKqXrgvIGnyU5BFn0wxAxzxlZz2MY02v3eIaRWK/7KD0IT4zxn1I20mUQwIINyX1hw6zu4NTjvA1bPXR9IdDS6852T75WIn/OzuQUbHdupv9XbTz0TLwyfvZE96IHbyc0nxa40z7zm6JQxXLZBVYTWV+Zmjt/Mf09jv9Jvq1wGoffGh69xyCry2eTCejIGnuK9rfyEwyqqwFtj9br9p3smAUIYb1NliaOVyNNK7E3rfmgA51UXH7PHQukLGWJUVE+05Zv3vFegpYvF+E3Q5tcXFLktnAk3T574As+b/RWTRuFgVgK3tG9T6/F0by0NWJs3QncoQmhBfF62e21mIWxkggACC3rTafb3sDpywgN1pfwXdV3dsuJZH+z/Kaf97xs+ejvXBJ2zpf6x0j4ya4REHzMh/nESen6bu0kLZ+/tqymoD5JVfowlL1NkbipzLdtKKAoJ7J6uzxRh4vQv1yS7Ikz0Uayev5mXxmFR+nSb7u3ZHPqkBrfy6bf2ya+XyaNtm9wbucQPkVBc91WlxaSZjrMqKJKvJll/bde6kpvxn0XI2tb0LybKI7+7e4r5AWw1vKiw57q55YDceetd3+UuGjVWfuNr3s0KAaFWamC3NRrPVBhBAAEFvNt3gBSebNy2QpoPVxmWLtQlvxBhQqZ+5O7RPpVZu3nNHr8bAX/Wyye0aaN3w3zPDX4+66i2tCiiL7RF76iBEe7aK+Qcz4h3fBO0Ap2qJ9lwMXIBIF5CEYmlC1/TOxsq/pW2gm45UAK2C1TI/02vlstq4mhOtAh3VUIVly8aqjLEqK6Z1QpMeY7T1DZPxSuc4m9rehehYFKdXE3M2NRsgSy7qtRbQaO9E5LzxO2uzYfOBhcYDQrSa7ItCupQAAQQw6JpIfV6sudIBStpAOIOmnxOxVd6d3jxw79t+Vn8QNK43gWXXmY8qILp4E9OetzFcoHPQ+CQGUqcZrV92tbw3Pdpeb3soe9QQbeuXUuA10WiMCr8X7Uul8lMhCV0S9mimQp0txqy5EuqFD6OjykERFOScaeS6jLEqK3G2oHXePRZm5bcW6vp18SyntrjYBT3jMVcTczY1GyBLLuq1FtBo76g0L9tJflkr3RFAAQG6GJYFvSSAAAIYdE2kPi/WXOkAJW0gnEHTz2Pdaz16emuSf7uq46rXuB4ty64zH1VAdPEmpj1vY7hQxx7a+GgMdB5owpKtzXv5vf7HAVoHCF0bqvxMCrzuk+lclYlyX7JVztlO+UmTNQFNhj1C5WVWnKG3szLrZx9BvXsAcMzI1C6ZVq7LGKuygkidMfmLu93BU8Nt3oqWF2NXXIiWJcFcTczZ1GyALLmo11pAo72j0rysqf4w69xVhxceqDPt/DnQSwoIIIAjrSH1ebHmSgcoaQPhjKi+FS3aijteD/WZMrlPJppu17mecZ39MALRxZuY9ryN4UITqLNkVLgvWlq/7Gp5r079j3w00gIuWVA5nzyvTvsqJIOCgIrK3X80iZ9R59HGZEyCNBtBtGe1GlzbsdwBFQWkLKjVLZlGrssYq7JiYne+CclWsBonB1ej42xqexeiY9FgribmbGo2QJZc1GstoNHeUWn+fnDb/rCw5VeS74UjQGjan3UxLAt6yQACCOASa0h9Xqy50gFK2kA4I6pv0bq/36V6s0c8Jqa4O7DN7TrXM66zH0YgungT0563MVxIhhdcHZIYcF3zFlX+gq3lmlJImY4+VgFW81ckmRdj4Ecq3XfbMvcNCERvpE5BebPG/a+mTUYUZs2B16mzxf40/EiEo1mzcMICUh38YYddNI25LmOsykp0siSisV7Q36rKndbr2dQWFzuvL1jkHWXOpmajLDize8D92gHa39wmmXPdgc2flCYcbgt7GgQb2tdSDMuCXrLMCWCSWVfhRQnymwiIq2/FuneuVX2rdXJu8+jseyM1Ix+9VAe3trT1L4aOD2aAIa3T+r/NY7gAnI1iJCXoFvRV6mzR1nLNYKPZLJ72QOhXF6izxdS5H/Qt32lsXisIpIzN0JqBfj+FdJaa3ADTw+lVkjm3c3T2w+A42XhOGyCk9g1Flm0j12WMVVmJTpaMxljo7IpXc6f1eja1xcXO6wsWeUeZs6nZQMqlgWl/2wO6rWx7e8QLuXav5NEeSSF+ZQDUoftREd1ZQS/xKQHKfrytpVkeVfWlDBjdPrCqwreD6lutk3Oju+GVmLUL/db3xep1Wrt4YFq/6wG/dmw9WhZtDK8By6pgBZTqYq8JS7Y27wl7muFXGyBP22/kVf5Cr+RNge80Nq8VBJLTZFqns1eKoMt1nvkS6Hx5MW/C0sF74UemLE40ntMJCKn9iUPOmUauyxirshKdLEmM9bEy3tpUc7tznE1t8Vp0LBrM1cScTc2GVr2X2tremAIx5yaU53XUvSpqFg7K7NE+Qua7CyR7zpAuKXPCnjC7q9H99cKWrtVAJ/n79Hb+d63p55U3y8Tww4zylG0PzbYPxw+7gsWs4XrHnjR6D9L/vBfDa+LTmSzO2sNArNMvaMKSrc17AmgMp3Igm5W/pM4WZwe67+fYM43JawWBlGV1yk3Z/bxznJuNmARAuvRTqmxRUviR7fzRxnM6B0Ls3gBZto1clzFWZSU6WUqp2t5sF2KZzN0q6HJqe691RbdokauWOZuajdgWlKmvEXCkU21IJ07U8Z2Y0oam7UP8TjIvgb6dmBOg8TLLmzhh2lfhPh0NpXzGqb5Ve7McCZeT2vVk9HiImqiPv1dlUmfsUU4kyZ6kCxdFWHTd9nQXqOLCxy6Zc66Wa5E9VTdMgKmzNZJ5UePwl6Lt3c4YVRBINrb5o6kevW/hu9PB1oct940+oMoWE/mVrrWfNB6ngBAt8JJ25n0ZszlqVgeJF7D2Cnt2Hrmz1q/yv/FN73WdDv7WIlcNczY1G6ICKPcJ5VOTY3e/NSi7K9WwvAux6gGSDJTFdxP6dmJOQEk21YPpmsuoM/bsLBxmVH01Wn2TWe8FCJeno3KD7dGxTEW7YmejDSTDnu3RmEH9tM78j32dLSfsFfZMB9VaQXe2qOVaRBGU++6OqxsZ7TImu7R5pPlYclUDqCaHytH+rPiYZJYEczkBs4V2Na/9C/2ol+sTu6utV2nASPStdvnfNerelTELt4r1qmC5deYKew7tdOtNxqKv7RvTPosGczUxZ1Oz0cWcZFQFiFYeTe3sr1wn72qXfySdJmcF01nqnJcj+nZiTkBROHEjrAuxHABVzjFXpq/jRt9XYakiXHYpv55yTmz7vjeluzJsqzQAHJySHb5up8deaQJnG2eusOfIzXydWe+7qZZrCUVQ7hvsZKtMBi/NTHZptNH/GCrJACXZZDjS5HYFzzKYywk4ut5fVWFZo7x9eMetQeUsCCraeP5qgHtHxmiVryc7+aeJM1fYY0x3C5p/vHUwvprbne9Y5KpjzqZmo/N1EOaU+NQtc/jJjvyDW8OwghhQkGRQuft/I/q2Z05AUejtuk+kTVkHONpHOx2PzaHNi1CdV/zl7VH40HHvyR6GWS7vDistEmDYfcrUj4ydn1601N/pnLnCHj/N1oGlVMt7GYoACkTJVlV4IZnsEm3/Y1LZj0BKKTPsPNua5p5K+w8N5jJ73Kx3Ayb/pFHejtbeRMuegqCiRPfyDPeOjOmaItwbyBPWmStAMq7LtuzgZKgO/LIwesoiVw1zttXbatqXo08RA5OjE2kDH039cPVg7cH33CEgnzn12uaRdEmZE1AUQhky6tEp9jRqpyLZB/XClre1PLpAuGyaoDHKk0d3N3fdrlShHJ1WwM3cLIvF+y2VBuVU4cwV9kjV81NXPVvU5j1BEUCBxmVhy5fPGZNd6rRvUpc92wJJYxaxZUvv1zH0T3rMZfZI3fc7+Kd7kd/U3ofdNn9OwUj0bfHJeCvg3pHjKKI+Vs9kQf7DAgIUO9nX1PHbfCLf3B3wr0PmbOVuUWXnu4phCyQ1Bqp3MkCS0zbT0+yxM6de27zz7lLHQwoYINvyT/YAp3aiI//v7Mk33NfboX+rn7y2O/3/ptP6nb6KpoZvGlB8E7Z72b8ZIOyY5zsvvwmAAOFe/vykH37tAEW5T1TI6/abyYZfK5CV5ln2RE1Zh5sdbHY+9tPwTEhcYo8B3C5/MRn5X1jAb+XPGtSkzkcrjW8X7L/KcRSoHV/vVfWlASBAxeh0mNWXxBbPJepfHmRu5t2tzVFabn3e2waSGqMmXu8AUUMb2q9mKG7q1WubxypeKXhIAQOY1H+yBZzaiZf0mwHQ1oOvGbpfjJKjq/1zvTq9n1TZyvNvlKD4JpjIr3tApb1v2Kq+NGCu6g4818b02z6gKPcJUHr3DT9Lvy2Aqes90wAppSxiy34sV0u7cDqvy//oA4Y9kWeHdL8ygG1Hz5Qg2vpkpHU9ml/JcRRoXPv0eJO1krlJVhx+5J6ubRb2xNFKrwmf0m4Dtv5PN5RagZSs2cjdxzUgCK1rnh6iuKlXr23ebtv1mocUMECy+QkPuOQmvcqvVggRd+z4zL2bkiGRTvSTX2lRtg/yqAfFNyGbZB9PgSa4E+NNXS+5z1Cb4tGFmVstAQVFQRR2F7pHT9xzN2qE7b4/MgJSSlnEllbSrabIjmRR33bMJc9j/dq+3wJGikcDKtr6ZKTxxcxcl+Mo4GT3SJwcaFrm1LbJ7YwiobS+XdjyzHXqpyM7e9YUm2sTICVrzDBfywBBaF3zxC0UN/U4bfNycjgmHlLAsKehPwOsuknRHS0jwiDtGpqj92wySKh7yfRu5qqY4b2sBcU3oa2OTyPgXenYPdQoc16TL+ujVQQUFAVRiMWulZ3jpUVI+Y4UQNKYRWyZnN3p+1JNMbqZMyeuGe22R7ciYJIpWhBtfbTS+Ko9NJHjKOConTIngKG1QPTSWIVkmEtYXbiXPzcdmd/UCCAoIICAqiRjeEBVQQFhPwESBsEAwu8IhgQkRA0YEI0IIIqCcp8QMXhaw56EoAiOTtijgAIKyn2mNiYZBFCEOeV3kgGFaAEBxHSCIgpIUssDyn2CRjmOsp+wn7Kf1qOvdba5bBBAUEAAAQUBhD2qCgoI+wmQMAgGEH5HMCQgIQgGEE0qgCgKyn2CIghzCgiKMKeAAgrKHgUSBgEUYU75LGVOAOWzhDnlPkGR4yifJzyk7NeRn1joWJkhgKCAAAKKGkDYo6qggLCfAAmDYABhTgBDAhQQDCCaAAFFQblPUARhTgFhPwVFUZQHEgYQFGFO+SzljxH2U+Q4yucJDyn7iKX1TRrNEgIICgggoKgBhD2qCgoI+wmQMAgGEOYEMCRAAcEAoiQQUBSU+wQQvoiCoijKAwkDCIowp3yW8scI+yn/HzF928euTHTpAAAAAElFTkSuQmCC"
)
_GAME_OVER_TITLE_TEMPLATE = cv2.imdecode(
    np.frombuffer(base64.b64decode(_GAME_OVER_TITLE_TEMPLATE_PNG_B64), dtype=np.uint8),
    cv2.IMREAD_GRAYSCALE,
)


def detect_game_over_button(frame: np.ndarray) -> dict | None:
    """Find Cristalix's replay button despite UI scaling and animation.

    The title template is checked at several nearby scales. If anti-aliasing or
    localization makes the title match weak, a large, stable blue button-shaped
    component can still be returned; wait_for_game_over_screen requires it to
    persist across fresh frames before any click is sent.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    height, width = frame.shape[:2]
    if height < 120 or width < 120:
        return None

    # Accept both the saturated blue fill and lighter anti-aliased button edges.
    mask = cv2.inRange(
        frame[:, :, :3],
        np.array([85, 35, 8], dtype=np.uint8),
        np.array([255, 230, 170], dtype=np.uint8),
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=2
    )
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    # OCR is deliberately limited to this slow recovery path. It supplements
    # the fixed Game Over template with "New Record" / "Ещё раз" labels.
    screen_text = _ocr_terminal_text(frame[:, :, :3])
    normalized_text = re.sub(r"\s+", " ", screen_text)
    game_over_text_match = any(
        token in normalized_text
        for token in ("game over", "игра окончена", "игра закончена", "конец игры")
    )
    new_record_match = any(
        token in normalized_text
        for token in ("new record", "new high score", "новый рекорд", "нов рекорд")
    )
    replay_text_match = any(
        token in normalized_text
        for token in ("еще раз", "ещераз", "again", "play again", "restart")
    )
    candidates = []
    min_button_w = max(70, int(round(width * 0.045)))
    min_button_h = max(16, int(round(height * 0.018)))

    for index in range(1, count):
        x, y, button_w, button_h, area = (int(value) for value in stats[index])
        ratio = button_w / max(1.0, float(button_h))
        center_x = x + button_w / 2.0
        center_y = y + button_h / 2.0
        if not (min_button_w <= button_w <= width * 0.48):
            continue
        if not (min_button_h <= button_h <= height * 0.12):
            continue
        if not (2.6 <= ratio <= 5.2):
            continue
        if not (0.08 * width <= center_x <= 0.92 * width):
            continue
        if not (0.35 * height <= center_y <= 0.99 * height):
            continue
        if area < 0.25 * button_w * button_h:
            continue

        title_score = 0.0
        title_x = title_y = -1
        if _GAME_OVER_TITLE_TEMPLATE is not None:
            base_scale = button_w / 144.0
            scale_candidates = (base_scale * 0.88, base_scale, base_scale * 1.12)
            for scale in scale_candidates:
                template_w = max(8, int(round(_GAME_OVER_TITLE_TEMPLATE.shape[1] * scale)))
                template_h = max(8, int(round(_GAME_OVER_TITLE_TEMPLATE.shape[0] * scale)))
                if template_w > width or template_h >= y:
                    continue
                interpolation = cv2.INTER_NEAREST if scale >= 0.8 else cv2.INTER_AREA
                title_template = cv2.resize(
                    _GAME_OVER_TITLE_TEMPLATE, (template_w, template_h),
                    interpolation=interpolation,
                )
                search = gray[:max(1, y), :]
                if search.shape[0] < template_h or search.shape[1] < template_w:
                    continue
                similarity = cv2.matchTemplate(
                    search, title_template, cv2.TM_CCOEFF_NORMED
                )
                _minimum, score, _min_loc, location = cv2.minMaxLoc(similarity)
                if score > title_score:
                    title_score = float(score)
                    title_x, title_y = int(location[0]), int(location[1])

        title_match = (
            title_score >= 0.38
            and title_x <= width * 0.90
            and title_y <= height * 0.82
        )
        button_only_fallback = (
            0.25 <= title_score < 0.38
            and button_w >= max(100, int(round(width * 0.055)))
            and button_h >= max(20, int(round(height * 0.022)))
            and center_y >= height * 0.48
        )
        # The replay button may be displayed without the original Game Over
        # title (for example after a new record). In recovery mode accept one
        # large, stable, lower-screen blue button even when OCR is unavailable.
        strong_replay_button = (
            button_w >= max(130, int(round(width * 0.080)))
            and button_h >= max(22, int(round(height * 0.024)))
            and center_y >= height * 0.52
            and area >= 0.45 * button_w * button_h
        )
        if not (
            title_match or button_only_fallback or strong_replay_button
            or game_over_text_match or new_record_match or replay_text_match
        ):
            continue

        terminal_label = (
            "new_record" if new_record_match else
            "game_over" if (title_match or game_over_text_match) else
            "replay_button" if replay_text_match else
            "button_only"
        )
        candidates.append({
            "x": x, "y": y, "width": button_w, "height": button_h,
            "center_x": int(round(center_x)), "center_y": int(round(center_y)),
            "title_score": float(title_score),
            "title_x": int(title_x), "title_y": int(title_y),
            "fallback": bool(button_only_fallback or strong_replay_button),
            "terminal_label": terminal_label,
            "ocr_text": screen_text[:500],
        })

    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            not item["fallback"], item["title_score"], item["width"] * item["height"]
        ),
        reverse=True,
    )
    return candidates[0]

def wait_for_game_over_screen(source, timeout: float = 5.0,
                             stable_frames: int = 3,
                             report_timeout: bool = True) -> tuple[np.ndarray, dict] | None:
    '''Wait for a stable Game Over / New Record / replay-button screen.

    A normal delayed spawn is not treated as an end screen: the button geometry
    must remain in the same place across multiple fresh frames.
    '''
    deadline = time.monotonic() + max(0.2, float(timeout))
    stable = 0
    previous_box = None
    last_reason = "кнопка «Ещё раз» не найдена"
    while time.monotonic() < deadline:
        try:
            frame = grab_frame(source, fresh=True, timeout=0.8)
        except Exception as exc:
            last_reason = f"ошибка захвата: {exc}"
            time.sleep(0.04)
            continue
        try:
            found = detect_game_over_button(frame)
        except Exception as exc:
            last_reason = f"ошибка распознавания кнопки: {exc}"
            stable = 0
            previous_box = None
            time.sleep(0.03)
            continue
        if found is None:
            stable = 0
            previous_box = None
            last_reason = "не подтверждены одновременно надпись Game Over и кнопка повторного старта"
        else:
            box = (found["x"], found["y"], found["width"], found["height"])
            if previous_box is not None:
                tolerance = max(3, int(found["width"] * 0.04))
                if all(abs(a - b) <= tolerance for a, b in zip(box, previous_box)):
                    stable += 1
                else:
                    stable = 1
            else:
                stable = 1
            previous_box = box
            if stable >= max(2, int(stable_frames)):
                return frame, found
        time.sleep(0.035)
    if report_timeout:
        print(f"Экран окончания/нового рекорда не подтверждён: {last_reason}.")
    return None


def wait_for_restarted_game(source, config, timeout: float = 12.0,
                            stable_frames: int = 2) -> tuple[np.ndarray, BoardObservation] | None:
    '''Wait for a new active piece over a completely empty locked board.'''
    deadline = time.monotonic() + max(1.0, float(timeout))
    previous = None
    stable = 0
    last_reason = "ожидаю пустое поле и первую фигуру"
    while time.monotonic() < deadline:
        try:
            frame = grab_frame(source, fresh=True, timeout=0.8)
            obs = get_observation(frame, config)
        except Exception as exc:
            last_reason = f"ошибка кадра: {exc}"
            time.sleep(0.04)
            continue

        active = obs.active
        if active is None or obs.locked_board is None:
            last_reason = obs.debug_message
            previous = None
            stable = 0
            time.sleep(0.035)
            continue
        locked = np.asarray(obs.locked_board, dtype=np.uint8)
        if np.count_nonzero(locked) != 0:
            last_reason = f"после перезапуска поле не пустое ({int(np.count_nonzero(locked))} клеток)"
            previous = None
            stable = 0
            time.sleep(0.035)
            continue
        if len(active.cells) < 2:
            last_reason = "первая фигура видна не полностью"
            previous = None
            stable = 0
            time.sleep(0.035)
            continue

        pose = (active.name, int(active.rotation), int(active.x), int(active.y))
        if previous is not None:
            same_piece = pose[0] == previous[0] and pose[1] == previous[1] and pose[2] == previous[2]
            falling_forward = pose[3] >= previous[3]
            if same_piece and falling_forward:
                stable += 1
            else:
                stable = 1
        else:
            stable = 1
        previous = pose
        if stable >= max(2, int(stable_frames)):
            return frame, obs
        time.sleep(0.035)

    print(f"Новая партия после клика не подтверждена: {last_reason}.")
    return None


def restart_game_from_game_over(source, config, controller,
                                timeout: float = 5.0) -> tuple[bool, tuple[np.ndarray, BoardObservation] | None]:
    """Detect Game Over / New Record, click «Ещё раз», retry, and verify reset."""
    state = wait_for_game_over_screen(source, timeout=timeout, stable_frames=3)
    if state is None:
        return False, None

    for attempt in range(2):
        frame, button = state
        fallback_note = " (резервное распознавание)" if button.get("fallback") else ""
        print(f"  Экран завершения/нового рекорда подтверждён: кнопка «Ещё раз» "
              f"x={button['center_x']} y={button['center_y']}; "
              f"метка={button.get('terminal_label', 'game_over')}; "
              f"совпадение надписи={button['title_score']:.2f}"
              f"{fallback_note}; попытка клика {attempt + 1}/2.")
        try:
            client_x, client_y = controller.click_frame_point(
                button["center_x"], button["center_y"],
                frame_width=frame.shape[1], frame_height=frame.shape[0],
            )
            print(f"  Клик по «Ещё раз» отправлен (client x={client_x}, y={client_y}); "
                  "жду сброса поля...")
        except Exception as exc:
            print(f"  Ошибка клика по «Ещё раз»: {type(exc).__name__}: {exc}")
            if attempt == 0:
                state = wait_for_game_over_screen(source, timeout=2.0, stable_frames=2)
                if state is not None:
                    continue
            return False, None

        restarted = wait_for_restarted_game(
            source, config, timeout=7.0 if attempt == 0 else 9.0, stable_frames=2
        )
        if restarted is not None:
            print(f"  Новая партия подтверждена: фигура {restarted[1].active.name}, "
                  f"x={restarted[1].active.x}, y={restarted[1].active.y}; "
                  "продолжаю автоматическую игру.")
            return True, restarted

        if attempt == 0:
            print("  Новая партия пока не подтверждена; проверяю, осталась ли кнопка «Ещё раз».")
            state = wait_for_game_over_screen(source, timeout=2.5, stable_frames=2)
            if state is not None:
                continue

        print("  Кнопка повторного старта исчезла или поле не удалось подтвердить; "
              "авторестарт не будет считать запуск успешным.")
        return True, None
    return True, None

def _urgent_control_mode(current: ActivePiece, gravity_rate: float) -> bool:
    """Switch to low-latency key timings as soon as gravity becomes material."""
    return current.y >= 1 or gravity_rate >= 3.0


def _high_gravity_mode(current: ActivePiece, gravity_rate: float) -> bool:
    """Use the short closed-loop cadence once a piece is falling at a meaningful rate."""
    return float(gravity_rate) >= 4.0 or int(current.y) >= 2


def _update_gravity_rate(previous: float, vertical_drift: int, elapsed: float) -> float:
    """Smooth a per-piece gravity estimate without freezing an old high value."""
    previous = max(0.0, float(previous))
    elapsed = max(0.008, float(elapsed))
    if vertical_drift > 0:
        observed = min(60.0, float(vertical_drift) / elapsed)
        if previous <= 0.0:
            return observed
        return min(60.0, 0.65 * previous + 0.35 * observed)
    # No vertical movement in one short sample is very weak evidence at high
    # levels: the discrete gravity tick may simply not have fired between frames.
    # Decay slowly so a few no-fall observations do not switch off the pre-rotate
    # safety path on a level whose gravity is still fast.
    return previous * 0.995


def _horizontal_step_seconds(controller, urgent: bool, correction: bool = False,
                              high_gravity: bool = False, final_retry: bool = False) -> float:
    """Estimate actual A/D timings, including the bounded final recovery pulse.

    Normal batches use 22-24 ms pulses, turbo batches 27-30 ms, ordinary
    corrections 30-35 ms, and the final one-cell probe 50-55 ms. Reachability
    must budget these actual durations before an input is sent.
    """
    if hasattr(controller, "user32"):
        if final_retry:
            hold = min(max(float(getattr(controller, "move_hold_seconds", 0.018)), 0.050), 0.055)
            gap = min(max(float(getattr(controller, "move_gap_seconds", 0.003)), 0.010), 0.014)
        elif correction:
            hold = min(max(float(getattr(controller, "move_hold_seconds", 0.018)), 0.030), 0.035)
            gap = min(max(float(getattr(controller, "move_gap_seconds", 0.003)), 0.005), 0.008)
        elif high_gravity:
            hold = min(max(float(getattr(controller, "move_hold_seconds", 0.018)), 0.027), 0.030)
            gap = min(max(float(getattr(controller, "move_gap_seconds", 0.003)), 0.002), 0.003)
        else:
            hold = min(max(float(getattr(controller, "move_hold_seconds", 0.018)), 0.022), 0.024)
            gap = min(max(float(getattr(controller, "move_gap_seconds", 0.003)), 0.001), 0.002)
        return max(0.005, hold + gap + 0.001)
    hold = float(getattr(controller, "hold_seconds", 0.055))
    gap = float(getattr(controller, "gap_seconds", 0.12))
    return max(0.035, hold + gap + 0.020)


def _horizontal_step_budget(locked_board, current: ActivePiece,
                            gravity_rate: float, step_seconds: float,
                            capture_latency: float = 0.040) -> int | None:
    """Maximum horizontal cells the piece can still travel before it lands.

    This is a strategy constraint, not a trigger to dump from an arbitrary
    column. The reachable-move planner uses it to select the best placement
    that is still physically achievable from the current observed pose.
    """
    if gravity_rate < 3.0:
        return None
    outcome = drop_and_lock(
        locked_board, current.name, current.x, current.rotation,
        start_y=current.y,
    )
    if outcome is None:
        return 0
    remaining_drop = max(0, int(outcome[2]))
    if remaining_drop == 0:
        return 0
    time_to_land = remaining_drop / max(1.0, float(gravity_rate))
    # capture_latency_estimate measures the whole closed-loop confirmation
    # (sometimes several frames), not just the next WGC frame. Charging that
    # entire value before movement made the planner report zero reachable
    # columns at level 11 even though a compact A/D batch still fit.
    capture_allowance = min(
        max(0.012, float(capture_latency)),
        0.055 if gravity_rate >= 6.0 else 0.085,
    )
    usable_time = max(0.0, time_to_land - capture_allowance - 0.012)
    return max(0, int(usable_time / max(0.005, step_seconds)))


def _piece_center(name: str, rotation: int, x: int, y: int) -> tuple[float, float]:
    shape = ROTATIONS[name][rotation]
    return (
        float(np.mean([x + dx for dx, _ in shape])),
        float(np.mean([y + dy for _, dy in shape])),
    )


def _rotation_extras_form_coherent_trail(
    extras: set[tuple[int, int]],
    visible_cells: set[tuple[int, int]],
    sweep_masks: list[set[tuple[int, int]]],
    max_masks: int = 5,
) -> bool:
    """Accept a large rotation trail only when it is coverable by actual piece masks.

    A WGC frame may contain several intermediate render poses from a rapid W
    burst. Large trails are accepted only when every extra cell belongs to a
    complete (or top/bottom-clipped) tetromino mask in the narrow rotation
    corridor, and at most five such masks cover all extras.
    """
    remaining = frozenset(extras)
    if not remaining:
        return True

    unique_masks = {
        frozenset(mask)
        for mask in sweep_masks
        if 2 <= len(mask) <= 4
        and set(mask).issubset(visible_cells)
        and bool(set(mask).intersection(remaining))
    }
    by_cell = {
        cell: tuple(mask for mask in unique_masks if cell in mask)
        for cell in remaining
    }
    if any(not masks for masks in by_cell.values()):
        return False

    def can_cover(todo: frozenset[tuple[int, int]], slots: int) -> bool:
        if not todo:
            return True
        if slots <= 0:
            return False
        cell = min(
            todo,
            key=lambda item: sum(
                1 for mask in by_cell[item] if mask.intersection(todo)
            ),
        )
        options = sorted(
            (mask for mask in by_cell[cell] if mask.intersection(todo)),
            key=lambda mask: len(mask.intersection(todo)),
            reverse=True,
        )
        for mask in options:
            newly_covered = todo.intersection(mask)
            if newly_covered and can_cover(frozenset(todo.difference(newly_covered)), slots - 1):
                return True
        return False

    return can_cover(remaining, max(1, int(max_masks)))


def _track_active_from_locked_board(occupied: np.ndarray, colors: np.ndarray,
                                    reference: ActivePiece, expected_board,
                                    expected_x: int | None = None,
                                    expected_rotation: int | None = None,
                                    max_y_drift: float = 15.0):
    """Track the active piece as an occupancy delta over the locked board.

    During a fast W rotation some clients briefly render both the old and new
    tetromino masks.  If that happens, accept the new mask only when every
    extra occupied cell is part of the immediately previous active pose and
    removing both masks reproduces the locked board *exactly*.  This avoids
    mistaking unrelated stack pixels for rotation animation.
    """
    locked = np.asarray(expected_board, dtype=np.uint8)
    if locked.shape != occupied.shape:
        return None, "размер закреплённого поля не совпадает с текущим кадром", set()
    locked_mask = locked.astype(bool)

    missing_locked = np.argwhere(locked_mask & ~occupied)
    if len(missing_locked):
        row, col = (int(v) for v in missing_locked[0])
        return None, f"закреплённое поле изменилось: исчезла клетка x={col}, y={row}", set()

    active_mask = occupied & ~locked_mask
    ys, xs = np.where(active_mask)
    visible_cells = {(int(x), int(y)) for x, y in zip(xs, ys)}
    visible_count = len(visible_cells)
    # A rapid multi-turn W burst can leave several intermediate masks in one
    # WGC frame. Rotation verification may inspect up to 20 cells, but any
    # trail larger than eight extras must be coverable by a small number of
    # actual tetromino masks in the narrow swept corridor. Ordinary tracking
    # remains capped at eight cells.
    max_visible_cells = 20 if expected_rotation is not None else 8
    if not 2 <= visible_count <= max_visible_cells:
        limit_note = (
            "до 20 при геометрически подтверждённом следе поворота"
            if expected_rotation is not None
            else "до 8 только при подтверждённом следе поворота"
        )
        return None, (
            f"вне известного поля найдено {visible_count} клеток; "
            f"ожидались 2-4 клетки ({limit_note})"
        ), set()

    old_pose_cells = {
        (reference.x + dx, reference.y + dy)
        for dx, dy in ROTATIONS[reference.name][reference.rotation]
        if 0 <= reference.x + dx < WIDTH and 0 <= reference.y + dy < HEIGHT
    }
    anchor_x = reference.x if expected_x is None else int(expected_x)
    ref_cx, ref_cy = _piece_center(
        reference.name, reference.rotation, anchor_x, reference.y
    )

    # Build a narrow mask of cells that could belong to the same tetromino's
    # intermediate rotation frames. Normalized rotation masks can shift their
    # integer anchor by half a cell around the game pivot; allow only anchors
    # whose piece centre remains close to the observed reference centre.
    # This is not a general "ignore extra pixels" rule: every extra cell must
    # fit one of these masks, and removing active + trace cells must reproduce
    # the locked board exactly.
    rotation_sweep_cells = set(old_pose_cells)
    rotation_sweep_masks = [set(old_pose_cells)] if len(old_pose_cells) >= 2 else []
    if expected_rotation is not None:
        for sweep_rotation, sweep_shape in enumerate(ROTATIONS[reference.name]):
            shape_cx = float(np.mean([dx for dx, _ in sweep_shape]))
            shape_cy = float(np.mean([dy for _, dy in sweep_shape]))
            ideal_x = ref_cx - shape_cx
            ideal_y = ref_cy - shape_cy
            # Gravity keeps moving the piece while queued W messages and
            # fresh WGC frames are being processed. A stale intermediate mask
            # can therefore be several rows below the original reference pose.
            # Sweep down the bounded fall corridor, but keep the horizontal
            # pivot tightly anchored and cap the number of ghost cells below.
            sweep_y_min = int(np.floor(ideal_y - 2.5)) - 1
            sweep_y_max = int(np.ceil(ideal_y + float(max_y_drift))) + 1
            for sweep_x in range(int(np.floor(ideal_x)) - 1,
                                 int(np.ceil(ideal_x)) + 2):
                for sweep_y in range(sweep_y_min, sweep_y_max + 1):
                    sweep_cx, sweep_cy = _piece_center(
                        reference.name, sweep_rotation, sweep_x, sweep_y
                    )
                    vertical_drift = sweep_cy - ref_cy
                    if (abs(sweep_cx - ref_cx) > 0.75
                            or vertical_drift < -2.5
                            or vertical_drift > float(max_y_drift)):
                        continue
                    sweep_mask = {
                        (sweep_x + dx, sweep_y + dy)
                        for dx, dy in sweep_shape
                        if 0 <= sweep_x + dx < WIDTH and 0 <= sweep_y + dy < HEIGHT
                    }
                    if len(sweep_mask) >= 2:
                        rotation_sweep_masks.append(sweep_mask)
                        rotation_sweep_cells.update(sweep_mask)
    possibilities = []
    for rotation, shape in enumerate(ROTATIONS[reference.name]):
        if expected_rotation is not None and rotation != int(expected_rotation):
            continue
        shape_width = max(x for x, _ in shape) + 1
        shape_height = max(y for _, y in shape) + 1
        for x0 in range(0, WIDTH - shape_width + 1):
            for y0 in range(-3, HEIGHT - shape_height + 1):
                visible = {
                    (x0 + dx, y0 + dy)
                    for dx, dy in shape
                    if 0 <= y0 + dy < HEIGHT
                }
                if not 2 <= len(visible) <= 4 or not visible.issubset(visible_cells):
                    continue

                extras = visible_cells - visible
                if extras:
                    # Extra cells are tolerated only as stale frames of this
                    # same piece during a rotation burst. The narrow swept-mask
                    # test above and exact locked-board reconstruction are both
                    # mandatory; arbitrary extra components are never removed.
                    if len(extras) > 16 or not extras.issubset(rotation_sweep_cells):
                        continue
                    if (len(extras) > 8
                            and not _rotation_extras_form_coherent_trail(
                                extras, visible_cells, rotation_sweep_masks,
                                max_masks=5,
                            )):
                        continue
                # The candidate active mask plus optional rotation-trail cells
                # must leave exactly the unchanged locked board.
                residual = occupied.copy()
                for col, row in visible | extras:
                    residual[row, col] = False
                if not np.array_equal(residual, locked_mask):
                    continue

                cx, cy = _piece_center(reference.name, rotation, x0, y0)
                dx_center = abs(cx - ref_cx)
                dy_center = cy - ref_cy
                if dx_center > 7.0 or dy_center < -2.5 or dy_center > max_y_drift:
                    continue

                rot_steps = min(
                    (rotation - reference.rotation) % len(ROTATIONS[reference.name]),
                    (reference.rotation - rotation) % len(ROTATIONS[reference.name]),
                )
                score = (1.8 * dx_center + 0.30 * max(0.0, dy_center)
                         + 1.2 * max(0.0, -dy_center) + 0.08 * rot_steps
                         + 0.01 * len(extras))
                rgb = np.mean([colors[y, x] for x, y in visible], axis=0)
                active = ActivePiece(
                    name=reference.name,
                    rotation=rotation,
                    x=x0,
                    y=y0,
                    cells=tuple(sorted(visible, key=lambda p: (p[1], p[0]))),
                    rgb=tuple(int(v) for v in rgb),
                )
                possibilities.append((score, active, extras))

    if not possibilities:
        return None, (
            f"клетки над закреплённым полем не совпали с {reference.name}; "
            f"видимо {visible_count}/4"
        ), set()

    possibilities.sort(key=lambda item: item[0])
    if len(possibilities) > 1 and abs(possibilities[1][0] - possibilities[0][0]) < 0.08:
        return None, "неоднозначная позиция активной фигуры относительно закреплённого поля", set()

    _, active, ghost_cells = possibilities[0]
    ghost_note = f"; очищен след поворота {len(ghost_cells)} кл." if ghost_cells else ""
    return active, (
        f"delta-track={active.name} rot={active.rotation} x={active.x} "
        f"y={active.y}; visible={len(active.cells)}/4{ghost_note}"
    ), ghost_cells


def get_observation(frame: np.ndarray, config: dict, reference=None,
                    expected_x: int | None = None, expected_board=None,
                    expected_rotation: int | None = None,
                    max_y_drift: float = 15.0) -> BoardObservation:
    obs = observe_frame(
        frame, config["board_roi"], config.get("preview_roi"),
        reference=reference, expected_x=expected_x
    )
    if reference is not None and expected_board is not None:
        # Preserve the independent colour-component detector result before the
        # delta tracker replaces it.  On some WGC frames the delta tracker can
        # fail to reconstruct a perfectly valid tetromino (usually during a
        # fast fall / partial render), even though the component detector has
        # found the full piece and removing it leaves the locked board exactly
        # unchanged.  In that narrow case the component result is a safe
        # fallback: require the same piece, the requested rotation, four
        # in-bounds cells, matching colour, and an exact locked-board match.
        component_active = obs.active
        component_locked = obs.locked_board

        active, message, rotation_ghosts = _track_active_from_locked_board(
            obs.occupied, obs.colors, reference, expected_board,
            expected_x=expected_x, expected_rotation=expected_rotation,
            max_y_drift=max_y_drift,
        )

        if active is None and component_active is not None and component_locked is not None:
            expected_arr = np.asarray(expected_board, dtype=np.uint8)
            component_arr = np.asarray(component_locked, dtype=np.uint8)
            cells = tuple(component_active.cells)
            cells_set = set(cells)
            expected_cells = {
                (component_active.x + dx, component_active.y + dy)
                for dx, dy in ROTATIONS[component_active.name][component_active.rotation]
            } if component_active.name in ROTATIONS else set()
            color_distance = float(np.linalg.norm(
                np.asarray(component_active.rgb, dtype=float)
                - np.asarray(reference.rgb, dtype=float)
            ))
            component_is_safe = (
                component_active.name == reference.name
                and (expected_rotation is None
                     or component_active.rotation == int(expected_rotation))
                and len(cells) == 4
                and len(cells_set) == 4
                and cells_set == expected_cells
                and all(0 <= col < WIDTH and 0 <= row < HEIGHT for col, row in cells_set)
                and color_distance <= 95.0
                and expected_arr.shape == obs.occupied.shape
                and component_arr.shape == expected_arr.shape
                and np.array_equal(component_arr, expected_arr)
            )
            if component_is_safe:
                active = component_active
                rotation_ghosts = set()
                message = (
                    f"component-fallback={active.name} rot={active.rotation} "
                    f"x={active.x} y={active.y}; visible=4/4; locked-board-exact-match"
                )

        # Last-resort recovery for a transiently bad reference match. Re-run
        # the colour-component detector without a pose anchor, then accept the
        # result only if it is the same full tetromino in the expected
        # orientation, remains close to the observed trajectory, and removing
        # it reproduces the locked board byte-for-byte. This specifically
        # handles batches where the piece travelled several columns before
        # the next WGC frame; it does not relax the board-integrity check.
        if active is None:
            independent = observe_frame(
                frame, config["board_roi"], config.get("preview_roi")
            )
            independent_active = independent.active
            independent_locked = independent.locked_board
            if independent_active is not None and independent_locked is not None:
                expected_arr = np.asarray(expected_board, dtype=np.uint8)
                independent_arr = np.asarray(independent_locked, dtype=np.uint8)
                independent_cells = tuple(independent_active.cells)
                independent_set = set(independent_cells)
                independent_shape = ROTATIONS.get(independent_active.name, ())
                exact_cells = {
                    (independent_active.x + dx, independent_active.y + dy)
                    for dx, dy in independent_shape[independent_active.rotation]
                } if independent_shape else set()
                color_distance = float(np.linalg.norm(
                    np.asarray(independent_active.rgb, dtype=float)
                    - np.asarray(reference.rgb, dtype=float)
                ))
                anchor_x = reference.x if expected_x is None else int(expected_x)
                ref_cx, ref_cy = _piece_center(
                    reference.name, reference.rotation, anchor_x, reference.y
                )
                candidate_cx, candidate_cy = _piece_center(
                    independent_active.name, independent_active.rotation,
                    independent_active.x, independent_active.y
                )
                dx_center = abs(candidate_cx - ref_cx)
                dy_center = candidate_cy - ref_cy
                independent_is_safe = (
                    independent_active.name == reference.name
                    and (expected_rotation is None
                         or independent_active.rotation == int(expected_rotation))
                    and len(independent_cells) == 4
                    and len(independent_set) == 4
                    and independent_set == exact_cells
                    and all(0 <= col < WIDTH and 0 <= row < HEIGHT
                            for col, row in independent_set)
                    and color_distance <= 95.0
                    and dx_center <= 7.0
                    and -2.5 <= dy_center <= float(max_y_drift)
                    and expected_arr.shape == obs.occupied.shape
                    and independent_arr.shape == expected_arr.shape
                    and np.array_equal(independent_arr, expected_arr)
                )
                if independent_is_safe:
                    active = independent_active
                    component_locked = independent_locked
                    rotation_ghosts = set()
                    message = (
                        f"independent-fallback={active.name} rot={active.rotation} "
                        f"x={active.x} y={active.y}; visible=4/4; "
                        "locked-board-exact-match"
                    )

        obs.active = active
        obs.debug_message = message
        if active is None:
            obs.locked_board = None
        elif message.startswith(("component-fallback=", "independent-fallback=")):
            # The independent detector already removed these four cells, and
            # its locked board was verified byte-for-byte against expected.
            obs.locked_board = component_locked
        else:
            locked_now = obs.occupied.astype(np.uint8)
            for col, row in set(active.cells) | set(rotation_ghosts):
                locked_now[row, col] = 0
            obs.locked_board = locked_now.tolist()
    return obs


def _rotation_trail_matches_previous_pose(candidate, reference, expected_board,
                                            pose_history=None) -> bool:
    """Return True only when every rotation ghost exactly matches a verified prior pose.

    Rendered rotation trails can lag by more than one quarter-turn: a frame may
    still contain the mask from an earlier, already verified intermediate pose.
    Accept only an exact match to one of this same piece's verified poses, with
    at most one gravity row of drift. Arbitrary 2+2 decompositions remain rejected.
    """
    try:
        active = getattr(candidate, "active", None)
        occupied = np.asarray(getattr(candidate, "occupied", None), dtype=np.uint8)
        locked = np.asarray(expected_board, dtype=np.uint8)
        if active is None or occupied.shape != locked.shape or occupied.ndim != 2:
            return False
        observed = {
            (int(col), int(row))
            for row, col in zip(*np.where(occupied.astype(bool) & ~locked.astype(bool)))
        }
        target_cells = set(active.cells)
        if not target_cells or not target_cells.issubset(observed):
            return False
        extras = observed.difference(target_cells)
        if not 1 <= len(extras) <= 2:
            return False

        # The newest verified pose is normally the best match, but older
        # verified poses must also be considered while the game clears stale
        # render masks left by a serialized multi-turn rotation.
        prior_poses = [reference]
        if pose_history is not None:
            prior_poses.extend(list(pose_history))
        seen_poses = set()
        for prior in reversed(prior_poses):
            if prior is None or getattr(prior, "name", None) != active.name:
                continue
            prior_rotation = int(prior.rotation) % len(ROTATIONS[active.name])
            pose_key = (
                int(prior.x), int(prior.y), prior_rotation
            )
            if pose_key in seen_poses:
                continue
            seen_poses.add(pose_key)
            # Gravity may tick between the verified pose and this frame.
            for vertical_shift in (0, 1):
                previous_cells = {
                    (int(prior.x) + int(dx),
                     int(prior.y) + int(dy) + vertical_shift)
                    for dx, dy in ROTATIONS[active.name][prior_rotation]
                    if 0 <= int(prior.x) + int(dx) < WIDTH
                    and 0 <= int(prior.y) + int(dy) + vertical_shift < HEIGHT
                }
                previous_only = previous_cells.difference(target_cells)
                if previous_only and extras == previous_only:
                    return True
        return False
    except Exception:
        return False


def _wait_for_rotation_target(source, config, reference, expected_board,
                              target_rotation: int, max_frames: int = 6,
                              stable_frames: int = 2,
                              max_y_drift: float = 22.0,
                              require_clean_rotation_frame: bool = False,
                              diagnostic_trace: dict | None = None,
                              diagnostic_context: dict | None = None,
                              pose_history=None):
    """Confirm a W turn from fresh frames while distinguishing exact prior-pose trails."""
    last_matching = None
    last_debug = "нет свежего кадра"
    stable_pose = None
    stable_count = 0
    expected_arr = np.asarray(expected_board, dtype=np.uint8)
    wait_started = time.monotonic()
    base_frame_limit = max(2, int(max_frames))
    extra_confirmation_frames = 2

    for frame_index in range(base_frame_limit + extra_confirmation_frames):
        frame = grab_frame(source, fresh=True, timeout=0.8)
        # Prefer the orientation we explicitly asked the game to reach.
        # Without this constraint, a partially clipped S/Z/T piece can match
        # both its old and new masks; the generic tracker then favours the old
        # orientation because it is spatially closer to the previous frame.
        candidate = get_observation(
            frame, config, reference=reference, expected_x=reference.x,
            expected_board=expected_board, expected_rotation=target_rotation,
            max_y_drift=max_y_drift
        )
        if (candidate.active is None or candidate.active.name != reference.name
                or candidate.active.rotation != target_rotation):
            target_debug = candidate.debug_message
            # If the requested orientation is not visible, run the unrestricted
            # tracker once to determine whether the old orientation is still
            # present. This distinguishes a dropped key from a successful turn
            # whose target mask is temporarily clipped/ambiguous.
            fallback = get_observation(
                frame, config, reference=reference, expected_x=reference.x,
                expected_board=expected_board, expected_rotation=None,
                max_y_drift=max_y_drift
            )
            candidate = fallback
            if candidate.active is None:
                last_debug = (
                    f"целевая rot={target_rotation}: {target_debug}; "
                    f"общий трекер: {candidate.debug_message}"
                )
            else:
                last_debug = candidate.debug_message
        else:
            last_debug = candidate.debug_message

        has_rotation_trail = "очищен след поворота" in candidate.debug_message
        trail_match = re.search(
            r"очищен след поворота\s+(\d+)\s+кл\.", candidate.debug_message
        )
        trail_cells = int(trail_match.group(1)) if trail_match else 0
        previous_pose_trail = bool(
            candidate.active is not None
            and int(candidate.active.y) < 0
            and len(candidate.active.cells) in (2, 3)
            and _rotation_trail_matches_previous_pose(
                candidate, reference, expected_arr, pose_history=pose_history
            )
        )
        if diagnostic_trace is not None:
            sample = dict(diagnostic_context or {})
            sample.update({
                "frame_index": frame_index + 1,
                "elapsed_ms": round((time.monotonic() - wait_started) * 1000.0, 1),
                "recognized": bool(
                    candidate.active is not None
                    and candidate.active.name == reference.name
                ),
                "requested_rotation": int(target_rotation),
                "trail_cells": int(trail_cells),
                "previous_pose_trail_exact": bool(previous_pose_trail),
                "debug": str(candidate.debug_message)[:300],
            })
            if candidate.active is not None:
                sample.update({
                    "piece": candidate.active.name,
                    "x": int(candidate.active.x),
                    "y": int(candidate.active.y),
                    "rotation": int(candidate.active.rotation),
                    "visible_cells": len(candidate.active.cells),
                })
            if candidate.locked_board is not None:
                observed_board = np.asarray(candidate.locked_board, dtype=np.uint8)
                sample["locked_board_same"] = bool(
                    observed_board.shape == expected_arr.shape
                    and np.array_equal(observed_board, expected_arr)
                )
            samples = diagnostic_trace.setdefault("samples", [])
            samples.append(sample)
            if len(samples) > 160:
                del samples[:-160]
            frame_samples = diagnostic_trace.setdefault("_frames", [])
            trace_frame = frame
            if frame.ndim == 3 and frame.shape[1] > 640:
                trace_width = 640
                trace_height = max(1, int(round(frame.shape[0] * trace_width / frame.shape[1])))
                trace_frame = cv2.resize(
                    frame, (trace_width, trace_height), interpolation=cv2.INTER_AREA
                )
            metadata = dict(sample)
            frame_samples.append((metadata, trace_frame.copy()))
            if len(frame_samples) > 12:
                del frame_samples[:-12]

        if candidate.active is None or candidate.active.name != reference.name:
            stable_pose = None
            stable_count = 0
            continue

        last_matching = (frame, candidate)
        if candidate.active.rotation == target_rotation:
            if (require_clean_rotation_frame and has_rotation_trail
                    and not previous_pose_trail):
                # Do not accept arbitrary 2+2 decompositions. A clipped target
                # is accepted only when the residuals are exactly the previous
                # orientation's visible cells; otherwise wait for a clean frame.
                stable_pose = None
                stable_count = 0
                last_debug = (
                    f"{candidate.debug_message}; след не совпал с предыдущей позой, "
                    "ожидание чистого/геометрически однозначного кадра"
                )
                continue

            visible_signature = tuple(sorted(candidate.active.cells))
            if previous_pose_trail:
                trail_signature = tuple(sorted(
                    {
                        (int(col), int(row))
                        for row, col in zip(
                            *np.where(
                                np.asarray(candidate.occupied, dtype=np.uint8).astype(bool)
                                & ~expected_arr.astype(bool)
                            )
                        )
                    }.difference(set(candidate.active.cells))
                ))
            else:
                trail_signature = ()
            pose = (
                int(candidate.active.x), int(candidate.active.y),
                int(candidate.active.rotation), visible_signature, trail_signature,
            )
            if pose == stable_pose:
                stable_count += 1
            else:
                stable_pose = pose
                stable_count = 1

            required_stable_frames = (
                max(2, int(stable_frames))
                if previous_pose_trail else max(1, int(stable_frames))
            )
            if stable_count >= required_stable_frames:
                return frame, candidate, True, last_debug
        else:
            stable_pose = None
            stable_count = 0

        # If a fully visible, clean target pose first appears on the final
        # allotted frame, do not stop one frame before it can be confirmed.
        # The same bounded extension applies to a trail exactly explained by
        # one of this piece's previously verified poses.
        if frame_index + 1 >= base_frame_limit:
            active_now = candidate.active
            locked_now = getattr(candidate, "locked_board", None)
            locked_matches = False
            if locked_now is not None:
                locked_array = np.asarray(locked_now, dtype=np.uint8)
                locked_matches = (
                    locked_array.shape == expected_arr.shape
                    and np.array_equal(locked_array, expected_arr)
                )
            required_for_extension = (
                max(2, int(stable_frames))
                if previous_pose_trail else max(1, int(stable_frames))
            )
            clean_full_pose = (
                active_now is not None
                and active_now.rotation == target_rotation
                and len(active_now.cells) == 4
                and not has_rotation_trail
                and locked_matches
            )
            exact_historical_trail = (
                active_now is not None
                and active_now.rotation == target_rotation
                and previous_pose_trail
                and locked_matches
            )
            may_extend = (
                stable_count >= 1
                and stable_count < required_for_extension
                and (clean_full_pose or exact_historical_trail)
            )
            if not may_extend:
                break

    if last_matching is not None:
        frame, candidate = last_matching
        return frame, candidate, False, last_debug
    return None, None, False, last_debug


def rotate_until_target(controller, source, config, current,
                        target_rotation: int, max_turns: int, expected_board,
                        urgent: bool = False, high_gravity: bool = False,
                        diagnostics_path=None, move_number: int | None = None):
    """Rotate with bounded escalating pulses and verify the actual pose.

    A/D and W input messages can be dropped by the game when the pulse is too
    short. Recompute from the observed orientation after every batch; if W did
    not register, retry with longer isolated pulses instead of assuming success.
    """
    set_high_gravity = getattr(controller, "set_high_gravity_mode", None)
    if callable(set_high_gravity):
        set_high_gravity(high_gravity)

    latest_observation = None
    no_progress_retries = 0
    max_no_progress_retries = 1 if high_gravity else 2
    rotations_count = len(ROTATIONS[current.name])
    rotation_trace = {"attempts": [], "samples": [], "_frames": []}
    verified_pose_history = [current]
    round_number = 0
    # Multi-W PostMessage bursts can leave an ambiguous 2+2 split at the top
    # of the board. Serialize every multi-turn W sequence, not only late-game
    # turns, so each verification is anchored to the immediately previous pose.
    serialized_rotation = bool(
        high_gravity and hasattr(controller, "user32") and int(current.y) >= 4
    )
    max_rounds = max(3, rotations_count + max_no_progress_retries + 1)

    def fail_rotation(error: str):
        if diagnostics_path is not None:
            _append_movement_trace(
                diagnostics_path, rotation_trace, "rotation_verification_failed", {
                    "move_number": int(move_number) if move_number is not None else None,
                    "piece": current.name,
                    "current_rotation": int(current.rotation),
                    "target_rotation": int(target_rotation),
                    "current_x": int(current.x),
                    "current_y": int(current.y),
                    "gravity_rate_mode_high": bool(high_gravity),
                    "reason": str(error),
                    "locked_board_rows": _diagnostic_board_rows(expected_board),
                },
            )
        return None, latest_observation, error

    for _ in range(max_rounds):
        if current.rotation == target_rotation:
            return current, latest_observation, None

        previous_rotation = current.rotation
        turns_needed = (int(target_rotation) - int(current.rotation)) % rotations_count
        if hasattr(controller, "user32") and turns_needed > 1:
            serialized_rotation = True
        turns_to_send = 1 if serialized_rotation else turns_needed
        verification_rotation = (
            (previous_rotation + turns_to_send) % rotations_count
            if serialized_rotation else int(target_rotation)
        )

        round_number += 1
        rotation_trace["attempts"].append({
            "attempt": int(round_number),
            "from_rotation": int(previous_rotation),
            "target_rotation": int(target_rotation),
            "verification_rotation": int(verification_rotation),
            "turns_needed": int(turns_needed),
            "turns_sent": int(turns_to_send),
            "start_x": int(current.x),
            "start_y": int(current.y),
            "high_gravity": bool(high_gravity),
            "retry_number": int(no_progress_retries),
        })

        if no_progress_retries == 0:
            if serialized_rotation:
                print(
                    f"  Поворот W по одному шагу: rot={previous_rotation} -> "
                    f"rot={verification_rotation} (цель rot={target_rotation})"
                )
            else:
                print(f"  Быстрый пакет W: {turns_needed} поворот(а/ов) до rot={target_rotation}")
            burst_tap = getattr(controller, "tap_rotation_burst", None)
            if burst_tap is None:
                burst_tap = getattr(controller, "tap_fast", controller.tap)
                for _turn in range(turns_to_send):
                    burst_tap("w")
            else:
                for _turn in range(turns_to_send):
                    burst_tap("w", urgent=urgent or current.y >= 2)
        elif no_progress_retries == 1:
            print("  Повтор W с увеличенной выдержкой 60 мс")
            retry_tap = getattr(controller, "tap_rotation_retry", controller.tap)
            retry_tap("w")
        else:
            print("  Последняя проверочная попытка W с выдержкой 80 мс")
            final_tap = getattr(
                controller, "tap_rotation_final",
                getattr(controller, "tap_rotation_retry", controller.tap),
            )
            final_tap("w")

        # A multi-W batch can pass through the requested orientation before
        # the final queued key has been fully reflected by the WGC frame stream.
        # Require two consecutive target-orientation frames before horizontal
        # movement starts; a single-W step remains on the low-latency path.
        batch_needs_settle = turns_to_send > 1
        # PostMessage frames can briefly retain the previous render mask even
        # after the target orientation is detected. Require that trail to clear
        # before any A/D, for both single-W and multi-W turns.
        rotation_requires_clean_frame = bool(
            batch_needs_settle or hasattr(controller, "user32")
        )
        frame, checked, confirmed, detail = _wait_for_rotation_target(
            source, config, current, expected_board, verification_rotation,
            max_frames=(
                8 if rotation_requires_clean_frame and (urgent or current.y >= 2)
                else 6 if rotation_requires_clean_frame
                else 3 if (urgent or current.y >= 2)
                else 6
            ),
            stable_frames=(
                2 if rotation_requires_clean_frame
                else 1 if (urgent or current.y >= 2)
                else 2
            ),
            max_y_drift=22.0,
            require_clean_rotation_frame=rotation_requires_clean_frame,
            diagnostic_trace=rotation_trace,
            diagnostic_context={
                "turn": int(move_number) if move_number is not None else None,
                "attempt": int(round_number),
                "phase": "primary",
                "piece": current.name,
                "start_x": int(current.x),
                "start_y": int(current.y),
                "from_rotation": int(previous_rotation),
            },
            pose_history=verified_pose_history,
        )
        if confirmed and checked is not None and checked.active is not None:
            current = checked.active
            latest_observation = checked
            if current.rotation == target_rotation:
                print(f"  Поворот подтверждён: rot={current.rotation}, x={current.x}, y={current.y}; {detail}")
                return current, latest_observation, None
            if serialized_rotation:
                verified_pose_history.append(current)
                print(
                    f"  Промежуточный поворот подтверждён: rot={current.rotation}, "
                    f"x={current.x}, y={current.y}; продолжаю после проверки кадра."
                )
                no_progress_retries = 0
                continue

        if checked is None or checked.active is None or checked.active.name != current.name:
            return fail_rotation(
                f"после W не подтверждена фигура над закреплённым полем ({detail})"
            )

        current = checked.active
        latest_observation = checked
        if current.rotation == target_rotation:
            return fail_rotation(
                f"ориентация {target_rotation} обнаружена, но не подтверждена устойчивыми кадрами; "
                f"сброс запрещён ({detail})"
            )

        if current.rotation == previous_rotation:
            # On a server/client lag spike, the first W can be processed after
            # the short confirmation window. Give that already-sent input one
            # more passive observation window before posting another W; this
            # avoids stacking delayed rotations and accidentally over-rotating.
            lag_frames = (3 if high_gravity else 8) if hasattr(controller, "user32") else 8
            late_frame, late_checked, late_confirmed, late_detail = _wait_for_rotation_target(
                source, config, current, expected_board, verification_rotation,
                max_frames=lag_frames, stable_frames=1, max_y_drift=22.0,
                require_clean_rotation_frame=hasattr(controller, "user32"),
                diagnostic_trace=rotation_trace,
                diagnostic_context={
                    "turn": int(move_number) if move_number is not None else None,
                    "attempt": int(round_number),
                    "phase": "late_passive",
                    "piece": current.name,
                    "start_x": int(current.x),
                    "start_y": int(current.y),
                    "from_rotation": int(previous_rotation),
                },
                pose_history=verified_pose_history,
            )
            if late_confirmed and late_checked is not None and late_checked.active is not None:
                current = late_checked.active
                latest_observation = late_checked
                if current.rotation == target_rotation:
                    print(f"  Запоздалый W подтверждён без повторного нажатия: "
                          f"rot={current.rotation}, x={current.x}, y={current.y}; {late_detail}")
                    return current, latest_observation, None
                if serialized_rotation:
                    verified_pose_history.append(current)
                    print(
                        f"  Запоздалый шаг W подтверждён без повторного нажатия: "
                        f"rot={current.rotation}, x={current.x}, y={current.y}; "
                        "продолжаю после отдельной проверки."
                    )
                    no_progress_retries = 0
                    continue
            if late_checked is not None and late_checked.active is not None:
                current = late_checked.active
                latest_observation = late_checked
                if current.rotation == target_rotation:
                    return fail_rotation(
                        f"ориентация {target_rotation} появилась после задержки, "
                        f"но не удержалась на проверочном кадре ({late_detail})"
                    )
                if current.rotation != previous_rotation:
                    # A queued/late partial rotation finally appeared. Re-plan
                    # the remaining turns from the newly observed orientation.
                    no_progress_retries = 0
                    continue

            no_progress_retries += 1
            if no_progress_retries > max_no_progress_retries:
                return fail_rotation(
                    "W не изменил ориентацию после трёх попыток с возрастающей выдержкой; "
                    f"клавиша не принята ({detail}; дополнительное ожидание: {late_detail})"
                )
        else:
            # The requested step (or a partial batch in legacy mode) was
            # accepted. Recompute from the observed orientation; serialized
            # high-gravity mode will issue only one new W after this check.
            no_progress_retries = 0

    return fail_rotation(
        f"не удалось получить ориентацию {target_rotation}; "
        f"после пакетных нажатий сейчас {current.rotation}"
    )


def wait_for_active_piece(source, config, timeout: float) -> tuple[np.ndarray, BoardObservation] | None:
    """Wait until a whole four-cell piece (or a safely tracked clipped piece) is visible."""
    deadline = time.time() + timeout
    last_frame = None
    last_obs = None
    while time.time() < deadline:
        try:
            frame = grab_frame(source, fresh=True, timeout=0.8)
        except Exception as exc:
            print(f"Ошибка захвата кадра: {exc}")
            time.sleep(0.015)
            continue
        obs = get_observation(frame, config)
        last_frame, last_obs = frame, obs
        if obs.active is not None and obs.locked_board is not None:
            return frame, obs
        time.sleep(0.015)
    if last_frame is not None and last_obs is not None:
        print(f"Ожидание видимой фигуры завершилось: {last_obs.debug_message}")
    return None


def _recover_spawn_from_board_delta(obs: BoardObservation,
                                   expected_arr: np.ndarray) -> bool:
    """Recover a new piece from the occupancy delta, including top-clipped spawns.

    At high gravity a newly spawned piece can be only 2-3 cells visible above
    row 0. Requiring all four cells makes the detector wait while the piece
    falls, which can consume the whole movement window. Partial recovery is
    accepted only when the visible-cell set maps to one unique tetromino pose
    (or is disambiguated by a confidently recognized preview).
    """
    occupied = np.asarray(obs.occupied, dtype=np.uint8)
    expected = np.asarray(expected_arr, dtype=np.uint8)
    if occupied.shape != expected.shape:
        return False

    missing = (expected != 0) & (occupied == 0)
    if int(np.count_nonzero(missing)) > 2:
        return False
    added = (occupied != 0) & (expected == 0)
    coords = np.argwhere(added)
    if not 2 <= len(coords) <= 4:
        return False

    cells = {(int(col), int(row)) for row, col in coords}
    candidates = []
    for name, rotations in ROTATIONS.items():
        for rotation, shape in enumerate(rotations):
            shape_w = max(x for x, _ in shape) + 1
            shape_h = max(y for _, y in shape) + 1
            for x0 in range(0, WIDTH - shape_w + 1):
                # A high-gravity spawn may already be several rows down by the
                # first usable WGC frame. Recover full four-cell silhouettes down
                # to row 8; partial silhouettes are still accepted only when they
                # are clipped by the top edge (y0 < 0).
                for y0 in range(-shape_h + 1, 9):
                    visible = {
                        (x0 + dx, y0 + dy)
                        for dx, dy in shape
                        if 0 <= y0 + dy < HEIGHT
                    }
                    if visible != cells:
                        continue
                    if len(visible) < 4 and y0 >= 0:
                        continue
                    candidates.append((name, rotation, x0, y0, visible))

    # Do not guess if the partial contour is compatible with multiple pieces.
    if len(candidates) != 1:
        return False

    name, rotation, min_x, min_y, visible_cells = candidates[0]
    rgb = np.mean([obs.colors[row, col] for col, row in visible_cells], axis=0)
    obs.active = ActivePiece(
        name=name,
        rotation=rotation,
        x=min_x,
        y=min_y,
        cells=tuple(sorted(visible_cells, key=lambda cell: (cell[1], cell[0]))),
        rgb=tuple(int(value) for value in rgb),
    )
    locked = occupied.copy()
    for col, row in visible_cells:
        locked[row, col] = 0
    obs.locked_board = locked.tolist()
    completeness = f"{len(visible_cells)}/4"
    obs.debug_message = (
        f"delta-spawn-track={name} rot={rotation} x={min_x} y={min_y}; "
        f"{completeness} visible cells recovered against predicted locked board"
    )
    return True


def _is_new_active_over_expected(active: ActivePiece | None,
                                 expected_board: np.ndarray) -> bool:
    """Reject a locked stack component mistaken for the newly spawned piece.

    A genuine falling piece must occupy cells that were empty in the board
    predicted immediately after the previous hard drop. Its Y coordinate is
    deliberately unrestricted: at high gravity the next random piece may
    already be several rows below its spawn point when WGC supplies a frame.
    """
    if active is None or active.name not in ROTATIONS:
        return False
    cells = tuple(active.cells)
    if not 2 <= len(cells) <= 4:
        return False
    for x, y in cells:
        x, y = int(x), int(y)
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            return False
        if expected_board[y, x] != 0:
            return False
    return True


def _is_plausible_spawn_pose(active: ActivePiece | None) -> bool:
    """Reject an old piece still visible at its previous landing column.

    Cristalix spawns pieces near the horizontal centre (I at x=3; the other
    default-width pieces around x=4). A piece at x=0 or x=7 after Space is
    almost always the just-dropped piece being re-detected, not the next spawn.
    """
    if active is None or active.name not in ROTATIONS:
        return False
    if active.y < -3 or active.y > 8:
        return False
    shape = ROTATIONS[active.name][active.rotation % len(ROTATIONS[active.name])]
    shape_width = max(dx for dx, _ in shape) + 1
    expected_x = (WIDTH - shape_width + 1) // 2
    return abs(int(active.x) - expected_x) <= 1


def wait_for_new_piece(source, config, expected_board, timeout: float,
                       expected_next_piece: str | None = None,
                       previous_locked_board=None,
                       report_timeout: bool = True) -> tuple[np.ndarray, BoardObservation] | None:
    """Confirm a genuinely new spawn, rebasing to the observed board if needed.

    The simulator is a prediction, not the authority. After a hard drop, the
    game may clear rows or resolve the lock in a way that leaves a stable board
    differing from our prediction. A centred new piece plus a stable, unchanged
    observed locked board is sufficient to continue from the real screen state.
    We still reject stale pieces, pieces overlapping the observed stack, and
    transient board frames.
    """
    deadline = time.time() + timeout
    expected_arr = np.asarray(expected_board, dtype=np.uint8)
    last_reason = "нет активной фигуры"
    while time.time() < deadline:
        try:
            frame = grab_frame(source, fresh=True, timeout=0.8)
        except Exception as exc:
            last_reason = f"ошибка захвата: {exc}"
            continue

        obs = get_observation(frame, config)
        if (obs.active is None or obs.locked_board is None
                or not _is_new_active_over_expected(obs.active, expected_arr)):
            _recover_spawn_from_board_delta(obs, expected_arr)

        active = obs.active
        if active is None or obs.locked_board is None:
            last_reason = obs.debug_message
            continue
        observed = np.asarray(obs.locked_board, dtype=np.uint8)
        if not _is_new_active_over_expected(active, observed):
            last_reason = (
                f"кандидат {active.name} x={active.x} y={active.y} пересекается "
                "с фактически распознанным закреплённым полем"
            )
            continue
        if previous_locked_board is not None:
            previous_arr = np.asarray(previous_locked_board, dtype=np.uint8)
            if previous_arr.shape == observed.shape and np.array_equal(previous_arr, observed):
                last_reason = "закреплённое поле не изменилось после Space; новая фиксация не подтверждена"
                continue
        if not _is_plausible_spawn_pose(active):
            last_reason = (
                f"похоже на старую фигуру, а не новый спавн: "
                f"{active.name} x={active.x} y={active.y}"
            )
            continue

        mismatch = int(np.count_nonzero(observed != expected_arr))
        preview_matches = expected_next_piece is None or active.name == expected_next_piece
        full_piece = len(active.cells) == 4

        # Normal path: a complete centred piece and the exact predicted board.
        if mismatch <= 2 and full_piece and preview_matches:
            return frame, obs

        # Exceptional path: the new piece is visible, but preview/board
        # prediction disagrees. Verify it against the *observed* locked board.
        # A static tetromino in the stack can otherwise look like a spawn when
        # the simulated board differs: the first detector removes that shape
        # from the board, then the old verification loop accidentally treats
        # the same static shape as a stable falling piece. When the preview is
        # contradicted, or a board mismatch occurs below the top rows, require
        # actual downward movement across fresh frames before accepting it.
        needs_motion_proof = (
            (mismatch > 2 and int(active.y) >= 2)
            or not preview_matches
        )
        reference_board = observed.copy()
        reference_piece = active
        verified_frame = frame
        verified = obs
        verify_count = 2 if mismatch > 2 or needs_motion_proof else 1
        vertical_motion_observed = False
        stable = True
        for _ in range(verify_count):
            if needs_motion_proof:
                # The gravity step may be slower than a single WGC frame.
                # This delay is used only on the ambiguous/rebased path.
                time.sleep(0.12)
            try:
                verify_frame = grab_frame(source, fresh=True, timeout=0.8)
                candidate = get_observation(
                    verify_frame, config,
                    reference=reference_piece,
                    expected_x=reference_piece.x,
                    expected_board=reference_board,
                    expected_rotation=reference_piece.rotation,
                    max_y_drift=8.0,
                )
            except Exception as exc:
                last_reason = f"не удалось проверить спавн следующим кадром: {exc}"
                stable = False
                break

            if candidate.active is None or candidate.locked_board is None:
                last_reason = candidate.debug_message
                stable = False
                break
            if (candidate.active.name != reference_piece.name
                    or candidate.active.rotation != reference_piece.rotation
                    or int(candidate.active.x) != int(reference_piece.x)
                    or int(candidate.active.y) < int(reference_piece.y)):
                last_reason = "новая фигура изменила X/ориентацию или трек стал немонотонным при проверке"
                stable = False
                break
            if int(candidate.active.y) > int(reference_piece.y):
                vertical_motion_observed = True
            # Check that the active cells are clear relative to the actual
            # observed stack, not the simulator's possibly imperfect board.
            if not _is_new_active_over_expected(candidate.active, reference_board):
                last_reason = "новая фигура пересекается с фактически распознанным закреплённым полем"
                stable = False
                break
            candidate_board = np.asarray(candidate.locked_board, dtype=np.uint8)
            board_drift = int(np.count_nonzero(candidate_board != reference_board))
            if board_drift != 0:
                last_reason = f"поле продолжило меняться между кадрами на {board_drift} клеток"
                stable = False
                break

            reference_piece = candidate.active
            verified_frame, verified = verify_frame, candidate

        if stable and needs_motion_proof and not vertical_motion_observed:
            last_reason = (
                f"кандидат {active.name} x={active.x} y={active.y} не показал "
                "движения вниз; возможна статичная фигура в закреплённом поле"
            )
            stable = False
        if not stable:
            continue

        stable_mismatch = int(np.count_nonzero(
            np.asarray(verified.locked_board, dtype=np.uint8) != expected_arr
        ))
        preview_note = (
            "preview-match" if expected_next_piece is None or verified.active.name == expected_next_piece
            else f"preview-disagree={expected_next_piece}/{verified.active.name}"
        )
        board_note = "predicted-board" if stable_mismatch <= 2 else f"rebased-observed-board-delta={stable_mismatch}"
        verified.debug_message = (
            f"new-spawn={verified.active.name} x={verified.active.x} y={verified.active.y}; "
            f"{board_note}; {preview_note}; confirmed-{verify_count + 1}-frames"
        )
        return verified_frame, verified

    if report_timeout:
        print(f"Переход к следующей фигуре не подтверждён: {last_reason}")
    return None


def wait_for_stable_active_pose(source, config, reference, expected_name: str,
                                expected_board, expected_x: int,
                                stable_frames: int = 2, max_frames: int = 7,
                                max_y_drift: float = 22.0,
                                previous_x: int | None = None,
                                no_progress_grace_seconds: float = 0.045,
                                min_settle_seconds: float = 0.0,
                                motion_direction: int | None = None,
                                diagnostic_trace: dict | None = None,
                                diagnostic_context: dict | None = None):
    """Track each fresh frame from the last observed pose, never from a stale anchor.

    The previous implementation reused the first reference pose for every WGC
    frame. When partial S/Z/T silhouettes were ambiguous, the tracker could
    snap back to that old X even after the piece had moved. We now advance the
    tracking reference after every valid frame and reject X changes opposite to
    the one direction commanded for this movement batch.

    A short settle window also prevents a second A/D tap being queued while the
    first PostMessage is still being processed. No opposite-direction recovery
    is performed here.
    """
    expected_arr = np.asarray(expected_board, dtype=np.uint8)
    tracking_reference = reference
    last_tracked_x = int(reference.x)
    direction = None if motion_direction is None else (1 if int(motion_direction) > 0 else -1)
    wait_started = time.monotonic()
    last_frame = None
    last_obs = None
    last_pose = None
    stable_count = 0
    required = max(1, int(stable_frames))
    last_reason = "нет свежего кадра"

    for frame_index in range(max(2, int(max_frames))):
        try:
            frame = grab_frame(source, fresh=True, timeout=0.8)
        except Exception as exc:
            last_reason = f"ошибка захвата кадра: {exc}"
            if diagnostic_trace is not None:
                samples = diagnostic_trace.setdefault("samples", [])
                sample = dict(diagnostic_context or {})
                sample.update({
                    "frame_index": frame_index + 1,
                    "elapsed_ms": round((time.monotonic() - wait_started) * 1000.0, 1),
                    "capture_error": f"{type(exc).__name__}: {exc}",
                })
                samples.append(sample)
            continue

        obs = get_observation(
            frame, config, reference=tracking_reference,
            expected_x=last_tracked_x, expected_board=expected_arr,
            expected_rotation=reference.rotation, max_y_drift=max_y_drift
        )
        last_frame, last_obs = frame, obs
        if diagnostic_trace is not None:
            sample = dict(diagnostic_context or {})
            sample.update({
                "frame_index": frame_index + 1,
                "elapsed_ms": round((time.monotonic() - wait_started) * 1000.0, 1),
                "recognized": bool(obs.active is not None and obs.active.name == expected_name),
                "debug": str(obs.debug_message)[:240],
            })
            if obs.active is not None:
                sample.update({
                    "piece": obs.active.name,
                    "x": int(obs.active.x),
                    "y": int(obs.active.y),
                    "rotation": int(obs.active.rotation),
                    "visible_cells": len(obs.active.cells),
                })
            if obs.locked_board is not None:
                observed_for_trace = np.asarray(obs.locked_board, dtype=np.uint8)
                sample["locked_board_same"] = bool(
                    observed_for_trace.shape == expected_arr.shape
                    and np.array_equal(observed_for_trace, expected_arr)
                )
            samples = diagnostic_trace.setdefault("samples", [])
            samples.append(sample)
            if len(samples) > 240:
                del samples[:-240]
            frame_samples = diagnostic_trace.setdefault("_frames", [])
            trace_frame = frame
            if frame.ndim == 3 and frame.shape[1] > 640:
                trace_width = 640
                trace_height = max(1, int(round(frame.shape[0] * trace_width / frame.shape[1])))
                trace_frame = cv2.resize(frame, (trace_width, trace_height), interpolation=cv2.INTER_AREA)
            frame_samples.append((sample, trace_frame.copy()))
            if len(frame_samples) > 12:
                del frame_samples[:-12]

        if obs.active is None or obs.active.name != expected_name:
            last_reason = obs.debug_message
            stable_count = 0
            continue
        if obs.locked_board is None:
            return frame, obs, "не удалось восстановить закреплённое поле при проверке позиции"

        observed_board = np.asarray(obs.locked_board, dtype=np.uint8)
        if observed_board.shape != expected_arr.shape or not np.array_equal(observed_board, expected_arr):
            return frame, obs, "закреплённое поле изменилось во время движения; фигура могла зафиксироваться"

        observed_x = int(obs.active.x)
        if direction is not None and (observed_x - last_tracked_x) * direction < 0:
            # This is commonly a one-frame tracker snap-back to the old shape.
            # Ignore it and keep tracking from the last valid pose; do not send
            # another key in response to this frame.
            last_reason = (
                f"отброшен немонотонный кадр x={observed_x} после x={last_tracked_x}; "
                f"команда была только {'D' if direction > 0 else 'A'}"
            )
            stable_count = 0
            continue

        pose = (observed_x, int(obs.active.rotation))
        if pose == last_pose:
            stable_count += 1
        else:
            last_pose = pose
            stable_count = 1

        # Advance the reference so the next partial-silhouette match is local
        # to the latest real position rather than biased toward the batch start.
        tracking_reference = obs.active
        last_tracked_x = observed_x

        elapsed = time.monotonic() - wait_started
        unchanged_from_start = previous_x is not None and observed_x == int(previous_x)
        # Do not label a successfully captured, correctly recognized frame as
        # "no fresh frame" merely because the same X has not yet passed the
        # no-progress grace window. This made a normal short wait look like a
        # WGC capture failure in the user's move-11 log.
        last_reason = (
            f"фигура распознана на x={observed_x}, rot={obs.active.rotation}; "
            f"стабильных кадров {stable_count}/{required}; ожидание подтверждения"
        )
        if stable_count >= required:
            if elapsed < max(0.0, float(min_settle_seconds)):
                last_reason = (
                    f"поза x={observed_x} стабильна, выдержка "
                    f"{elapsed * 1000.0:.0f} ms / "
                    f"{max(0.0, float(min_settle_seconds)) * 1000.0:.0f} ms"
                )
                continue
            if unchanged_from_start and elapsed < max(0.0, float(no_progress_grace_seconds)):
                last_reason = (
                    f"новый X пока не появился (x={observed_x}); выдержка "
                    f"{elapsed * 1000.0:.0f} ms / "
                    f"{max(0.0, float(no_progress_grace_seconds)) * 1000.0:.0f} ms"
                )
                continue
            return frame, obs, None

    detail = last_obs.debug_message if last_obs is not None else last_reason
    return last_frame, last_obs, (
        f"горизонтальная позиция не стабилизировалась за {max(2, int(max_frames))} свежих кадров "
        f"({detail}; {last_reason})"
    )


def _same_direction_remaining(target_x: int, current_x: int, direction: int) -> int | None:
    """Return remaining same-direction cells, or None if target is behind us.

    ``None`` indicates an overshoot. A separate, tightly bounded one-cell
    recovery may handle that case only after a stable pose has been confirmed.
    """
    remaining = int(target_x) - int(current_x)
    if remaining == 0:
        return 0
    direction = 1 if int(direction) > 0 else -1
    if remaining * direction < 0:
        return None
    return remaining


def _overshoot_recovery_direction(target_x: int, current_x: int,
                                  original_direction: int) -> int | None:
    """Return the reverse direction only for a confirmed one-column overshoot."""
    remaining = int(target_x) - int(current_x)
    direction = 1 if int(original_direction) > 0 else -1
    if remaining * direction < 0 and abs(remaining) == 1:
        return -direction
    return None


def _safe_drop_from_confirmed_pose(locked_board, current: ActivePiece,
                                   next_piece: str | None) -> Move | None:
    """Return the best legal drop that needs no more horizontal input.

    This is the recovery path when a delayed/missed A/D batch does not land on
    the planned column. It never guesses a new x: only the currently observed
    x/rotation are considered. If the planner's next-spawn safety filter is too
    restrictive, a physically legal drop from that same pose is still allowed.
    """
    fallback = best_reachable_move(
        locked_board, current.name, next_piece,
        start_x=current.x, start_y=current.y,
        rotation=current.rotation,
        max_horizontal_steps=0,
        gravity_rate=0.0,
        horizontal_step_seconds=0.0,
        next_spawn_y=0,
    )
    if fallback is not None:
        return fallback

    outcome = drop_and_lock(
        locked_board, current.name, current.x, current.rotation,
        start_y=current.y,
    )
    if outcome is None:
        return None
    _fallback_board, lines, distance = outcome
    gain = score_for_placement(lines, distance)
    return Move(current.rotation, current.x, float(gain), lines, distance, gain)


def describe_move(obs: BoardObservation, move: Move) -> str:
    a = obs.active
    assert a is not None
    return (f"текущая={a.name}, ориентация={a.rotation}, x={a.x}; "
            f"следующая={obs.next_piece or 'не распознана'}; "
            f"цель: rot={move.rotation}, x={move.x}; "
            f"очистка={move.lines_cleared}, hard-drop≈{move.drop_distance} клеток, "
            f"ожидаемые очки≈{move.score_gain}")


def validate_wgc_config(config: dict, frame: np.ndarray) -> None:
    if config.get("capture_backend") != "wgc" or config.get("roi_coordinates") != "window_frame":
        raise SystemExit(
            "Для WGC нужна отдельная калибровка: запусти calibrate_screen_wgc.py "
            "и используй screen_config_wgc.json. Старые ROI MSS заданы в координатах монитора."
        )
    expected_size = config.get("capture_frame_size")
    if expected_size and list(map(int, expected_size)) != [int(frame.shape[1]), int(frame.shape[0])]:
        raise SystemExit(
            f"Размер WGC-окна изменился: при калибровке было {expected_size[0]}x{expected_size[1]}, "
            f"сейчас {frame.shape[1]}x{frame.shape[0]}. Повтори calibrate_screen_wgc.py."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cristalix Tetris AI: MSS/WGC capture + foreground/background input")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="only analyze; never send keys (default)")
    mode.add_argument("--execute", action="store_true", help="enable keyboard control")
    parser.add_argument("--config", default="screen_config.json")
    parser.add_argument("--window-title", default="Minecraft", help="unique substring in game window title")
    parser.add_argument("--capture-backend", choices=["mss", "wgc"], default="mss",
                        help="mss=monitor capture; wgc=window capture, works when covered but not minimized")
    parser.add_argument("--input-backend", choices=["foreground", "postmessage"], default="foreground",
                        help="foreground=PyAutoGUI; postmessage=send WM_KEY* to game HWND without activation")
    parser.add_argument("--confirm-background-input-tested", action="store_true",
                        help="confirm that test_background_input.py made the game react while covered")
    parser.add_argument("--continuous", action="store_true", help="keep playing after each verified hard drop")
    parser.add_argument("--auto-restart", action="store_true",
                        help="wait for Game Over / New Record / «Ещё раз», restart, and keep playing forever")
    parser.add_argument("--diagnostics-log", default="agent_diagnostics.log",
                        help="JSONL movement retries/recoveries/stops; contact sheets are saved beside the log")
    parser.add_argument("--max-moves", type=int, default=2000,
                        help="move limit; ignored when --auto-restart is enabled")
    parser.add_argument("--no-lookahead", action="store_true", help="do not use the detected next piece")
    parser.add_argument("--spawn-timeout", type=float, default=None)
    parser.add_argument("--detect-timeout", type=float, default=2.0)
    parser.add_argument("--move-hold-ms", type=float, default=18.0,
                        help="base A/D tap duration; reliable normal batches clamp this to 30-35 ms")
    parser.add_argument("--move-gap-ms", type=float, default=3.0,
                        help="base gap between A/D taps; reliable normal batches clamp this to 5-8 ms")
    parser.add_argument("--rotate-hold-ms", type=float, default=30.0,
                        help="key-down duration for W rotation taps in PostMessage mode")
    parser.add_argument("--rotate-gap-ms", type=float, default=5.0,
                        help="gap after W rotation taps in PostMessage mode")
    parser.add_argument("--correction-hold-ms", type=float, default=35.0,
                        help="longer key-down duration for one-cell A/D recovery taps")
    parser.add_argument("--correction-gap-ms", type=float, default=12.0,
                        help="release interval after one-cell A/D recovery taps")
    parser.add_argument("--move-settle-ms", type=float, default=25.0,
                        help="compatibility option; A/D synchronization now uses fresh stable frames directly")
    parser.add_argument("--move-correction-attempts", type=int, default=18,
                        help="maximum additional correction cells sent in compact same-direction batches")
    parser.add_argument("--calibrate-score-ocr", action="store_true",
                        help="enable slow Tesseract score/line OCR for calibration; disabled in the fast game loop by default")
    parser.add_argument("--show-preview", action="store_true", help="show debug frame until a key is pressed; dry-run only")
    parser.add_argument("--debug-image", default="vision_debug_live.png")
    args = parser.parse_args()

    execute = bool(args.execute)
    if args.auto_restart and not (
        args.execute and args.continuous and args.capture_backend == "wgc"
        and args.input_backend == "postmessage"
    ):
        raise SystemExit(
            "--auto-restart требует --execute --continuous --capture-backend wgc "
            "--input-backend postmessage."
        )
    if args.capture_backend == "wgc":
        if not args.window_title:
            raise SystemExit("Для WGC необходимо указать --window-title.")
        if args.input_backend == "postmessage" and execute and not args.confirm_background_input_tested:
            raise SystemExit(
                "Перед фоновым управлением проверь test_background_input.py. "
                "Если M действительно сработала в неактивном окне, добавь "
                "--confirm-background-input-tested для первого тестового хода."
            )
        if args.input_backend == "postmessage" and not args.execute:
            print("WGC + PostMessage: тестовый режим захвата; клавиши не отправляются.")
    elif args.input_backend == "postmessage":
        raise SystemExit("Фоновый ввод требует --capture-backend wgc; MSS не видит окно за другими приложениями.")

    config = load_config(args.config)
    hold = float(config.get("key_hold_seconds", 0.055))
    gap = float(config.get("key_gap_seconds", 0.12))
    timeout = args.spawn_timeout or float(config.get("spawn_wait_seconds", 2.5))

    if args.capture_backend == "wgc":
        if config.get("capture_backend") != "wgc":
            raise SystemExit(
                "WGC не использует старую калибровку MSS. Выполни: "
                "python calibrate_screen_wgc.py --window-title \"Minecraft\" "
                "и затем передай --config screen_config_wgc.json."
            )
        source = WGCFrameSource(args.window_title)
    else:
        source = MSSFrameSource(int(config.get("monitor", 1)))

    if args.input_backend == "postmessage":
        controller = WindowMessageInputController(
            args.window_title, hold, gap,
            move_hold_seconds=max(0.006, args.move_hold_ms / 1000.0),
            move_gap_seconds=max(0.0, args.move_gap_ms / 1000.0),
            rotate_hold_seconds=max(0.006, args.rotate_hold_ms / 1000.0),
            rotate_gap_seconds=max(0.0, args.rotate_gap_ms / 1000.0),
            correction_hold_seconds=max(0.010, args.correction_hold_ms / 1000.0),
            correction_gap_seconds=max(0.005, args.correction_gap_ms / 1000.0),
        )
        print(f"Фоновый ввод через PostMessage подготовлен для {controller.title} (HWND=0x{controller.hwnd:X}).")
        fast_hold_ms = min(max(args.move_hold_ms, 22.0), 24.0)
        fast_gap_ms = min(max(args.move_gap_ms, 1.0), 2.0)
        high_gravity_hold_ms = min(max(args.move_hold_ms, 27.0), 30.0)
        high_gravity_correction_ms = min(max(args.move_hold_ms, 30.0), 35.0)
        rotation_burst_hold_ms = min(max(args.rotate_hold_ms, 35.0), 40.0)
        rotation_burst_gap_ms = min(max(args.rotate_gap_ms, 8.0), 10.0)
        rotation_high_gravity_hold_ms = min(max(args.rotate_hold_ms, 35.0), 40.0)
        rotation_high_gravity_gap_ms = min(max(args.rotate_gap_ms, 8.0), 10.0)
        print(f"A/D с первого хода: hold={fast_hold_ms:.1f} ms, gap={fast_gap_ms:.1f} ms; "
              f"турбо при гравитации от 4.0 клеток/с: пакет {high_gravity_hold_ms:.1f} ms, "
              f"пакетные коррекции {high_gravity_correction_ms:.1f} ms; "
              "подтверждение: 2 кадра обычно, 1 кадр в турбо при распознанном движении; "
              "пассивная повторная проверка в турбо ограничена 4-6 кадрами; "
              f"W пакет: обычный {rotation_burst_hold_ms:.1f}/{rotation_burst_gap_ms:.1f} ms, "
              f"в турбо {rotation_high_gravity_hold_ms:.1f}/{rotation_high_gravity_gap_ms:.1f} ms "
              "(повторы 45/60 ms); синхронизация без длинных пауз settle.")
        print("Окно должно оставаться восстановленным; его можно перекрывать другими окнами.")
    else:
        focused = focus_game_window(args.window_title) if args.window_title else False
        if args.window_title and not focused:
            raise SystemExit(f"Не удалось активировать окно '{args.window_title}'. Проверь --window-title.")
        controller = InputController(hold, gap)
        if args.capture_backend == "wgc":
            print("Ввод foreground: игра будет активирована; для фонового ввода нужен --input-backend postmessage.")

    if execute:
        print("РЕЖИМ УПРАВЛЕНИЯ ВКЛЮЧЁН. Для аварийной остановки нажми Stop в PyCharm или Ctrl+C.")
    else:
        print("DRY-RUN: нажатия клавиш отключены.")

    score_model = AdaptiveScoreModel(config.get("score_model_path", "score_model.json"))
    print(f"Модель очков: hard drop={score_model.data['drop_points_per_cell']:.3f} очка/клетку; "
          f"бонусы за линии={score_model.data['line_clear_points']}")
    if not args.calibrate_score_ocr:
        print("Быстрый режим: OCR счёта отключён (Tesseract не задерживает Space); score_model.json не изменяется.")

    if args.auto_restart:
        print("Бесконечный режим включён: при ошибке сохраняю диагностику, "
              "жду новый спавн или Game Over / New Record / кнопку «Ещё раз», "
              "затем продолжаю либо перезапускаю партию.")
    if args.execute and args.continuous and args.input_backend == "postmessage":
        print("Защита A/D: 2 стабильных кадра, ожидание с учётом запаса падения, "
              "до 3 ступеней подтверждения и финальный одиночный импульс; "
              "при невозможности сдвига — безопасный пересчёт по текущей колонке.")

    diagnostics_path = Path(args.diagnostics_log).expanduser()
    print(f"Журнал диагностики: {diagnostics_path.resolve()}")
    moves_done = 0
    gravity_rate_estimate = 0.0  # observed downward cells per second, smoothed across actions
    capture_latency_estimate = 0.040  # updated from real WGC pose-confirmation latency
    spawn_confirmation_latency = 0.45  # EWMA visual response after Space; not a raw ping reading
    try:
        with source as capture:
            first_frame = grab_frame(capture, fresh=False, timeout=5.0)
            if args.capture_backend == "wgc":
                validate_wgc_config(config, first_frame)
                print(f"WGC подключён: кадр окна {first_frame.shape[1]}x{first_frame.shape[0]}.")
            elif args.input_backend != "foreground":
                raise SystemExit("MSS требует захвата монитора; для фонового режима выбери WGC.")

            cached_frame = first_frame
            pending_detected = None
            precomputed_next_plan = None

            def recover_after_agent_stop(stage, reason, *, observed=None,
                                         board=None, previous_board=None, target=None):
                nonlocal pending_detected, precomputed_next_plan, gravity_rate_estimate

                active = getattr(observed, "active", None) if observed is not None else None
                locked = board
                if locked is None and observed is not None:
                    locked = getattr(observed, "locked_board", None)
                if locked is not None:
                    try:
                        locked_array = np.asarray(locked, dtype=np.uint8)
                        recovery_board = locked_array.tolist()
                    except Exception:
                        recovery_board = None
                else:
                    recovery_board = None

                if previous_board is None:
                    previous_locked_for_spawn = recovery_board
                else:
                    try:
                        previous_locked_for_spawn = np.asarray(
                            previous_board, dtype=np.uint8
                        ).tolist()
                    except Exception:
                        previous_locked_for_spawn = None

                target_data = None
                if target is not None:
                    target_data = {
                        "rotation": getattr(target, "rotation", None),
                        "x": getattr(target, "x", None),
                        "value": getattr(target, "value", None),
                        "lines": getattr(target, "lines", None),
                        "drop_distance": getattr(target, "drop_distance", None),
                    }
                details = {
                    "stage": str(stage),
                    "reason": str(reason),
                    "confirmed_placements": int(moves_done),
                    "gravity_rate_cells_per_second": round(float(gravity_rate_estimate), 4),
                    "active_piece": None if active is None else {
                        "name": active.name,
                        "rotation": int(active.rotation),
                        "x": int(active.x),
                        "y": int(active.y),
                        "visible_cells": len(active.cells),
                    },
                    "target": target_data,
                    "vision_debug": getattr(observed, "debug_message", None)
                        if observed is not None else None,
                    "locked_board_rows": _diagnostic_board_rows(recovery_board),
                    "previous_locked_board_rows": _diagnostic_board_rows(
                        previous_locked_for_spawn
                    ),
                }
                append_diagnostic_log(diagnostics_path, "recoverable_stop", details)
                print(
                    f"  Ошибка записана в {diagnostics_path.resolve()}; "
                    "безопасные нажатия прекращены, ожидаю следующий спавн "
                    "или экран окончания/нового рекорда."
                )

                # In the requested endless mode, do not terminate the process
                # on an unverified pose. Let gravity finish the current piece,
                # then rebase on the next verified spawn, or restart on an end screen.
                if not (args.auto_restart and args.continuous and execute):
                    return False

                recovery_started = time.monotonic()
                last_wait_notice = recovery_started
                recovery_attempt = 0
                while True:
                    recovery_attempt += 1
                    try:
                        # Check for a fresh spawn first: at late gravity a
                        # newly spawned piece may already have fallen several
                        # rows by the time the next capture arrives.
                        if recovery_board is not None:
                            recovered = wait_for_new_piece(
                                capture, config, recovery_board, timeout=0.25,
                                expected_next_piece=None,
                                previous_locked_board=previous_locked_for_spawn,
                                report_timeout=False,
                            )
                        else:
                            recovered = wait_for_active_piece(
                                capture, config, timeout=0.25
                            )

                        if recovered is not None:
                            pending_detected = recovered
                            precomputed_next_plan = None
                            append_diagnostic_log(
                                diagnostics_path, "natural_spawn_recovered", {
                                    "trigger_stage": str(stage),
                                    "confirmed_placements": int(moves_done),
                                    "active_piece": recovered[1].active.name
                                        if recovered[1].active is not None else None,
                                    "active_x": recovered[1].active.x
                                        if recovered[1].active is not None else None,
                                    "active_y": recovered[1].active.y
                                        if recovered[1].active is not None else None,
                                    "locked_board_rows": _diagnostic_board_rows(
                                        recovered[1].locked_board
                                    ),
                                }
                            )
                            print(
                                "  Следующая фигура и фактическое поле подтверждены; "
                                "продолжаю без повторного Space."
                            )
                            return True

                        terminal_state = wait_for_game_over_screen(
                            capture, timeout=0.25, stable_frames=2,
                            report_timeout=False,
                        )
                        if terminal_state is not None:
                            _terminal_frame, terminal_button = terminal_state
                            append_diagnostic_log(
                                diagnostics_path, "terminal_screen_detected", {
                                    "label": terminal_button.get("terminal_label"),
                                    "button": {
                                        "x": terminal_button.get("x"),
                                        "y": terminal_button.get("y"),
                                        "width": terminal_button.get("width"),
                                        "height": terminal_button.get("height"),
                                    },
                                    "ocr_text": terminal_button.get("ocr_text", ""),
                                }
                            )
                            _game_over_found, restarted = restart_game_from_game_over(
                                capture, config, controller, timeout=2.5
                            )
                            if restarted is not None:
                                pending_detected = restarted
                                precomputed_next_plan = None
                                gravity_rate_estimate = 0.0
                                append_diagnostic_log(
                                    diagnostics_path, "automatic_restart_confirmed", {
                                        "trigger_stage": str(stage),
                                        "confirmed_placements": int(moves_done),
                                        "new_piece": restarted[1].active.name
                                            if restarted[1].active is not None else None,
                                    }
                                )
                                print("  Новая партия подтверждена; бесконечный режим продолжается.")
                                return True

                            append_diagnostic_log(
                                diagnostics_path, "automatic_restart_not_confirmed", {
                                    "trigger_stage": str(stage),
                                    "attempt": recovery_attempt,
                                }
                            )
                    except Exception as recovery_error:
                        append_diagnostic_log(
                            diagnostics_path, "recovery_poll_exception", {
                                "trigger_stage": str(stage),
                                "error_type": type(recovery_error).__name__,
                                "error": str(recovery_error),
                                "traceback": traceback.format_exc(),
                            }
                        )
                        print(
                            f"  Ошибка при ожидании восстановления: "
                            f"{type(recovery_error).__name__}: {recovery_error}; "
                            "записал её в журнал и продолжаю ожидание."
                        )

                    now = time.monotonic()
                    if now - last_wait_notice >= 30.0:
                        recovery_elapsed = round(now - recovery_started, 1)
                        append_diagnostic_log(
                            diagnostics_path, "recovery_wait_heartbeat", {
                                "trigger_stage": str(stage),
                                "reason": str(reason),
                                "confirmed_placements": int(moves_done),
                                "recovery_attempt": int(recovery_attempt),
                                "seconds_waiting": recovery_elapsed,
                                "locked_board_rows": _diagnostic_board_rows(recovery_board),
                                "previous_locked_board_rows": _diagnostic_board_rows(
                                    previous_locked_for_spawn
                                ),
                            }
                        )
                        print(
                            f"  Всё ещё жду следующую фигуру или экран повтора "
                            f"({int(recovery_elapsed)} с); процесс не завершён. "
                            "Состояние ожидания записано в JSONL."
                        )
                        last_wait_notice = now

            while args.auto_restart or moves_done < args.max_moves:
                # Reuse the next piece that was already confirmed after the prior
                # hard drop; an extra capture/wait here costs valuable gravity time.
                if pending_detected is not None:
                    detected = pending_detected
                    pending_detected = None
                else:
                    detected = wait_for_active_piece(capture, config, args.detect_timeout)
                if detected is None:
                    print("СТОП: не удалось распознать текущую фигуру. Клавиши не отправлялись.")
                    if recover_after_agent_stop(
                        "startup_detection", "активная фигура не распознана",
                        observed=None, board=None, target=None,
                    ):
                        continue
                    break
                frame, obs = detected

                next_piece = None if args.no_lookahead else obs.next_piece
                cached_plan_used = False
                move = None
                plan_elapsed_ms = 0.0
                cached_plan = precomputed_next_plan
                precomputed_next_plan = None
                if cached_plan is not None:
                    cached_piece, cached_board, cached_move = cached_plan
                    observed_board = np.asarray(obs.locked_board, dtype=np.uint8)
                    cached_board_matches = (
                        obs.active.name == cached_piece
                        and int(obs.active.y) <= 1
                        and observed_board.shape == cached_board.shape
                        and np.array_equal(observed_board, cached_board)
                    )
                    cached_move_legal = (
                        cached_board_matches
                        and drop_and_lock(
                            obs.locked_board, obs.active.name, cached_move.x,
                            cached_move.rotation, start_y=obs.active.y
                        ) is not None
                    )
                    if cached_move_legal:
                        move = cached_move
                        cached_plan_used = True
                        print(f"  План следующей фигуры {cached_piece} использован из предрасчёта: "
                              f"rot={move.rotation}, x={move.x}.")
                    else:
                        print("  Предрасчёт следующей фигуры отброшен: реальное поле/спавн отличаются.")
                if move is None:
                    plan_started = time.perf_counter()
                    move = best_move(
                        obs.locked_board, obs.active.name, next_piece,
                        start_y=obs.active.y, next_spawn_y=0,
                        start_rotation=obs.active.rotation,
                    )
                    plan_elapsed_ms = (time.perf_counter() - plan_started) * 1000.0
                if move is None:
                    reason = "планировщик не нашёл допустимого размещения из фактической позиции"
                    print(f"СТОП: {reason}. Клавиши не отправлялись.")
                    if recover_after_agent_stop(
                        "planner_no_legal_move", reason, observed=obs,
                        board=obs.locked_board, target=None,
                    ):
                        continue
                    break

                plan_suffix = " (предрасчёт)" if cached_plan_used else ""
                print(f"[{moves_done + 1}] {describe_move(obs, move)}; "
                      f"планирование={plan_elapsed_ms:.2f} мс{plan_suffix}")
                if not execute:
                    debug = draw_debug(frame, config["board_roi"], obs, (move.rotation, move.x))
                    debug_path = Path(args.debug_image)
                    if cv2.imwrite(str(debug_path), debug):
                        print(f"Диагностический снимок сохранён: {debug_path.resolve()}")
                    if args.show_preview:
                        cv2.imshow("Vision debug - captured frame", debug)
                        cv2.waitKey(0)
                    print("Анализ завершён. Зелёные рамки должны точно обводить 4 клетки текущей фигуры.")
                    break

                assert obs.active is not None
                current = obs.active
                pose_obs = obs
                rotations_count = len(ROTATIONS[current.name])

                # Choose the action order from the real landing reserve.
                # At high gravity, moving horizontally before rotating can burn
                # most of the fall time; the logs showed pieces reaching y=12-17
                # while the bot was still issuing serial W taps. If the rotated
                # pose is legal at the current X and there is enough time for the
                # complete turn, rotate now and let the post-rotation planner
                # choose the best reachable column from the observed pose.
                prefer_rotate_first = False
                if (current.rotation != move.rotation
                        and hasattr(controller, "user32")
                        and gravity_rate_estimate >= 3.0
                        and obs.locked_board is not None):
                    probe_turns = (
                        int(move.rotation) - int(current.rotation)
                    ) % rotations_count
                    probe_start_shape = ROTATIONS[current.name][current.rotation]
                    probe_target_shape = ROTATIONS[current.name][move.rotation]
                    probe_start_center_x = float(np.mean(
                        [dx for dx, _dy in probe_start_shape]
                    ))
                    probe_target_center_x = float(np.mean(
                        [dx for dx, _dy in probe_target_shape]
                    ))
                    probe_x_shift = int(round(
                        probe_start_center_x - probe_target_center_x
                    ))
                    probe_rotated_x = int(current.x) + probe_x_shift
                    probe_rotated_drop = drop_and_lock(
                        obs.locked_board, current.name, probe_rotated_x,
                        move.rotation, start_y=int(current.y),
                    )
                    if probe_rotated_drop is not None and probe_turns > 0:
                        probe_rotation_hold = min(
                            max(float(getattr(
                                controller, "rotate_hold_seconds", 0.030
                            )), 0.035),
                            0.040,
                        )
                        probe_rotation_gap = min(
                            max(float(getattr(
                                controller, "rotate_gap_seconds", 0.005
                            )), 0.008),
                            0.010,
                        )
                        # A full WGC observation cycle can take several frames.
                        # Reserve ~0.08-0.16 s per turn for a near-spawn batch and
                        # ~0.10-0.20 s per serialized late turn.
                        if _high_gravity_mode(current, gravity_rate_estimate):
                            probe_observe_per_turn = min(
                                0.200, max(0.100, capture_latency_estimate * 3.5)
                            )
                        else:
                            probe_observe_per_turn = min(
                                0.100, max(0.045, capture_latency_estimate * 1.8)
                            )
                        probe_rotation_seconds = (
                            probe_turns * (
                                probe_rotation_hold + probe_rotation_gap
                                + probe_observe_per_turn
                            )
                            + max(0.050, min(0.120, capture_latency_estimate * 1.8))
                        )
                        probe_after_turnance = max(
                            0.060, min(0.100, capture_latency_estimate * 1.5)
                        )
                        probe_required_rows = int(np.ceil(
                            gravity_rate_estimate
                            * (probe_rotation_seconds + probe_after_turnance)
                        )) + 3
                        if int(probe_rotated_drop[2]) > probe_required_rows:
                            prefer_rotate_first = True
                            print(
                                f"  Высокая гравитация: сначала поворачиваю на месте "
                                f"({probe_turns} шаг(а/ов) W, запас падения "
                                f"{int(probe_rotated_drop[2])} строк против "
                                f"{probe_required_rows} требуемых); горизонтальную "
                                "цель пересчитаю после подтверждения ориентации."
                            )

                # If there is not enough vertical reserve to rotate at the
                # current X, the alternative is to pre-position first. This
                # branch is retained for cases where the rotated shape would
                # collide with the stack at the current column.
                if (current.rotation != move.rotation
                        and hasattr(controller, "user32")
                        and gravity_rate_estimate >= 3.0
                        and obs.locked_board is not None
                        and not prefer_rotate_first):
                    pre_turns = (int(move.rotation) - int(current.rotation)) % rotations_count
                    start_shape = ROTATIONS[current.name][current.rotation]
                    target_shape = ROTATIONS[current.name][move.rotation]
                    start_center_x = float(np.mean([dx for dx, _dy in start_shape]))
                    target_center_x = float(np.mean([dx for dx, _dy in target_shape]))
                    rotation_x_shift = int(round(start_center_x - target_center_x))
                    ideal_pre_rotation_x = int(move.x) - rotation_x_shift
                    # At a board edge, the mathematically ideal pre-turn anchor
                    # can sit one column outside the spawn-orientation bounds.
                    # Clamp to the nearest legal edge and reserve the one-cell
                    # correction after rotation instead of abandoning pre-positioning.
                    start_shape_width = max(x for x, _dy in start_shape) + 1
                    pre_rotation_max_x = WIDTH - start_shape_width
                    pre_rotation_x = max(0, min(pre_rotation_max_x, ideal_pre_rotation_x))
                    pre_rotation_delta = pre_rotation_x - int(current.x)
                    expected_after_turn_x = pre_rotation_x + rotation_x_shift
                    pre_rotation_adjustment = expected_after_turn_x - int(move.x)

                    pre_high_gravity = _high_gravity_mode(current, gravity_rate_estimate)
                    # This pre-position path deliberately uses move_horizontal_fast
                    # (22-24 ms), not the slower turbo batch, so model that exact pulse.
                    pre_step_seconds = _horizontal_step_seconds(
                        controller, True, high_gravity=False
                    )
                    pre_step_budget = _horizontal_step_budget(
                        obs.locked_board, current, gravity_rate_estimate,
                        pre_step_seconds, capture_latency=capture_latency_estimate,
                    )
                    pre_route_ok = (
                        (pre_rotation_delta != 0 or pre_rotation_adjustment != 0)
                        and abs(pre_rotation_adjustment) <= 1
                        and can_reach_position(
                            obs.locked_board, current.name, current.x, current.y,
                            current.rotation, pre_rotation_x,
                            gravity_rate=gravity_rate_estimate,
                            horizontal_step_seconds=pre_step_seconds,
                            max_horizontal_steps=pre_step_budget,
                        )
                    )
                    pre_drop = None
                    if pre_route_ok:
                        pre_drop = drop_and_lock(
                            obs.locked_board, current.name, pre_rotation_x,
                            current.rotation, start_y=current.y
                        )

                    if pre_route_ok and pre_drop is not None and gravity_rate_estimate > 0.0:
                        rotation_hold = min(
                            max(float(getattr(controller, "rotate_hold_seconds", 0.030)), 0.035),
                            0.040,
                        )
                        rotation_gap = min(
                            max(float(getattr(controller, "rotate_gap_seconds", 0.005)), 0.008),
                            0.010,
                        )
                        rotation_time_reserve = (
                            pre_turns * (rotation_hold + rotation_gap + 0.005)
                            + max(0.045, min(0.100, capture_latency_estimate))
                            + 0.025
                        )
                        # Serialized high-gravity turns each need their own
                        # fresh-frame confirmation. Reserve the full observation
                        # cadence, not just one raw WGC frame.
                        if pre_high_gravity:
                            rotation_time_reserve += (
                                pre_turns * min(
                                    0.200,
                                    max(0.100, capture_latency_estimate * 3.5),
                                )
                            )
                        pre_move_time_reserve = (
                            (abs(pre_rotation_delta) + 1) * pre_step_seconds
                            + max(0.030, min(0.100, capture_latency_estimate))
                        )
                        if pre_rotation_adjustment:
                            pre_move_time_reserve += (
                                abs(pre_rotation_adjustment) * pre_step_seconds
                                + max(0.030, min(0.100, capture_latency_estimate))
                            )
                        required_drop_rows = int(np.ceil(
                            gravity_rate_estimate
                            * (pre_move_time_reserve + rotation_time_reserve)
                        )) + 1
                        if int(pre_drop[2]) > required_drop_rows:
                            print(
                                f"  Высокая гравитация: сначала ставлю фигуру по горизонтали "
                                f"x={pre_rotation_x}, затем поворачиваю до rot={move.rotation}"
                                + (
                                    f" и довожу с x≈{expected_after_turn_x} до x={move.x}."
                                    if pre_rotation_adjustment
                                    else f"; после поворота ожидается x={move.x}."
                                )
                            )
                            set_high_gravity = getattr(controller, "set_high_gravity_mode", None)
                            if callable(set_high_gravity):
                                set_high_gravity(True)
                            pre_start_x = int(current.x)
                            pre_start_y = int(current.y)
                            pre_start_rotation = int(current.rotation)
                            pre_move_started = time.monotonic()
                            fast_pre_move = getattr(
                                controller, "move_horizontal_fast",
                                getattr(controller, "move_horizontal_urgent", controller.move_horizontal),
                            )
                            fast_pre_move(pre_rotation_delta)
                            pre_frame, pre_obs, pre_error = wait_for_stable_active_pose(
                                capture, config, current, current.name, obs.locked_board,
                                expected_x=pre_rotation_x, stable_frames=1, max_frames=4,
                                max_y_drift=22.0, previous_x=current.x,
                                no_progress_grace_seconds=0.025,
                                min_settle_seconds=0.0,
                                motion_direction=1 if pre_rotation_delta > 0 else -1,
                            )
                            pre_move_elapsed = max(0.001, time.monotonic() - pre_move_started)

                            def _pre_pose_is_board_safe(candidate_obs):
                                if (candidate_obs is None or candidate_obs.active is None
                                        or candidate_obs.active.name != current.name
                                        or candidate_obs.active.rotation != pre_start_rotation
                                        or candidate_obs.locked_board is None):
                                    return False
                                candidate_board = np.asarray(candidate_obs.locked_board, dtype=np.uint8)
                                expected_board_array = np.asarray(obs.locked_board, dtype=np.uint8)
                                return (
                                    candidate_board.shape == expected_board_array.shape
                                    and np.array_equal(candidate_board, expected_board_array)
                                    and drop_and_lock(
                                        expected_board_array.tolist(),
                                        candidate_obs.active.name,
                                        int(candidate_obs.active.x),
                                        int(candidate_obs.active.rotation),
                                        start_y=int(candidate_obs.active.y),
                                    ) is not None
                                )

                            # A single 22 ms A/D pulse can be lost. The pose
                            # waiter intentionally returns a stable unchanged X
                            # after its no-progress grace period, so distinguish
                            # "stable but did not move" from "reached target".
                            # First retry tracking if the target X was observed
                            # but the initial sample did not stabilize.
                            if pre_error and _pre_pose_is_board_safe(pre_obs):
                                verify_frame, verify_obs, verify_error = wait_for_stable_active_pose(
                                    capture, config, pre_obs.active, current.name,
                                    obs.locked_board, expected_x=int(pre_obs.active.x),
                                    stable_frames=2, max_frames=4, max_y_drift=22.0,
                                    previous_x=None, no_progress_grace_seconds=0.0,
                                    min_settle_seconds=0.0,
                                    motion_direction=None,
                                )
                                if verify_obs is not None:
                                    pre_frame, pre_obs = verify_frame, verify_obs
                                    pre_error = verify_error

                            # A partial X change does not mean the whole PostMessage batch
                            # has drained. The first queued A/D tap can be visible while later
                            # taps from the same batch are still waiting in the game thread.
                            # Observe a short passive settle window before calculating a retry;
                            # otherwise we can duplicate the tail of the original batch.
                            if (_pre_pose_is_board_safe(pre_obs) and not pre_error
                                    and int(pre_obs.active.x) != pre_rotation_x):
                                pending_settle = min(
                                    0.060, max(0.025, capture_latency_estimate * 0.35)
                                )
                                settled_frame, settled_obs, settled_error = wait_for_stable_active_pose(
                                    capture, config, pre_obs.active, current.name,
                                    obs.locked_board, expected_x=int(pre_obs.active.x),
                                    stable_frames=2, max_frames=7, max_y_drift=22.0,
                                    previous_x=None, no_progress_grace_seconds=0.0,
                                    min_settle_seconds=pending_settle,
                                    motion_direction=None,
                                )
                                # Always advance to the newest observation, including
                                # an unsafe/failed one; never retry from a stale pose.
                                pre_frame, pre_obs, pre_error = (
                                    settled_frame, settled_obs, settled_error
                                )

                            if (_pre_pose_is_board_safe(pre_obs) and not pre_error
                                    and int(pre_obs.active.x) != pre_rotation_x):
                                observed_pre_x = int(pre_obs.active.x)
                                remaining_pre_delta = pre_rotation_x - observed_pre_x
                                observed_pre_elapsed = max(0.001, time.monotonic() - pre_move_started)
                                observed_pre_gravity = _update_gravity_rate(
                                    gravity_rate_estimate,
                                    max(0, int(pre_obs.active.y) - pre_start_y),
                                    observed_pre_elapsed,
                                )
                                same_direction_remainder = (
                                    remaining_pre_delta != 0
                                    and remaining_pre_delta * pre_rotation_delta > 0
                                    and abs(remaining_pre_delta) <= abs(pre_rotation_delta)
                                )
                                # move_horizontal_retry sends 30-35/5-8 ms;
                                # reserve for its real duration before approving a retry.
                                retry_hold = min(
                                    max(float(getattr(controller, "move_hold_seconds", 0.018)), 0.030),
                                    0.035,
                                )
                                retry_gap = min(
                                    max(float(getattr(controller, "move_gap_seconds", 0.003)), 0.005),
                                    0.008,
                                )
                                retry_step_seconds = retry_hold + retry_gap + 0.001
                                retry_budget = _horizontal_step_budget(
                                    obs.locked_board, pre_obs.active, observed_pre_gravity,
                                    retry_step_seconds, capture_latency=capture_latency_estimate,
                                )
                                retry_route_ok = (
                                    same_direction_remainder
                                    and can_reach_position(
                                        obs.locked_board, current.name,
                                        observed_pre_x, int(pre_obs.active.y),
                                        pre_start_rotation, pre_rotation_x,
                                        gravity_rate=observed_pre_gravity,
                                        horizontal_step_seconds=retry_step_seconds,
                                        max_horizontal_steps=retry_budget,
                                    )
                                )
                                if retry_route_ok:
                                    print(
                                        f"  Первое смещение не дошло до x={pre_rotation_x} "
                                        f"(факт x={observed_pre_x}); повторяю "
                                        f"{abs(remaining_pre_delta)} шаг(а/ов) усиленным импульсом."
                                    )
                                    retry_pre_move = getattr(
                                        controller, "move_horizontal_retry",
                                        getattr(controller, "move_horizontal_fast_correction",
                                                controller.move_horizontal_urgent),
                                    )
                                    retry_pre_move(remaining_pre_delta)
                                    retry_frame, retry_obs, retry_error = wait_for_stable_active_pose(
                                        capture, config, pre_obs.active, current.name,
                                        obs.locked_board, expected_x=pre_rotation_x,
                                        stable_frames=1, max_frames=5, max_y_drift=22.0,
                                        previous_x=observed_pre_x,
                                        no_progress_grace_seconds=0.025,
                                        min_settle_seconds=0.0,
                                        motion_direction=1 if remaining_pre_delta > 0 else -1,
                                    )
                                    pre_move_elapsed = max(
                                        0.001, time.monotonic() - pre_move_started
                                    )
                                    pre_frame, pre_obs, pre_error = retry_frame, retry_obs, retry_error

                            # If a late queued tap or an over-long retry crossed the
                            # pre-position target by exactly one column, recover only after
                            # confirming the same active piece and unchanged locked board.
                            # The reverse tap is sent only when the one-step route remains legal.
                            if (_pre_pose_is_board_safe(pre_obs) and not pre_error
                                    and int(pre_obs.active.x) != pre_rotation_x):
                                reverse_direction = _overshoot_recovery_direction(
                                    pre_rotation_x, int(pre_obs.active.x), pre_rotation_delta
                                )
                                if reverse_direction is not None:
                                    verify_frame, verify_obs, verify_error = wait_for_stable_active_pose(
                                        capture, config, pre_obs.active, current.name,
                                        obs.locked_board, expected_x=int(pre_obs.active.x),
                                        stable_frames=2, max_frames=5, max_y_drift=22.0,
                                        previous_x=None, no_progress_grace_seconds=0.0,
                                        min_settle_seconds=0.012,
                                        motion_direction=None,
                                    )
                                    # Use the latest sample even when it invalidates
                                    # the pose; the final guard will stop without sending Space.
                                    pre_frame, pre_obs, pre_error = (
                                        verify_frame, verify_obs, verify_error
                                    )

                                    if (_pre_pose_is_board_safe(pre_obs) and not pre_error
                                            and _overshoot_recovery_direction(
                                                pre_rotation_x, int(pre_obs.active.x),
                                                pre_rotation_delta
                                            ) is not None):
                                        reverse_delta = pre_rotation_x - int(pre_obs.active.x)
                                        recovery_elapsed = max(
                                            0.001, time.monotonic() - pre_move_started
                                        )
                                        recovery_gravity = _update_gravity_rate(
                                            gravity_rate_estimate,
                                            max(0, int(pre_obs.active.y) - pre_start_y),
                                            recovery_elapsed,
                                        )
                                        recovery_step_seconds = _horizontal_step_seconds(
                                            controller, True, correction=True,
                                            high_gravity=pre_high_gravity,
                                        )
                                        recovery_feedback = min(
                                            0.060, max(0.015, capture_latency_estimate * 0.25)
                                        )
                                        recovery_route_ok = can_reach_position(
                                            obs.locked_board, current.name,
                                            int(pre_obs.active.x), int(pre_obs.active.y),
                                            pre_start_rotation, pre_rotation_x,
                                            gravity_rate=recovery_gravity,
                                            horizontal_step_seconds=(
                                                recovery_step_seconds + recovery_feedback
                                            ),
                                            max_horizontal_steps=1,
                                        )
                                        if recovery_route_ok:
                                            reverse_key = "D" if reverse_delta > 0 else "A"
                                            print(
                                                f"  Перелёт на 1 клетку (x={pre_obs.active.x} вместо "
                                                f"x={pre_rotation_x}); проверяю безопасную "
                                                f"обратную коррекцию {reverse_key}."
                                            )
                                            reverse_pre_move = getattr(
                                                controller, "move_horizontal_fast_correction",
                                                getattr(
                                                    controller, "move_horizontal_high_gravity_correction",
                                                    getattr(controller, "move_horizontal_retry",
                                                            controller.move_horizontal_urgent),
                                                ),
                                            )
                                            previous_recovery_x = int(pre_obs.active.x)
                                            reverse_pre_move(reverse_delta)
                                            recovery_frame, recovery_obs, recovery_error = (
                                                wait_for_stable_active_pose(
                                                    capture, config, pre_obs.active, current.name,
                                                    obs.locked_board, expected_x=pre_rotation_x,
                                                    stable_frames=2, max_frames=6,
                                                    max_y_drift=22.0,
                                                    previous_x=previous_recovery_x,
                                                    no_progress_grace_seconds=0.025,
                                                    min_settle_seconds=0.0,
                                                    motion_direction=(
                                                        1 if reverse_delta > 0 else -1
                                                    ),
                                                )
                                            )
                                            pre_move_elapsed = max(
                                                0.001, time.monotonic() - pre_move_started
                                            )
                                            pre_frame, pre_obs, pre_error = (
                                                recovery_frame, recovery_obs, recovery_error
                                            )

                            # A safe one-cell shortfall should not kill an entire run.
                            # Re-sync the *observed* pose independently from the planned
                            # destination. If the piece and locked board remain identical,
                            # rotation can proceed from this real pose and the ordinary
                            # post-rotation planner will choose a reachable destination.
                            pre_position_fallback = False
                            if pre_error and _pre_pose_is_board_safe(pre_obs):
                                observed_x_for_sync = int(pre_obs.active.x)
                                sync_frame, sync_obs, sync_error = wait_for_stable_active_pose(
                                    capture, config, pre_obs.active, current.name,
                                    obs.locked_board, expected_x=observed_x_for_sync,
                                    stable_frames=2, max_frames=7, max_y_drift=22.0,
                                    previous_x=None, no_progress_grace_seconds=0.0,
                                    min_settle_seconds=0.010,
                                    motion_direction=None,
                                )
                                pre_frame, pre_obs, pre_error = (
                                    sync_frame, sync_obs, sync_error
                                )

                            pre_pose_safe = _pre_pose_is_board_safe(pre_obs)
                            pre_actual_x = (
                                int(pre_obs.active.x)
                                if pre_pose_safe else None
                            )

                            if (pre_pose_safe and not pre_error
                                    and pre_actual_x != pre_rotation_x):
                                # The requested pre-turn column was missed, but the
                                # current pose is fully verified against the unchanged
                                # locked board. Compute the anchor column after the
                                # requested rotation and ensure it is a legal drop pose.
                                fallback_rotated_x = int(pre_actual_x) + rotation_x_shift
                                fallback_rotation_drop = drop_and_lock(
                                    obs.locked_board, current.name,
                                    fallback_rotated_x, move.rotation,
                                    start_y=int(pre_obs.active.y),
                                )
                                fallback_gravity = _update_gravity_rate(
                                    gravity_rate_estimate,
                                    max(0, int(pre_obs.active.y) - pre_start_y),
                                    max(0.001, time.monotonic() - pre_move_started),
                                )
                                fallback_rotation_hold = min(
                                    max(float(getattr(controller, "rotate_hold_seconds", 0.030)), 0.035),
                                    0.040,
                                )
                                fallback_rotation_gap = min(
                                    max(float(getattr(controller, "rotate_gap_seconds", 0.005)), 0.008),
                                    0.010,
                                )
                                fallback_rotation_time = (
                                    (pre_turns + 1)
                                    * (fallback_rotation_hold + fallback_rotation_gap + 0.008)
                                    + max(0.045, min(0.100, capture_latency_estimate))
                                    + 0.035
                                )
                                fallback_required_rows = int(np.ceil(
                                    fallback_gravity * fallback_rotation_time
                                )) + 1
                                fallback_has_time = (
                                    fallback_rotation_drop is not None
                                    and int(fallback_rotation_drop[2]) > fallback_required_rows
                                )
                                if fallback_has_time:
                                    pre_position_fallback = True
                                    print(
                                        f"  Пред-позиционирование не дошло до x={pre_rotation_x}, "
                                        f"но фактическая поза x={pre_actual_x}, y={pre_obs.active.y} "
                                        f"подтверждена; поворот даст x≈{fallback_rotated_x}. "
                                        "Проверяю поворот из реальной позиции, затем пересчитаю маршрут."
                                    )
                                else:
                                    pre_error = (
                                        f"целевая колонка x={pre_rotation_x} не достигнута "
                                        f"(факт x={pre_actual_x}); безопасного временного запаса "
                                        f"для поворота из фактической позиции нет"
                                    )

                            if (pre_error or not pre_pose_safe
                                    or (pre_actual_x != pre_rotation_x and not pre_position_fallback)):
                                board_delta_detail = "неизвестно"
                                if pre_obs is not None and pre_obs.locked_board is not None:
                                    observed_board = np.asarray(pre_obs.locked_board, dtype=np.uint8)
                                    expected_board_array = np.asarray(obs.locked_board, dtype=np.uint8)
                                    if observed_board.shape == expected_board_array.shape:
                                        board_delta_detail = str(int(np.count_nonzero(
                                            observed_board != expected_board_array
                                        )))
                                actual_pose_detail = (
                                    f"трекер видит {pre_obs.active.name} "
                                    f"rot={pre_obs.active.rotation}, x={pre_obs.active.x}, "
                                    f"y={pre_obs.active.y}"
                                    if pre_obs is not None and pre_obs.active is not None
                                    else "трекер не вернул активную фигуру"
                                )
                                reason_parts = []
                                if pre_error:
                                    reason_parts.append(pre_error)
                                reason_parts.append(
                                    f"старт x={pre_start_x}; {actual_pose_detail}"
                                )
                                reason_parts.append(
                                    f"цель x={pre_rotation_x}; изменение закреплённого поля="
                                    f"{board_delta_detail} кл.; pose-safe={pre_pose_safe}"
                                )
                                reason = "; ".join(reason_parts)
                                print(
                                    f"СТОП: не удалось безопасно подтвердить пред-позиционирование "
                                    f"x={pre_rotation_x} ({reason}); Space не отправлялся."
                                )
                                if recover_after_agent_stop(
                                    "pre_rotation_position", reason,
                                    observed=pre_obs if pre_obs is not None else obs,
                                    board=obs.locked_board, target=move,
                                ):
                                    continue
                                break

                            previous_y = pre_start_y
                            current = pre_obs.active
                            obs = pre_obs
                            frame = pre_frame
                            pose_obs = pre_obs
                            gravity_rate_estimate = _update_gravity_rate(
                                gravity_rate_estimate,
                                max(0, int(current.y) - previous_y),
                                pre_move_elapsed,
                            )
                            if not pre_position_fallback:
                                if pre_rotation_adjustment:
                                    print(
                                        f"  Пред-позиционирование подтверждено: x={current.x}, "
                                        f"y={current.y}; после поворота ожидается x≈"
                                        f"{expected_after_turn_x}, затем доводка до x={move.x}."
                                    )
                                else:
                                    print(
                                        f"  Пред-позиционирование подтверждено: x={current.x}, "
                                        f"y={current.y}; после поворота ожидается целевая x={move.x}."
                                    )

                if current.rotation != move.rotation:
                    print("  Поворачиваю W с отдельной проверкой каждого шага")
                    rotation_start = time.monotonic()
                    rotation_start_y = current.y
                    current, rotated_obs, rotate_error = rotate_until_target(
                        controller, capture, config, current, move.rotation,
                        rotations_count, obs.locked_board,
                        urgent=_urgent_control_mode(current, gravity_rate_estimate),
                        high_gravity=_high_gravity_mode(current, gravity_rate_estimate),
                        diagnostics_path=diagnostics_path,
                        move_number=moves_done + 1,
                    )
                    rotation_elapsed = max(0.001, time.monotonic() - rotation_start)
                    rotation_drift = max(0, current.y - rotation_start_y) if current is not None else 0
                    gravity_rate_estimate = _update_gravity_rate(
                        gravity_rate_estimate, rotation_drift, rotation_elapsed
                    )
                    if rotate_error:
                        print(f"СТОП: {rotate_error}; Space не отправлялся.")
                        if recover_after_agent_stop(
                            "rotation_verification", rotate_error,
                            observed=rotated_obs if rotated_obs is not None else obs,
                            board=obs.locked_board, target=move,
                        ):
                            continue
                        break
                    if rotated_obs is None or rotated_obs.locked_board is None:
                        reason = "после поворота не подтверждено неизменное закреплённое поле"
                        print(f"СТОП: {reason}; Space не отправлялся.")
                        if recover_after_agent_stop(
                            "rotation_locked_board_missing", reason,
                            observed=rotated_obs if rotated_obs is not None else obs,
                            board=obs.locked_board, target=move,
                        ):
                            continue
                        break
                    pose_obs = rotated_obs

                working_locked_board = pose_obs.locked_board
                if working_locked_board is None:
                    reason = "не удалось восстановить закреплённое поле после поворота"
                    print(f"СТОП: {reason}; Space не отправлялся.")
                    if recover_after_agent_stop(
                        "locked_board_recovery", reason, observed=pose_obs,
                        board=obs.locked_board, target=move,
                    ):
                        continue
                    break
                board_delta = int(np.count_nonzero(
                    np.asarray(working_locked_board, dtype=np.uint8) !=
                    np.asarray(obs.locked_board, dtype=np.uint8)
                ))
                if board_delta:
                    reason = (
                        f"после поворота изменилось закреплённое поле на {board_delta} клеток; "
                        "распознавание фигуры неоднозначно"
                    )
                    print(f"СТОП: {reason}. Space не отправлялся.")
                    if recover_after_agent_stop(
                        "locked_board_changed_after_rotation", reason,
                        observed=pose_obs, board=working_locked_board, target=move,
                    ):
                        continue
                    break

                # Re-plan after rotation from the actual observed pose. The
                # planner now receives a real-time movement budget, calculated
                # from observed gravity and the controller's tap latency.
                postmessage_fast_mode = hasattr(controller, "user32")
                urgent_mode = _urgent_control_mode(current, gravity_rate_estimate) or postmessage_fast_mode
                high_gravity_mode = _high_gravity_mode(current, gravity_rate_estimate)
                step_seconds = _horizontal_step_seconds(
                    controller, urgent_mode, high_gravity=high_gravity_mode
                )
                max_steps = _horizontal_step_budget(
                    working_locked_board, current, gravity_rate_estimate,
                    step_seconds, capture_latency=capture_latency_estimate,
                )
                route_started = time.perf_counter()
                reachable_move = None

                # Preserve the strategy's exact target whenever it remains
                # reachable from the *actual* post-rotation pose. Previously,
                # only cached moves received this check; fresh plans were always
                # replaced by a second, one-orientation search that could choose
                # a different column even when the original target was viable.
                if can_reach_position(
                    working_locked_board, current.name, current.x, current.y,
                    current.rotation, move.x,
                    gravity_rate=gravity_rate_estimate,
                    horizontal_step_seconds=step_seconds,
                    max_horizontal_steps=max_steps,
                ):
                    planned_outcome = drop_and_lock(
                        working_locked_board, current.name, move.x,
                        current.rotation, start_y=current.y
                    )
                    if planned_outcome is not None:
                        planned_lines = planned_outcome[1]
                        planned_drop = planned_outcome[2]
                        reachable_move = Move(
                            move.rotation, move.x, move.value,
                            planned_lines, planned_drop,
                            score_for_placement(planned_lines, planned_drop),
                        )
                        route_label = "Предрассчитанный" if cached_plan_used else "Выбранный"
                        print(
                            f"  {route_label} маршрут x={move.x} подтверждён "
                            "как достижимый из фактической позиции."
                        )

                # If the observed spawn is late, the board changed, or the
                # cached route is no longer reachable, compute a fresh safe
                # destination from the real piece pose.
                if reachable_move is None:
                    reachable_move = best_reachable_move(
                        working_locked_board, current.name, next_piece,
                        start_x=current.x, start_y=current.y, rotation=current.rotation,
                        max_horizontal_steps=max_steps,
                        gravity_rate=gravity_rate_estimate,
                        horizontal_step_seconds=step_seconds,
                        next_spawn_y=0,
                    )
                route_elapsed_ms = (time.perf_counter() - route_started) * 1000.0
                if reachable_move is None:
                    reason = (
                        f"из подтверждённой позиции rot={current.rotation}, "
                        f"x={current.x}, y={current.y} нет безопасного достижимого сброса"
                    )
                    print(f"СТОП: {reason}; Space не отправлялся.")
                    if recover_after_agent_stop(
                        "no_reachable_drop", reason, observed=pose_obs,
                        board=working_locked_board, target=move,
                    ):
                        continue
                    break
                if reachable_move.x != move.x:
                    print(f"  Время до приземления ограничивает маршрут: x={move.x} -> "
                          f"стратегически лучший достижимый x={reachable_move.x}.")
                move = reachable_move
                print(f"  Перепланирование по фактической позиции: {route_elapsed_ms:.2f} мс; "
                      f"лимит горизонтальных клеток={max_steps if max_steps is not None else 'без ограничения'}")

                delta_x = move.x - current.x
                confirmed_frame = frame
                confirmed_obs = pose_obs
                if delta_x:
                    movement_failed = False
                    movement_trace = {"attempts": [], "samples": [], "_frames": []}
                    stay_fallback_used = False
                    initial_target_x = int(move.x)
                    move_key = 'D' if delta_x > 0 else 'A'
                    print(f"  Пакетный сдвиг {move_key}: {abs(delta_x)} клет(ок)" +
                          (" (быстрый режим с первого хода)" if hasattr(controller, "user32") else
                           (" (быстрый режим)" if urgent_mode else "")))

                    def send_and_confirm(delta: int, *, retry: bool = False, final_retry: bool = False):
                        """Send a bounded A/D action and trace every fresh frame used to confirm it."""
                        nonlocal capture_latency_estimate
                        action_started_local = time.monotonic()
                        postmessage_fast = hasattr(controller, "user32")
                        set_high_gravity = getattr(controller, "set_high_gravity_mode", None)
                        if callable(set_high_gravity):
                            set_high_gravity(high_gravity_mode)

                        attempt_number = len(movement_trace["attempts"]) + 1
                        phase = "final_retry" if final_retry else ("retry" if retry else "initial")
                        drop_before = drop_and_lock(
                            working_locked_board, current.name, current.x,
                            current.rotation, start_y=current.y,
                        )
                        remaining_drop = int(drop_before[2]) if drop_before is not None else None
                        estimated_land_seconds = (
                            remaining_drop / max(4.0, float(gravity_rate_estimate))
                            if remaining_drop is not None and high_gravity_mode else None
                        )
                        attempt_record = {
                            "attempt": attempt_number,
                            "phase": phase,
                            "delta": int(delta),
                            "key": "D" if delta > 0 else "A",
                            "from": {
                                "piece": current.name, "x": int(current.x),
                                "y": int(current.y), "rotation": int(current.rotation),
                                "visible_cells": len(current.cells),
                            },
                            "gravity_rate_before": round(float(gravity_rate_estimate), 4),
                            "remaining_drop_before": remaining_drop,
                            "estimated_time_to_land_seconds": (
                                round(float(estimated_land_seconds), 4)
                                if estimated_land_seconds is not None else None
                            ),
                            "capture_latency_before": round(float(capture_latency_estimate), 4),
                            "input_profile": None,
                        }
                        movement_trace["attempts"].append(attempt_record)

                        if postmessage_fast:
                            if final_retry and abs(delta) == 1:
                                final_action = getattr(
                                    controller, "move_horizontal_final_retry",
                                    getattr(controller, "move_horizontal_retry", controller.move_horizontal),
                                )
                                final_action(delta)
                                attempt_record["input_profile"] = "final_retry_50-55ms"
                            elif retry and abs(delta) == 1:
                                retry_action = getattr(
                                    controller, "move_horizontal_retry",
                                    getattr(controller, "move_horizontal_fast_correction",
                                            controller.move_horizontal_urgent),
                                )
                                retry_action(delta)
                                attempt_record["input_profile"] = "retry_30-35ms"
                            elif high_gravity_mode:
                                urgent_action = getattr(
                                    controller, "move_horizontal_urgent",
                                    getattr(controller, "move_horizontal_high_gravity",
                                            controller.move_horizontal_fast),
                                )
                                urgent_action(delta)
                                attempt_record["input_profile"] = "high_gravity_27-30ms"
                            else:
                                fast_action = getattr(
                                    controller, "move_horizontal_fast",
                                    getattr(controller, "move_horizontal_high_gravity",
                                            controller.move_horizontal_urgent),
                                )
                                fast_action(delta)
                                attempt_record["input_profile"] = "fast_22-24ms"
                        elif retry and abs(delta) == 1:
                            retry_move = getattr(
                                controller, "move_horizontal_correction",
                                getattr(controller, "move_horizontal_retry", controller.move_horizontal),
                            )
                            retry_move(delta)
                            attempt_record["input_profile"] = "foreground_retry"
                        elif urgent_mode:
                            fast_move = getattr(controller, "move_horizontal_urgent", controller.move_horizontal)
                            fast_move(delta)
                            attempt_record["input_profile"] = "foreground_urgent"
                        else:
                            batch_move = getattr(controller, "move_horizontal_batched", controller.move_horizontal)
                            batch_move(delta)
                            attempt_record["input_profile"] = "foreground_batch"

                        input_elapsed = max(0.0, time.monotonic() - action_started_local)
                        attempt_record["input_elapsed_ms"] = round(input_elapsed * 1000.0, 1)
                        capture_started = time.monotonic()
                        diagnostic_context = {
                            "turn": int(moves_done + 1),
                            "attempt": attempt_number,
                            "phase": phase,
                            "delta": int(delta),
                            "key": "D" if delta > 0 else "A",
                            "start_x": int(current.x),
                            "start_y": int(current.y),
                            "gravity_rate": round(float(gravity_rate_estimate), 3),
                        }
                        if postmessage_fast:
                            if high_gravity_mode:
                                # Keep a short loop when the piece is almost down,
                                # but stop treating a 2-frame timeout as proof that
                                # an already-posted key was ignored.
                                if estimated_land_seconds is not None and estimated_land_seconds >= 0.60:
                                    if final_retry:
                                        adaptive_grace, adaptive_settle, confirm_frames = 0.125, 0.025, 12
                                    else:
                                        adaptive_grace, adaptive_settle, confirm_frames = 0.060, 0.012, 8
                                elif estimated_land_seconds is not None and estimated_land_seconds >= 0.30:
                                    if final_retry:
                                        adaptive_grace, adaptive_settle, confirm_frames = 0.060, 0.014, 7
                                    else:
                                        adaptive_grace, adaptive_settle, confirm_frames = 0.035, 0.008, 5
                                else:
                                    if final_retry:
                                        adaptive_grace, adaptive_settle, confirm_frames = 0.025, 0.006, 4
                                    else:
                                        adaptive_grace, adaptive_settle, confirm_frames = 0.014, 0.003, 3
                            else:
                                adaptive_grace = max(0.040, min(0.100, capture_latency_estimate * 1.20))
                                adaptive_settle = max(0.012, min(0.035, capture_latency_estimate * 0.45))
                                confirm_frames = max(8, min(11, int(round(adaptive_grace * 75.0)) + 4))
                            out_frame, out_obs, out_error = wait_for_stable_active_pose(
                                capture, config, current, current.name,
                                working_locked_board, current.x,
                                stable_frames=2,
                                max_frames=confirm_frames,
                                max_y_drift=22.0,
                                previous_x=current.x,
                                no_progress_grace_seconds=adaptive_grace,
                                min_settle_seconds=adaptive_settle,
                                motion_direction=1 if delta > 0 else -1,
                                diagnostic_trace=movement_trace,
                                diagnostic_context=diagnostic_context,
                            )
                            no_horizontal_progress = (
                                out_obs is not None and out_obs.active is not None
                                and int(out_obs.active.x) == int(current.x)
                            )
                            board_changed_during_move = (
                                out_error is not None and "закреплённое поле изменилось" in out_error
                            )
                            if not board_changed_during_move and (out_error is not None or no_horizontal_progress):
                                late_reference = (
                                    out_obs.active if out_obs is not None and out_obs.active is not None
                                    and out_obs.active.name == current.name else current
                                )
                                if high_gravity_mode:
                                    if estimated_land_seconds is not None and estimated_land_seconds >= 0.60:
                                        lag_grace_frames = 12 if final_retry else 9
                                        late_no_progress_grace = 0.160 if final_retry else 0.095
                                        late_min_settle = 0.035 if final_retry else 0.020
                                    elif estimated_land_seconds is not None and estimated_land_seconds >= 0.30:
                                        lag_grace_frames = 7 if final_retry else 5
                                        late_no_progress_grace = 0.070 if final_retry else 0.045
                                        late_min_settle = 0.015 if final_retry else 0.010
                                    else:
                                        lag_grace_frames = 3 if final_retry else 2
                                        late_no_progress_grace = 0.025 if final_retry else 0.018
                                        late_min_settle = 0.006 if final_retry else 0.004
                                else:
                                    lag_grace_frames = min(
                                        12, max(8, int(round(capture_latency_estimate * 30.0)))
                                    )
                                    late_no_progress_grace = max(
                                        0.070, min(0.150, adaptive_grace * 1.35)
                                    )
                                    late_min_settle = max(
                                        0.025, min(0.055, adaptive_settle * 1.50)
                                    )
                                print(f"  Подтверждение задержалось/нет сдвига; пассивная "
                                      f"проверка до {lag_grace_frames} свежих кадров "
                                      "без повторного A/D.")
                                late_frame, late_obs, late_error = wait_for_stable_active_pose(
                                    capture, config, late_reference, current.name,
                                    working_locked_board, late_reference.x,
                                    stable_frames=2,
                                    max_frames=lag_grace_frames,
                                    max_y_drift=26.0,
                                    previous_x=current.x,
                                    no_progress_grace_seconds=late_no_progress_grace,
                                    min_settle_seconds=late_min_settle,
                                    motion_direction=1 if delta > 0 else -1,
                                    diagnostic_trace=movement_trace,
                                    diagnostic_context={**diagnostic_context, "phase": phase + "_passive"},
                                )
                                if late_error is None:
                                    out_frame, out_obs, out_error = late_frame, late_obs, None
                                elif out_error is None:
                                    out_error = f"пассивная проверка не подтвердила новый X: {late_error}"
                                else:
                                    out_error = (
                                        f"первое ожидание: {out_error}; "
                                        f"пассивная проверка: {late_error}"
                                    )
                        else:
                            out_frame, out_obs, out_error = wait_for_stable_active_pose(
                                capture, config, current, current.name,
                                working_locked_board, current.x,
                                stable_frames=4,
                                max_frames=36,
                                max_y_drift=22.0,
                                previous_x=current.x,
                                no_progress_grace_seconds=0.20,
                                min_settle_seconds=0.075,
                                motion_direction=1 if delta > 0 else -1,
                                diagnostic_trace=movement_trace,
                                diagnostic_context=diagnostic_context,
                            )

                        capture_elapsed = max(0.005, time.monotonic() - capture_started)
                        capture_sample = min(0.450, capture_elapsed)
                        capture_latency_estimate = max(
                            0.008, min(0.450, 0.65 * capture_latency_estimate + 0.35 * capture_sample)
                        )
                        elapsed_local = max(0.001, time.monotonic() - action_started_local)
                        final_active = out_obs.active if out_obs is not None else None
                        attempt_record.update({
                            "capture_elapsed_ms": round(capture_elapsed * 1000.0, 1),
                            "total_elapsed_ms": round(elapsed_local * 1000.0, 1),
                            "capture_latency_after": round(float(capture_latency_estimate), 4),
                            "result_error": out_error,
                            "observed": None if final_active is None else {
                                "piece": final_active.name, "x": int(final_active.x),
                                "y": int(final_active.y), "rotation": int(final_active.rotation),
                                "visible_cells": len(final_active.cells),
                            },
                            "vision_debug": (
                                str(out_obs.debug_message)[:300] if out_obs is not None else None
                            ),
                        })
                        return out_frame, out_obs, out_error, elapsed_local

                    # Phase 1: one compact batch in the planned direction.
                    # Phase 2: if the batch undershoots, finish the SAME
                    # destination with one-cell taps in the original direction.
                    # We never send the opposite key to chase an overshoot: an
                    # overshot piece is re-planned from its real observed pose.
                    direction = 1 if delta_x > 0 else -1
                    no_progress_attempts = 0
                    initial_action_x = int(current.x)
                    followup_steps = 0
                    max_followup_steps = max(1, min(WIDTH * 2, int(args.move_correction_attempts)))

                    def update_confirmed_pose(out_frame, check, elapsed, action_label: str) -> bool:
                        nonlocal current, confirmed_frame, confirmed_obs, gravity_rate_estimate
                        if check is None or check.active is None or check.locked_board is None:
                            detail = check.debug_message if check is not None else "нет свежего кадра"
                            print(f"  {action_label} не подтверждён: {detail}.")
                            return False
                        if check.active.rotation != move.rotation:
                            print(f"  {action_label}: ориентация изменилась на {check.active.rotation}; "
                                  "дальнейшие A/D запрещены.")
                            return False
                        observed_board = np.asarray(check.locked_board, dtype=np.uint8)
                        if observed_board.shape != np.asarray(working_locked_board).shape or not np.array_equal(
                                observed_board, np.asarray(working_locked_board, dtype=np.uint8)):
                            print(f"  {action_label}: закреплённое поле изменилось; "
                                  "дальнейшие A/D запрещены.")
                            return False
                        previous_y = current.y
                        current = check.active
                        confirmed_frame, confirmed_obs = out_frame, check
                        vertical_drift = max(0, current.y - previous_y)
                        gravity_rate_estimate = _update_gravity_rate(
                            gravity_rate_estimate, vertical_drift, elapsed
                        )
                        if vertical_drift > 0:
                            print(f"  Гравитация: +{vertical_drift} строк(и), y={current.y}; "
                                  f"скорость≈{gravity_rate_estimate:.1f} клеток/с.")
                        return True

                    out_frame, check, sync_error, elapsed = send_and_confirm(delta_x)
                    if sync_error is not None:
                        detail = sync_error or (check.debug_message if check is not None else "нет свежего кадра")
                        print(f"СТОП: не удалось синхронизировать первый пакет A/D: {detail}; "
                              "Space не отправлялся.")
                        movement_failed = True
                    elif not update_confirmed_pose(out_frame, check, elapsed, "Пакет A/D"):
                        movement_failed = True
                    elif int(current.x) == initial_action_x:
                        no_progress_attempts = 1
                        print("  Первый пакет не дал горизонтального движения; "
                              "следующая попытка будет усиленным одиночным шагом.")

                    while not movement_failed and int(current.x) != initial_target_x:
                        remaining = _same_direction_remaining(
                            initial_target_x, int(current.x), direction
                        )
                        if remaining is None:
                            reverse_direction = _overshoot_recovery_direction(
                                initial_target_x, current.x, direction
                            )
                            recovered = False
                            if reverse_direction is not None:
                                correction_step = _horizontal_step_seconds(
                                    controller, urgent_mode, correction=True,
                                    high_gravity=high_gravity_mode,
                                )
                                feedback_capture = min(0.090, max(0.025, capture_latency_estimate))
                                if can_reach_position(
                                        working_locked_board, current.name, current.x, current.y,
                                        current.rotation, initial_target_x,
                                        gravity_rate=gravity_rate_estimate,
                                        horizontal_step_seconds=correction_step + feedback_capture):
                                    reverse_key = "D" if reverse_direction > 0 else "A"
                                    print(f"  Промах на 1 клетку (x={current.x} вместо x={initial_target_x}); "
                                          f"проверяю одну безопасную коррекцию {reverse_key}.")
                                    previous_x = int(current.x)
                                    out_frame, check, sync_error, elapsed = send_and_confirm(
                                        reverse_direction, retry=True
                                    )
                                    followup_steps += 1
                                    if sync_error is not None:
                                        detail = sync_error or (
                                            check.debug_message if check is not None else "нет свежего кадра"
                                        )
                                        print(f"  Обратная коррекция не подтверждена: {detail}.")
                                        movement_failed = True
                                        break
                                    if not update_confirmed_pose(out_frame, check, elapsed, "Обратная коррекция"):
                                        movement_failed = True
                                        break
                                    recovered = int(current.x) == initial_target_x
                                    if recovered:
                                        print(f"  Целевая колонка восстановлена: x={current.x}.")
                                    else:
                                        print(f"  Обратная коррекция не вернула фигуру к цели "
                                              f"(было x={previous_x}, стало x={current.x}); "
                                              "пересчитываю сброс из фактической позиции.")
                            if not recovered:
                                print(f"  Фигура прошла целевую колонку x={initial_target_x} и оказалась в x={current.x}; "
                                      "дальнейшие корректировки прекращены, пересчитываю сброс из фактической позиции.")
                            break
                        if remaining == 0:
                            break
                        if followup_steps >= max_followup_steps:
                            print(f"  Лимит дополнительных шагов ({max_followup_steps}) достигнут; "
                                  f"цель x={initial_target_x} пока не достигнута.")
                            break

                        urgent_mode = _urgent_control_mode(current, gravity_rate_estimate) or hasattr(controller, "user32")
                        high_gravity_mode = _high_gravity_mode(current, gravity_rate_estimate)
                        final_retry = no_progress_attempts >= 2
                        retry_drop = drop_and_lock(
                            working_locked_board, current.name, current.x,
                            current.rotation, start_y=current.y,
                        )
                        retry_remaining_drop = int(retry_drop[2]) if retry_drop is not None else 0
                        retry_time_to_land = (
                            retry_remaining_drop / max(4.0, float(gravity_rate_estimate))
                            if high_gravity_mode else float("inf")
                        )
                        if final_retry and retry_time_to_land < 0.90:
                            print(
                                f"  Финальный импульс A/D пропущен: до приземления "
                                f"≈{retry_time_to_land:.2f} с; перехожу к безопасному "
                                "пересчёту из текущей позиции."
                            )
                            break
                        correction_step = _horizontal_step_seconds(
                            controller, urgent_mode, correction=True,
                            high_gravity=high_gravity_mode,
                            final_retry=final_retry,
                        )
                        if hasattr(controller, "user32"):
                            if final_retry:
                                # Budget for both the longer key pulse and the
                                # full confirmation grace, not just one screenshot.
                                feedback_capture = min(0.360, max(0.280, capture_latency_estimate * 2.20))
                            elif high_gravity_mode and retry_time_to_land >= 0.60:
                                feedback_capture = min(0.120, max(0.060, capture_latency_estimate * 1.20))
                            else:
                                feedback_capture = min(0.040, max(0.020, capture_latency_estimate))
                        elif high_gravity_mode:
                            feedback_capture = min(0.026, max(0.016, capture_latency_estimate))
                        else:
                            feedback_capture = max(0.075, capture_latency_estimate)

                        # Finish every remaining cell in the same direction as
                        # one compact A/D batch. The previous loop sent one tap,
                        # waited for screenshots, then repeated the cycle for
                        # every single cell. At level 11+ that wasted multiple
                        # gravity ticks per placement.
                        # After a batch produced no confirmed movement, probe
                        # with one stronger single-cell pulse before sending any
                        # further multi-cell sequence. This avoids repeating a
                        # whole missed batch and keeps gravity-time exposure low.
                        batch_cells = (
                            1 if no_progress_attempts > 0
                            else min(abs(remaining), max_followup_steps - followup_steps)
                        )
                        batch_delta = direction * batch_cells
                        feedback_per_cell = feedback_capture / max(1, batch_cells)
                        feedback_step_seconds = correction_step + feedback_per_cell
                        if not can_reach_position(
                                working_locked_board, current.name, current.x, current.y,
                                current.rotation, initial_target_x,
                                gravity_rate=gravity_rate_estimate,
                                horizontal_step_seconds=feedback_step_seconds):
                            print(f"  Цель x={initial_target_x} больше недостижима с y={current.y}; "
                                  "пересчитываю безопасный сброс по фактической позиции.")
                            break

                        correction_key = "D" if direction > 0 else "A"
                        print(f"  Пакетная доводка {correction_key}: {batch_cells} "
                              f"клет. одним пакетом (до цели x={initial_target_x}; факт x={current.x}).")
                        previous_x = int(current.x)
                        out_frame, check, sync_error, elapsed = send_and_confirm(
                            batch_delta, retry=(no_progress_attempts > 0),
                            final_retry=final_retry,
                        )
                        followup_steps += batch_cells
                        if sync_error is not None:
                            detail = sync_error or (check.debug_message if check is not None else "нет свежего кадра")
                            print(f"  Не удалось подтвердить пакетную доводку: {detail}.")
                            movement_failed = True
                            break
                        if not update_confirmed_pose(out_frame, check, elapsed, "Пакетная доводка"):
                            movement_failed = True
                            break

                        moved = int(current.x) - previous_x
                        if moved == 0:
                            no_progress_attempts += 1
                            print(f"  Пакет не сдвинул фигуру "
                                  f"({no_progress_attempts}/3 подтверждённых попыток без прогресса).")
                            if no_progress_attempts >= 3:
                                print("  Даже финальный восстановительный импульс не дал прогресса; "
                                      "дальше клавиши не отправляются.") 
                                break
                        elif moved * direction < 0:
                            print("  Наблюдаемое движение оказалось противоположным команде; "
                                  "повторные клавиши не отправляются.")
                            break
                        elif abs(moved) > batch_cells:
                            reverse_direction = _overshoot_recovery_direction(
                                initial_target_x, current.x, direction
                            )
                            if reverse_direction is not None:
                                print(f"  Пакет прошёл цель на одну клетку (x={current.x}); "
                                      "проверяю ограниченную обратную коррекцию.")
                                continue
                            print(f"  Пакет сместил фигуру на {moved} клетки; "
                                  "повторные нажатия прекращены до перепланирования.")
                            break
                        else:
                            no_progress_attempts = 0

                    if movement_failed:
                        _append_movement_trace(
                            diagnostics_path, movement_trace, "horizontal_move_sync_lost", {
                                "move_number": int(moves_done + 1),
                                "reason": "не удалось подтвердить A/D по активной фигуре или неизменному полю",
                                "piece": current.name,
                                "actual_x": int(current.x),
                                "intended_x": int(initial_target_x),
                                "y": int(current.y),
                                "gravity_rate_cells_per_second": round(float(gravity_rate_estimate), 4),
                                "locked_board_rows": _diagnostic_board_rows(working_locked_board),
                            },
                        )
                        # At very high levels the piece can touch/lock on the stack
                        # while a long A/D batch is being confirmed. A failed
                        # delta-track must not be "repaired" with blind inputs.
                        # First reacquire the same falling piece or the next spawn.
                        if args.continuous and execute and hasattr(controller, "user32"):
                            print(
                                "  Потерян трекинг после A/D; восстанавливаю фактическую "
                                "позицию/следующий спавн без дополнительных нажатий."
                            )
                            recovery_started = time.monotonic()
                            reacquired = wait_for_active_piece(
                                capture, config, timeout=0.45
                            )
                            if reacquired is not None:
                                reacquired_frame, reacquired_obs = reacquired
                                candidate = reacquired_obs.active
                                candidate_board = reacquired_obs.locked_board
                                same_falling_piece = False
                                if (candidate is not None and candidate_board is not None
                                        and candidate.name == current.name
                                        and candidate.rotation == current.rotation
                                        and len(candidate.cells) == 4
                                        and int(candidate.y) > int(current.y)):
                                    observed_candidate_board = np.asarray(
                                        candidate_board, dtype=np.uint8
                                    )
                                    expected_candidate_board = np.asarray(
                                        working_locked_board, dtype=np.uint8
                                    )
                                    color_distance = float(np.linalg.norm(
                                        np.asarray(candidate.rgb, dtype=float)
                                        - np.asarray(current.rgb, dtype=float)
                                    ))
                                    same_falling_piece = (
                                        observed_candidate_board.shape == expected_candidate_board.shape
                                        and np.array_equal(
                                            observed_candidate_board,
                                            expected_candidate_board
                                        )
                                        and color_distance <= 95.0
                                        and drop_and_lock(
                                            expected_candidate_board.tolist(),
                                            candidate.name, int(candidate.x),
                                            int(candidate.rotation),
                                            start_y=int(candidate.y),
                                        ) is not None
                                    )
                                if same_falling_piece:
                                    verified_frame, verified_obs, verify_error = (
                                        wait_for_stable_active_pose(
                                            capture, config, candidate, current.name,
                                            working_locked_board,
                                            expected_x=int(candidate.x),
                                            stable_frames=2, max_frames=6,
                                            max_y_drift=22.0,
                                            previous_x=None,
                                            no_progress_grace_seconds=0.0,
                                            min_settle_seconds=0.012,
                                            motion_direction=None,
                                        )
                                    )
                                    verified_active = (
                                        verified_obs.active
                                        if verified_obs is not None else None
                                    )
                                    verified_board = (
                                        np.asarray(verified_obs.locked_board, dtype=np.uint8)
                                        if verified_obs is not None
                                        and verified_obs.locked_board is not None else None
                                    )
                                    if (verify_error is None and verified_active is not None
                                            and verified_active.name == current.name
                                            and verified_active.rotation == current.rotation
                                            and int(verified_active.y) > int(candidate.y)
                                            and verified_board is not None
                                            and np.array_equal(
                                                verified_board,
                                                np.asarray(working_locked_board, dtype=np.uint8)
                                            )
                                            and drop_and_lock(
                                                working_locked_board, verified_active.name,
                                                int(verified_active.x),
                                                int(verified_active.rotation),
                                                start_y=int(verified_active.y),
                                            ) is not None):
                                        gravity_rate_estimate = _update_gravity_rate(
                                            gravity_rate_estimate,
                                            max(0, int(verified_active.y) - int(current.y)),
                                            max(0.008, time.monotonic() - recovery_started),
                                        )
                                        pending_detected = (verified_frame, verified_obs)
                                        precomputed_next_plan = None
                                        print(
                                            f"  Трекинг восстановлен: {verified_active.name} "
                                            f"rot={verified_active.rotation}, x={verified_active.x}, "
                                            f"y={verified_active.y}; следующий расчёт будет по реальной позе."
                                        )
                                        continue

                            # If the active piece locked from gravity before it could
                            # reach its planned column, wait for a centred next spawn.
                            # wait_for_new_piece verifies a changed, stable board and
                            # rebases the planner to that observed board; no Space is sent.
                            recovered_spawn = wait_for_new_piece(
                                capture, config, working_locked_board,
                                timeout=2.4,
                                expected_next_piece=next_piece,
                                previous_locked_board=working_locked_board,
                            )
                            if recovered_spawn is not None:
                                pending_detected = recovered_spawn
                                precomputed_next_plan = None
                                moves_done += 1
                                print(
                                    "  Предыдущая фигура успела зафиксироваться гравитацией "
                                    "до Space; поле и следующая фигура подтверждены по экрану. "
                                    "Продолжаю с фактического поля."
                                )
                                continue

                            if args.auto_restart:
                                _game_over_found, restarted = restart_game_from_game_over(
                                    capture, config, controller, timeout=4.0
                                )
                                if restarted is not None:
                                    pending_detected = restarted
                                    precomputed_next_plan = None
                                    gravity_rate_estimate = 0.0
                                    continue
                        break

                    if int(current.x) != initial_target_x:
                        # Never silently replace the strategic target with the
                        # current column. Re-run the full reachable-placement
                        # planner against the observed pose and actual gravity.
                        # A drop at the current x is permitted only when that
                        # fresh planner independently selects it as best.
                        recovery_step = _horizontal_step_seconds(
                            controller, _urgent_control_mode(current, gravity_rate_estimate),
                            high_gravity=_high_gravity_mode(current, gravity_rate_estimate),
                        )
                        recovery_budget = _horizontal_step_budget(
                            working_locked_board, current, gravity_rate_estimate,
                            recovery_step, capture_latency=capture_latency_estimate,
                        )
                        recovery_move = best_reachable_move(
                            working_locked_board, current.name, next_piece,
                            start_x=current.x, start_y=current.y,
                            rotation=current.rotation,
                            max_horizontal_steps=recovery_budget,
                            gravity_rate=gravity_rate_estimate,
                            horizontal_step_seconds=recovery_step,
                            next_spawn_y=0,
                        )
                        if recovery_move is None or int(recovery_move.x) != int(current.x):
                            planned_x = (
                                "нет допустимого размещения"
                                if recovery_move is None else str(recovery_move.x)
                            )
                            # If A/D was genuinely missed, do not end the run
                            # merely because the original best column is still
                            # preferred. A fully observed, four-cell piece may
                            # be hard-dropped in its current column when a
                            # stay-only simulation independently proves it safe.
                            verified_active = (
                                confirmed_obs.active
                                if confirmed_obs is not None else None
                            )
                            verified_board = (
                                np.asarray(confirmed_obs.locked_board, dtype=np.uint8)
                                if confirmed_obs is not None and confirmed_obs.locked_board is not None
                                else None
                            )
                            expected_locked = np.asarray(working_locked_board, dtype=np.uint8)
                            verified_stay_pose = (
                                verified_active is not None
                                and verified_active.name == current.name
                                and int(verified_active.x) == int(current.x)
                                and int(verified_active.rotation) == int(current.rotation)
                                and int(verified_active.y) >= 0
                                and len(verified_active.cells) == 4
                                and verified_board is not None
                                and verified_board.shape == expected_locked.shape
                                and np.array_equal(verified_board, expected_locked)
                            )
                            stay_outcome = (
                                drop_and_lock(
                                    working_locked_board, current.name, current.x,
                                    current.rotation, start_y=current.y,
                                )
                                if verified_stay_pose else None
                            )
                            stay_move = None
                            if stay_outcome is not None:
                                stay_move = best_reachable_move(
                                    working_locked_board, current.name, next_piece,
                                    start_x=current.x, start_y=current.y,
                                    rotation=current.rotation,
                                    max_horizontal_steps=0,
                                    gravity_rate=0.0,
                                    horizontal_step_seconds=0.0,
                                    next_spawn_y=0,
                                )
                            if (stay_move is not None
                                    and int(stay_move.x) == int(current.x)
                                    and int(stay_move.rotation) == int(current.rotation)):
                                move = stay_move
                                recovery_move = stay_move
                                stay_fallback_used = True
                                print(
                                    f"  Цель x={initial_target_x} не достигнута (факт x={current.x}), "
                                    f"повторный план хотел x={planned_x}; но текущая поза "
                                    f"{current.name} rot={current.rotation}, x={current.x}, y={current.y} "
                                    "полностью подтверждена, поле не изменилось, а вертикальный "
                                    "сброс в этой колонке проверен симулятором. Продолжаю без нового A/D."
                                )
                            else:
                                print(f"СТОП: выбранная колонка x={initial_target_x} не достигнута "
                                      f"(факт x={current.x}); повторный стратегический расчёт выбрал "
                                      f"x={planned_x}, а безопасный сброс из текущей колонки "
                                      "не подтверждён. Space не отправлялся.")
                                movement_failed = True
                        else:
                            move = recovery_move
                            print(f"  Полный стратегический пересчёт по фактической позиции "
                                  f"выбрал текущую колонку x={current.x}; размещение подтверждено.")
                    else:
                        print(f"  Сдвиг подтверждён: x={current.x}")

                    if stay_fallback_used:
                        _append_movement_trace(
                            diagnostics_path, movement_trace, "horizontal_move_fallback", {
                                "move_number": int(moves_done + 1),
                                "reason": "целевой X не достигнут; выбран проверенный вертикальный сброс из текущей колонки",
                                "piece": current.name,
                                "rotation": int(current.rotation),
                                "actual_x": int(current.x),
                                "intended_x": int(initial_target_x),
                                "y": int(current.y),
                                "gravity_rate_cells_per_second": round(float(gravity_rate_estimate), 4),
                                "locked_board_rows": _diagnostic_board_rows(working_locked_board),
                            },
                        )
                    elif not movement_failed and len(movement_trace["attempts"]) > 1:
                        _append_movement_trace(
                            diagnostics_path, movement_trace, "horizontal_move_recovered", {
                                "move_number": int(moves_done + 1),
                                "piece": current.name,
                                "actual_x": int(current.x),
                                "intended_x": int(initial_target_x),
                                "y": int(current.y),
                                "gravity_rate_cells_per_second": round(float(gravity_rate_estimate), 4),
                            },
                        )

                    if movement_failed:
                        reason = (
                            "не удалось безопасно подтвердить горизонтальное перемещение/"
                            "коррекцию; Space не отправлялся"
                        )
                        _append_movement_trace(
                            diagnostics_path, movement_trace, "horizontal_move_failed", {
                                "move_number": int(moves_done + 1),
                                "reason": reason,
                                "piece": current.name,
                                "actual_x": int(current.x),
                                "intended_x": int(initial_target_x),
                                "y": int(current.y),
                                "gravity_rate_cells_per_second": round(float(gravity_rate_estimate), 4),
                                "locked_board_rows": _diagnostic_board_rows(working_locked_board),
                            },
                        )
                        if recover_after_agent_stop(
                            "horizontal_movement", reason,
                            observed=confirmed_obs if confirmed_obs is not None else pose_obs,
                            board=working_locked_board, target=move,
                        ):
                            continue
                        break

                # The last pose was already verified after A/D. Re-capturing and
                # demanding another 3 stable frames here used to waste critical
                # time at high levels and could let a landed piece lock/spawn.
                # With no A/D action, pose_obs is the latest verified state (the
                # rotation routine requires two matching fresh frames).
                final_obs = confirmed_obs
                if final_obs is None or final_obs.active is None or final_obs.locked_board is None:
                    reason = "нет подтверждённой позиции перед сбросом"
                    print(f"СТОП: {reason}; Space не отправлялся.")
                    if recover_after_agent_stop(
                        "final_pose_missing", reason, observed=pose_obs,
                        board=working_locked_board, target=move,
                    ):
                        continue
                    break
                frame = confirmed_frame
                if final_obs.active.x != move.x or final_obs.active.rotation != move.rotation:
                    reason = (
                        f"перед сбросом получено rot={final_obs.active.rotation}, "
                        f"x={final_obs.active.x}; требуется rot={move.rotation}, x={move.x}"
                    )
                    print(f"СТОП: проверка не пройдена ({reason}). Space не отправлялся.")
                    if recover_after_agent_stop(
                        "final_pose_mismatch", reason, observed=final_obs,
                        board=final_obs.locked_board, target=move,
                    ):
                        continue
                    break

                score_before = read_integer(frame, config.get("score_roi")) if args.calibrate_score_ocr else None
                lines_before = read_integer(frame, config.get("lines_roi")) if args.calibrate_score_ocr else None
                expected = drop_and_lock(final_obs.locked_board, final_obs.active.name,
                                          move.x, move.rotation, start_y=final_obs.active.y)
                if expected is None:
                    reason = "симулятор не подтверждает безопасное размещение"
                    print(f"СТОП: {reason}; Space не отправлялся.")
                    if recover_after_agent_stop(
                        "simulator_rejected_drop", reason, observed=final_obs,
                        board=final_obs.locked_board, target=move,
                    ):
                        continue
                    break
                expected_board, expected_lines, expected_drop = expected
                precomputed_next_plan = None
                if args.continuous and next_piece is not None:
                    future_started = time.perf_counter()
                    # Cristalix spawns J/L/T in the 180-degree pose used by
                    # the vision tracker; I/O/S/Z spawn at rotation zero.
                    # Use the real spawn orientation so the next-piece planner
                    # minimizes the number of W taps the controller will send.
                    next_spawn_rotation = 2 if next_piece in {"J", "L", "T"} else 0
                    future_move = best_move(
                        expected_board, next_piece, None,
                        start_y=0, next_spawn_y=0,
                        start_rotation=next_spawn_rotation,
                    )
                    future_elapsed_ms = (time.perf_counter() - future_started) * 1000.0
                    if future_move is not None:
                        precomputed_next_plan = (
                            next_piece,
                            np.asarray(expected_board, dtype=np.uint8).copy(),
                            future_move,
                        )
                        print(f"  Следующая {next_piece} уже рассчитана до Space: "
                              f"rot={future_move.rotation}, x={future_move.x}; "
                              f"подготовка={future_elapsed_ms:.2f} мс.")
                controller.hard_drop()
                print("  Space отправлен; ожидаю появления следующей фигуры...")
                spawn_wait_timeout = min(12.0, max(timeout, spawn_confirmation_latency * 1.8 + 1.0))
                if spawn_wait_timeout > timeout + 0.05:
                    print(f"  Сетевая/визуальная задержка повышена: увеличенное ожидание спавна "
                          f"до {spawn_wait_timeout:.1f} с.")
                spawn_wait_started = time.monotonic()
                confirmed = wait_for_new_piece(
                    capture, config, expected_board, spawn_wait_timeout,
                    expected_next_piece=next_piece,
                    previous_locked_board=final_obs.locked_board,
                )

                # A ping spike can postpone the next visible spawn. First check
                # for a real, stable Game Over screen; otherwise keep observing
                # for a little longer without sending any extra key presses.
                if confirmed is None and args.continuous and execute:
                    game_over_found = False
                    if args.auto_restart:
                        game_over_found, restarted = restart_game_from_game_over(
                            capture, config, controller, timeout=5.0
                        )
                        if restarted is not None:
                            pending_detected = restarted
                            gravity_rate_estimate = 0.0
                            continue
                    if not game_over_found:
                        print("  Новая фигура/экран окончания пока не подтверждены; "
                              "продлеваю пассивное ожидание без повторных клавиш.")
                        confirmed = wait_for_new_piece(
                            capture, config, expected_board,
                            timeout=min(6.0, max(3.5, spawn_wait_timeout * 1.5)),
                            expected_next_piece=next_piece,
                            previous_locked_board=final_obs.locked_board,
                        )
                        # A lag spike may delay the end-screen itself as well as
                        # the next spawn. Recheck once after the grace window.
                        if confirmed is None and args.auto_restart:
                            game_over_found, restarted = restart_game_from_game_over(
                                capture, config, controller, timeout=5.0
                            )
                            if restarted is not None:
                                pending_detected = restarted
                                gravity_rate_estimate = 0.0
                                continue

                if confirmed is not None:
                    elapsed_spawn = max(0.0, time.monotonic() - spawn_wait_started)
                    spawn_confirmation_latency = min(6.0, max(0.20,
                        0.70 * spawn_confirmation_latency + 0.30 * elapsed_spawn))

                if confirmed is None:
                    # Capture one diagnostic frame only on failure. This does
                    # not slow successful turns, and distinguishes a missing
                    # spawn from a board-recognition / expected-board mismatch.
                    diagnostic_obs = None
                    try:
                        diagnostic_frame = grab_frame(capture, fresh=True, timeout=0.8)
                        diagnostic_obs = get_observation(diagnostic_frame, config)
                        top_occupied = int(np.count_nonzero(diagnostic_obs.occupied[:3]))
                        active_status = (
                            f"активная фигура видна: {diagnostic_obs.active.name} "
                            f"x={diagnostic_obs.active.x} y={diagnostic_obs.active.y}"
                            if diagnostic_obs.active is not None else
                            f"активная фигура не распознана ({diagnostic_obs.debug_message})"
                        )
                        print(f"  Диагностика после Space: {active_status}; "
                              f"занято клеток в верхних 3 рядах: {top_occupied}.")
                    except Exception as diagnostic_error:
                        print(f"  Диагностика кадра недоступна: {diagnostic_error}")
                    reason = "следующая фигура/поле после Space не подтверждены"
                    print(f"СТОП: {reason}. Следующие клавиши не отправляются.")
                    if recover_after_agent_stop(
                        "spawn_after_space", reason, observed=diagnostic_obs,
                        board=expected_board, previous_board=final_obs.locked_board,
                        target=None,
                    ):
                        continue
                    break
                after_frame, new_obs = confirmed
                observed_locked = np.asarray(new_obs.locked_board, dtype=np.uint8)
                expected_arr = np.asarray(expected_board, dtype=np.uint8)
                mismatch = int(np.count_nonzero(observed_locked != expected_arr))
                if mismatch > 2:
                    # Do not stop a live random game because the simulator and
                    # rendered frame differ (gravity/line-clear timing or a
                    # previous imperfectly modelled placement). The verified
                    # image-derived locked board is authoritative for the next
                    # turn, so the planner starts fresh from what is on screen.
                    added_cells = int(np.count_nonzero((observed_locked != 0) & (expected_arr == 0)))
                    missing_cells = int(np.count_nonzero((observed_locked == 0) & (expected_arr != 0)))
                    changed_rows = [
                        row for row in range(observed_locked.shape[0])
                        if not np.array_equal(observed_locked[row], expected_arr[row])
                    ]
                    print(f"  ВНИМАНИЕ: поле отличается от симуляции на {mismatch} клеток "
                          f"(лишних={added_cells}, недостающих={missing_cells}, строки={changed_rows}); "
                          "следующий расчёт будет выполнен по фактически распознанному полю.")
                    append_diagnostic_log(
                        diagnostics_path, "board_mismatch_warning", {
                            "move_number": int(moves_done + 1),
                            "mismatch_cells": mismatch,
                            "extra_cells": added_cells,
                            "missing_cells": missing_cells,
                            "changed_rows": changed_rows,
                            "predicted_board_rows": _diagnostic_board_rows(expected_arr),
                            "observed_board_rows": _diagnostic_board_rows(observed_locked),
                            "differing_cells": [
                                {
                                    "x": int(col),
                                    "y": int(row),
                                    "predicted": int(expected_arr[row, col]),
                                    "observed": int(observed_locked[row, col]),
                                }
                                for row, col in np.argwhere(observed_locked != expected_arr)
                            ],
                            "placed_piece": {
                                "name": final_obs.active.name,
                                "observed_rotation": int(final_obs.active.rotation),
                                "observed_x": int(final_obs.active.x),
                                "observed_y_before_drop": int(final_obs.active.y),
                                "planned_rotation": int(move.rotation),
                                "planned_x": int(move.x),
                                "predicted_drop_distance": int(expected_drop),
                                "predicted_lines": int(expected_lines),
                            },
                            "spawn_debug": new_obs.debug_message,
                        }
                    )
                    print(f"  Диагностика спавна: {new_obs.debug_message}")

                moves_done += 1
                score_after = read_integer(after_frame, config.get("score_roi")) if args.calibrate_score_ocr else None
                lines_after = read_integer(after_frame, config.get("lines_roi")) if args.calibrate_score_ocr else None
                score_delta = (score_after - score_before) if score_before is not None and score_after is not None else None
                lines_delta = (lines_after - lines_before) if lines_before is not None and lines_after is not None else None
                print(f"  Новая фигура подтверждена: {new_obs.active.name}, x={new_obs.active.x}, y={new_obs.active.y}; "
                      f"расхождение поля: {mismatch}; прогноз hard-drop {expected_drop}, линий {expected_lines}")
                if score_delta is not None:
                    print(f"  Фактический прирост счёта по OCR: +{score_delta}; изменение линий: "
                          f"{lines_delta if lines_delta is not None else 'не распознано'}")
                    calibration = score_model.observe(expected_drop, expected_lines, score_delta)
                    if calibration:
                        print(f"  Калибровка: {calibration}")
                elif args.calibrate_score_ocr and config.get("score_roi"):
                    print("  OCR счёта не распознал цифры; измерение очков пропущено.")

                if not args.continuous:
                    print("Один ход выполнен. Для следующего запуска добавь --continuous.")
                    break
                pending_detected = (after_frame, new_obs)
    finally:
        if args.show_preview and not execute:
            cv2.destroyAllWindows()

    print(f"Завершено. Подтверждённых размещений: {moves_done}.")


if __name__ == "__main__":
    retry_delay = 2.0
    while True:
        try:
            main()
            break
        except KeyboardInterrupt:
            print("Остановлено пользователем.")
            break
        except Exception as exc:
            log_path = Path("agent_diagnostics.log")
            for index, value in enumerate(sys.argv):
                if value == "--diagnostics-log" and index + 1 < len(sys.argv):
                    log_path = Path(sys.argv[index + 1]).expanduser()
                elif value.startswith("--diagnostics-log="):
                    log_path = Path(value.split("=", 1)[1]).expanduser()
            append_diagnostic_log(
                log_path, "unhandled_exception", {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "auto_restart_enabled": "--auto-restart" in sys.argv,
                }
            )
            if type(exc).__name__ == "FailSafeException":
                print("Аварийная остановка PyAutoGUI; событие записано в журнал.")
                break
            if "--auto-restart" not in sys.argv:
                raise
            print(
                f"Непредвиденная ошибка {type(exc).__name__}: {exc}. "
                f"Подробности записаны в {log_path.resolve()}; "
                f"переподключаюсь и продолжаю бесконечный режим через {retry_delay:.0f} с."
            )
            time.sleep(retry_delay)
            retry_delay = min(15.0, retry_delay * 1.5)
