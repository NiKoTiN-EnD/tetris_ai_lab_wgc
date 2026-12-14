"""Persist and adapt the score model from observed in-game score deltas."""
from __future__ import annotations

import json
from pathlib import Path

import tetris_core


DEFAULT_PATH = Path("score_model.json")


class AdaptiveScoreModel:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        self.data = {
            "drop_points_per_cell": float(tetris_core.HARD_DROP_POINTS_PER_CELL),
            "drop_samples": 0,
            "line_clear_points": list(tetris_core.LINE_CLEAR_POINTS),
            "line_samples": [0, 0, 0, 0, 0],
        }
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self.data.update(loaded)
            except Exception:
                # Corrupt calibration should not prevent the agent from starting.
                pass
        self._apply()

    def _apply(self) -> None:
        drop_rate = float(self.data.get("drop_points_per_cell", 2.0))
        line_points = list(self.data.get("line_clear_points", [0, 100, 300, 500, 800]))
        if len(line_points) != 5:
            line_points = [0, 100, 300, 500, 800]
        if not (0 <= drop_rate <= 20):
            drop_rate = 2.0
        self.data["drop_points_per_cell"] = drop_rate
        self.data["line_clear_points"] = [float(v) for v in line_points]
        tetris_core.HARD_DROP_POINTS_PER_CELL = drop_rate
        tetris_core.LINE_CLEAR_POINTS = tuple(self.data["line_clear_points"])

    def observe(self, drop_distance: int, lines_cleared: int, score_delta: int | None) -> str | None:
        """Update the linear score model from one completed placement."""
        if score_delta is None or drop_distance < 0 or score_delta < 0:
            return None

        lines = max(0, min(4, int(lines_cleared)))
        drop_distance = int(drop_distance)
        if lines == 0:
            if drop_distance <= 0:
                return None
            sample = score_delta / drop_distance
            if not (0 <= sample <= 20):
                return None
            count = int(self.data.get("drop_samples", 0))
            old = float(self.data["drop_points_per_cell"])
            updated = sample if count == 0 else (old * count + sample) / (count + 1)
            self.data["drop_points_per_cell"] = updated
            self.data["drop_samples"] = count + 1
            self._apply()
            self._save()
            return f"коэффициент hard drop обновлён: {updated:.3f} очка/клетку (из {count + 1} измерений)"

        if int(self.data.get("drop_samples", 0)) == 0:
            return "бонус линии пока не обновлён: сначала нужен хотя бы один сброс без очистки линий для калибровки hard drop"
        line_award = score_delta - float(self.data["drop_points_per_cell"]) * drop_distance
        if not (0 <= line_award <= 10000):
            return None
        line_values = list(self.data["line_clear_points"])
        counts = list(self.data.get("line_samples", [0, 0, 0, 0, 0]))
        if len(counts) != 5:
            counts = [0, 0, 0, 0, 0]
        count = int(counts[lines])
        old = float(line_values[lines])
        line_values[lines] = line_award if count == 0 else (old * count + line_award) / (count + 1)
        counts[lines] = count + 1
        self.data["line_clear_points"] = line_values
        self.data["line_samples"] = counts
        self._apply()
        self._save()
        return f"бонус за {lines} линий обновлён: {line_values[lines]:.1f} (из {count + 1} измерений)"

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
