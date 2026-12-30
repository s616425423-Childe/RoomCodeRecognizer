"""Low-overhead, conservative, self-calibrating OCR for LLLDDD room codes.

The classifier NEVER guesses from a missing glyph. Templates are learned only
from validated high-confidence RapidOCR results on the actual captured pixels.
The score thresholds intentionally favour fallback over a fast wrong guess.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

import cv2
import numpy as np


class AdaptiveRoomOCR:
    SHAPE = (24, 16)
    LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    DIGITS = set("0123456789")

    def __init__(self, db_path: str | Path, max_per_symbol: int = 8,
                 max_distance: float = 0.075, min_margin: float = 0.035):
        self.path = Path(db_path)
        self.max_per_symbol = max_per_symbol
        self.max_distance = max_distance
        self.min_margin = min_margin
        self.templates: dict[str, list[np.ndarray]] = defaultdict(list)
        self.dirty = False
        self.learned = 0
        self.hits = 0
        self.misses = 0
        self.load()

    @staticmethod
    def valid(code: str) -> bool:
        return bool(re.fullmatch(r"[A-Z]{3}[0-9]{3}", code or ""))

    def extract(self, frame: np.ndarray):
        """Return six binary normalised glyphs, or None if any segmentation is uncertain."""
        if frame is None or frame.size == 0:
            return None
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Use an adaptive image-derived threshold, rather than a hard-coded BG colour.
        threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # The reference display uses bright text on a dark rectangle. Also handle inverted themes.
        border = np.concatenate((binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]))
        if np.mean(border > 0) > 0.5:
            binary = cv2.bitwise_not(binary)

        col = np.any(binary != 0, axis=0)
        transitions = np.diff(np.concatenate(([False], col, [False])).astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        if len(starts) != 6 or len(ends) != 6:
            return None

        out = []
        height = binary.shape[0]
        for left, right in zip(starts, ends):
            if right - left < 2:
                return None
            roi = binary[:, left:right]
            rr = np.flatnonzero(np.any(roi != 0, axis=1))
            if rr.size < 3:
                return None
            y0, y1 = int(rr[0]), int(rr[-1] + 1)
            glyph = roi[y0:y1, :]
            # Characters of this UI should be neither a full-screen decoration nor a speck.
            if (y1-y0) < max(4, height // 7):
                return None
            # Preserve silhouettes, resize to a common representation.
            normalized = cv2.resize(glyph, (self.SHAPE[1], self.SHAPE[0]),
                                    interpolation=cv2.INTER_AREA).astype(np.uint8)
            out.append(normalized)
        return out

    def predict(self, frame):
        """Returns (code, confidence) or None. Never invents an untrained character."""
        if not self.templates:
            self.misses += 1
            return None
        glyphs = self.extract(frame)
        if glyphs is None:
            self.misses += 1
            return None

        predicted = []
        confidences = []
        for idx, glyph in enumerate(glyphs):
            allowed = self.LETTERS if idx < 3 else self.DIGITS
            choices = []
            # Single image is just 24x16px; comparing known glyphs is very cheap.
            for letter in allowed:
                exemplars = self.templates.get(letter)
                if exemplars:
                    distances = [float(np.mean(cv2.absdiff(glyph, template))) / 255.0
                                 for template in exemplars]
                    choices.append((min(distances), letter))
            if not choices:
                self.misses += 1
                return None
            choices.sort()
            distance, symbol = choices[0]
            next_distance = choices[1][0] if len(choices) > 1 else None
            # Stronger requirement when only one known symbol in this position group:
            # otherwise an unknown letter could be misclassified as that one letter.
            max_allowed = self.max_distance if next_distance is not None else min(self.max_distance, 0.025)
            if distance > max_allowed:
                self.misses += 1
                return None
            if next_distance is not None and (next_distance - distance) < self.min_margin:
                self.misses += 1
                return None
            predicted.append(symbol)
            confidences.append(max(0.65, min(0.995, 1.0 - distance * 3.0)))
        code = "".join(predicted)
        if not self.valid(code):
            self.misses += 1
            return None
        self.hits += 1
        return code, min(confidences)

    def learn(self, frame, code: str, confidence: float):
        """Learn from actual live pixels only after a high-confidence valid OCR result."""
        if not self.valid(code) or confidence < 0.95:
            return False
        glyphs = self.extract(frame)
        if glyphs is None:
            return False
        new = False
        for ch, glyph in zip(code, glyphs):
            prior = self.templates[ch]
            if prior:
                closest = min(float(np.mean(cv2.absdiff(glyph, p))) / 255.0 for p in prior)
                if closest < 0.012:
                    continue
                if len(prior) >= self.max_per_symbol:
                    # Avoid replacing useful known examples on every repeated frame.
                    continue
            prior.append(glyph.copy())
            new = True
            self.learned += 1
        if new:
            self.dirty = True
        return new

    def load(self):
        if not self.path.is_file():
            return
        try:
            with np.load(self.path, allow_pickle=False) as data:
                labels = data['labels'].astype(str).tolist()
                glyphs = data['glyphs']
                if glyphs.ndim != 3 or tuple(glyphs.shape[1:]) != self.SHAPE:
                    raise ValueError('Invalid glyph dimensions')
                for label, glyph in zip(labels, glyphs):
                    if len(label) == 1 and label in self.LETTERS | self.DIGITS:
                        if len(self.templates[label]) < self.max_per_symbol:
                            self.templates[label].append(glyph.astype(np.uint8, copy=True))
        except Exception as exc:
            print(f'[极速模板] 读取失败，继续使用 RapidOCR：{exc}', flush=True)
            self.templates.clear()

    def save(self):
        if not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pairs = [(ch, im) for ch, samples in self.templates.items() for im in samples]
            if not pairs:
                return
            # No pickle / no code execution on load.
            np.savez_compressed(str(self.path),
                                labels=np.array([ch for ch, _ in pairs], dtype='<U1'),
                                glyphs=np.stack([im for _, im in pairs]))
            self.dirty = False
        except Exception as exc:
            print(f'[极速模板] 保存失败（不影响识别）：{exc}', flush=True)

    def summary(self):
        letters = sum(1 for ch in self.LETTERS if self.templates.get(ch))
        digits = sum(1 for ch in self.DIGITS if self.templates.get(ch))
        return f'字母 {letters}/26，数字 {digits}/10，命中 {self.hits}，回退 {self.misses}'
