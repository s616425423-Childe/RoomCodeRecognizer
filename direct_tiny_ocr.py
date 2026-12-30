"""Direct Tiny OCR path using RapidOCR's ALREADY-LOADED recognition model.

Bypasses general OCR image wrapping/result construction, but keeps exactly the
same RapidOCR recognition preprocessing, ONNX session and CTC decoder.
Falls back to public RapidOCR if implementation internals have changed.
"""
from __future__ import annotations

import numpy as np


class DirectTinyOCR:
    def __init__(self, rapidocr_engine):
        rec = getattr(rapidocr_engine, "text_rec", None)
        if rec is None:
            loader = getattr(rapidocr_engine, "_load_rec_model", None)
            if loader is not None:
                rec = loader()
        if rec is None:
            raise RuntimeError("RapidOCR text_rec is inaccessible")
        for name in ("rec_image_shape", "resize_norm_img", "session", "postprocess_op"):
            if not hasattr(rec, name):
                raise RuntimeError(f"RapidOCR recognition internal is missing: {name}")
        self.rec = rec
        shape = list(rec.rec_image_shape)
        if len(shape) != 3 or shape[0] != 3 or shape[1] <= 0 or shape[2] <= 0:
            raise RuntimeError(f"Unsupported Tiny rec shape: {shape}")
        self.height = int(shape[1])
        self.width = int(shape[2])

    def recognize(self, frame):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected one BGR image with 3 channels")
        h, w = frame.shape[:2]
        max_wh_ratio = max(self.width / self.height, w / h)
        # Use the SAME preprocessing as RapidOCR's TextRecognizer to avoid
        # changing the model's normalization or channel convention.
        normalized = self.rec.resize_norm_img(frame, max_wh_ratio)
        model_input = np.ascontiguousarray(normalized[np.newaxis, ...], dtype=np.float32)
        logits = self.rec.session(model_input)
        # Reuse the model's own onnx-embedded character dictionary and CTC decode.
        lines, _ = self.rec.postprocess_op(logits, return_word_box=False)
        if not lines:
            return "", 0.0
        text, score = lines[0]
        return str(text or ""), float(score or 0.0)
