"""Streaming (chunked) preprocessing for huge images.

Implements chunked versions of the independent preprocessors so that
images larger than RAM (or above the streaming threshold) can be
preprocessed without materializing full-image float intermediates.

Design:
- invert / hue_shift / manual color_balance: pointwise -> single pass.
- auto_contrast / gray_world & white_patch color_balance: two passes
  (global histogram / clipped-sum accumulation, then bounded per-chunk
  application). Percentile bounds replicate np.percentile's linear
  interpolation exactly via bincount, so bounds match the RAM path.
- flatten: NOT streamable (global FFT / full-canvas morphology /
  O(H*W) python loops) -> raises a clear ValueError.
"""

from typing import Any

import numpy as np

from .decorrelation import _should_stream
from .independent_processors import ProcessingResult

_STREAMING_CHUNK_ROWS = 512


def _ensure_uint8_range(image: np.ndarray) -> np.ndarray:
    """Same contract as BaseProcessor._ensure_uint8_range."""
    return np.clip(image, 0, 255).astype(np.uint8)


def percentile_from_counts(counts: np.ndarray, q: float) -> float:
    """Replicate np.percentile(linear) exactly from an integer histogram."""
    n = int(counts.sum())
    if n == 0:
        return 0.0
    idx = (q / 100.0) * (n - 1)
    k = int(np.floor(idx))
    frac = idx - k
    cum = np.cumsum(counts)
    v_k = int(np.searchsorted(cum, k + 1, side="left"))
    v_k1 = int(np.searchsorted(cum, k + 2, side="left"))
    return float(v_k + frac * (v_k1 - v_k))


class _ClippedChannelStats:
    """Accumulates percentile bounds and clipped mean for one channel."""

    def __init__(self, percentile_clip: float):
        self.percentile_clip = percentile_clip
        self.counts = np.zeros(256, dtype=np.int64)
        self.clipped_sum = 0.0
        self.clipped_count = 0

    def update(self, values: np.ndarray) -> None:
        """values: 1-D uint8/float array of one channel (a chunk)."""
        v_u8 = values.astype(np.uint8)
        self.counts += np.bincount(v_u8, minlength=256)

    def finalize_bounds(self) -> tuple[float, float]:
        lower = percentile_from_counts(
            self.counts, self.percentile_clip
        )
        upper = percentile_from_counts(
            self.counts, 100 - self.percentile_clip
        )
        return lower, upper


def _iter_chunks(image: np.ndarray, chunk_rows: int = _STREAMING_CHUNK_ROWS):
    height = image.shape[0]
    for i in range(0, height, chunk_rows):
        end = min(i + chunk_rows, height)
        yield i, end, image[i:end]


def _write_output_like(image: np.ndarray) -> np.ndarray:
    """Allocate an output buffer matching the input storage mode."""
    if isinstance(image, np.memmap):
        import os
        import tempfile

        fd, temp_path = tempfile.mkstemp()
        os.close(fd)
        return np.memmap(
            temp_path, dtype="uint8", mode="w+", shape=image.shape
        )
    return np.empty(image.shape, dtype=np.uint8)


def _stream_invert(image: np.ndarray, params: dict[str, Any]) -> ProcessingResult:
    output = _write_output_like(image)
    abs_sum = 0.0
    abs_count = 0
    for i, end, chunk in _iter_chunks(image):
        inverted = 255 - chunk
        output[i:end] = inverted
        abs_sum += float(
            np.abs(inverted.astype(np.float32) - chunk.astype(np.float32)).sum()
        )
        abs_count += inverted.size
    stats = {
        "mean_change": abs_sum / max(abs_count, 1),
        "processing_time": "instant (streaming)",
    }
    return ProcessingResult(
        image=output,
        processor_type="Invert",
        parameters={},
        statistics=stats,
    )


def _stream_hue_shift(image: np.ndarray, params: dict[str, Any]) -> ProcessingResult:
    import cv2

    hue_shift = params.get("hue_shift", 0)
    target_hue = params.get("target_hue", None)
    hue_range = params.get("hue_range", 60)
    saturation_boost = params.get("saturation_boost", 1.0)
    selective = params.get("selective", False)

    output = _write_output_like(image)

    for i, end, chunk in _iter_chunks(image):
        hsv = cv2.cvtColor(chunk, cv2.COLOR_RGB2HSV).astype(np.float64)
        if selective and target_hue is not None:
            from .independent_processors import HueShiftProcessor

            helper = HueShiftProcessor()
            hsv = helper._selective_hue_shift(
                hsv, hue_shift, target_hue, hue_range, saturation_boost
            )
        else:
            from .independent_processors import HueShiftProcessor

            helper = HueShiftProcessor()
            hsv = helper._global_hue_shift(hsv, hue_shift, saturation_boost)

        hsv[:, :, 0] = np.clip(hsv[:, :, 0], 0, 179)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
        output[i:end] = cv2.cvtColor(
            hsv.astype(np.uint8), cv2.COLOR_HSV2RGB
        )

    return ProcessingResult(
        image=output,
        processor_type="Hue Shift",
        parameters={
            "hue_shift": hue_shift,
            "target_hue": target_hue,
            "hue_range": hue_range,
            "saturation_boost": saturation_boost,
            "selective": selective,
        },
        statistics={"mode": "streaming (per-chunk statistics omitted)"},
    )


def _stream_auto_contrast(
    image: np.ndarray, params: dict[str, Any]
) -> ProcessingResult:
    saturated_pixels = params.get("saturated_pixels", 0.35)
    normalize = params.get("normalize", True)
    equalize = params.get("equalize", False)
    if equalize:
        raise ValueError(
            "equalize=True is not supported in streaming (huge image) mode; "
            "process without equalization or use a smaller image"
        )

    # Pass 1: exact channel histograms
    hists = [np.zeros(256, dtype=np.int64) for _ in range(3)]
    for _, _, chunk in _iter_chunks(image):
        for c in range(3):
            hists[c] += np.bincount(
                chunk[:, :, c].astype(np.uint8).ravel(), minlength=256
            )

    # Pass 2: apply the same stretch formula per chunk
    output = _write_output_like(image)
    lower_bounds, upper_bounds = [], []
    for c in range(3):
        lower_bounds.append(
            percentile_from_counts(hists[c], saturated_pixels / 2)
        )
        upper_bounds.append(
            percentile_from_counts(hists[c], 100 - saturated_pixels / 2)
        )

    for i, end, chunk in _iter_chunks(image):
        enhanced = np.empty_like(chunk)
        for c in range(3):
            channel = chunk[:, :, c]
            lower, upper = lower_bounds[c], upper_bounds[c]
            if upper - lower < 1e-6:
                enhanced[:, :, c] = channel
                continue
            stretched = (channel.astype(float) - lower) / (upper - lower)
            if normalize:
                stretched = stretched * 255
            enhanced[:, :, c] = _ensure_uint8_range(stretched)
        output[i:end] = enhanced

    return ProcessingResult(
        image=output,
        processor_type="Auto Contrast",
        parameters={
            "saturated_pixels": saturated_pixels,
            "normalize": normalize,
            "equalize": equalize,
        },
        statistics={
            "mode": "streaming",
            "bounds": {
                f"channel_{c}": (lower_bounds[c], upper_bounds[c])
                for c in range(3)
            },
        },
    )


def _stream_color_balance(
    image: np.ndarray, params: dict[str, Any]
) -> ProcessingResult:
    method = params.get("method", "gray_world")
    strength = params.get("strength", 0.8)
    temperature = params.get("temperature", 0.0)
    tint = params.get("tint", 0.0)
    preserve_luminance = params.get("preserve_luminance", True)
    percentile_clip = params.get("percentile_clip", 1.0)
    if method not in ("gray_world", "white_patch", "manual"):
        raise ValueError(f"Unknown color balance method: {method}")

    # Pass 1: global statistics needed by the chosen method
    if method in ("gray_world", "white_patch"):
        stats_acc = [_ClippedChannelStats(percentile_clip) for _ in range(3)]
        for _, _, chunk in _iter_chunks(image):
            for c in range(3):
                stats_acc[c].update(chunk[:, :, c].ravel())
        # Derive clipped means exactly from histograms (gray_world only)
        correction_factors = [1.0, 1.0, 1.0]
        if method == "gray_world":
            channel_means = []
            for c in range(3):
                counts = stats_acc[c].counts
                lower = percentile_from_counts(counts, percentile_clip)
                upper = percentile_from_counts(counts, 100 - percentile_clip)
                values = np.arange(256)
                in_range = (values >= lower) & (values <= upper)
                weighted = counts * values
                total = weighted[in_range].sum()
                count = counts[in_range].sum()
                mean = float(total) / float(count) if count > 0 else 0.0
                channel_means.append(mean)
            global_mean = np.mean(channel_means)
            for c, mean in enumerate(channel_means):
                if mean > 1e-6:
                    factor = global_mean / mean
                    factor = 1.0 + strength * (factor - 1.0)
                    correction_factors[c] = factor
        elif method == "white_patch":
            max_values = []
            for c in range(3):
                counts = stats_acc[c].counts
                max_values.append(
                    percentile_from_counts(counts, 100 - percentile_clip)
                )
            global_max = max(max_values)
            for c, max_val in enumerate(max_values):
                if max_val > 1e-6:
                    factor = global_max / max_val
                    factor = 1.0 + strength * (factor - 1.0)
                    correction_factors[c] = factor
    else:
        correction_factors = None  # manual: pointwise per chunk

    # Pass 2: apply per chunk
    output = _write_output_like(image)
    from .independent_processors import ColorBalanceProcessor

    helper = ColorBalanceProcessor()
    for i, end, chunk in _iter_chunks(image):
        chunk_float = chunk.astype(np.float64)
        if correction_factors is not None:
            corrected = chunk_float.copy()
            for c in range(3):
                corrected[:, :, c] *= correction_factors[c]
        else:
            corrected = helper._manual_balance(
                chunk_float, temperature, tint, strength
            )
        if preserve_luminance:
            corrected = helper._preserve_luminance(
                chunk, corrected
            )
        output[i:end] = _ensure_uint8_range(corrected)

    return ProcessingResult(
        image=output,
        processor_type="Color Balance",
        parameters={
            "method": method,
            "strength": strength,
            "temperature": temperature,
            "tint": tint,
            "preserve_luminance": preserve_luminance,
            "percentile_clip": percentile_clip,
        },
        statistics={
            "mode": "streaming",
            "correction_factors": correction_factors,
        },
    )


def _stream_flatten(image: np.ndarray, params: dict[str, Any]) -> ProcessingResult:
    raise ValueError(
        "Flatten preprocessing is not available in streaming (huge image) "
        "mode: its methods need full-image FFT/morphology or run O(H*W) "
        "python loops. Process at full size only if it fits in RAM, or "
        "flatten tiles separately."
    )


_STREAM_DISPATCH = {
    "invert": _stream_invert,
    "hue_shift": _stream_hue_shift,
    "auto_contrast": _stream_auto_contrast,
    "color_balance": _stream_color_balance,
    "flatten": _stream_flatten,
}


def stream_preprocess_step(
    image: np.ndarray, step_config: dict[str, Any]
) -> ProcessingResult:
    """Run one preprocessing step in streaming mode on a huge image."""
    processor_type = step_config.get("type")
    params = step_config.get("params", {})
    if processor_type not in _STREAM_DISPATCH:
        raise ValueError(f"Unknown preprocessing type: {processor_type}")
    if image is None or len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Image must be RGB with 3 channels")
    if image.dtype != np.uint8:
        raise ValueError("Image must be uint8 format")
    return _STREAM_DISPATCH[processor_type](image, params)


__all__ = ["stream_preprocess_step", "_should_stream", "percentile_from_counts"]
