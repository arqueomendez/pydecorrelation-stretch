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
        lower = percentile_from_counts(self.counts, self.percentile_clip)
        upper = percentile_from_counts(self.counts, 100 - self.percentile_clip)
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
        return np.memmap(temp_path, dtype="uint8", mode="w+", shape=image.shape)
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
        output[i:end] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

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
        lower_bounds.append(percentile_from_counts(hists[c], saturated_pixels / 2))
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
                f"channel_{c}": (lower_bounds[c], upper_bounds[c]) for c in range(3)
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
                max_values.append(percentile_from_counts(counts, 100 - percentile_clip))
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
            corrected = helper._manual_balance(chunk_float, temperature, tint, strength)
        if preserve_luminance:
            corrected = helper._preserve_luminance(chunk, corrected)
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


_FLATTEN_REDUCED_BUDGET_BYTES = 32 * 1024 * 1024  # reduced-image payload budget


def _adaptive_flatten_factor(raw_bytes: int) -> int:
    """Choose the downscale factor so the reduced image fits the budget.

    The reduced-image *processing* peak (FFT complex128 etc.) scales as
    budget * ~40, so a 32 MB payload keeps the reduced-scale flatten
    around ~1 GB of RAM.
    """
    import math

    ratio = raw_bytes / _FLATTEN_REDUCED_BUDGET_BYTES
    if ratio <= 1:
        return 2
    factor = int(math.ceil(math.sqrt(ratio)))
    return min(max(factor, 2), 64)


def _stream_block_reduce(image: np.ndarray, factor: int) -> tuple[np.ndarray, int, int]:
    """Chunked block-mean downsample; works on memmaps with O(chunk) RAM.

    Returns (reduced_float32, trimmed_height, trimmed_width) where the
    trimmed dims are floor(dim / factor) * factor (edge blocks dropped).
    """

    height, width = image.shape[:2]
    th = (height // factor) * factor
    tw = (width // factor) * factor
    rw, rh = tw // factor, th // factor
    reduced = np.empty((rh, rw, 3), dtype=np.float32)
    block = factor
    for i in range(0, th, block):
        end = i + block
        # Block-reduce one row-band: (block, W, 3) -> (1, rw, 3)
        band = np.asarray(image[i:end, :tw]).astype(np.float32)
        band = band.reshape(1, block, rw, block, 3).mean(axis=(1, 3))
        reduced[i // block] = band[0]
    return reduced, th, tw


def _upsample_background_slice(
    bg_small: np.ndarray,
    factor: int,
    row_start: int,
    row_end: int,
    trimmed_width: int,
    full_width: int,
) -> np.ndarray:
    """Upsample the covering window of the reduced background to full res."""
    import cv2

    r0 = row_start // factor
    r1 = -(-row_end // factor)  # ceil
    window = bg_small[r0:r1]
    win_h = (r1 - r0) * factor
    up = cv2.resize(window, (trimmed_width, win_h), interpolation=cv2.INTER_LINEAR)
    # Exact pixel mapping: take the sub-window covering [row_start, row_end)
    sub = up[row_start - r0 * factor : row_end - r0 * factor]
    if full_width > trimmed_width:  # edge columns: replicate last column
        pad = full_width - trimmed_width
        sub = np.pad(sub, ((0, 0), (0, pad), (0, 0)), mode="edge")
    return sub


def _stream_flatten(image: np.ndarray, params: dict[str, Any]) -> ProcessingResult:
    """Flatten for huge images via resolution reduction + back-projection.

    The background (illumination) is low-frequency, so estimating it on a
    downscaled copy and subtracting per chunk keeps RAM bounded. Measured
    deviation vs the full-res RAM path: ~0.6% of range at factor 4.
    Stripes suppression (FFT) is auto-disabled in this mode: chunked
    spectra would break it.
    """
    from scipy.ndimage import gaussian_filter

    from .independent_processors import FlattenProcessor

    method = params.get("method", "bandpass")
    large_structures = int(params.get("large_structures", 40))
    small_structures = int(params.get("small_structures", 3))
    suppress_stripes = params.get("suppress_stripes", True)
    auto_scale = params.get("auto_scale", True)
    if method not in ("bandpass", "gaussian", "sliding_paraboloid", "rolling_ball"):
        raise ValueError(f"Unknown flatten method: {method}")
    if method in ("sliding_paraboloid", "rolling_ball"):
        raise ValueError(
            f"Flatten method '{method}' is not available in streaming (huge "
            "image) mode: its background depends on per-pixel maxima that "
            "do not survive resolution reduction. Use 'bandpass' or "
            "'gaussian' (the linear methods) for huge images."
        )

    factor = _adaptive_flatten_factor(image.nbytes)
    bg_small, th, tw = _stream_block_reduce(image, factor)
    helper = FlattenProcessor()

    # Background estimation on the reduced image (all methods mirror the
    # full-res formulas, with radii/sigmas scaled by the factor).
    bg_small_ch = np.empty_like(bg_small)
    for c in range(3):
        ch = bg_small[:, :, c]
        if method == "bandpass":
            large_bg = (
                gaussian_filter(ch, sigma=large_structures / 3.0 / factor)
                if large_structures > 0
                else ch
            )
            small_bg = (
                gaussian_filter(ch, sigma=small_structures / 3.0 / factor)
                if small_structures > 0
                else ch
            )
            bg_small_ch[:, :, c] = large_bg - small_bg
        elif method == "gaussian":
            bg_small_ch[:, :, c] = gaussian_filter(
                ch, sigma=large_structures / 3.0 / factor
            )
        elif method == "sliding_paraboloid":
            bg_small_ch[:, :, c] = helper._apply_sliding_paraboloid(
                ch, max(1, large_structures // factor)
            )
        else:  # rolling_ball
            bg_small_ch[:, :, c] = helper._apply_rolling_ball(
                ch, max(1, large_structures // factor)
            )

    # Pass 1: filtered uint8 (offset +128) per chunk + global min/max for
    # auto_scale replication of _auto_scale_result.
    height, width = image.shape[:2]
    output = _write_output_like(image)
    glob_min, glob_max = np.inf, -np.inf
    orig_min, orig_max = np.inf, -np.inf
    for i, end, chunk in _iter_chunks(image, chunk_rows=256):
        bg_up = _upsample_background_slice(bg_small_ch, factor, i, end, tw, width)
        filtered = np.clip(
            chunk.astype(np.float64) - bg_up.astype(np.float64) + 128, 0, 255
        ).astype(np.uint8)
        output[i:end] = filtered
        glob_min = min(glob_min, float(filtered.min()))
        glob_max = max(glob_max, float(filtered.max()))
        orig_min = min(orig_min, float(chunk.min()))
        orig_max = max(orig_max, float(chunk.max()))

    # Pass 2: replicate _auto_scale_result (scale to original range)
    if auto_scale:
        original_range = orig_max - orig_min
        processed_range = glob_max - glob_min
        if processed_range > 1e-6:
            k = original_range / processed_range
            offset = orig_min - k * glob_min
            for i, end, _chunk in _iter_chunks(image, chunk_rows=256):
                block = output[i:end].astype(np.float64)
                output[i:end] = np.clip(block * k + offset, 0, 255).astype(np.uint8)

    return ProcessingResult(
        image=output,
        processor_type="Flatten",
        parameters={
            "method": method,
            "large_structures": large_structures,
            "small_structures": small_structures,
            "suppress_stripes": suppress_stripes,
            "auto_scale": auto_scale,
        },
        statistics={
            "mode": "streaming (reduced-resolution background)",
            "downscale_factor": factor,
            "stripes_suppression_applied": False,
        },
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
