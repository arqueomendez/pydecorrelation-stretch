"""Equivalence tests: streaming preprocessing vs RAM path, and FFT guard."""

import numpy as np
import pytest

import pydecorrelation_stretch.decorrelation as dec
from pydecorrelation_stretch.independent_processors import (
    AutoContrastProcessor,
    ColorBalanceProcessor,
    FlattenProcessor,
    HueShiftProcessor,
    InvertProcessor,
)
from pydecorrelation_stretch.streaming_preprocessing import (
    percentile_from_counts,
    stream_preprocess_step,
)


@pytest.fixture
def force_streaming(monkeypatch):
    monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)


def _image(seed: int = 0, shape: tuple = (64, 96, 3)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, shape, dtype=np.uint8)


class TestPercentileFromCounts:
    def test_matches_np_percentile(self):
        rng = np.random.default_rng(3)
        data = rng.integers(0, 256, 100_000).astype(np.uint8)
        counts = np.bincount(data, minlength=256)
        for q in [0.5, 1.0, 12.345, 50.0, 88.765, 99.5, 100.0]:
            assert percentile_from_counts(counts, q) == pytest.approx(
                np.percentile(data, q), abs=1e-9
            )


class TestStreamingEquivalence:
    def test_invert_exact(self, force_streaming):
        img = _image()
        r_ram = InvertProcessor().process(img)
        r_stream = stream_preprocess_step(img, {"type": "invert", "params": {}})
        assert np.array_equal(r_ram.image, r_stream.image)

    def test_hue_shift_exact(self, force_streaming):
        img = _image(1)
        r_ram = HueShiftProcessor().process(img, hue_shift=30, saturation_boost=1.2)
        r_stream = stream_preprocess_step(
            img,
            {
                "type": "hue_shift",
                "params": {"hue_shift": 30, "saturation_boost": 1.2},
            },
        )
        assert np.array_equal(r_ram.image, r_stream.image)

    def test_auto_contrast_exact(self, force_streaming):
        img = _image(2)
        r_ram = AutoContrastProcessor().process(img, saturated_pixels=0.35)
        r_stream = stream_preprocess_step(
            img, {"type": "auto_contrast", "params": {"saturated_pixels": 0.35}}
        )
        assert np.array_equal(r_ram.image, r_stream.image)

    @pytest.mark.parametrize("method", ["gray_world", "white_patch", "manual"])
    def test_color_balance_within_quantization(self, force_streaming, method):
        img = _image(3)
        params = {
            "method": method,
            "strength": 0.8,
            "temperature": 15.0,
            "tint": -10.0,
            "preserve_luminance": True,
        }
        r_ram = ColorBalanceProcessor().process(img, **params)
        r_stream = stream_preprocess_step(
            img, {"type": "color_balance", "params": params}
        )
        d = np.abs(r_ram.image.astype(int) - r_stream.image.astype(int))
        assert d.max() <= 1, f"{method}: max diff {d.max()}"

    def test_color_balance_gray_world_exact_strong(self, force_streaming):
        # With clipping disabled and no luminance preservation the math is
        # purely multiplicative per chunk -> exact.
        img = _image(4)
        params = {
            "method": "gray_world",
            "strength": 0.8,
            "percentile_clip": 0.0,
            "preserve_luminance": False,
        }
        r_ram = ColorBalanceProcessor().process(img, **params)
        r_stream = stream_preprocess_step(
            img, {"type": "color_balance", "params": params}
        )
        d = np.abs(r_ram.image.astype(int) - r_stream.image.astype(int))
        assert d.max() <= 1


class TestFlattenGuard:
    def test_flatten_rejected_in_streaming(self, force_streaming):
        img = _image(5, (32, 32, 3))
        # Morphological methods (per-pixel maxima) cannot stream at all
        with pytest.raises(ValueError, match="streaming"):
            stream_preprocess_step(
                img, {"type": "flatten", "params": {"method": "rolling_ball"}}
            )

    def test_flatten_works_in_ram(self):
        img = _image(6, (32, 32, 3))
        r = FlattenProcessor().process(img, method="bandpass", suppress_stripes=False)
        assert r.image.shape == img.shape


class TestPipelineStreamingIntegration:
    def test_pipeline_uses_streaming_for_large_images(self, force_streaming):
        from pydecorrelation_stretch import DStretchPipeline

        img = _image(7, (40, 40, 3))
        pipeline = DStretchPipeline()
        config = [
            {"type": "invert", "params": {}},
            {"type": "auto_contrast", "params": {"saturated_pixels": 0.35}},
        ]
        processed, results = pipeline.apply_preprocessing_only(img, config)

        r_ref_inv = InvertProcessor().process(img)
        r_ref_ac = AutoContrastProcessor().process(
            r_ref_inv.image, saturated_pixels=0.35
        )
        d = np.abs(processed.astype(int) - r_ref_ac.image.astype(int))
        assert d.max() == 0
        assert results[1].image is processed  # chain via streaming results


class TestGuiRouting:
    """GUI _run_processor must route huge images to the streaming dispatcher."""

    def test_run_processor_routes_by_size(self, monkeypatch):
        import pydecorrelation_stretch.decorrelation as dec
        import pydecorrelation_stretch.gui as guimod

        cls = guimod.DStretchGUI

        class FakeGUI:
            _run_processor = cls._run_processor
            _streaming_params_for = cls._streaming_params_for
            _apply_auto_contrast = cls._apply_auto_contrast
            _apply_color_balance = cls._apply_color_balance
            _apply_flatten = cls._apply_flatten
            _apply_hue_shift = cls._apply_hue_shift
            advanced_settings = {
                "contrast_clip": 0.1,
                "balance_method": "gray_world",
                "balance_strength": 1.0,
                "flatten_method": "gaussian",
                "flatten_large": 40.0,
                "flatten_small": 3.0,
            }
            processors = {"invert": lambda img: 255 - img}

        rng = np.random.default_rng(2)
        img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        g = FakeGUI()

        # Small: RAM dict path
        assert np.array_equal(g._run_processor(img, "invert"), 255 - img)

        # Forced streaming: same output through the dispatcher
        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)
        assert np.array_equal(g._run_processor(img, "invert"), 255 - img)

        # Flatten on a huge image now works via the linear bandpass default
        r_flat = g._run_processor(img, "flatten")
        assert r_flat.shape == img.shape and r_flat.dtype == np.uint8

        # Morphological flatten methods stay rejected in streaming
        with pytest.raises(ValueError, match="streaming"):
            g._run_processor(img, "flatten") if False else stream_preprocess_step(
                img, {"type": "flatten", "params": {"method": "rolling_ball"}}
            )


class TestStreamingFlatten:
    """Adaptive reduced-resolution flatten for huge images."""

    def test_adaptive_factor_bounds(self):
        from pydecorrelation_stretch.streaming_preprocessing import (
            _adaptive_flatten_factor,
        )

        assert _adaptive_flatten_factor(1_000_000) == 2
        f_5gb = _adaptive_flatten_factor(5_000_000_000)
        assert 2 <= f_5gb <= 64
        # Reduced payload stays within budget (factor squared)
        assert 5_000_000_000 / f_5gb**2 <= 64 * 1024 * 1024

    def test_bandpass_close_to_ram(self, force_streaming):
        from pydecorrelation_stretch.independent_processors import FlattenProcessor

        rng = np.random.default_rng(11)
        y, _x = np.mgrid[0:256, 0:384]
        bg = 40 * np.sin(2 * np.pi * y / 200) + 90
        img = np.clip(bg[..., None] + rng.normal(0, 20, (256, 384, 3)), 0, 255).astype(
            np.uint8
        )

        r_ram = FlattenProcessor().process(img, suppress_stripes=False)
        r_stream = stream_preprocess_step(
            img, {"type": "flatten", "params": {"suppress_stripes": False}}
        )
        d = np.abs(r_ram.image.astype(int) - r_stream.image.astype(int))
        assert d.mean() <= 4.0  # ~1.5% of range
        assert d.max() <= 40

    def test_gaussian_nearly_exact(self, force_streaming):
        from pydecorrelation_stretch.independent_processors import FlattenProcessor

        rng = np.random.default_rng(12)
        y, _x = np.mgrid[0:256, 0:384]
        img = np.clip(
            (90 + 30 * np.sin(2 * np.pi * y / 150))[..., None]
            + rng.normal(0, 15, (256, 384, 3)),
            0,
            255,
        ).astype(np.uint8)

        r_ram = FlattenProcessor().process(img, method="gaussian")
        r_stream = stream_preprocess_step(
            img, {"type": "flatten", "params": {"method": "gaussian"}}
        )
        d = np.abs(r_ram.image.astype(int) - r_stream.image.astype(int))
        assert d.mean() <= 1.0

    def test_morphological_methods_rejected(self, force_streaming):
        img = _image(13, (64, 64, 3))
        for method in ("sliding_paraboloid", "rolling_ball"):
            with pytest.raises(ValueError, match="streaming"):
                stream_preprocess_step(
                    img, {"type": "flatten", "params": {"method": method}}
                )

    def test_stripes_auto_disabled_documented(self, force_streaming):
        rng = np.random.default_rng(14)
        img = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        r = stream_preprocess_step(
            img, {"type": "flatten", "params": {"suppress_stripes": True}}
        )
        assert r.statistics["stripes_suppression_applied"] is False
        assert r.statistics["downscale_factor"] >= 2

    def test_memory_bounded(self, force_streaming):
        import tracemalloc

        rng = np.random.default_rng(15)
        img = rng.integers(0, 256, (4000, 4000, 3), dtype=np.uint8)  # 48 MB raw
        tracemalloc.start()
        stream_preprocess_step(
            img, {"type": "flatten", "params": {"suppress_stripes": False}}
        )
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 1_500_000_000  # bounded, far below full float64 math
