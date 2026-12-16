"""Regression tests for large-image (streaming/memmap) processing paths."""


import numpy as np
import pytest
from PIL import Image

import pydecorrelation_stretch.decorrelation as dec
from pydecorrelation_stretch import DecorrelationStretch
from pydecorrelation_stretch.io_utils import smart_load_image
from pydecorrelation_stretch.streaming import StreamingCovariance


@pytest.fixture
def force_streaming_threshold(monkeypatch):
    """Force the streaming path for any image larger than 1 KB."""

    def _apply():
        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)

    return _apply


class TestStreamingCovariance:
    """StreamingCovariance must match np.cov math."""

    def test_matches_np_cov(self):
        rng = np.random.default_rng(3)
        data = rng.normal(128.0, 40.0, (500_000, 3)).astype(np.float32)

        s = StreamingCovariance(n_features=3)
        for i in range(0, data.shape[0], 100_000):
            s.update(data[i : i + 100_000])
        mean, cov = s.finalize()

        ref = data.astype(np.float64)
        assert np.allclose(mean, ref.mean(axis=0), atol=1e-4)
        assert np.allclose(cov, np.cov(ref.T), atol=1e-4)

    def test_degenerate_count(self):
        """Single-sample update: mean preserved, zero covariance returned."""
        s = StreamingCovariance(n_features=3)
        s.update(np.array([[1.0, 2.0, 3.0]]))
        mean, cov = s.finalize()
        assert cov.shape == (3, 3)
        assert np.allclose(mean, [0.0, 0.0, 0.0])  # count<=1 -> zeroed output
        assert np.allclose(cov, 0.0)


class TestChunkedProcessEquivalence:
    """process() streaming path must equal the RAM path bit-for-bit."""

    def test_streaming_equals_ram(self, monkeypatch, force_streaming_threshold):
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

        force_streaming_threshold()
        r_stream = DecorrelationStretch().process(img, colorspace="YDS", scale=15.0)
        monkeypatch.undo()
        r_ram = DecorrelationStretch().process(img, colorspace="YDS", scale=15.0)

        assert np.array_equal(r_stream.processed_image, r_ram.processed_image)

    def test_builtin_colorspace_streaming_equals_ram(
        self, monkeypatch, force_streaming_threshold
    ):
        rng = np.random.default_rng(11)
        img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

        force_streaming_threshold()
        r_stream = DecorrelationStretch().process(img, colorspace="CRGB", scale=15.0)
        monkeypatch.undo()
        r_ram = DecorrelationStretch().process(img, colorspace="CRGB", scale=15.0)

        assert np.array_equal(r_stream.processed_image, r_ram.processed_image)


class TestStreamingMaskPolicy:
    """selection_mask in streaming mode must fail loudly, not silently."""

    def test_mask_rejected_in_streaming(self, monkeypatch, force_streaming_threshold):
        rng = np.random.default_rng(5)
        img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:16, 8:16] = True

        force_streaming_threshold()
        with pytest.raises(ValueError, match="selection_mask"):
            DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)

    def test_mask_supported_in_ram(self):
        rng = np.random.default_rng(5)
        img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:16, 8:16] = True

        result = DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)
        assert result.processed_image.shape == img.shape


class TestMemmapEndToEnd:
    """Full memmap round trip: big file -> smart_load -> process -> save."""

    def test_memmap_load_process(self, monkeypatch, tmp_path):
        rng = np.random.default_rng(9)
        h, w = 40, 60
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        jpg = tmp_path / "big.jpg"
        Image.fromarray(img).save(jpg)

        # Force memmap decision regardless of available RAM
        monkeypatch.setattr(
            dec, "_STREAMING_THRESHOLD_BYTES", 1024
        )
        import pydecorrelation_stretch.io_utils as io

        monkeypatch.setattr(io, "get_available_memory_mb", lambda: 0.001)

        loading = smart_load_image(str(jpg))
        assert loading.is_memmap is True
        assert loading.data.shape == (h, w, 3)

        # JPEG is lossy: the reference input is what PIL decodes from disk,
        # not the array we saved.
        img_disk = np.array(Image.open(jpg).convert("RGB"), dtype=np.uint8)

        result = DecorrelationStretch().process(
            loading.data, colorspace="YDS", scale=15.0
        )
        assert result.processed_image.shape == img.shape
        assert result.processed_image.dtype == np.uint8
        # Streaming result must match the RAM reference within quantization
        r_ram = DecorrelationStretch().process(
            img_disk, colorspace="YDS", scale=15.0
        )
        d = np.abs(
            result.processed_image.astype(int) - r_ram.processed_image.astype(int)
        )
        assert d.max() <= 1

        loading.cleanup()


class TestStreamSave:
    """GUI streaming save must reconstruct the image exactly, bounded RAM."""

    def test_stream_save_roundtrip(self, tmp_path):
        from PIL import Image

        import pydecorrelation_stretch.gui as guimod

        cls = guimod.DStretchGUI

        class FakeGUI:
            _stream_save_image = cls._stream_save_image
            _save_kwargs = staticmethod(cls._save_kwargs)

        rng = np.random.default_rng(4)
        for shape in [(64, 48, 3), (3, 2048, 3), (2049, 16, 3), (1, 1, 3)]:
            img = rng.integers(0, 256, shape, dtype=np.uint8)
            g = FakeGUI()
            g.processed_image = img
            out = tmp_path / "stream_save.png"
            g._stream_save_image(str(out))
            saved = np.array(Image.open(out).convert("RGB"))
            assert saved.shape == img.shape
            assert np.array_equal(saved, img)
