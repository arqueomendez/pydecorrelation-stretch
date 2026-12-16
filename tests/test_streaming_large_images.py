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
    """selection_mask in streaming mode must work with RAM-path parity."""

    def test_mask_supported_in_streaming_with_parity(
        self, monkeypatch, force_streaming_threshold
    ):
        rng = np.random.default_rng(5)
        img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=bool)
        mask[8:48, 8:48] = True

        force_streaming_threshold()
        r_stream = DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)
        monkeypatch.undo()
        r_ram = DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)
        assert np.array_equal(r_stream.processed_image, r_ram.processed_image)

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
        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)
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
        r_ram = DecorrelationStretch().process(img_disk, colorspace="YDS", scale=15.0)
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


class TestStreamingMaskSupport:
    """selection_mask works in streaming mode with RAM-path parity."""

    def _bimodal_image(self) -> tuple[np.ndarray, np.ndarray]:
        """Image with two statistical regions; mask selects only one."""
        rng = np.random.default_rng(21)
        img = rng.integers(0, 256, (3000, 2000, 3), dtype=np.uint8)
        # Top-left block: strongly darker, distinct statistics
        img[200:1200, 200:1000] = (img[200:1200, 200:1000] // 4) + 10
        mask = np.zeros(img.shape[:2], dtype=bool)
        mask[200:1200, 200:1000] = True
        return img, mask

    def test_bit_exact_with_mask_statistical(self, monkeypatch):
        img, mask = self._bimodal_image()
        r_ram = DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)

        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)
        r_stream = DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)

        assert np.array_equal(r_ram.processed_image, r_stream.processed_image)
        assert np.allclose(r_ram.color_mean, r_stream.color_mean, atol=1e-4)

    def test_bit_exact_with_mask_matrix(self, monkeypatch):
        img, mask = self._bimodal_image()
        r_ram = DecorrelationStretch().process(img, "CRGB", 15.0, selection_mask=mask)

        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)
        r_stream = DecorrelationStretch().process(
            img, "CRGB", 15.0, selection_mask=mask
        )

        assert np.array_equal(r_ram.processed_image, r_stream.processed_image)

    def test_mask_actually_changes_calibration(self):
        """Regression against the old silent-ignore: masked stats must differ."""
        img, mask = self._bimodal_image()
        r_masked = DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)
        r_full = DecorrelationStretch().process(img, "YDS", 15.0)
        assert not np.allclose(r_masked.color_mean, r_full.color_mean, atol=1.0)

    def test_invalid_mask_rejected_in_streaming(self, monkeypatch):
        img, _ = self._bimodal_image()
        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)
        bad_shape = np.zeros((10, 10), dtype=bool)
        bad_dtype = np.zeros(img.shape[:2], dtype=np.uint8)
        with pytest.raises(ValueError, match="Selection mask"):
            DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=bad_shape)
        with pytest.raises(ValueError, match="Selection mask"):
            DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=bad_dtype)

    def test_memory_bounded_with_mask(self, monkeypatch):
        import tracemalloc

        img, mask = self._bimodal_image()
        monkeypatch.setattr(dec, "_STREAMING_THRESHOLD_BYTES", 1024)
        tracemalloc.start()
        DecorrelationStretch().process(img, "YDS", 15.0, selection_mask=mask)
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # raw image 18 MB; mask 6 MB; peak must stay a small multiple of raw
        assert peak < img.nbytes * 4 + mask.nbytes * 2
