"""Full-coverage tests for io_utils, colorspaces, processors and helpers."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pydecorrelation_stretch import (
    DecorrelationStretch,
    ProcessingResult,
    list_available_colorspaces,
)
from pydecorrelation_stretch.colorspaces import (
    ColorspaceManager,
    build_srgb_to_linear_lut,
)
from pydecorrelation_stretch.exact_matrices import BUILTIN_MATRICES
from pydecorrelation_stretch.io_utils import (
    ImageLoadingResult,
    get_available_memory_mb,
    smart_load_image,
)
from pydecorrelation_stretch.numba_utils import lab_to_rgb_fast, rgb_to_lab_fast
from pydecorrelation_stretch.pipeline import (
    CompletePipelineResult,
    DStretchPipeline,
)


def _image(seed=0, shape=(48, 64, 3)):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, shape, dtype=np.uint8)


class TestIoUtils:
    def test_get_available_memory_mb_positive(self):
        assert get_available_memory_mb() > 0

    def test_smart_load_small_image_ram(self, tmp_path):
        src = tmp_path / "small.tiff"
        img = _image(1)
        Image.fromarray(img).save(src)  # TIFF: lossless roundtrip
        result = smart_load_image(str(src))
        assert result.is_memmap is False
        assert result.data.shape == img.shape
        assert result.data.dtype == np.uint8
        assert np.array_equal(result.data, img)

    def test_smart_load_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            smart_load_image(str(tmp_path / "nope.jpg"))

    def test_load_result_cleanup_memmap(self, tmp_path):
        img = _image(2, (600, 800, 3))
        src = tmp_path / "m.tiff"
        Image.fromarray(img).save(src)
        import numpy as np

        fd, path = tempfile.mkstemp(suffix=".npy")
        import os

        os.close(fd)
        mm = np.memmap(path, dtype="uint8", mode="w+", shape=img.shape)
        mm[:] = img
        mm.flush()
        r = ImageLoadingResult(mm, True, temp_file_path=path)
        r.cleanup()
        assert not Path(path).exists()

    def test_load_memmap_large_image(self, tmp_path, monkeypatch):
        """A file above the (patched) threshold must go to memmap."""
        import pydecorrelation_stretch.io_utils as io

        monkeypatch.setattr(io.get_available_memory_mb, "__self__", io, raising=False)
        monkeypatch.setattr(io, "get_available_memory_mb", lambda: 0.001)
        img = _image(3, (400, 600, 3))
        src = tmp_path / "big.tiff"
        Image.fromarray(img).save(src)
        result = smart_load_image(str(src))
        assert result.is_memmap is True
        assert result.data.shape == img.shape
        assert np.abs(np.asarray(result.data).astype(int) - img.astype(int)).max() <= 1
        result.cleanup()


class TestExactMatrices:
    @pytest.mark.parametrize("name", ["CRGB", "RGB0", "LABI", "YBG", "YBL"])
    def test_builtin_matrices_exist(self, name):
        m = BUILTIN_MATRICES[name]
        assert m.shape == (3, 3) and np.isfinite(m).all()

    def test_builtin_matrices_registry_complete(self):
        assert set(BUILTIN_MATRICES) >= {"CRGB", "RGB0", "LABI", "YBG", "YBL"}
        for name, m in BUILTIN_MATRICES.items():
            assert m.shape == (3, 3), name
            assert np.isfinite(m).all(), name


class TestColorspacesFull:
    def test_all_23_colorspaces_roundtrip(self):
        """Every colorspace must survive to->from roundtrip within quantization."""
        manager = ColorspaceManager()
        img = _image(4, (32, 48, 3))
        for name in list_available_colorspaces():
            cs = manager.get_colorspace(name)
            to = cs.to_colorspace(img)
            back = cs.from_colorspace(to)
            assert back.shape == img.shape, name
            assert back.dtype == np.uint8, name
            diff = np.abs(back.astype(int) - img.astype(int))
            # Roundtrip through clipping/quantization: allow small drift
            assert diff.mean() < 12, f"{name}: mean diff {diff.mean()}"

    def test_lut_built(self):
        lut = build_srgb_to_linear_lut()
        assert lut.shape == (256,)
        assert lut[0] == pytest.approx(0.0, abs=1e-5)
        assert lut[255] == pytest.approx(100.0, abs=0.5)  # XYZ Y scaled to 100
        assert (np.diff(lut) >= -1e-6).all()  # monotonic

    def test_manager_caching(self):
        m1 = ColorspaceManager()
        cs = m1.get_colorspace("YDS")
        assert m1.get_colorspace("YDS") is cs  # cached instance
        assert cs.name == "YDS"


class TestNumbaUtils:
    def test_rgb_to_lab_and_back(self):
        img = _image(5, (16, 16, 3))
        manager = ColorspaceManager()
        lab_cs = manager.get_colorspace("LAB")
        lab = rgb_to_lab_fast(
            img,
            lab_cs.rgb_to_xyz_lut,
            lab_cs.RGB_TO_XYZ,
            lab_cs.D65_WHITE,
            lab_cs.xyz_to_lab_lut,
        )
        assert lab.dtype == np.float32
        assert lab.shape == img.shape
        back = lab_to_rgb_fast(
            lab[..., 0],
            lab[..., 1],
            lab[..., 2],
            lab_cs.D65_WHITE,
            lab_cs.XYZ_TO_RGB,
            img.shape[:2],
        )
        assert back.shape == img.shape
        assert back.dtype == np.uint8
        diff = np.abs(back.astype(int) - img.astype(int))
        assert diff.mean() < 6  # roundtrip within quantization


class TestProcessingResult:
    def test_save_writes_file(self, tmp_path):
        img = _image(6)
        r = DecorrelationStretch().process(img, "YDS", 15.0)
        assert isinstance(r, ProcessingResult)
        out = tmp_path / "saved.jpg"
        r.save(str(out))
        assert out.exists()
        saved = np.array(Image.open(out).convert("RGB"))
        assert saved.shape == img.shape

    def test_fields_present(self):
        img = _image(7)
        r = DecorrelationStretch().process(img, "LRE", 30.0)
        assert r.colorspace == "LRE" and r.scale == 30.0
        assert r.final_matrix is not None
        assert r.color_mean is not None


class TestPipelineExtras:
    def test_create_dstretch_pipeline(self):
        from pydecorrelation_stretch import create_dstretch_pipeline

        pipeline = create_dstretch_pipeline()
        assert isinstance(pipeline, DStretchPipeline)

    def test_create_preprocessing_pipeline(self):
        from pydecorrelation_stretch import create_preprocessing_pipeline

        prep = create_preprocessing_pipeline()
        assert hasattr(prep, "process")

    def test_complete_result_savers_and_summary(self, tmp_path):
        pipeline = DStretchPipeline()
        img = _image(8)
        result = pipeline.process_complete(
            img,
            preprocessing_steps=[{"type": "invert", "params": {}}],
            colorspace="YDS",
            scale=10.0,
        )
        assert isinstance(result, CompletePipelineResult)
        summary = result.get_pipeline_summary()
        assert "decorrelation_colorspace" in summary
        assert summary["decorrelation_colorspace"] == "YDS"
        f_out = tmp_path / "final.jpg"
        p_out = tmp_path / "pre.jpg"
        result.save_final(str(f_out))
        result.save_preprocessed(str(p_out))
        assert f_out.exists() and p_out.exists()

    def test_get_pipeline_info_reports_version(self):
        from pydecorrelation_stretch import get_pipeline_info

        info = get_pipeline_info()
        assert "0.7.1" in str(info)

    def test_process_with_preset_all_presets(self):
        from pydecorrelation_stretch import process_with_preset

        img = _image(9, (32, 32, 3))
        for preset in ["standard", "faint_reds", "yellows", "high_contrast"]:
            out = process_with_preset(img, preset=preset)
            assert out.final_image.shape == img.shape, preset


class TestQuickEnhance:
    def test_all_enhancement_types(self):
        from pydecorrelation_stretch import quick_enhance

        img = _image(10, (32, 32, 3))
        for etype in ["balanced", "contrast", "color", "illumination"]:
            try:
                out = quick_enhance(img, enhancement_type=etype)
                assert out.shape == img.shape, etype
            except ValueError:
                raise

    def test_unknown_type_raises(self):
        from pydecorrelation_stretch import quick_enhance

        with pytest.raises(ValueError):
            quick_enhance(_image(11), enhancement_type="nope")
