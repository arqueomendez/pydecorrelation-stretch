"""Full-coverage tests for CLI functions (both argv-invoked main() and subprocess)."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pydecorrelation_stretch.cli import (
    _convert_config_to_list,
    main,
)


def _write_test_image(directory: Path, name: str = "in.jpg", size=(64, 80)) -> Path:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    path = directory / name
    Image.fromarray(img).save(path)
    return path


class TestConvertConfigToList:
    def test_order_matters(self):
        config = {
            "auto_contrast": {"enabled": True, "clip_percentage": 0.2},
            "invert": {"enabled": True},
            "flatten": {"enabled": False},
        }
        steps = _convert_config_to_list(config)
        # CLI applies fixed pipeline order (cli.py order list: flatten,
        # color_balance, auto_contrast, hue_shift, invert) - not dict order
        assert [s["type"] for s in steps] == ["auto_contrast", "invert"]
        # enabled flag removed from params
        assert all("enabled" not in s["params"] for s in steps)
        assert steps[0]["params"]["clip_percentage"] == 0.2  # auto_contrast first

    def test_empty_config(self):
        assert _convert_config_to_list({}) == []


class TestMainArgv:
    """Drive the real main() with argv (no subprocess overhead)."""

    def test_basic_process(self, tmp_path, monkeypatch, capsys):
        src = _write_test_image(tmp_path)
        out = tmp_path / "out.jpg"
        monkeypatch.setattr(
            "sys.argv",
            [
                "pydecorrelation-stretch",
                str(src),
                "--colorspace",
                "YDS",
                "--scale",
                "15",
                "--output",
                str(out),
            ],
        )
        main()  # success path returns normally (no sys.exit)
        assert out.exists()

    def test_list_colorspaces(self, monkeypatch, capsys):
        monkeypatch.setattr(
            "sys.argv", ["pydecorrelation-stretch", "--list-colorspaces"]
        )
        with pytest.raises(SystemExit) as exc:
            main()
        captured = capsys.readouterr()
        assert exc.value.code == 0
        assert "YDS" in captured.out

    def test_list_processors(self, monkeypatch, capsys):
        monkeypatch.setattr(
            "sys.argv", ["pydecorrelation-stretch", "--list-processors"]
        )
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
        assert "Invert" in capsys.readouterr().out

    def test_pipeline_info(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["pydecorrelation-stretch", "--pipeline-info"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0

    def test_version_flag(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["pydecorrelation-stretch", "--version"])
        with pytest.raises(SystemExit):
            main()
        assert "0.7.1" in capsys.readouterr().out

    def test_missing_input_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["pydecorrelation-stretch", str(tmp_path / "missing.jpg")],
        )
        with pytest.raises((FileNotFoundError, SystemExit)):
            main()

    def test_decorrelation_only(self, tmp_path, monkeypatch):
        src = _write_test_image(tmp_path)
        out = tmp_path / "dec.jpg"
        monkeypatch.setattr(
            "sys.argv",
            [
                "pydecorrelation-stretch",
                str(src),
                "--decorrelation-only",
                "--output",
                str(out),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
        assert out.exists()

    def test_preprocessing_only(self, tmp_path, monkeypatch):
        src = _write_test_image(tmp_path)
        out = tmp_path / "pre.jpg"
        monkeypatch.setattr(
            "sys.argv",
            [
                "pydecorrelation-stretch",
                str(src),
                "--preprocessing-only",
                "--invert",
                "--output",
                str(out),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
        assert out.exists()


class TestMainSubprocess:
    """Real installed entry point via uv run (matches end-user experience)."""

    def test_subprocess_end_to_end(self, tmp_path):
        src = _write_test_image(tmp_path)
        out = tmp_path / "out.jpg"
        result = subprocess.run(
            ["uv", "run", "pydecorrelation-stretch", str(src), "--output", str(out)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr[-500:]
        assert out.exists()

    def test_subprocess_help(self):
        result = subprocess.run(
            ["uv", "run", "pydecorrelation-stretch", "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0
        assert "pydecorrelation-stretch input.jpg" in result.stdout
