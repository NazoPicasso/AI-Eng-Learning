"""Automatic grader for the Phase 1 project (see ../index.md).

These tests SKIP until you create project/gd_visualizer.py. Once it exists, run:
    pytest docs/phases/01-math/project -q
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

gdv = pytest.importorskip("gd_visualizer", reason="create project/gd_visualizer.py to start the project")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def run_main(argv):
    """Accept either a returned exit code or argparse's own SystemExit."""
    try:
        return gdv.main(argv)
    except SystemExit as exc:
        return exc.code


# ---- Stage 1: surfaces and descend() ----------------------------------------------------

def test_surfaces_bowl_and_valley_are_defined_correctly():
    for name in ("bowl", "valley"):
        s = gdv.SURFACES[name]
        assert callable(s["f"]) and callable(s["grad"])
        assert len(s["start"]) == 2
    bowl, valley = gdv.SURFACES["bowl"], gdv.SURFACES["valley"]
    p = np.array([1.0, 2.0])
    assert bowl["f"](p) == pytest.approx(5.0)                      # x^2 + y^2
    assert np.allclose(bowl["grad"](p), [2.0, 4.0])
    assert valley["f"](p) == pytest.approx(41.0)                   # x^2 + 10 y^2
    assert np.allclose(valley["grad"](p), [2.0, 40.0])


def test_descend_returns_the_whole_path_starting_at_start():
    path = gdv.descend(gdv.SURFACES["bowl"]["grad"], [1.0, 2.0], 0.1, 10)
    assert np.asarray(path).shape == (11, 2)
    assert np.allclose(path[0], [1.0, 2.0])


def test_descend_does_not_modify_the_start_point():
    start = np.array([3.0, -1.0])
    gdv.descend(gdv.SURFACES["bowl"]["grad"], start, 0.1, 5)
    assert np.array_equal(start, [3.0, -1.0])


def test_descend_takes_a_single_correct_step():
    path = gdv.descend(lambda p: np.array([2.0 * p[0], 2.0 * p[1]]), [1.0, 1.0], 0.25, 1)
    assert np.allclose(path[1], [0.5, 0.5])        # x - lr * grad = 1 - 0.25 * 2


def test_descend_converges_on_the_bowl():
    path = gdv.descend(gdv.SURFACES["bowl"]["grad"], gdv.SURFACES["bowl"]["start"], 0.1, 100)
    assert np.linalg.norm(path[-1]) < 1e-3


def test_loss_falls_every_step_with_a_small_learning_rate():
    s = gdv.SURFACES["valley"]
    losses = [s["f"](p) for p in gdv.descend(s["grad"], s["start"], 0.02, 30)]
    assert all(b < a for a, b in zip(losses, losses[1:]))


def test_valley_diverges_above_the_stability_limit_and_settles_below_it():
    s = gdv.SURFACES["valley"]
    start_loss = s["f"](np.asarray(s["start"], float))
    bad = gdv.descend(s["grad"], s["start"], 0.11, 50)[-1]
    good = gdv.descend(s["grad"], s["start"], 0.09, 300)[-1]
    assert s["f"](bad) > 100 * start_loss
    assert s["f"](good) < 1e-6


# ---- Stage 2: plot and command line ------------------------------------------------------

def test_plot_descent_writes_a_real_png(tmp_path):
    out = gdv.plot_descent("valley", 0.09, 30, tmp_path / "p.png")
    assert Path(out).read_bytes().startswith(PNG_SIGNATURE)
    assert Path(out).stat().st_size > 3000


def test_main_writes_the_image_and_reports_the_final_loss(tmp_path, capsys):
    out = tmp_path / "run.png"
    code = run_main(["--surface", "valley", "--lr", "0.09", "--steps", "40", "--out", str(out)])
    text = capsys.readouterr().out.lower()
    assert code == 0
    assert out.read_bytes().startswith(PNG_SIGNATURE)
    assert "valley" in text and "final loss" in text


def test_main_accepts_a_custom_start_point(tmp_path):
    out = tmp_path / "s.png"
    assert run_main(["--surface", "bowl", "--lr", "0.1", "--steps", "20",
                     "--start", "2", "-1", "--out", str(out)]) == 0
    assert out.exists()


def test_main_rejects_an_unknown_surface_with_a_message_and_exit_code_2(tmp_path, capsys):
    code = run_main(["--surface", "mountain", "--out", str(tmp_path / "x.png")])
    assert code == 2
    assert capsys.readouterr().err.strip() != ""


@pytest.mark.parametrize("bad", [["--steps", "0"], ["--steps", "-5"], ["--lr", "0"], ["--lr", "-0.1"]])
def test_main_rejects_nonsense_numbers(tmp_path, bad, capsys):
    code = run_main(["--surface", "bowl", "--out", str(tmp_path / "x.png"), *bad])
    assert code == 2
    assert capsys.readouterr().err.strip() != ""


def test_running_the_script_directly_works(tmp_path):
    out = tmp_path / "direct.png"
    result = subprocess.run(
        [sys.executable, str(PROJECT / "gd_visualizer.py"), "--surface", "bowl",
         "--lr", "0.1", "--steps", "10", "--out", str(out)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()


# ---- Stage 3 (optional): a harder surface ------------------------------------------------

def test_optional_rosenbrock_surface():
    if "rosenbrock" not in gdv.SURFACES:
        pytest.skip("optional stretch goal: add a 'rosenbrock' surface")
    s = gdv.SURFACES["rosenbrock"]
    assert s["f"](np.array([1.0, 1.0])) == pytest.approx(0.0)       # (1-x)^2 + 100 (y - x^2)^2
    assert np.allclose(s["grad"](np.array([1.0, 1.0])), [0.0, 0.0])
    assert s["f"](np.array([0.0, 0.0])) == pytest.approx(1.0)
