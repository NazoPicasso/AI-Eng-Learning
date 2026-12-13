"""Automatic grader for the Phase 2 project (see ../index.md).

These tests SKIP until you create project/pipeline.py. Once it exists, run:
    pytest docs/phases/02-classical-ml/project -q
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

pl = pytest.importorskip("pipeline", reason="create project/pipeline.py to start the project")

REPORT_KEYS = {"seed", "n_train", "n_test", "model_name", "baseline_accuracy", "cv_accuracy_mean",
               "test_accuracy", "test_precision", "test_recall", "test_f1"}


def run_main(argv):
    """Accept either a returned exit code or argparse's own SystemExit."""
    try:
        return pl.main(argv)
    except SystemExit as exc:
        return exc.code


# ---- Stage 1: data, split, preprocessing, metrics ------------------------------------------

def test_load_dataset_shape_labels_and_orientation():
    X, y, names = pl.load_dataset()
    assert np.asarray(X).shape == (569, 30) and len(names) == 30
    assert set(np.unique(y)) == {0, 1}
    assert int(np.sum(y)) == 212                          # 1 = MALIGNANT (the class we must not miss)


def test_split_is_disjoint_complete_stratified_and_reproducible():
    _, y, _ = pl.load_dataset()
    y = np.asarray(y)
    train, test = pl.stratified_split(y, 0.25, seed=0)
    assert set(train).isdisjoint(set(test)) and len(train) + len(test) == len(y)
    assert abs(len(test) - 142) <= 1
    assert abs(y[test].mean() - y.mean()) < 0.01          # class balance kept in the test set
    assert abs(y[train].mean() - y.mean()) < 0.01
    again = pl.stratified_split(y, 0.25, seed=0)[1]
    assert np.array_equal(np.sort(test), np.sort(again))
    assert not np.array_equal(np.sort(test), np.sort(pl.stratified_split(y, 0.25, seed=1)[1]))


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5])
def test_split_rejects_nonsense_fractions(bad):
    with pytest.raises(ValueError):
        pl.stratified_split(np.array([0, 1] * 20), bad, 0)


def test_standardizer_learns_from_the_fitted_rows_only():
    train = np.array([[0.0], [2.0], [4.0], [6.0]])
    other = np.array([[10.0], [12.0]])
    s = pl.Standardizer()
    assert s.fit(train) is s                               # fit returns itself
    z = np.asarray(s.transform(train))
    assert z.mean() == pytest.approx(0.0, abs=1e-9) and z.std() == pytest.approx(1.0)
    assert np.asarray(s.transform(other)).mean() > 3       # about 3.6; re-centring on its own mean would give 0


def test_standardizer_survives_a_constant_column():
    out = np.asarray(pl.Standardizer().fit([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]).transform([[2.0, 5.0]]))
    assert np.isfinite(out).all() and out[0, 1] == 0.0


def test_evaluate_known_values_and_undefined_cases():
    m = pl.evaluate([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["accuracy"] == pytest.approx(4 / 6) and m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    never_positive = pl.evaluate([1, 0, 1], [0, 0, 0])
    assert never_positive["precision"] == 0.0 and never_positive["f1"] == 0.0


# ---- Stage 2: the experiment ---------------------------------------------------------------

def test_run_pipeline_returns_the_agreed_report():
    r = pl.run_pipeline(seed=0)
    assert REPORT_KEYS <= set(r)
    assert isinstance(r["model_name"], str) and r["model_name"]
    assert r["n_train"] + r["n_test"] == 569 and abs(r["n_test"] - 142) <= 1
    assert r["seed"] == 0


def test_the_baseline_is_the_majority_class_of_the_training_set():
    _, y, _ = pl.load_dataset()
    y = np.asarray(y)
    train, test = pl.stratified_split(y, 0.25, seed=0)
    majority = int(np.bincount(y[train]).argmax())
    expected = float(np.mean(y[test] == majority))
    assert pl.run_pipeline(seed=0)["baseline_accuracy"] == pytest.approx(expected, abs=1e-6)


def test_the_model_clearly_beats_the_baseline_and_misses_few_malignant_tumours():
    r = pl.run_pipeline(seed=0)
    assert r["test_accuracy"] > r["baseline_accuracy"] + 0.25
    assert r["test_accuracy"] >= 0.92
    assert r["test_recall"] >= 0.85
    assert r["cv_accuracy_mean"] >= 0.90


def test_results_are_reproducible_for_the_same_seed():
    assert pl.run_pipeline(seed=3) == pl.run_pipeline(seed=3)


def test_the_split_follows_the_seed():
    a, b = pl.run_pipeline(seed=0), pl.run_pipeline(seed=7)
    assert (a["test_accuracy"], a["cv_accuracy_mean"]) != (b["test_accuracy"], b["cv_accuracy_mean"])


# ---- Stage 3: the command line -------------------------------------------------------------

def test_main_writes_a_json_report_and_prints_a_summary(tmp_path, capsys):
    out = tmp_path / "report.json"
    code = run_main(["--seed", "1", "--out", str(out)])
    text = capsys.readouterr().out.lower()
    assert code == 0
    data = json.loads(out.read_text())
    assert REPORT_KEYS <= set(data) and data["seed"] == 1
    assert "test accuracy" in text


def test_main_rejects_bad_arguments_with_a_message_and_exit_code_2(tmp_path, capsys):
    for bad in (["--test-fraction", "1.5"], ["--test-fraction", "0"], ["--seed", "-4"]):
        assert run_main([*bad, "--out", str(tmp_path / "x.json")]) == 2
        assert capsys.readouterr().err.strip() != ""
        assert not (tmp_path / "x.json").exists()


def test_running_the_script_directly_works(tmp_path):
    out = tmp_path / "direct.json"
    result = subprocess.run([sys.executable, str(PROJECT / "pipeline.py"), "--out", str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert out.exists()
