import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from pipeline_demo import (  # noqa: E402
    CANDIDATES,
    LogisticRegression,
    Pipeline,
    Standardizer,
    accuracy_over_seeds,
    cv_f1_scores,
    duplicate_leak_demo,
    load_data,
    metrics,
    plot_overview,
    roc_auc,
    run_experiment,
    save_report,
    select_model,
    sklearn_comparison,
    stratified_folds,
    stratified_split,
    winners_curse,
)


def test_dataset_orientation():
    X, y, names = load_data()
    assert X.shape == (569, 30) and len(names) == 30
    assert y.sum() == 212                      # 1 = malignant


def test_stratified_split_is_disjoint_complete_balanced_and_reproducible():
    _, y, _ = load_data()
    tr, te = stratified_split(y, 0.25, seed=0)
    assert set(tr).isdisjoint(set(te)) and len(tr) + len(te) == 569
    assert abs(len(te) - 142) <= 1
    assert abs(y[te].mean() - y.mean()) < 0.01 and abs(y[tr].mean() - y.mean()) < 0.01
    tr2, te2 = stratified_split(y, 0.25, seed=0)
    assert np.array_equal(te, te2)
    assert not np.array_equal(te, stratified_split(y, 0.25, seed=1)[1])
    with pytest.raises(ValueError):
        stratified_split(y, 1.5)


def test_standardizer_uses_only_the_rows_it_was_fitted_on():
    train = np.array([[0.0], [2.0], [4.0]])
    other = np.array([[10.0], [12.0]])
    s = Standardizer().fit(train)
    assert s.transform(train).mean() == pytest.approx(0.0)
    assert s.transform(other).mean() > 5                 # not re-centred on its own mean
    assert np.allclose(Standardizer().fit_transform(train), s.transform(train))


def test_constant_column_does_not_produce_nan():
    out = Standardizer().fit_transform(np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]))
    assert np.isfinite(out).all() and np.all(out[:, 1] == 0)


def test_pipeline_fit_ignores_data_it_was_not_given():
    X, y, _ = load_data()
    tr, te = stratified_split(y, 0.25, 0)
    a = Pipeline(LogisticRegression(l2=0.01)).fit(X[tr], y[tr])
    b = Pipeline(LogisticRegression(l2=0.01)).fit(X[tr], y[tr])
    X_changed = X.copy()
    X_changed[te] += 1000                                 # wreck the test rows
    assert np.allclose(a.model.coef_, b.model.coef_)
    assert np.array_equal(a.predict(X[tr]), b.predict(X_changed[tr]))


def test_auc_matches_scikit_learn_and_handles_ties():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y, 1)
    assert roc_auc(y, s) == pytest.approx(sk.roc_auc_score(y, s))
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        roc_auc([1, 1], [0.1, 0.2])


def test_metrics_known_values():
    m = metrics([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_folds_cover_everything_once_and_keep_balance():
    _, y, _ = load_data()
    folds = stratified_folds(y, 5, 0)
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(569))
    for _, te in folds:
        assert abs(y[te].mean() - y.mean()) < 0.02


def test_model_selection_uses_only_the_training_data_it_is_given():
    X, y, _ = load_data()
    tr, te = stratified_split(y, 0.25, 0)
    best, table = select_model(X[tr], y[tr])
    assert best in CANDIDATES and set(table) == set(CANDIDATES)
    assert table["majority baseline"][0] == 0.0                         # never predicts malignant: F1 = 0
    assert max(v[0] for v in table.values()) > 0.9
    assert best == run_experiment(0)["selected_model"]                  # the experiment chose the same way


def test_experiment_beats_the_baseline_and_is_reproducible():
    r = run_experiment(0)
    assert r["test"]["accuracy"] > r["baseline_test_accuracy"] + 0.25
    assert r["test"]["recall"] > 0.9 and r["test_auc"] > 0.95
    assert r["n_train"] + r["n_test"] == 569
    assert json.dumps(run_experiment(0), sort_keys=True) == json.dumps(r, sort_keys=True)


def test_report_is_valid_json_with_the_expected_fields(tmp_path):
    path = save_report(run_experiment(1), tmp_path / "sub" / "report.json")
    data = json.loads(path.read_text())
    for key in ("seed", "n_train", "n_test", "cv_f1_by_model", "selected_model", "baseline_test_accuracy",
                "test", "test_auc", "environment"):
        assert key in data
    assert data["seed"] == 1


def test_scikit_learn_agrees_closely():
    pytest.importorskip("sklearn")
    ours, sk = run_experiment(0), sklearn_comparison(0)
    assert abs(ours["test"]["accuracy"] - sk["accuracy"]) <= 0.03
    assert abs(ours["test_auc"] - sk["auc"]) <= 0.02


def test_cv_scores_are_deterministic():
    X, y, _ = load_data()
    a = cv_f1_scores(CANDIDATES["nearest centroid"], X, y, 5, 3)
    assert a == cv_f1_scores(CANDIDATES["nearest centroid"], X, y, 5, 3) and len(a) == 5


def test_winners_curse_inflates_the_best_of_many_useless_models():
    mean_best, best = winners_curse()
    assert 0.60 < mean_best < 0.72                       # truly 0.5, yet the best looks like ~0.65
    assert len(best) == 300 and best.min() > 0.5


def test_a_single_useless_model_is_not_inflated():
    mean_best, _ = winners_curse(n_models=1, n_repeats=2000)
    assert mean_best == pytest.approx(0.5, abs=0.01)


def test_duplicate_rows_in_the_test_set_inflate_the_score():
    d = duplicate_leak_demo()
    assert 0.35 < d["clean_test_accuracy"] < 0.65
    assert d["leaky_test_accuracy"] > d["clean_test_accuracy"] + 0.15


def test_the_headline_number_varies_from_split_to_split():
    s = accuracy_over_seeds(8)
    assert s["f1"].max() - s["f1"].min() > 0.02 and len(s["selected"]) == 8


def test_plot_is_written(tmp_path):
    assert plot_overview(tmp_path / "o.png").stat().st_size > 1000
