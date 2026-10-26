import contextlib
import io

import numpy as np

import analysis.robust_evaluation as robust
import analysis.enhanced_evaluation as enhanced


def quietly(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def test_random_labels_score_near_chance(refine_data):
    # Regression: features built from revised_answer scored ~1.0 F1 even on random labels,
    # because sufficient answers are copied unchanged into revised_answer.
    df = refine_data(signal=False)
    cv = quietly(robust.cross_validation_evaluation, df)
    assert np.mean(cv["accuracy"]) < 0.75


def test_real_signal_is_still_detected(refine_data):
    df = refine_data(signal=True)
    cv = quietly(robust.cross_validation_evaluation, df)
    assert np.mean(cv["accuracy"]) > 0.75


def test_held_out_returns_calibrated_probabilities(refine_data):
    df = refine_data(signal=True)
    for module in (robust, enhanced):
        results = quietly(module.held_out_test_evaluation, df)
        probs = results["y_probs"]
        assert probs.shape == results["y_test"].shape
        assert np.all((probs >= 0) & (probs <= 1))


def test_evaluation_features_ignore_revised_answer(refine_data, monkeypatch):
    # The evaluation must not change when revised_answer changes: it may only see the draft.
    df = refine_data(signal=False)
    tampered = df.assign(revised_answer="totally different text")
    a = quietly(robust.cross_validation_evaluation, df)
    b = quietly(robust.cross_validation_evaluation, tampered)
    assert a["accuracy"] == b["accuracy"]
