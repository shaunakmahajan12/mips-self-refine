import contextlib
import io

import joblib
import pandas as pd
import pytest

from src.core.critics.improved_svm_critic import ImprovedSVMCritic
from src.utils.csv_loader import load_training_data


def test_load_training_data_drops_unusable_rows(tmp_path):
    path = tmp_path / "refine.csv"
    pd.DataFrame({
        "prompt": ["a", "b", "c", "d", "e"],
        "original_answer": ["good answer", "[ERROR: quota]", "", "fine answer", "ok answer"],
        "feedback": ["f", "f", "f", "f", "f"],
        "revised_answer": ["good answer", "x", "x", "better answer", "ok answer"],
        "needs_improvement": [0, 1, 1, 1, "maybe"],
    }).to_csv(path, index=False)
    df = load_training_data(path)
    assert df["prompt"].tolist() == ["a", "d"]
    assert df["needs_improvement"].tolist() == [0, 1]


def test_critic_trains_saves_and_loads(tmp_path, refine_data):
    data_path = tmp_path / "refine.csv"
    refine_data(n=40, signal=True).to_csv(data_path, index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        critic = ImprovedSVMCritic().train(data_path)
        critic.save_model(tmp_path)
    loaded = ImprovedSVMCritic.load_model(tmp_path)
    result = loaded.predict("the model data plant energy light")
    assert set(result) == {"needs_improvement", "confidence_score", "decision_score", "threshold"}
    assert result == critic.predict("the model data plant energy light")


def test_critic_rejects_single_class_data(tmp_path, refine_data):
    data_path = tmp_path / "refine.csv"
    refine_data(n=20).assign(needs_improvement=1).to_csv(data_path, index=False)
    with pytest.raises(ValueError, match="two classes"), contextlib.redirect_stdout(io.StringIO()):
        ImprovedSVMCritic().train(data_path)


def test_load_model_rejects_models_from_old_feature_layout(tmp_path, refine_data):
    data_path = tmp_path / "refine.csv"
    refine_data(n=40, signal=True).to_csv(data_path, index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        critic = ImprovedSVMCritic().train(data_path)
        critic.save_model(tmp_path)
    # Simulate a vectorizer from an older pipeline with a different vocabulary size
    critic.vectorizer.vocabulary_ = {**critic.vectorizer.vocabulary_, "extra-term": 10_000}
    joblib.dump(critic.vectorizer, tmp_path / "improved_svm_critic_vectorizer.pkl")
    with pytest.raises(ValueError, match="retrain"):
        ImprovedSVMCritic.load_model(tmp_path)
