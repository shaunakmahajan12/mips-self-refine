"""Improved SVM Critic with optimized decision threshold and class balancing

The critic judges a single answer: it is trained on ``original_answer`` with the
``needs_improvement`` label, which is exactly the input available inside the
refinement loop. (Earlier versions also used the revised answer and the feedback,
which leaked the label during training and were unavailable at inference time.)
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import re
from sklearn.base import BaseEstimator, TransformerMixin
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import joblib
from sklearn.utils.class_weight import compute_class_weight
try:
    from ...utils.csv_loader import load_training_data
    from ...utils.config import REFINE_OUTPUTS_FILE, MODELS_DIR, CRITIC_THRESHOLD
except ImportError:
    # Fallback for direct script execution
    import sys
    from pathlib import Path as _Path
    sys.path.append(str(_Path(__file__).parent.parent.parent))
    from utils.csv_loader import load_training_data
    from utils.config import REFINE_OUTPUTS_FILE, MODELS_DIR, CRITIC_THRESHOLD

# Download required NLTK data (NLTK >= 3.8.2 tokenizes with punkt_tab, older versions with punkt)
for _resource_path, _package in [
    ('tokenizers/punkt_tab', 'punkt_tab'),
    ('tokenizers/punkt', 'punkt'),
    ('corpora/stopwords', 'stopwords'),
]:
    try:
        nltk.data.find(_resource_path)
    except LookupError:
        nltk.download(_package, quiet=True)

def make_critic_model(C=0.1, class_weight='balanced'):
    """Standardized features + linear SVM.

    Scaling matters: raw counts such as text_length (hundreds) otherwise swamp the
    TF-IDF values (0-1), the SVM fails to converge, and on real data the unscaled
    critic scored below chance (47% vs 65% cross-validated accuracy).
    """
    return make_pipeline(
        StandardScaler(),
        LinearSVC(C=C, class_weight=class_weight, max_iter=5000, random_state=42),
    )

def calibrated_probabilities(X_train, y_train, X_test):
    """P(needs improvement) for X_test from a probability-calibrated critic model.

    SVM decision scores are not probabilities; squashing them through a sigmoid (as
    earlier evaluation code did) made the critic look badly calibrated by construction.
    Platt scaling is fitted with internal cross-validation on the training split only.
    """
    folds = int(min(3, np.bincount(y_train).min()))
    model = CalibratedClassifierCV(make_critic_model(), method='sigmoid', cv=folds)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]

class ImprovedTextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Enhanced text feature extractor"""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

    def fit(self, X, y=None):
        return self

    def _token_ratio(self, text, predicate):
        tokens = word_tokenize(text)
        if not tokens:
            return 0
        return len([t for t in tokens if predicate(t.lower())]) / len(tokens)

    def _unique_word_ratio(self, text):
        tokens = [t.lower() for t in word_tokenize(text)]
        return len(set(tokens)) / len(tokens) if tokens else 0

    def transform(self, X):
        X = pd.Series(X).fillna('').astype(str)
        features = pd.DataFrame(index=X.index)

        features['text_length'] = X.str.len()
        features['word_count'] = X.str.split().str.len()
        features['avg_word_length'] = X.str.split().apply(lambda x: np.mean([len(w) for w in x]) if x else 0)
        features['unique_word_ratio'] = X.apply(self._unique_word_ratio)
        features['stop_word_ratio'] = X.apply(lambda x: self._token_ratio(x, lambda t: t in self.stop_words))
        features['sentence_count'] = X.apply(lambda x: len(nltk.sent_tokenize(x)))
        features['avg_sentence_length'] = features['word_count'] / features['sentence_count'].replace(0, 1)
        features['has_code_block'] = X.str.contains(r'```', regex=False).astype(int)
        features['has_bullet_points'] = X.str.contains(r'(?m)^\s*[\*\-]', regex=True, na=False).astype(int)
        features['has_numbered_list'] = X.str.contains(r'(?m)^\s*\d+\.', regex=True, na=False).astype(int)
        features['has_headers'] = X.str.contains(r'(?m)^#+\s', regex=True, na=False).astype(int)
        features['question_marks'] = X.str.count(r'\?')
        features['exclamation_marks'] = X.str.count(r'!')
        features['quotes'] = X.str.count(r'["\']')
        features['parentheses'] = X.str.count(r'[\(\)]')
        features['technical_terms'] = X.str.lower().str.count(r'\b(algorithm|function|method|class|variable|parameter|return|loop|condition)\b')

        return features.fillna(0)

def preprocess_text(text):
    """Enhanced text preprocessing"""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^\w\s\`\#\-\*\.]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

class ImprovedSVMCritic:
    """Enhanced SVM critic that scores a single answer"""

    def __init__(self, decision_threshold=CRITIC_THRESHOLD, use_class_weights=True):
        self.decision_threshold = decision_threshold
        self.use_class_weights = use_class_weights
        self.model = None
        self.vectorizer = None
        self.text_extractor = None
        self.feature_names = None

    def _build_features(self, answers):
        """Numeric + TF-IDF features for a Series of answers (vectorizer must be fitted)"""
        X_numeric = self.text_extractor.transform(answers)
        X_tfidf = self.vectorizer.transform(answers.apply(preprocess_text))
        return np.hstack([X_numeric.values, X_tfidf.toarray()])

    def fit_features(self, answers):
        """Fit the feature pipeline on a Series of answers and return their feature matrix"""
        # TF-IDF features (adjust thresholds for tiny datasets)
        if len(answers) < 10:
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                ngram_range=(1, 2),
                min_df=1,
                max_df=1.0,
                stop_words=None
            )
        else:
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                stop_words='english'
            )
        self.vectorizer.fit(answers.apply(preprocess_text))
        self.text_extractor = ImprovedTextFeatureExtractor()

        numeric_names = list(self.text_extractor.transform(answers.head(1)).columns)
        self.feature_names = numeric_names + [f"tfidf_{name}" for name in self.vectorizer.get_feature_names_out()]
        return self._build_features(answers)

    def train(self, data_path=None):
        """Train the improved critic model"""

        # Read and prepare data
        if data_path is None:
            data_path = REFINE_OUTPUTS_FILE

        df = load_training_data(data_path)

        print(f"Training with {len(df)} samples")
        print(f"Class distribution: {df['needs_improvement'].value_counts().to_dict()}")

        # Target variable
        y = df['needs_improvement'].values
        if len(np.unique(y)) < 2:
            raise ValueError("Need at least two classes to train the critic. Collect more diverse samples.")

        answers = df['original_answer']
        X_combined = self.fit_features(answers)

        # Compute class weights if requested
        class_weights = None
        if self.use_class_weights:
            class_weights = compute_class_weight(
                'balanced',
                classes=np.unique(y),
                y=y
            )
            class_weights = dict(zip(np.unique(y), class_weights))
            print(f"Class weights: {class_weights}")

        # Create and train the scaled SVM
        self.model = make_critic_model(class_weight=class_weights)

        # Train the model
        self.model.fit(X_combined, y)

        # Evaluate performance
        y_pred = self.model.predict(X_combined)
        accuracy = accuracy_score(y, y_pred)

        print(f"Training accuracy: {accuracy:.3f}")
        print(f"Decision threshold: {self.decision_threshold}")

        return self

    def predict(self, answer):
        """Predict if an answer needs improvement with optimized threshold"""

        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        X_combined = self._build_features(pd.Series([answer if isinstance(answer, str) else ""]))

        # Positive decision scores mean class 1 ("needs improvement"). The threshold sits
        # above 0 so that only confident predictions trigger another refinement pass.
        decision_score = float(self.model.decision_function(X_combined)[0])
        needs_improvement = decision_score > self.decision_threshold

        return {
            'needs_improvement': bool(needs_improvement),
            'confidence_score': abs(decision_score),
            'decision_score': decision_score,
            'threshold': self.decision_threshold
        }

    def save_model(self, models_dir):
        """Save the trained model and components"""
        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, models_dir / "improved_svm_critic_model.pkl")
        joblib.dump(self.vectorizer, models_dir / "improved_svm_critic_vectorizer.pkl")
        joblib.dump(self.text_extractor, models_dir / "improved_svm_text_extractor.pkl")

        print(f"Model saved to {models_dir}")

    @classmethod
    def load_model(cls, models_dir):
        """Load a trained model"""
        models_dir = Path(models_dir)

        critic = cls()
        critic.model = joblib.load(models_dir / "improved_svm_critic_model.pkl")
        critic.vectorizer = joblib.load(models_dir / "improved_svm_critic_vectorizer.pkl")

        # Recreate the text extractor since it can't be pickled properly
        critic.text_extractor = ImprovedTextFeatureExtractor()

        n_expected = len(critic.text_extractor.transform(pd.Series([""])).columns) + len(critic.vectorizer.vocabulary_)
        if critic.model.n_features_in_ != n_expected:
            raise ValueError(
                f"Saved critic in {models_dir} expects {critic.model.n_features_in_} features but the current "
                f"feature pipeline produces {n_expected}. It was trained by an older version of the critic; "
                "retrain it with `python -m src.core.critics.improved_svm_critic`."
            )

        return critic

def critic_feature_matrix(answers):
    """Features the critic sees for each answer, plus their names, for evaluation scripts.

    Only the original answer is used: the revised answer and feedback reveal the label
    (sufficient answers are copied unchanged into revised_answer).
    """
    critic = ImprovedSVMCritic()
    X = critic.fit_features(pd.Series(answers).reset_index(drop=True))
    return X, critic.feature_names

def main():
    """Train and test the improved critic"""

    # Initialize improved critic
    critic = ImprovedSVMCritic(decision_threshold=CRITIC_THRESHOLD, use_class_weights=True)

    # Train the model
    print("🧠 Training Improved SVM Critic...")
    critic.train()

    # Save the model where the refinement loop and demo load it from
    critic.save_model(MODELS_DIR)

    # Test the model
    print("\n🧪 Testing Improved Critic...")

    test_cases = [
        "Machine learning is AI.",
        "Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed.",
        "Photosynthesis makes food.",
        "Photosynthesis is the process by which plants convert light energy into chemical energy stored in glucose.",
    ]

    for i, answer in enumerate(test_cases, 1):
        result = critic.predict(answer)
        print(f"\nTest Case {i}: {answer[:60]}")
        print(f"Needs improvement: {result['needs_improvement']}")
        print(f"Confidence: {result['confidence_score']:.3f}")
        print(f"Decision score: {result['decision_score']:.3f}")

if __name__ == "__main__":
    main()
