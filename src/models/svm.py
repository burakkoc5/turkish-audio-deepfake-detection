"""Classical baseline: StandardScaler and an RBF support vector machine in one pipeline."""
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "svm.yaml"


def load_config(path=DEFAULT):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def make_svm(config, **changes):
    """Unfitted pipeline. `probability` is deprecated in scikit-learn 1.10; its default is no probabilities."""
    settings = {**config["baseline"], **changes}
    return Pipeline([("scaler", StandardScaler()), ("svm", SVC(cache_size=config["cache_size_mb"], **settings))])


def scores(pipeline, matrix):
    """Signed decision values. Positive means synthetic (label 1). They are not probabilities."""
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("expected the labels 0 = human and 1 = synthetic")
    return pipeline.decision_function(matrix)


def save(path, pipeline, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, temporary)
    temporary.replace(path)


def load(path):
    """Load only files made by this project: joblib files can run code."""
    stored = joblib.load(path)
    return stored["pipeline"], stored["metadata"]
