"""One recording in, one decision per model out: the chain that all detectors share.

Only the audio enters. The added MP3 step belongs to dataset construction
and is not applied here.
"""
from pathlib import Path

import numpy as np

from audio_prep import load_config as preprocessing_config
from audio_prep import preprocess_file
from features import extract, feature_names
from features import load_config as feature_config


def prepare(path, metadata):
    """Preprocess one file and return (classical vector, log-Mel matrix, column names)."""
    preparation, settings = preprocessing_config(), feature_config()
    if (preparation["version"], settings["config_hash"]) != (metadata["preprocessing_version"], metadata["feature_config_hash"]):
        raise ValueError("the model was trained with other preprocessing or feature settings")
    result = preprocess_file(path, preparation)
    vector, log_mel, _ = extract(result.samples, result.rate, settings)
    return vector, log_mel, feature_names(settings)


def feature_row(path, metadata):
    """The feature columns an SVM was trained on, in its order."""
    vector, _, names = prepare(path, metadata)
    position = {name: i for i, name in enumerate(names)}
    return vector[[position[name] for name in metadata["feature_names"]]][None]


def classify_file(path, model_path, policy="common_validation_eer"):
    """Return the raw score, the threshold and the decision. The score is not a probability."""
    if Path(model_path).suffix == ".pt":
        from . import cnn
        model, metadata = cnn.load(model_path)
        score = float(cnn.logits(model, [prepare(path, metadata)[1]], (metadata["band_mean"], metadata["band_std"]))[0])
    else:
        from . import svm
        pipeline, metadata = svm.load(model_path)
        score = float(svm.scores(pipeline, feature_row(path, metadata))[0])
    threshold = metadata["decision_thresholds"][policy]
    return {"model": metadata["model_id"], "decision_score": score, "threshold": threshold, "threshold_policy": policy,
            "decision": "synthetic" if score >= threshold else "human"}


class Detector:
    """Scores one recording with several stored models. WavLM is loaded once and runs once per recording."""

    def __init__(self, model_paths):
        import torch
        from . import cnn, mlp, svm
        self.models, self.encoder = {}, None
        for path in map(Path, model_paths):
            if path.suffix == ".pt":
                family = torch.load(path, weights_only=True)["metadata"].get("family", "CNN")
                model, metadata = (mlp if family == "MLP" else cnn).load(path)
            else:
                model, metadata = svm.load(path)
                family = metadata.get("family", "SVM")
            self.models[metadata["model_id"]] = (family, model, metadata)
        used = [m for _, _, m in self.models.values() if m.get("wavlm_layer")]
        if used:
            from features import wavlm
            self.encoder = wavlm.WavlmEncoder()
            found = (self.encoder.config["config_hash"], wavlm.code_hash())
            if any((m["wavlm_config_hash"], m["wavlm_code_version"]) != found for m in used):
                raise ValueError("a model was trained with other WavLM settings")

    def scores(self, path):
        """Raw scores by model ID. They are not probabilities and not comparable between models."""
        from . import cnn, mlp, svm
        preparation, settings = preprocessing_config(), feature_config()
        if any((m["preprocessing_version"], m["feature_config_hash"]) != (preparation["version"], settings["config_hash"]) for _, _, m in self.models.values()):
            raise ValueError("a model was trained with other preprocessing or feature settings")
        audio = preprocess_file(path, preparation)
        vector, log_mel, _ = extract(audio.samples, audio.rate, settings)
        values = dict(zip(feature_names(settings), vector))
        if self.encoder:
            from features.wavlm import column_names
            for layer, row in zip(self.encoder.config["layers"], self.encoder.embed(audio.samples, audio.rate)):
                values.update(zip(column_names(layer), row))
        found = {}
        for name, (family, model, m) in self.models.items():
            if family == "CNN":
                found[name] = float(cnn.logits(model, [log_mel], (m["band_mean"], m["band_std"]))[0])
                continue
            row = np.array([[values[n] for n in m["feature_names"]]], dtype=np.float64)
            found[name] = float(mlp.logits(model, row, m["scaler_mean"], m["scaler_scale"])[0] if family == "MLP" else svm.scores(model, row)[0])
        return found

    def classify(self, path, policy="common_validation_eer"):
        found = {}
        for name, score in self.scores(path).items():
            threshold = self.models[name][2]["decision_thresholds"][policy]
            found[name] = {"decision_score": score, "threshold": threshold, "threshold_policy": policy, "decision": "synthetic" if score >= threshold else "human"}
        return found
