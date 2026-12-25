"""One processed waveform in, one pooled embedding per chosen Transformer layer out.

Only samples and their rate enter. The encoder is frozen, and every clip is processed
alone: the first convolution of WavLM Base Plus is followed by a normalisation over the
whole time axis, so padding would change the embedding even with an attention mask.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "configs" / "wavlm.yaml"
MODEL_DIR = ROOT / "artifacts" / "models" / "wavlm-base-plus"


def load_config(path=DEFAULT):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config["config_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    return config


def code_hash():
    """Hash of this package, so changed code never reuses an old cache."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def weights_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode() + value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def column_names(layer, hidden=768):
    return [f"wavlm_l{layer}_{part}_{i}" for part in ("mean", "std") for i in range(hidden)]


def pool(frames):
    """Mean and population standard deviation over time; frames: (T, D). Returns 2 D float32 values."""
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 2 or not len(x):
        raise ValueError("no frames to pool")
    return np.concatenate([x.mean(axis=0), x.std(axis=0)]).astype(np.float32)


def check_files(config, folder=MODEL_DIR):
    for name, key in (("pytorch_model.bin", "weights_sha256"), ("config.json", "config_sha256"), ("preprocessor_config.json", "feature_extractor_sha256")):
        with (Path(folder) / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != config["model"][key]:
                raise ValueError(f"{name} differs from the pinned model revision")


class WavlmEncoder:
    def __init__(self, config=None, folder=MODEL_DIR):
        # The library's own classes only; no code from the model repository is run.
        from transformers import Wav2Vec2FeatureExtractor, WavLMModel
        self.config = config or load_config()
        check_files(self.config, folder)
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(folder, local_files_only=True)
        if self.extractor.do_normalize or self.extractor.sampling_rate != self.config["rate_hz"]:
            raise ValueError("unexpected feature extractor settings")
        self.model, info = WavLMModel.from_pretrained(folder, local_files_only=True, output_loading_info=True, dtype=torch.float32)
        if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("the weights do not match the architecture")
        self.model.eval().requires_grad_(False)
        torch.set_num_threads(self.config["threads"])

    def hidden(self, waves, rate):
        """Frames of the chosen layers for each waveform, padding removed: a list of {layer: (T, D) array}.

        The extraction always passes one waveform. Several are accepted for the padding study only.
        """
        waves = [np.asarray(w, dtype=np.float32) for w in waves]
        if rate != self.config["rate_hz"] or any(w.ndim != 1 for w in waves):
            raise ValueError("expected 16 kHz mono audio")
        inputs = self.extractor(waves, sampling_rate=rate, padding=len(waves) > 1, return_attention_mask=True, return_tensors="pt")
        with torch.inference_mode():
            states = self.model(inputs["input_values"], attention_mask=inputs["attention_mask"], output_hidden_states=True).hidden_states
            frames = self.model._get_feat_extract_output_lengths(torch.tensor([len(w) for w in waves])).tolist()
        return [{layer: states[layer][i, :n].numpy() for layer in self.config["layers"]} for i, n in enumerate(frames)]

    def embed(self, samples, rate):
        """(number of layers, 2 x hidden size) float32 matrix, rows in the order of config['layers']."""
        found = self.hidden([samples], rate)[0]
        return np.stack([pool(found[layer]) for layer in self.config["layers"]])

    def embed_file(self, path):
        """Preprocess any recording with the shared chain, then embed it."""
        from audio_prep import load_config as preprocessing_config
        from audio_prep import preprocess_file
        settings = preprocessing_config()
        if settings["version"] != self.config["preprocessing_version"]:
            raise ValueError("the embeddings were defined for another preprocessing version")
        result = preprocess_file(path, settings)
        return self.embed(result.samples, result.rate)
