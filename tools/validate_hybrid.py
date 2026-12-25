"""Integrity checks of the fused features, the trained models and single-file inference.

    data         both caches joined by sample ID, seal, separation, values
    models       registry, reload, thresholds, scalers, checkpoints, layer selection
    inference    15 validation recordings through the full chain; loading and warm times
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np

from hybrid_data import KEY, MODELS, Features, common_rows, labels_of, names_of, training_rows
from svm_data import MANIFESTS, PREDICTIONS, REPORTS, ROOT, file_hash, load_rows, pick
from data_common import read_csv
from extract_wavlm import settings_of
from features import wavlm
from models import linear, mlp, svm
from models.inference import Detector
from models.metrics import equal_error_threshold
from preprocess_dataset import codec_input
from train_hybrid import REGISTRY, SELECTION
from validate_svm import read_vector, report

SCORES = PREDICTIONS / "hybrid_validation_scores.npz"


def data():
    """`validate_svm.py data` covers the hashes of all classical files."""
    rows, f = load_rows(), Features()
    manifest, settings = read_csv(MANIFESTS / "wavlm_embeddings.csv"), settings_of(f.config)
    sealed = {KEY(r): r for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] != "test"}
    keys, embedded = [KEY(r) for r in rows], {(KEY(m), m["layer_number"]) for m in manifest}
    audio = {KEY(m): m["input_audio_hash"] for m in manifest}
    part = lambda split, key, source=None: {r[key] for r in rows if r["split"] == split and (source is None or r["source"] == source)}
    seal = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True)
    everything = np.concatenate([f.wavlm(rows, layer) for layer in f.config["layers"]], axis=1)  # Raises if a value differs from its hash.
    drawn = np.random.default_rng(42).permutation(len(rows))[:300]  # Direct files against the joined matrix, in random order.
    joined = f.matrix([rows[i] for i in drawn], "hybrid", 12)
    direct = np.array([read_vector(rows[i])[0] for i in drawn])
    sizes = {(s, d): len(pick(rows, s, d)) for s in ("train", "validation") for d in "AB"}
    subsets = {n: len(pick(rows, "validation", subset=n)) for n in ("common", "mms")}
    aligned = [[(r["pair_id"], r["label"]) for r in training_rows(rows, d)] for d in "AB"]
    report([
        ("Split seal broken", int(seal.returncode != 0)),
        ("Clips missing from or added to the sealed parts", len(set(keys) ^ set(sealed))), ("Clips listed twice", len(keys) - len(set(keys))),
        ("Clips without four embeddings, or embeddings without a clip", len(embedded ^ {(k, str(layer)) for k in keys for layer in f.config["layers"]})),
        ("Embeddings listed twice", len(manifest) - len(embedded)),
        ("Embeddings and classical features made from different audio", sum(audio[KEY(r)] != r["input_audio_hash"] for r in rows)),
        ("Embeddings with another preprocessing, model or code version", sum(any(m[k] != str(settings[k]) for k in settings if k != "layers") for m in manifest)),
        ("Joined classical part differs from the feature files", int((joined[:, 1536:] != direct).any(axis=1).sum())),
        ("Joined WavLM part differs from the looked-up layer", int((joined[:, :1536] != everything[drawn, 3 * 1536:]).any(axis=1).sum())),
        ("Values that are NaN or infinite", int((~np.isfinite(everything)).sum() + (~np.isfinite(f.vectors)).sum())),
        ("Labels that do not match source or sealed manifest", sum(r["label"] != (r["source"] != "common_voice") or r["label"] != (sealed[KEY(r)]["label"] == "synthetic") for r in rows)),
        ("Wrong number or order of columns", sum((len(n := names_of(k, 12)), len(set(n))) != (size, size) for k, size in (("classical", 282), ("wavlm", 1536), ("hybrid", 1818))) + (names_of("hybrid", 12) != names_of("wavlm", 12) + names_of("classical", 12))),
        ("Parts with a wrong size", int(list(sizes.values()) != [8000, 8000, 1000, 1000] or subsets != {"common": 800, "mms": 200})),
        ("Common Voice speakers in both parts", len(part("train", "speaker", "common_voice") & part("validation", "speaker", "common_voice"))),
        ("Alania voices in both parts", len(part("train", "speaker", "alania") & part("validation", "speaker", "alania"))),
        ("Text groups in both parts", len(part("train", "text_group") & part("validation", "text_group"))),
        ("Training order of A and B not aligned by pair", int(aligned[0] != aligned[1])),
        ("Test clips loaded", sum(r["split"] == "test" for r in rows))], "hybrid_checks_data")


def models():
    config, rows, f = mlp.load_config(), load_rows(), Features()
    valid, common = [rows[i] for i in pick(rows, "validation")], common_rows(rows)
    position, y = {KEY(r): i for i, r in enumerate(valid)}, labels_of(common)
    at_common = [position[KEY(r)] for r in common]
    registry, stored, selection = read_csv(REGISTRY), np.load(SCORES), json.loads(SELECTION.read_text(encoding="utf-8"))
    layer, probes = selection["selected_layer"], read_csv(REPORTS / "wavlm_layer_selection.csv")
    seal = json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"]
    mean = {k: np.mean([float(p["common_bce"]) for p in probes if int(p["layer"]) == k]) for k in config["layer_selection"]["tie_order"]}
    count = dict.fromkeys(("Model files that differ from the registry", "Reloaded models with other validation scores", "Thresholds that cannot be reproduced or differ from the registry",
                           "Scalers not fitted on exactly their own training part", "Checkpoints that are not the first epoch with the lowest common loss", "Logistic regressions that did not converge",
                           "Models with incomplete metadata", "Models with a wrong score direction", "Models that use another WavLM layer"), 0)
    needed = {"feature_names", "feature_blocks", "preprocessing_version", "feature_extraction_version", "wavlm_revision", "wavlm_layer", "training_split_sha256", "decision_thresholds", "seed", "library_versions"}
    cache, initial, gradients = {}, {}, []
    for r in registry:
        inputs, d = r["inputs"], r["dataset"]
        if (inputs, d) not in cache:
            x = f.matrix(training_rows(rows, d), inputs, layer)
            cache[inputs, d] = (x.mean(axis=0), x.std(axis=0), f.matrix(valid, inputs, layer))
        average, spread, x_valid = cache[inputs, d]
        path = MODELS / f"{r['model_id']}{'.pt' if r['family'] == 'MLP' else '.joblib'}"
        if r["family"] == "MLP":
            model, m = mlp.load(path)
            found, scaler = mlp.logits(model, x_valid, m["scaler_mean"], m["scaler_scale"]), (np.array(m["scaler_mean"]), np.array(m["scaler_scale"]))
            losses = [h["common_loss"] for h in m["history"]]
            count["Checkpoints that are not the first epoch with the lowest common loss"] += int(np.argmin(losses)) + 1 != m["checkpoint_epoch"] or abs(min(losses) - mlp.bce(y, found[at_common])) > 1e-6
            initial.setdefault((inputs, m["seed"]), []).append(m["initial_state_sha256"])
        else:
            pipeline, m = svm.load(path)
            found, scaler = svm.scores(pipeline, x_valid), (pipeline["scaler"].mean_, pipeline["scaler"].scale_)
            count["Logistic regressions that did not converge"] += not linear.converged(pipeline)
            gradients.append(m["largest_gradient"])
        threshold = m["decision_thresholds"]["common_validation_eer"]
        count["Model files that differ from the registry"] += file_hash(path) != r["file_sha256"]
        count["Reloaded models with other validation scores"] += not np.array_equal(found, stored[r["model_id"]])
        count["Thresholds that cannot be reproduced or differ from the registry"] += abs(equal_error_threshold(y, found[at_common]) - threshold) > 1e-5 or float(r["threshold_common_validation_eer"]) != threshold
        count["Scalers not fitted on exactly their own training part"] += not (np.allclose(scaler[0], average, rtol=1e-9, atol=1e-12) and np.allclose(scaler[1], spread, rtol=1e-7, atol=1e-12))
        count["Models with incomplete metadata"] += bool(needed - set(m)) or m["training_split_sha256"] != seal[f"split_dataset_{d.lower()}.csv"] or m["feature_names"] != names_of(inputs, layer)
        count["Models with a wrong score direction"] += found[at_common][y == 1].mean() <= found[at_common][y == 0].mean()
        count["Models that use another WavLM layer"] += m["wavlm_layer"] != (None if inputs == "classical" else layer)
    print("largest gradient entry per training clip, logistic regressions:", max(gradients))
    report([("Registered models missing", 24 - len(registry)), ("Layer selection cannot be reproduced", int(min(mean, key=mean.get) != layer)),
            ("Seeds with different initial weights for A and B", sum(len(h) != 2 or len(set(h)) != 1 for h in initial.values()) + (len(initial) != 9)), *count.items()], "hybrid_checks_models")


def inference():
    rows = load_rows()
    valid = [rows[i] for i in pick(rows, "validation")]
    stored = {**np.load(PREDICTIONS / "svm_validation_scores.npz"), **np.load(PREDICTIONS / "cnn_validation_scores.npz"), **np.load(SCORES)}
    folder = MODELS.parent
    paths = [p for d in "AB" for p in (folder / "svm" / f"SVM-7_{d}.joblib", folder / "cnn" / f"CNN_{d}_seed42.pt", *(MODELS / f"M{k}_{d}.joblib" for k in (1, 2, 3)), *(MODELS / f"M{k}_{d}_seed42.pt" for k in (4, 5, 6)))]
    start = time.perf_counter()
    detector = Detector(paths)
    load = time.perf_counter() - start
    encoder, calls = detector.encoder.embed, []
    detector.encoder.embed = lambda *a: calls.append(1) or encoder(*a)
    processed = {KEY(r): r for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] == "validation"}
    chosen = [i for s in ("common_voice", "alania", "mms") for i in [i for i, r in enumerate(valid) if r["source"] == s][:6]]
    seconds, worst, first = [], {}, None
    for i in chosen:
        source = codec_input(processed[KEY(valid[i])])
        start = time.perf_counter()
        found = detector.scores(source)
        seconds.append(time.perf_counter() - start)
        for name, score in found.items():
            worst[name] = max(worst.get(name, 0), abs(score - stored[name][i]))
    first, warm, audio = seconds[0], seconds[1:], [float(valid[i]["audio_seconds"]) for i in chosen[1:]]
    timing = {"models": len(paths), "load_seconds": round(load, 2), "first_recording_seconds": round(first, 3), "warm_median_seconds": round(float(np.median(warm)), 3),
              "warm_max_seconds": round(max(warm), 3), "warm_real_time_factor": round(sum(warm) / sum(audio), 4), "recordings": len(chosen)}
    (REPORTS / "hybrid_inference_timing.json").write_text(json.dumps(timing, indent=1) + "\n", encoding="utf-8")
    print(timing, "\nlargest difference from the stored score:", {k: float(f"{v:.2g}") for k, v in worst.items()})
    report([("Models missing from the result", 16 - len(worst)), ("Scores that differ from the stored ones by more than 1e-4", sum(v > 1e-4 for v in worst.values())),
            ("WavLM runs beyond one per recording", len(calls) - len(chosen))], "hybrid_checks_inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("data", "models", "inference"))
    {"data": data, "models": models, "inference": inference}[parser.parse_args().stage]()
