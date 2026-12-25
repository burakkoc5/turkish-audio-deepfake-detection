"""Checks around the final test.

    before    everything that must hold before a final test clip is scored
    freeze    record the SHA256 of the protocol, settings, manifests, models and code (once, after `before`)
    after     coverage, unchanged files, reproduced scores and independently recomputed metrics
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import subprocess
import sys

import numpy as np

from build_arms import MANIFESTS, REPORTS, ROOT
from data_common import read_csv, write_csv
import evaluate_final as final
from evaluate_final import CHECKS, LINEAR, SCORES, SEAL, TestArm, arms_of, inventory, score_file, subset_index
from extract_wavlm import layer_hashes, read_log
from features import select_columns, wavlm
from final_arms import ARMS, CONFIG, FIELDS, base_rows, load_arm, manifest
from models import cnn, mlp, svm
from svm_data import file_hash, stored_names
from train_arms import EXPERIMENTS, LAYER, Arm, parts

INVENTORY, PROTOCOL = REPORTS / "final_model_inventory.csv", ROOT / "docs" / "FINAL_EVALUATION_PROTOCOL.md"
CODE = ["tools/final_arms.py", "tools/final_e01.py", "tools/evaluate_final.py", "tools/evaluate_arms.py", "src/models/metrics.py", "src/models/svm.py", "src/models/cnn.py", "src/models/mlp.py"]
key = lambda r: (r["source"], r["sample_id"])  # noqa: E731


def load(m):
    return (svm if m["file"].endswith(".joblib") else cnn if m["model"] == "CNN" else mlp).load(ROOT / m["file"])


def expected_names(name):
    classical = stored_names()
    if name.startswith("SVM"):
        group, exclude, _ = svm.load_config()["feature_sets"][name]
        return [classical[i] for i in select_columns(classical, group, exclude)]
    blocks = {"classical": classical, "wavlm": wavlm.column_names(LAYER)}
    return [n for b in mlp.load_config()["inputs"][mlp.load_config()["models"][name][1]] for n in blocks[b]]


def model_checks():
    models, bad = inventory(), Counter()
    expected = {"clean": 46, "E07": 40, "E05": 20, "E08M": 16, "E08U": 16, "E09": 16}
    bad["planned models missing or extra"] = int(Counter(m["trained"] for m in models) != expected) + len(models) - len({m["model_id"] for m in models})
    for m in models:
        bad["model hash differs from the registry"] += file_hash(ROOT / m["file"]) != m["sha256"]
        model, stored = load(m)
        bad["threshold in the model file differs from the registry"] += abs(stored["decision_thresholds"]["common_validation_eer"] - m["threshold_frozen_eer"]) > 1e-12 or stored["decision_thresholds"]["default"] != 0
        if m["model"] != "CNN":
            bad["feature order"] += stored["feature_names"] != expected_names(m["model"])
        if m["file"].endswith(".pt"):
            history = stored["history"]
            losses = [h["common_loss"] for h in history] if "common_loss" in history[0] else None
            bad["checkpoint is not the epoch with the lowest selection loss"] += losses is not None and int(np.argmin(losses)) + 1 != stored["checkpoint_epoch"]
            bad["checkpoint loss could not be read"] += losses is None
        bad["other preprocessing, feature or WavLM version"] += stored["preprocessing_version"] != "1.0.0" or stored["feature_extraction_version"] != "1.0.0"
    for r in read_csv(REPORTS / "phase6c_frozen_files.csv"):
        path = ROOT / r["file"]
        bad["frozen file of earlier phases changed"] += not path.exists() or file_hash(path) != r["sha256"]
    bad["frozen file of earlier phases changed"] += 0
    return [(f"models: {k}", int(v)) for k, v in bad.items()]


def normalisation(experiment):
    """Stored scaling values against statistics recomputed from the training clips only."""
    wrong = 0
    names = [m for m in inventory() if m["trained"] == experiment]
    if experiment == "clean":
        EXPERIMENTS["clean"] = {"train": ["clean"], "select": ["clean"]}
    arms = {a: Arm(a) for a in EXPERIMENTS[experiment]["train"]}
    column = {n: i for i, n in enumerate(stored_names())}
    for d in "AB":
        train = [(arms[a], arms[a].pick("train", d)) for a in EXPERIMENTS[experiment]["train"]]
        matrices = {b: np.vstack([a.matrix(i, b) for a, i in train]) for b in ("classical", "wavlm")}
        found = {b: (x.mean(axis=0), x.std(axis=0)) for b, x in matrices.items()}
        bands = None
        for m in names:
            if m["dataset"] != d:
                continue
            model, stored = load(m)
            if m["model"] == "CNN":
                bands = bands or cnn.fit_statistics([x for a, i in train for x in a.log_mels(i)])
                mean, std, have = *bands, (stored["band_mean"], stored["band_std"])
            else:
                pick = lambda k: np.concatenate([found["classical"][k][[column[n]]] if n in column else found["wavlm"][k][[place[n]]] for n in stored["feature_names"]])  # noqa: E731, B023
                place = {n: i for i, n in enumerate(wavlm.column_names(LAYER))}
                mean, std = pick(0), pick(1)
                have = (stored["scaler_mean"], stored["scaler_scale"]) if m["file"].endswith(".pt") else (model[0].mean_, model[0].scale_)
            std = np.where(np.asarray(std) < 1e-12, 1.0, std)
            wrong += not (np.allclose(have[0], mean, rtol=1e-6, atol=1e-6 * std) and np.allclose(have[1], std, rtol=1e-5))
    return [(f"normalisation: {experiment} models whose values do not come from their training clips", wrong)]


def data_checks():
    checks = [("split seal broken", int(subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True).returncode != 0))]
    master = read_csv(MANIFESTS / "split_master.csv")
    seen = [r for r in master if r["split"] != "test"] + [r for a in ("lowpass", "distorted", "margin0", "matched_raw", "unmatched_raw") for r in read_csv(MANIFESTS / f"arm_{a}.csv")]
    base = {key(r): r for r in base_rows()}
    test = list(base.values())
    voices = lambda rows: {(r["source"].replace("xtts", "alania"), r["speaker"]) for r in rows if r["source"] != "mms"}  # noqa: E731
    used = {r["input_audio_hash"] for r in read_csv(MANIFESTS / "features_full.csv")} | {r["input_audio_hash"] for a in ("lowpass", "distorted", "margin0", "matched_raw", "unmatched_raw") for r in read_csv(MANIFESTS / f"arm_{a}.csv")}
    rows = {a: load_arm(a) for a in ARMS}
    checks += [("test clips used in training or validation", len({key(r) for r in seen} & set(base))),
               ("test speakers or voices, XTTS reference voices included, used in training or validation", len(voices(seen) & voices(test))),
               ("test texts used in training or validation", len({r["text_group"] for r in seen} & {r["text_group"] for r in test})),
               ("test audio identical to training or validation audio", len(used & {r["input_audio_hash"] for some in rows.values() for r in some}))]
    plan = {r["planned_sample_id"]: r for r in read_csv(MANIFESTS / "xtts_test_plan.csv")}
    by_id = {r["sample_id"]: r for r in test if r["source"] == "alania"}
    checks.append(("XTTS clips that do not share pair, voice and text with their Alania clip", len(set(plan) ^ {r["sample_id"] for r in test if r["source"] == "xtts"})
                   + sum((by_id[p["paired_alania_id"]]["pair_id"], by_id[p["paired_alania_id"]]["speaker"], by_id[p["paired_alania_id"]]["text_group"]) != (base["xtts", i]["pair_id"], base["xtts", i]["speaker"], base["xtts", i]["text_group"]) for i, p in plan.items())))
    material = [r for name in ("robustness.csv", "robustness_v1.2.0.csv") for r in read_csv(MANIFESTS / name)]
    for field in ("noise_file", "room_file"):
        part = lambda test_part: {r[field] for r in material if r[field] and (r["split"] == "test") == test_part}  # noqa: E731, B023
        checks.append((f"{field.replace('_', ' ')}s shared by the test and the training or validation material", len(part(True) & part(False))))
    checks.append(("test codecs used in the training or validation material", len({r["condition"] for r in material if r["split"] != "test"} & {"g711", "gsm"})))
    sizes = {"common": (400, 400), "mms": (100, 100), "own_A": (500, 500), "own_B": (500, 500), "xtts": (400, 400)}
    for arm, some in rows.items():
        sealed = {k for k in base if (k[0] != "xtts") or arm in ("clean", "onset")}
        if arm == "onset":
            sealed = {k for k in sealed if base[k]["role"] in ("real_core", "alania_core", "xtts")}
        wrong = len({key(r) for r in some} ^ sealed) + len(some) - len({key(r) for r in some})
        wrong += sum(any(str(r[f]) != str(base[key(r)][f]) for f in FIELDS) for r in some)
        for subset, n in sizes.items():
            if (arm == "onset" and subset not in ("common", "xtts")) or (subset == "xtts" and arm not in ("clean", "onset")):
                continue
            index = subset_index(some, subset)
            wrong += Counter(some[i]["label"] for i in index) != {0: n[0], 1: n[1]}
            pairs = defaultdict(set)
            for i in index:
                pairs[some[i]["pair_id"]].add(some[i]["label"])
            wrong += sum(v != {0, 1} for v in pairs.values())
        wrong += sum(Counter(some[i]["label"] for i in subset_index(some, f"common_snr{s}")) != {0: 100, 1: 100} for s in final.SNR) if arm == "noise" else 0
        checks.append((f"{arm}: clips, labels, pairs or subset sizes differ from the sealed plan", int(wrong)))
        loaded = TestArm(arm)
        log = read_log(loaded.folder / "wavlm" / "records.jsonl")
        bad = sum(log[key(r)]["status"] != "pass" or log[key(r)]["row"] != i or log[key(r)]["input_audio_hash"] != r["input_audio_hash"] or layer_hashes(np.array(loaded.embeddings[i])) != log[key(r)]["output_hash"] for i, r in enumerate(some))
        bad += int((~np.isfinite(loaded.vectors)).any(axis=1).sum()) + int(not np.isfinite(loaded.log_mel).all()) + int(len(loaded.offsets) != len(some) + 1) + int(loaded.vectors.shape != (len(some), len(stored_names())))
        checks.append((f"{arm}: features missing, changed or not finite", int(bad)))
    return checks


def extraction():
    """The final extraction code on stored validation clips must give the stored features."""
    from build_arms import features_of
    from features.wavlm import WavlmEncoder
    import soundfile as sf
    encoder, wrong = WavlmEncoder(), 0
    for name in ("clean", "distorted"):
        arm = Arm(name)
        index = arm.pick("validation")[::55]
        for i, stored in zip(index, arm.matrix(index, "hybrid")):
            path = {"audio_file": arm.rows[i]["audio_file"], "input_audio_hash": arm.rows[i]["input_audio_hash"], "sample_id": ""}
            samples, rate = sf.read(str(ROOT / path["audio_file"]), dtype="float32")
            fresh = np.r_[encoder.embed(samples, rate)[wavlm.load_config()["layers"].index(LAYER)], features_of(path)[0]]
            wrong += not np.allclose(fresh, stored, rtol=1e-3, atol=1e-4)
    return [("extraction: validation clips whose stored features are not reproduced", wrong)]


def matrix_checks():
    cells = [(m, a) for m in inventory() for a in arms_of(m)]
    wrong = sum(a not in ARMS for _, a in cells)
    planned = Counter(m["trained"] for m, _ in cells)
    want = {"clean": 46 * 6 + 40 + 2 * 20, "E05": 20 * 6, "E07": 40 * 2, "E09": 16 * 2, "E08M": 16 * 2, "E08U": 16 * 2}
    families = Counter(f for f, *_ in final.comparisons(inventory()))
    return [("matrix: planned model and arm cells missing", wrong + int(planned != want)), ("matrix: comparisons of a family missing", int((families["primary"], families["S1"], families["S2"], families["S3"]) != (1, 4, 4, 8)))]


def before():
    if SCORES.exists():
        raise SystemExit("final scores exist; the checks before the test cannot be repeated")
    write_csv(INVENTORY, [{**m, "threshold_frozen_eer": repr(m["threshold_frozen_eer"]), "arms": "+".join(arms_of(m))} for m in inventory()])
    with ProcessPoolExecutor(4) as pool:
        waiting = [pool.submit(f) for f in (data_checks, model_checks, extraction, matrix_checks)] + [pool.submit(normalisation, e) for e in ("clean", "E07", "E05", "E08M", "E08U", "E09")]
        checks = [c for w in waiting for c in w.result()]
    checks.append(("rehearsal on validation clips failed", sum(r["result"] != "pass" for r in read_csv(REPORTS / "final_rehearsal.csv"))))
    checks.append(("E01 not reproduced", sum(r["result"] != "pass" for r in read_csv(REPORTS / "final_checks_e01.csv"))))
    write_csv(CHECKS, [{"check": n, "violations": v, "result": "fail" if v else "pass"} for n, v in checks])
    for n, v in checks:
        print("FAIL" if v else "PASS", "|", n, "|", v)
    raise SystemExit(any(v for _, v in checks))


def freeze():
    if SEAL.exists() or SCORES.exists():
        raise SystemExit("already frozen or scored; the seal is not replaced")
    if any(r["result"] != "pass" for r in read_csv(CHECKS)):
        raise SystemExit("the checks did not pass")
    files = [PROTOCOL, ROOT / "configs" / "final_evaluation.yaml", INVENTORY, *(manifest(a) for a in ARMS), ROOT / "artifacts" / "models" / "e01" / "e01_models.joblib", *(ROOT / c for c in CODE), *(ROOT / m["file"] for m in inventory())]
    SEAL.write_text(json.dumps({"phase": "6D", "frozen_at": datetime.now().isoformat(timespec="seconds"), "status": "fixed before any final test score; validation results were known; not an independent preregistration",
                                "protocol_sha256": file_hash(PROTOCOL), "checks_sha256": file_hash(CHECKS), "sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}}, indent=2) + "\n", encoding="utf-8")
    print("protocol", file_hash(PROTOCOL), len(files), "files sealed")


def recheck(arm):
    """Recomputes every third score of an arm and all its metrics with separate, simple code."""
    loaded, caches, bad = TestArm(arm), {}, Counter()
    results = defaultdict(list)
    for r in read_csv(REPORTS / "final_results.csv"):
        if r["arm"] == arm:
            results[f"{r['trained']}_{r['model']}_{r['dataset']}_seed{r['seed']}"].append(r)
    for k, m in enumerate(m for m in inventory() if arm in arms_of(m)):
        scores = np.load(SCORES / arm / f"{m['model_id']}.npy")
        used = [i for i, r in enumerate(loaded.rows) if m["trained"] in CONFIG["xtts_scored_by"] or r["source"] != "xtts"]
        bad["scores missing or not finite"] += not np.isfinite(scores[used]).all() or np.isfinite(scores).sum() != len(used)
        if k % 3 == 0:
            again, _ = score_file(m, loaded, used, caches.setdefault(len(used), {}))
            bad["score not reproduced"] += np.abs(again - scores[used]).max() > 1e-3
        for r in results[m["model_id"]]:
            index = subset_index(loaded.rows, r["subset"])
            human = np.array([scores[i] for i in index if loaded.rows[i]["source"] == "common_voice"])
            fake = np.array([scores[i] for i in index if loaded.rows[i]["source"] != "common_voice"])
            area = ((fake[:, None] > human).sum() + 0.5 * (fake[:, None] == human).sum()) / (len(fake) * len(human))
            t = m["threshold_frozen_eer"] if r["threshold_policy"] == "frozen" else 0.0
            fp, fn = int((human >= t).sum()), int((fake < t).sum())
            precision = (len(fake) - fn) / (len(fake) - fn + fp) if len(fake) - fn + fp else 0.0
            recall = 1 - fn / len(fake)
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            want = {"auc": area, "false_alarm": fp, "miss": fn, "true_human": len(human) - fp, "true_synthetic": len(fake) - fn, "fpr": fp / len(human), "fnr": fn / len(fake), "precision": precision, "recall": recall, "f1": f1,
                    "accuracy": 1 - (fp + fn) / (len(human) + len(fake)), "balanced_accuracy": 1 - (fp / len(human) + fn / len(fake)) / 2}
            bad["metric differs"] += any(abs(float(r[n]) - v) > 2e-6 for n, v in want.items())
            ends = sorted(np.r_[human, fake])
            gap = min(max((human >= c).mean(), (fake < c).mean()) for c in np.r_[ends, ends[-1] + 1])
            bad["EER above the simple bound or interval without the point value"] += float(r["eer"]) > gap + 1e-6 or not float(r["auc_ci_low"]) - 1e-6 <= float(r["auc"]) <= float(r["auc_ci_high"]) + 1e-6
            bad["result rows"] += 1
    return arm, bad


def after():
    seal = json.loads(SEAL.read_text(encoding="utf-8"))
    checks = [("files changed since the protocol was frozen", sum(file_hash(ROOT / f) != h for f, h in seal["sha256"].items())),
              ("frozen files of earlier phases changed", sum(file_hash(ROOT / r["file"]) != r["sha256"] for r in read_csv(REPORTS / "phase6c_frozen_files.csv"))),
              ("split seal broken", int(subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True).returncode != 0))]
    log = read_csv(REPORTS / "final_scoring_log.csv")
    done = {(r["arm"], r["model_id"]): r["sha256"] for r in log if r["status"] in ("scored", "kept")}
    cells = {(a, m["model_id"]) for m in inventory() for a in arms_of(m)}
    checks += [("planned scores missing or extra", len(cells ^ set(done))), ("score files changed since scoring", sum(file_hash(SCORES / a / f"{m}.npy") != h for (a, m), h in done.items())),
               ("failed scoring attempts", sum(r["status"] == "failed" for r in log)),
               ("scores older than the seal", sum(r["time"] <= seal["frozen_at"] for r in log))]
    rows = 0
    with ProcessPoolExecutor(3) as pool:
        for arm, bad in pool.map(recheck, ARMS):
            rows += bad.pop("result rows")
            checks += [(f"{arm}: {k}", int(v)) for k, v in bad.items()]
    checks.append(("result rows not checked", len(read_csv(REPORTS / "final_results.csv")) - rows))
    write_csv(REPORTS / "final_checks_after.csv", [{"check": n, "violations": v, "result": "fail" if v else "pass"} for n, v in checks])
    for n, v in checks:
        print("FAIL" if v else "PASS", "|", n, "|", v)
    raise SystemExit(any(v for _, v in checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("before", "freeze", "after"))
    {"before": before, "freeze": freeze, "after": after}[parser.parse_args().stage]()
