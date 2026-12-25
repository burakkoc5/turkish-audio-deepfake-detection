"""Checks of the frozen WavLM embeddings.

    model        architecture, frozen state, layer numbering, official input settings
    padding      the same clip alone and in batches with equal, shorter and longer clips
    cache        a killed and restarted extraction, damaged data and changed settings, on 60 clips
    embeddings   the full cache: keys, hashes, values, repeatability, single-file inference; writes the summary
"""
import argparse
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

from extract_wavlm import MANIFESTS, REPORTS, ROOT, SEED, SETTINGS, SOURCES, cache_folder, extract, layer_hashes, load_rows, read_audio, read_log, settings_of
from data_common import read_csv, write_csv
from features import wavlm
from preprocess_dataset import codec_input

CHECKS = REPORTS / "wavlm_validation.csv"


def report(stage, checks):
    rows = [r for r in (read_csv(CHECKS) if CHECKS.exists() else []) if r["stage"] != stage]
    write_csv(CHECKS, rows + [{"stage": stage, "check": n, "violations": int(v), "result": "fail" if v else "pass"} for n, v in checks])
    for name, violations in checks:
        print("FAIL" if violations else "PASS", "|", name, "|", int(violations))


def model():
    encoder = wavlm.WavlmEncoder()
    net, c = encoder.model, encoder.model.config
    samples, rate = read_audio(next(r for r in load_rows() if r["split"] == "train"))
    seen = {}
    hooks = [layer.register_forward_hook(lambda m, i, o, k=k: seen.__setitem__(k, o[0].clone())) for k, layer in enumerate(net.encoder.layers, 1)]
    hooks += [net.encoder.layers[0].register_forward_pre_hook(lambda m, i: seen.__setitem__(0, i[0].clone())),
              net.feature_projection.register_forward_hook(lambda m, i, o: seen.__setitem__("projection", o[0].clone()))]
    inputs = encoder.extractor(samples, sampling_rate=rate, return_tensors="pt", return_attention_mask=True)
    before = wavlm.weights_hash(net)
    with torch.inference_mode():
        states = net(inputs["input_values"], attention_mask=inputs["attention_mask"], output_hidden_states=True).hidden_states
        states = [s.clone() for s in states]
        plain = net(inputs["input_values"], output_hidden_states=True).hidden_states
    for h in hooks:
        h.remove()
    norms = [type(m).__name__ for m in net.feature_extractor.modules() if isinstance(m, (nn.GroupNorm, nn.LayerNorm))]
    facts = {**encoder.config["model"], "license_named_by_model_card": "microsoft/UniSpeech LICENSE: Creative Commons Attribution-ShareAlike 3.0 Unported",
             "license_of_original_repository": "microsoft/unilm LICENSE: MIT", "architecture": type(net).__name__, "parameters": sum(p.numel() for p in net.parameters()),
             "hidden_size": c.hidden_size, "transformer_layers": c.num_hidden_layers, "attention_heads": c.num_attention_heads, "feed_forward_size": c.intermediate_size,
             "convolution_channels": c.conv_dim, "convolution_kernels": c.conv_kernel, "convolution_strides": c.conv_stride, "convolution_normalisation": norms,
             "feature_extractor": json.loads((ROOT / "artifacts/models/wavlm-base-plus/preprocessor_config.json").read_text(encoding="utf-8")),
             "state_dict_sha256": before, "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__}}
    (REPORTS / "wavlm_model.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(facts))
    print("frames", states[0].shape[1], "projection equals hidden_states[0]:", torch.equal(seen["projection"], states[0]),
          "| largest difference with and without an all-ones mask:", max(float((a - b).abs().max()) for a, b in zip(states, plain)))
    report("model", [
        ("Modules in training mode", sum(m.training for m in net.modules())),
        ("Parameters that require gradients", sum(p.requires_grad for p in net.parameters())),
        ("Weights not in CPU float32", sum(p.dtype != torch.float32 or p.device.type != "cpu" for p in net.parameters())),
        ("Architecture differs from 12 layers of 768", (c.num_hidden_layers, c.hidden_size, len(states)) != (12, 768, 13)),
        ("hidden_states[k] is not the output of Transformer layer k", sum(not torch.equal(states[k], seen[k]) for k in range(13))),
        ("Frame count differs from the length formula", states[0].shape[1] != int(net._get_feat_extract_output_lengths(torch.tensor(len(samples))))),
        ("The official feature extractor changes the samples", not np.array_equal(inputs["input_values"][0].numpy(), samples)),
        ("Weights changed by the forward passes", wavlm.weights_hash(net) != before)])


def variant(encoder, waves, attention=True, masked_norm=False):
    """Pooled embeddings of the first clip of a zero-padded batch; pooling always leaves padded frames out."""
    inputs = encoder.extractor(waves, sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors="pt")
    first, valid, hook = encoder.model.feature_extractor.conv_layers[0], [(len(w) - 10) // 5 + 1 for w in waves], None
    if masked_norm:  # Study only: the same normalisation with statistics from valid frames.
        def replace(module, args, output):
            x = args[0]
            keep = (torch.arange(x.shape[2])[None] < torch.tensor(valid)[:, None])[:, None].float()
            count = keep.sum(dim=2, keepdim=True)
            mean = (x * keep).sum(dim=2, keepdim=True) / count
            variance = ((x - mean) ** 2 * keep).sum(dim=2, keepdim=True) / count
            return (x - mean) / torch.sqrt(variance + module.eps) * module.weight[None, :, None] + module.bias[None, :, None]
        hook = first.layer_norm.register_forward_hook(replace)
    with torch.inference_mode():
        states = encoder.model(inputs["input_values"], attention_mask=inputs["attention_mask"] if attention else None, output_hidden_states=True).hidden_states
    if hook:
        hook.remove()
    frames = int(encoder.model._get_feat_extract_output_lengths(torch.tensor(len(waves[0]))))
    return np.stack([wavlm.pool(states[layer][0, :frames].numpy()) for layer in encoder.config["layers"]])


def distances(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), float(np.abs(a - b).max()), float(np.linalg.norm(a - b) / np.linalg.norm(a))


def padding():
    encoder, rng = wavlm.WavlmEncoder(), np.random.default_rng(SEED)
    rows = [r for r in load_rows() if r["split"] == "train"]
    lengths = np.array([float(r["audio_seconds"]) for r in rows])
    wave = lambda i: read_audio(rows[i])[0]
    table, alone = [], {}
    for source in SOURCES:
        own = np.array([r["source"] == source for r in rows])
        choice = [i for i in np.flatnonzero(own & (lengths > 2) & (lengths < 4)) if (lengths == lengths[i]).sum() >= 4]
        for i in rng.choice(choice, 3, replace=False):
            x = wave(i)
            alone.setdefault(source, []).append(reference := encoder.embed(x, 16000))
            draw = lambda k: [wave(j) for j in rng.choice(np.setdiff1d(np.flatnonzero(k), [i]), 3, replace=False)]
            longer = draw(lengths > lengths[i] + 1)
            cases = {"alone, repeated": encoder.embed(x, 16000), "equal lengths": variant(encoder, [x, *draw(lengths == lengths[i])]),
                     "with shorter clips": variant(encoder, [x, *draw(lengths < lengths[i] - 0.5)]), "with longer clips": variant(encoder, [x, *longer]),
                     "with longer clips, pooling mask only": variant(encoder, [x, *longer], attention=False),
                     "with longer clips, masked first normalisation": variant(encoder, [x, *longer], masked_norm=True)}
            for case, found in cases.items():
                for layer, a, b in zip(encoder.config["layers"], reference, found):
                    cosine, largest, relative = distances(a, b)
                    table.append({"source": source, "case": case, "layer": layer, "cosine": cosine, "max_abs": largest, "relative_l2": relative})
    summary = []
    for case in dict.fromkeys(t["case"] for t in table):
        for layer in encoder.config["layers"]:
            some = [t for t in table if (t["case"], t["layer"]) == (case, layer)]
            summary.append({"case": case, "layer": layer, "clips": len(some), "lowest_cosine": f"{min(t['cosine'] for t in some):.8f}",
                            "largest_abs_difference": f"{max(t['max_abs'] for t in some):.3g}", "median_relative_l2": f"{np.median([t['relative_l2'] for t in some]):.3g}",
                            "largest_relative_l2": f"{max(t['relative_l2'] for t in some):.3g}"})
    for k, layer in enumerate(encoder.config["layers"]):  # Scale: how far apart different clips of one source are.
        pairs = [distances(e[a][k], e[b][k]) for e in alone.values() for a, b in ((0, 1), (0, 2), (1, 2))]
        summary.append({"case": "reference: different clips of one source", "layer": layer, "clips": len(pairs), "lowest_cosine": f"{min(p[0] for p in pairs):.8f}",
                        "largest_abs_difference": f"{max(p[1] for p in pairs):.3g}", "median_relative_l2": f"{np.median([p[2] for p in pairs]):.3g}",
                        "largest_relative_l2": f"{max(p[2] for p in pairs):.3g}"})
    write_csv(REPORTS / "wavlm_padding.csv", summary)
    for r in summary:
        print(*r.values(), sep=" | ")
    worst = lambda case: max(t["relative_l2"] for t in table if t["case"] == case)
    report("padding", [("Repeated clips with any difference", worst("alone, repeated") > 0), ("Padding-free batches off by more than 1e-4 (relative L2)", worst("equal lengths") > 1e-4),
                       ("Unpadded clip in a mixed batch off by more than 1e-4", worst("with shorter clips") > 1e-4)])


def cache():
    config, clips = wavlm.load_config(), 60
    with tempfile.TemporaryDirectory(dir=ROOT / "data" / "features") as name:
        whole, broken = Path(name) / "whole", Path(name) / "broken"
        command = lambda folder: [sys.executable, "-X", "utf8", str(ROOT / "tools" / "extract_wavlm.py"), "extract", "--sample", str(clips), "--output", str(folder)]
        subprocess.run(command(whole), check=True, capture_output=True)
        process, limit = subprocess.Popen(command(broken), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), time.time() + 60
        while not read_log(broken / "records.jsonl") and process.poll() is None and time.time() < limit:
            time.sleep(0.05)
        process.kill()
        process.wait()
        saved = len(read_log(broken / "records.jsonl"))
        run = lambda folder: subprocess.run(command(folder), capture_output=True, text=True, encoding="utf-8")
        second = run(broken).stdout
        load = lambda folder: np.load(folder / "embeddings.npy")
        same = np.array_equal(load(whole), load(broken))
        store = np.lib.format.open_memmap(broken / "embeddings.npy", mode="r+")
        store[7, 2, 100] += 1.0
        store.flush()
        del store
        with (broken / "records.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"sample_id": "cut')
        third, fourth = run(broken).stdout, run(broken).stdout
        repaired = np.array_equal(load(whole), load(broken))
        text = (broken / "records.jsonl").read_text(encoding="utf-8")
        (broken / "records.jsonl").write_text(text.replace(config["config_hash"], "0" * 16), encoding="utf-8")
        changed = run(broken)
    print(f"killed after {saved} saved clips;", second.splitlines()[0], ";", third.splitlines()[0], ";", fourth.splitlines()[0], ";", changed.stderr.strip().splitlines()[-1])
    report("cache", [("The run was not interrupted part-way", not 0 < saved < clips), ("Finished clips computed again after the restart", f"done before: {saved}, damaged: 0" not in second),
                     ("Resumed cache differs from an uninterrupted one", not same), ("Damaged clip not found or not repaired", "damaged: 1, to process: 1" not in third or not repaired),
                     ("Complete cache computed again", "to process: 0" not in fourth), ("Changed settings accepted", changed.returncode == 0)])


def embeddings():
    config, rows = wavlm.load_config(), load_rows()
    folder, layers = cache_folder(config), config["layers"]
    store, done, settings = np.load(folder / "embeddings.npy"), read_log(folder / "records.jsonl"), settings_of(config)
    log = [done.get((r["source"], r["sample_id"]), {}) for r in rows]
    sealed = {(r["source"], r["sample_id"]): r["split"] for r in read_csv(MANIFESTS / "split_master.csv")}
    manifest = read_csv(MANIFESTS / "wavlm_embeddings.csv")
    hashes = [layer_hashes(m) for m in store]
    spread = store.std(axis=0, dtype=np.float64)
    train, source = np.array([r["split"] == "train" for r in rows]), np.array([r["source"] for r in rows])

    encoder, rng = wavlm.WavlmEncoder(config), np.random.default_rng(SEED)
    before, processed = wavlm.weights_hash(encoder.model), {(r["source"], r["sample_id"]): r for r in read_csv(MANIFESTS / "processed_full.csv") if r["split"] != "test"}
    again = {n: 0.0 for n in ("fresh process", "4 threads", "single file")}
    with tempfile.TemporaryDirectory() as name:
        for s in SOURCES:
            for i in rng.choice(np.flatnonzero(source == s), 10, replace=False):
                relative = lambda m: max(distances(a, b)[2] for a, b in zip(store[i], m))
                samples, rate = read_audio(rows[i])
                again["fresh process"] = max(again["fresh process"], relative(encoder.embed(samples, rate)))
                torch.set_num_threads(4)
                again["4 threads"] = max(again["4 threads"], relative(encoder.embed(samples, rate)))
                torch.set_num_threads(config["threads"])
                original = Path(codec_input(processed[s, rows[i]["sample_id"]]))
                neutral = Path(name) / f"clip{original.suffix}"  # The name and folder no longer tell the source.
                shutil.copyfile(original, neutral)
                again["single file"] = max(again["single file"], relative(encoder.embed_file(neutral)))
    print("largest relative L2 difference from the cache:", again)

    summary = []
    for k, layer in enumerate(layers):
        for split in ("train", "validation"):
            for s in SOURCES:
                x = store[(train == (split == "train")) & (source == s), k].astype(np.float64)
                norm = np.linalg.norm(x, axis=1)
                summary.append({"layer": layer, "split": split, "source": s, "clips": len(x), "dimension": x.shape[1], "norm_mean": round(norm.mean(), 4), "norm_std": round(norm.std(), 4),
                                "norm_min": round(norm.min(), 4), "norm_median": round(float(np.median(norm)), 4), "norm_max": round(norm.max(), 4),
                                "mean_part_total_variance": round(x[:, :768].var(axis=0).sum(), 4), "std_part_total_variance": round(x[:, 768:].var(axis=0).sum(), 4),
                                "largest_dimension_share_of_variance": round(x.var(axis=0).max() / x.var(axis=0).sum(), 4), "constant_dimensions": int((x.std(axis=0) < 1e-6).sum())})
    write_csv(REPORTS / "wavlm_embedding_summary.csv", summary)
    for r in summary:
        print(*r.values(), sep=" | ")
    size = {p.name: p.stat().st_size for p in (folder / "embeddings.npy", folder / "records.jsonl", MANIFESTS / "wavlm_embeddings.csv")}
    print("bytes:", size, "| total extraction ms:", round(sum(r.get("total_ms", 0) for r in log)))
    duplicates = [len(rows) - len({h[k] for h in hashes}) for k in range(len(layers))]
    report("embeddings", [
        ("Clips without a passed record", sum(r.get("status") != "pass" for r in log)),
        ("Clips outside the sealed training and validation parts", sum(sealed.get((r["source"], r["sample_id"])) != r["split"] for r in rows) + abs(len(rows) - 10100)),
        ("Test clips in the cache log", sum(sealed[k] == "test" for k in done)),
        ("Records with other settings, code or audio", sum(any(d.get(k) != settings[k] for k in SETTINGS) or d.get("input_audio_hash") != r["input_audio_hash"] for d, r in zip(log, rows))),
        ("Stored embeddings that differ from their hash", sum(d.get("output_hash") != h for d, h in zip(log, hashes))),
        ("Manifest lines that differ from the cache", sum(m["output_hash"] != hashes[int(m["row"])][layers.index(int(m["layer_number"]))] for m in manifest) + abs(len(manifest) - 4 * len(rows))),
        ("Unexpected shape or type", store.shape != (len(rows), 4, 1536) or store.dtype != np.float32), ("Values that are NaN or infinite", (~np.isfinite(store)).sum()),
        ("Empty embeddings", (np.abs(store).sum(axis=2) == 0).sum()), ("Negative standard deviations", (store[:, :, 768:] < 0).sum()),
        ("Constant dimensions", (spread < 1e-6).sum()), ("Duplicate embeddings of different clips", sum(duplicates)),
        ("Repeated clips off by more than 1e-4", again["fresh process"] > 1e-4), ("Clips off by more than 1e-4 with another thread count", again["4 threads"] > 1e-4),
        ("Single-file inference off by more than 1e-4", again["single file"] > 1e-4),
        ("Embedding functions that take more than audio", list(inspect.signature(encoder.embed).parameters) != ["samples", "rate"] or list(inspect.signature(encoder.embed_file).parameters) != ["path"]),
        ("Weights changed", wavlm.weights_hash(encoder.model) != before)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("model", "padding", "cache", "embeddings"))
    {"model": model, "padding": padding, "cache": cache, "embeddings": embeddings}[parser.parse_args().stage]()
