"""Check our MMS token IDs against Meta's own preprocessing code.

Downloads the official inference script and the VITS helper at fixed commits, checks
their hashes, and runs the original `TextMapper` class and `intersperse` function
unchanged (only those definitions are executed). Writes golden sequences for the unit
tests and counts how many clips the Transformers tokenizer call would have changed.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import types
import urllib.request

import generate_mms as mms
from data_common import normalize_text, read_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "artifacts" / "reference" / "mms"
GOLDEN = ROOT / "tests" / "fixtures" / "mms_reference_ids.json"
REPORT = ROOT / "reports" / "mms_tokenizer_check.csv"
SOURCES = {
    "infer.py": ("https://raw.githubusercontent.com/facebookresearch/fairseq/"
                 "533644c3fb0e74c6c8aa3c1db663478bc3957bb2/examples/mms/tts/infer.py",
                 "2a5450547f3f15b743d8c847591ea2e010533440195a27407dedca6f0a52b648"),
    "commons.py": ("https://raw.githubusercontent.com/jaywalnut310/vits/"
                   "2f0e29bd84f4584d1ffc98a94e843ba7e9f4513c/commons.py", "f223dc1df791d2fb2953cfebd7014a7bc2a6ed614c05de6c17c7b44718a42cdd"),
    "vocab.txt": ("https://huggingface.co/facebook/mms-tts/resolve/"
                  "44cc7fb408064ef9ea6e7c59130d88cac1274671/models/tur/vocab.txt",
                  "421d4e7cff3200cdb30ec158f4e57fc8326f80155d54d4a3871be45b7b884e50"),
    "config.json": ("https://huggingface.co/facebook/mms-tts/resolve/"
                    "44cc7fb408064ef9ea6e7c59130d88cac1274671/models/tur/config.json",
                    "ec453d50be1976ddb3b501c7dc09128cdf360b83e5b0cf7dec68dc5caa460f49")}
CASES = ["d", "dede", "düdük", "dondurma", "iddia", "reddetmek", "ad", "IŞIK", "İstanbul"]


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        path = CACHE / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} does not match the pinned hash.")


def definitions(path, names, space):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    exec(compile(tree, str(path), "exec"), space)
    return space


class Reference:
    """The official code path of infer.py for a language without romanisation."""

    def __init__(self):
        import torch
        helper = types.SimpleNamespace(
            intersperse=definitions(CACHE / "commons.py", {"intersperse"}, {})["intersperse"])
        space = {"torch": torch, "commons": helper, "print": lambda *a: None}
        self.mapper = definitions(CACHE / "infer.py", {"TextMapper"}, space)["TextMapper"](
            str(CACHE / "vocab.txt"))
        config = json.loads((CACHE / "config.json").read_text(encoding="utf-8"))["data"]
        if config["training_files"].split(".")[-1] == "uroman" or not config["add_blank"]:
            raise SystemExit("Unexpected reference configuration.")
        self.settings = types.SimpleNamespace(data=types.SimpleNamespace(**config))

    def ids(self, text, lower=True):
        text = self.mapper.filter_oov(text.lower() if lower else text)
        return self.mapper.get_text(text, self.settings).tolist()


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    fetch()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(mms.MODEL_DIR, local_files_only=True)
    vocabulary = json.loads((mms.MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))
    reference = Reference()
    print("vocab.json equals the official vocab.txt:", vocabulary == reference.mapper._symbol_to_id)
    rows, golden = [], {}
    for raw in CASES:
        text = mms.synthesis_text(raw)
        ours, call = mms.encode(tokenizer, text), tokenizer(text)
        official = reference.ids(text)
        golden[raw] = {"synthesis_text": text, "reference_ids": official}
        rows.append({
            "input": raw, "normalized_text": normalize_text(raw), "synthesis_text": text,
            "our_ids": " ".join(map(str, ours)), "official_ids": " ".join(map(str, official)),
            "library_ids": " ".join(map(str, call["input_ids"])),
            "blank_positions": " ".join(map(str, range(0, len(ours), 2))),
            "letter_d_positions": " ".join(str(2 * i + 1) for i, c in enumerate(text) if c == "d"),
            "ours_equals_official": ours == official, "library_equals_official": call["input_ids"] == official,
            "library_mask_all_ones": all(call["attention_mask"]),
            "official_ids_for_raw_input_equal": reference.ids(raw) == official})
    write_csv(REPORT, rows)
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps({"sources": {k: v[0] for k, v in SOURCES.items()}, "cases": golden},
                                 indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for row in rows:
        print(row)
    pilot = [{"sample_id": f"mms_pilot_{i:02d}", "text": t, "synthesis_text": mms.synthesis_text(t)}
             for i, t in enumerate(mms.PILOT_TEXTS)]
    for name, items in (("pilot", pilot), ("candidates", read_csv(mms.MANIFEST))):
        found, count = [], Counter()
        for item in items:
            text = item["synthesis_text"]
            ours, official = mms.encode(tokenizer, text), reference.ids(text)
            library = tokenizer(text)["input_ids"]
            count["ours_equals_official"] += ours == official
            count["library_call_differs"] += library != official
            count["library_call_differs_in_letters"] += (
                [i for i in library if i] != [i for i in official if i])
            count["text_has_capital_I_or_dotted_I"] += any(c in item["text"] for c in "Iİ")
            count["case_rule_changes_ids"] += reference.ids(mms.synthesis_text(item["text"].replace("I", "i").replace("İ", "i\u0307"))) != official
            if library != official:
                found.append(item["sample_id"])
                if name == "pilot":
                    print(item["sample_id"], "|", item["text"], "|", len(library), "instead of", len(official))
        print(name, len(items), dict(count))
        (CACHE / f"affected_{name}.json").write_text(json.dumps(found), encoding="utf-8")


if __name__ == "__main__":
    main()
