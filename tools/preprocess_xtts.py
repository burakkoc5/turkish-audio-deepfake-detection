"""Preprocessing of the finished XTTS clips for the final test.

Each XTTS clip gets the MP3 profile of the real test clip in its pair and then goes through
preprocessing 1.0.0, with the same code as every other clip. It stops unless the production
manifest covers the whole sealed plan. No score or test result is computed.
"""
from data_common import read_csv
from preprocess_dataset import run
from xtts_common import MANIFEST, MANIFESTS, PLAN


def jobs(plan, made, master):
    """One job per clip with audio, linked by pair to the real and the Alania test clip."""
    real = {r["pair_id"]: r for r in master if r["source"] == "common_voice" and r["split"] == "test"}
    alania = {r["pair_id"]: r for r in master if r["source"] == "alania" and r["split"] == "test"}
    by_id = {r["sample_id"]: r for r in made}
    if set(by_id) != {r["planned_sample_id"] for r in plan}:
        raise SystemExit("the production manifest does not cover the sealed plan")
    result = []
    for r in plan:
        clip = by_id[r["planned_sample_id"]]
        if alania[r["pair_id"]]["sample_id"] != r["paired_alania_id"]:
            raise SystemExit("the plan and the test split disagree about a pair")
        if clip["qc_status"] == "pass":
            result.append({"sample_id": clip["sample_id"], "source": "xtts", "split": "test", "role": "xtts_unseen", "pair_id": r["pair_id"], "file": clip["output_file"],
                           "assigned_codec_profile": real[r["pair_id"]]["codec_profile"], "codec_origin": "added",
                           "paired_real_id": real[r["pair_id"]]["sample_id"], "paired_alania_id": r["paired_alania_id"], "voice_id": r["voice_id"]})
    print(f"{len(result)} of {len(plan)} planned clips passed the technical checks")
    return result


if __name__ == "__main__":
    if not MANIFEST.exists():
        raise SystemExit("the 400 XTTS clips do not exist yet")
    run(jobs(read_csv(PLAN), read_csv(MANIFEST), read_csv(MANIFESTS / "split_master.csv")), "xtts")
