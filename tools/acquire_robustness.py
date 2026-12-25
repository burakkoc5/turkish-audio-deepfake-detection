"""Download the noise and room-response collections. Hashes are checked and recorded.

SLR28 (Apache 2.0): point-source noises (from MUSAN), simulated and real room responses.
DEMAND (CC BY 4.0): environmental noise at 16 kHz; only the first of 16 channels is kept.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "robustness"
SLR28 = ("https://www.openslr.org/resources/28/rirs_noises.zip", "https://openslr.elda.org/resources/28/rirs_noises.zip")  # Main site, official mirror.
SLR28_BYTES = 1311166223  # The page gives no checksum; the size is the same on both servers.
DEMAND = "https://zenodo.org/api/records/1227121"


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
        temporary.replace(path)
    return path


def digest(path, name):
    value = hashlib.new(name)
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def unpack(archive, folder, wanted):
    """Extract members below `folder` only; existing files of the right size are kept."""
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (folder / member.filename).resolve()
            if member.is_dir() or not wanted(member.filename):
                continue
            if folder.resolve() not in target.parents:
                raise SystemExit(f"unsafe path in {archive.name}")
            if not target.exists() or target.stat().st_size != member.file_size:
                bundle.extract(member, folder)


def demand_file(entry):
    path = fetch(entry["links"]["self"], RAW / "archives" / entry["key"])
    if digest(path, "md5") != entry["checksum"].split(":")[1]:
        raise SystemExit(f"{entry['key']}: wrong checksum")
    unpack(path, RAW / "demand", lambda n: n.endswith("ch01.wav"))
    return {"file": entry["key"], "bytes": path.stat().st_size, "sha256": digest(path, "sha256"), "published_md5_ok": True}


def slr28():
    path, note = RAW / "archives" / "rirs_noises.zip", RAW / "archives" / "rirs_noises.url.txt"
    for url in SLR28 * 2:
        if path.exists():
            break
        try:
            fetch(url, path)
            note.write_text(url, encoding="utf-8")
        except OSError as error:  # Includes HTTP errors; the next address is tried.
            print("retry after", url, error, flush=True)
            time.sleep(5)
    if not path.exists() or path.stat().st_size != SLR28_BYTES:
        raise SystemExit("rirs_noises.zip is missing or has a wrong size")
    unpack(path, RAW / "slr28", lambda n: True)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path, "sha256"), "published_md5_ok": None, "downloaded_from": note.read_text(encoding="utf-8")}


def main():
    with urllib.request.urlopen(DEMAND, timeout=60) as handle:
        record = json.load(handle)
    entries = sorted((f for f in record["files"] if f["key"].endswith("_16k.zip")), key=lambda f: f["key"])
    with ThreadPoolExecutor(5) as pool:
        first = pool.submit(slr28)
        files = list(pool.map(demand_file, entries))
        files.append(first.result())
    result = {"slr28": {"url": SLR28[0], "licence": "Apache 2.0"}, "demand": {"doi": "10.5281/zenodo.1227121", "licence": record["metadata"]["license"]["id"]}, "archives": files}
    (ROOT / "reports" / "robustness_sources.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(len(files), "archives,", sum(f["bytes"] for f in files) >> 20, "MiB, all checks passed")


if __name__ == "__main__":
    main()
