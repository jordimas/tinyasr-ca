"""Prepare only the four training splits of Projecte Aina ParlamentParla v3."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile

REPO = "projecte-aina/parlament_parla_v3"
REVISION = "10743b326fd465ce3a5f38b17a0131d3b63a46b0"
SPLITS = ("clean_train_short", "other_train_short", "clean_train_long", "other_train_long")

# The pinned release ends partway through this WAV. Keep the 2,566 complete
# members before it. Check both the published bytes and the missing IDs.
SHORT_ARCHIVE = "corpus/speech/clean_train_short/clean_train_short_37.tar.gz"
SHORT_SHA256 = "31dc0278ba2b1e60f180d45d636ea402e299adcd0eae51fc4103a654a92cb1ff"
PARTIAL_ID = "959915740ac3e71a50eb1c53fca68a77"
MISSING_SHA256 = "77a94b508f59219e89524618ecc8fa752d32961b2c2a904f7d80a563d09b4d68"


def prepare_parlament(root, limit=0, splits=SPLITS):
    import soundfile as sf
    from huggingface_hub import hf_hub_download, list_repo_files

    root.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f"Unexpected training split: {split}")
        csv_name = split.replace("_train_", "_train_parlament_") + ".csv"
        csv_path = hf_hub_download(REPO, "corpus/files/" + csv_name, repo_type="dataset",
                                   revision=REVISION, local_dir=root)
        with open(csv_path, encoding="utf-8", newline="") as stream:
            rows = {row["identifier"]: row["text"] for row in csv.DictReader(stream)}
        archives = sorted(name for name in files if name.startswith(f"corpus/speech/{split}/")
                          and name.endswith(".tar.gz"))
        directory = root / split
        directory.mkdir(exist_ok=True)
        manifest = root / f"{split}.jsonl"
        partial = split == "clean_train_short" and not limit
        expected = limit or (144600 if partial else len(rows))
        if manifest.is_file():
            with manifest.open() as stream:
                if sum(1 for _ in stream) == expected:
                    continue
        count = 0
        temp = manifest.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as out:
            for name in archives:
                # Keep just one compressed shard on disk during full preparation.
                with tempfile.TemporaryDirectory(dir=root) as staging:
                    path = root / name
                    cached = root.parent / "parlament-check" / name
                    if not path.is_file() and cached.is_file():
                        path = cached
                    if not path.is_file():
                        path = hf_hub_download(REPO, name, repo_type="dataset",
                                               revision=REVISION, local_dir=staging)
                    with tarfile.open(path, "r|gz", bufsize=1024 * 1024) as archive:
                        for member in archive:
                            if not member.isfile() or not member.name.endswith(".wav"):
                                continue
                            key = Path(member.name).stem
                            if name == SHORT_ARCHIVE and key == PARTIAL_ID:
                                with open(path, "rb") as data:
                                    if hashlib.file_digest(data, "sha256").hexdigest() != SHORT_SHA256:
                                        raise ValueError(f"Unexpected archive contents: {name}")
                                break
                            text = rows.pop(key)
                            audio = directory / f"{key}.flac"
                            if not audio.exists():
                                samples, rate = sf.read(io.BytesIO(archive.extractfile(member).read()),
                                                        dtype="float32", always_2d=True)
                                tmp = audio.with_suffix(".tmp")
                                sf.write(tmp, samples.mean(axis=1), rate, format="FLAC", subtype="PCM_16")
                                tmp.replace(audio)
                            record = {"id": key, "text": text}
                            out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            count += 1
                            if limit and count == limit:
                                break
                print(f"{split}: {count}/{expected}", flush=True)
                if limit and count == limit:
                    break
        if not count or count != expected:
            raise ValueError(f"{split}: expected {expected} training clips, found {count}")
        if partial:
            missing = "".join(key + "\n" for key in sorted(rows)).encode()
            if hashlib.sha256(missing).hexdigest() != MISSING_SHA256:
                raise ValueError("Unexpected missing ParlamentParla training IDs")
            (root / f"{split}.missing.txt").write_bytes(missing)
            print(f"{split}: {len(rows)} IDs unavailable in the published archives")
        temp.replace(manifest)


def recordings(root, split):
    with (root / f"{split}.jsonl").open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line)
            yield root / split / (row["id"] + ".flac"), row["text"], None
