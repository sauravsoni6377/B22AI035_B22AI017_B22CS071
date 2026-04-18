"""
Prepare LibriSpeech train-clean-100 + test-clean for speaker verification.

Creates:
  data/manifests/train.csv       training manifest (wav_path, speaker_id, duration_sec)
  data/manifests/test.csv        test-clean manifest
  data/manifests/trials.txt      5k same-speaker + 5k different-speaker trial pairs
  data/manifests/speakers.txt    SPEAKERS.TXT (gender metadata, for fairness analysis)
"""
import os
import random
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

HERE = Path(__file__).resolve().parent            # svr-edge/data
LIBRI_ROOT = HERE / "librispeech"
MANIFEST_DIR = HERE / "manifests"

URLS = {
    "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
    "test-clean":      "https://www.openslr.org/resources/12/test-clean.tar.gz",
}


def download(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip download] {dest.name} already present ({dest.stat().st_size/1e9:.2f} GB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}")
    subprocess.run(["curl", "-L", "--fail", "--progress-bar", "-o", str(dest), url], check=True)


def extract(tar_path: Path, out_dir: Path):
    marker = out_dir / f".extracted_{tar_path.name}"
    if marker.exists():
        print(f"[skip extract] {tar_path.name} already extracted")
        return
    print(f"[extract] {tar_path.name}")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(out_dir)
    marker.touch()


def build_manifest(split_dir: Path, out_csv: Path, min_dur: float = 2.0) -> pd.DataFrame:
    rows = []
    flacs = sorted(split_dir.rglob("*.flac"))
    for f in tqdm(flacs, desc=f"scan {split_dir.name}"):
        try:
            info = sf.info(str(f))
            dur = info.frames / info.samplerate
        except Exception as e:
            print(f"  skip {f}: {e}", file=sys.stderr)
            continue
        if dur < min_dur:
            continue
        # LibriSpeech layout: <split>/<speaker>/<chapter>/<file>.flac
        spk = f.parts[-3]
        rows.append({"wav_path": str(f), "speaker_id": spk, "duration_sec": round(dur, 3)})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    n_spk = df["speaker_id"].nunique()
    hours = df["duration_sec"].sum() / 3600.0
    print(f"[manifest] {out_csv.name}: {len(df)} utts, {n_spk} speakers, {hours:.2f} h")
    return df


def build_trials(test_df: pd.DataFrame, out_path: Path,
                 n_same: int = 5000, n_diff: int = 5000, seed: int = 42):
    rng = random.Random(seed)
    by_spk = test_df.groupby("speaker_id")["wav_path"].apply(list).to_dict()
    speakers = [s for s, utts in by_spk.items() if len(utts) >= 2]
    print(f"[trials] eligible test speakers (>=2 utts): {len(speakers)}")

    seen = set()
    pairs = []

    while len(pairs) < n_same:
        s = rng.choice(speakers)
        a, b = rng.sample(by_spk[s], 2)
        key = (1, *sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((1, a, b))

    while len(pairs) < n_same + n_diff:
        s1, s2 = rng.sample(speakers, 2)
        a = rng.choice(by_spk[s1])
        b = rng.choice(by_spk[s2])
        key = (0, *sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((0, a, b))

    rng.shuffle(pairs)
    with open(out_path, "w") as f:
        for label, a, b in pairs:
            f.write(f"{label} {a} {b}\n")
    print(f"[trials] {out_path.name}: {len(pairs)} pairs written")


def copy_speakers_file(libri_base: Path):
    src = libri_base / "SPEAKERS.TXT"
    dst = MANIFEST_DIR / "speakers.txt"
    if src.exists():
        dst.write_text(src.read_text())
        print(f"[meta] copied SPEAKERS.TXT -> {dst}")
    else:
        print(f"[meta] SPEAKERS.TXT not found at {src}", file=sys.stderr)


def main():
    LIBRI_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    for name, url in URLS.items():
        tar = LIBRI_ROOT / f"{name}.tar.gz"
        download(url, tar)
        extract(tar, LIBRI_ROOT)

    libri_base = LIBRI_ROOT / "LibriSpeech"
    copy_speakers_file(libri_base)

    train_df = build_manifest(libri_base / "train-clean-100", MANIFEST_DIR / "train.csv")
    test_df = build_manifest(libri_base / "test-clean",        MANIFEST_DIR / "test.csv")

    build_trials(test_df, MANIFEST_DIR / "trials.txt")

    print("\nDone. Summary:")
    print(f"  train: {len(train_df)} utts / {train_df['speaker_id'].nunique()} speakers")
    print(f"  test : {len(test_df)} utts / {test_df['speaker_id'].nunique()} speakers")


if __name__ == "__main__":
    main()
