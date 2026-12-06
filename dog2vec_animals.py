#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dog2vec canine word classifier - pretrained canine embeddings -> nearest class mean.

Dog2vec (Thank you Li, Zhu & Wu! (Interspeech 2025)) is a wav2vec 2.0 model self-supervised
pre-trained on ~6000 hours of dog video audio. It is NOT a HuggingFace model: it
ships as a fairseq checkpoint, dog2vec_130k_9.pt (1.1 GB), from
https://zenodo.org/records/15494042. "130k_9" 
This requires a download, dog2vec_130k_9.pt from https://zenodo.org/records/15494042 and an older version of python

This script turns each clip into one
768-dimension vector and classifies by nearest class mean under leave-one-out.

    chance for seven balanced words ................. 14.3%


Usage
-----
    python dog2vec_words.py check
    python dog2vec_words.py embed
    python dog2vec_words.py evaluate
    python dog2vec_words.py evaluate --layer 12 --out runs/dog2vec_l12
    python dog2vec_words.py predict "C:\\...\\Master Testing Folder\\otter_01.wav"
    python dog2vec_words.py predict clip.wav --top-k 7 --json

Swapping word sets
------------------
Edit WORD_NAMES below - that is the only edit needed to change classes. Folder names in the learning
directory must match those words. FOLDER_ALIASES folds spelling variants for splits.

Install (Dog2vec is a fairseq checkpoint, so this needs its own environment)
---------------------------------------------------------------------------
fairseq 0.12.2 is from 2022 and does not install on Python 3.11+, wants
omegaconf<2.1 (which modern pip rejects unless pip<24.1), and calls
torch.load() without weights_only, which breaks on torch>=2.6. This script
retries around that last one automatically, but the Python version you cannot
work around:

    py -3.10 -m venv .venv-dog2vec
    .venv-dog2vec\\Scripts\\activate
    python -m pip install "pip==23.3.2" "setuptools<70" wheel cython "numpy<2"
    python -m pip install "torch==2.4.1" "torchaudio==2.4.1" --index-url https://download.pytorch.org/whl/cpu
    python -m pip install scipy soundfile
    curl.exe -L -o fairseq-src.zip https://github.com/facebookresearch/fairseq/archive/refs/tags/v0.12.2.zip
    Expand-Archive fairseq-src.zip -DestinationPath .
    cd fairseq-0.12.2
    $env:CUDA_HOME = ""
    python -m pip install --no-build-isolation .
    cd ..
    python dog2vec_words.py check

Not "pip install fairseq==0.12.2": the PyPI sdist for 0.12.2 omits
fairseq/clib/libbase, fairseq/clib/libnat and examples/operators, so its C++
step always dies with C1083 "cannot open source file" whenever a compiler is
present - which is why the release was never installable on Python 3.10. The
v0.12.2 source archive above has all of those files. Setting CUDA_HOME empty
keeps setup.py from adding the .cu sources. Its extensions are only for
balanced assignment, BLEU scoring and non-autoregressive translation; none are
used to load a wav2vec2 checkpoint.



This requires a download, dog2vec_130k_9.pt from https://zenodo.org/records/15494042 and an older version of python,
put it next to this script (or in "Dog Translator 2.0\\", or point --model at
it, or set DOG2VEC_MODEL). 

What it writes (to --out, default runs/dog2vec_words)
---------------------------------------------------------------------------
    dog2vec_embeddings_<fingerprint>.npz   one vector per clip, reused until a
                                           file changes (size + mtime)
    dog2vec_loo_metrics.json               accuracy, top-k, per class, confusion
    dog2vec_predictions.csv                per-clip prediction, rank, similarity
    dog2vec_class_means.npz                what predict compares against
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# ==============================================================================
# LABELS  (the only place word names are defined)
# ==============================================================================
# One entry per class, in class-index order, matching the sub-folder names in

WORD_NAMES = [
    "skunk",
    "armadillo",
    "otter",
    "groundhog",
    "dog",
    "squirrel",
    "racoon",
]

# Folder spelling -> canonical word. Several folders may belong to one word;
# they are merged, counts are added, and the chance level is unaffected. These can be used for variants.
FOLDER_ALIASES = {
    "ground_hog": "groundhog",
    "ground-hog": "groundhog",
    "ground hog": "groundhog",
    "veesheballa": "veesheeballa",
    "veeshee_balla": "veesheeballa",
    "armadilo": "armadillo",
}

WORD_TO_INDEX = {word: index for index, word in enumerate(WORD_NAMES)}
INDEX_TO_WORD = {index: word for word, index in WORD_TO_INDEX.items()}

AUDIO_EXTS = {".wav", ".flac", ".ogg"}

# What the log-mel probe scored with this exact protocol, for the delta line.
SPECTRO_BASELINE_LOO = 0.52

# ==============================================================================
# PATHS  (edit these two when the dataset moves; --train-dir / --test-dir override)
# ==============================================================================
DESKTOP_PROJECT_DIR = Path(r"C:\Users\Valued\Desktop\Dog Translator 2.0")
LEARNING_DIR = DESKTOP_PROJECT_DIR / "Master Learning Folder"
TESTING_DIR = DESKTOP_PROJECT_DIR / "Master Testing Folder"

TRAIN_CANDIDATES = [
    str(LEARNING_DIR),
    os.environ.get("CANINE_TRAIN_DIR"),
    "Master Learning Folder",
    "ds",
]
TEST_CANDIDATES = [
    str(TESTING_DIR),
    os.environ.get("CANINE_TEST_DIR"),
    "Master Testing Folder",
]

MODEL_FILENAME = "dog2vec_130k_9.pt"
MODEL_CANDIDATES = []
for _candidate in (os.environ.get("DOG2VEC_MODEL"),
                   str(DESKTOP_PROJECT_DIR / MODEL_FILENAME),
                   str(Path(__file__).resolve().parent / MODEL_FILENAME),
                   str(Path.cwd() / MODEL_FILENAME)):
    if _candidate and _candidate not in MODEL_CANDIDATES:
        MODEL_CANDIDATES.append(_candidate)
del _candidate

SAMPLE_RATE = 16000          # wav2vec 2.0 front end; the checkpoint was trained at 16 kHz
MAX_CHUNK = 1600000          # samples per forward pass (100 s), as in the authors' code


# ==============================================================================
# CONFIG
# ==============================================================================
@dataclass
class Config:
    train_dir: Path | None = None
    test_dir: Path | None = None
    model_path: Path | None = None
    out: Path = Path("runs/dog2vec_words")

    layer: int = 9           # output_layer of the encoder; the published file is layer 9
    device: str = "auto"
    max_chunk: int = MAX_CHUNK
    sample_rate: int = SAMPLE_RATE
    top_k: int = 3           # for the shortlist lines in the report


def cfg_to_dict(cfg: Config) -> dict:
    d = asdict(cfg)
    for key, value in d.items():
        if isinstance(value, Path):
            d[key] = str(value)
    return d


# ==============================================================================
# PATH RESOLUTION
# ==============================================================================
def resolve_dir(explicit: Path | None, candidates: list, kind: str, flag: str) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_dir():
            raise SystemExit(f"❌ {kind} directory not found: {path}\n   Pass a valid path with {flag}.")
        return path
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_dir():
            return path
    raise SystemExit(
        f"❌ Could not find the {kind} directory.\n"
        f"   Tried: {', '.join(str(c) for c in candidates if c)}\n"
        f"   Pass it explicitly with {flag}, or set CANINE_{'TRAIN' if kind == 'train' else 'TEST'}_DIR."
    )


def resolve_model(explicit: Path | None) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise SystemExit(
                f"❌ Dog2vec checkpoint not found: {path}\n"
                f"   Download {MODEL_FILENAME} from https://zenodo.org/records/15494042"
            )
        return path
    for candidate in MODEL_CANDIDATES:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file():
            return path
    raise SystemExit(
        f"❌ Could not find {MODEL_FILENAME}.\n"
        f"   Tried: {', '.join(str(c) for c in MODEL_CANDIDATES if c)}\n"
        f"   Download it from https://zenodo.org/records/15494042 and put it next to\n"
        f"   this script, pass --model, or set DOG2VEC_MODEL."
    )


# ==============================================================================
# AUDIO I/O
# ==============================================================================
_LINEAR_WARNED = False


def resample_audio(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    try:
        from scipy.signal import resample_poly
        step = math.gcd(int(sr_in), int(sr_out))
        return resample_poly(x, int(sr_out) // step, int(sr_in) // step).astype(np.float32)
    except ImportError:
        global _LINEAR_WARNED
        if not _LINEAR_WARNED:
            print("⚠️  scipy not installed - resampling with plain interpolation "
                  "(install scipy for the clean polyphase resampler).")
            _LINEAR_WARNED = True
        n_out = int(round(len(x) * float(sr_out) / float(sr_in)))
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.interp(np.linspace(0, len(x) - 1, n_out),
                         np.arange(len(x)), x).astype(np.float32)


def read_wav_riff(path: Path) -> tuple:
    """Minimal RIFF/WAVE reader: PCM and IEEE float, any channel count.

    The stdlib wave module rejects IEEE-float WAVs (format tag 3), which is what
    phone and DAW exports often are - including the clips in this dataset. This
    keeps the script working with no audio library installed at all.
    """
    blob = Path(path).read_bytes()
    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise RuntimeError(f"Not a RIFF/WAVE file: {path}")

    fmt = payload = None
    position = 12
    while position + 8 <= len(blob):
        chunk_id = blob[position:position + 4]
        size = int.from_bytes(blob[position + 4:position + 8], "little")
        body = blob[position + 8:position + 8 + size]
        if chunk_id == b"fmt ":
            fmt = body
        elif chunk_id == b"data":
            payload = body
            if fmt is not None:
                break
        position += 8 + size + (size & 1)

    if fmt is None or payload is None or len(fmt) < 16:
        raise RuntimeError(f"Missing fmt/data chunk: {path}")

    audio_format = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    sr = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if audio_format == 0xFFFE and len(fmt) >= 26:      # WAVE_FORMAT_EXTENSIBLE
        audio_format = int.from_bytes(fmt[24:26], "little")
    if channels <= 0 or sr <= 0:
        raise RuntimeError(f"Invalid WAV header: {path}")

    if audio_format == 3 and bits == 32:
        data = np.frombuffer(payload, "<f4").astype(np.float32)
    elif audio_format == 3 and bits == 64:
        data = np.frombuffer(payload, "<f8").astype(np.float32)
    elif audio_format == 1 and bits in (8, 16, 24, 32):
        data = _pcm_to_float(payload, bits)
    else:
        raise RuntimeError(f"Unsupported WAV encoding (format {audio_format}, {bits} bit): {path}")

    if channels > 1:
        usable = (len(data) // channels) * channels
        data = data[:usable].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _pcm_to_float(raw: bytes, bits: int) -> np.ndarray:
    if bits == 8:
        return (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    if bits == 16:
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    if bits == 24:
        packed = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        values = np.where(values >= 1 << 23, values - (1 << 24), values)
        return values.astype(np.float32) / float(1 << 23)
    return np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0


def decode_audio(path: Path) -> tuple:
    """Decode any supported file to (mono float32 array, sample rate)."""
    try:
        import soundfile as sf
    except ImportError:
        sf = None

    if sf is not None:
        try:
            data, sr = sf.read(str(path), always_2d=True, dtype="float32")
            return data.mean(axis=1), int(sr)
        except Exception:
            pass          # odd WAV variant: fall through to the RIFF reader

    if path.suffix.lower() == ".wav":
        return read_wav_riff(path)
    raise RuntimeError(f"Could not decode audio file: {path} (install soundfile for "
                       f"non-WAV formats)")


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load a file as mono float32 at `sample_rate`."""
    data, sr = decode_audio(path)
    data = np.asarray(data, dtype=np.float32)
    if sr != sample_rate:
        data = resample_audio(data, sr, sample_rate)
    return np.ascontiguousarray(data, dtype=np.float32)


# ==============================================================================
# DATASET SCAN
# ==============================================================================
def canonical_word(name: str) -> str:
    lowered = name.strip().lower()
    return FOLDER_ALIASES.get(lowered, lowered)


def word_from_filename(path: Path) -> str | None:
    """Leading word of a clip name: 'otter_01.wav' -> 'otter', 'ground_hog_130' -> 'ground_hog'."""
    stem = path.stem
    trimmed = re.sub(r"[_\-\s]*\d+$", "", stem).strip().lower()
    if trimmed and trimmed != stem.lower():
        return trimmed
    match = re.match(r"[A-Za-z]+", stem)
    return match.group(0).lower() if match else None


def scan_word_folders(root: Path) -> tuple:
    """Every word folder at or below `root` -> (samples, mismatched, unknown)."""
    folders = sorted((p for p in root.rglob("*") if p.is_dir()),
                     key=lambda p: len(p.parts))
    samples, mismatched, unknown = [], [], []
    claimed: list[Path] = []

    for folder in folders:
        if any(parent in claimed for parent in folder.parents):
            continue
        word = canonical_word(folder.name)
        label = WORD_TO_INDEX.get(word)
        clips = sorted(f for f in folder.iterdir()
                       if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
        if label is None:
            if clips:
                unknown.append((folder, len(clips)))
            continue
        if not clips:
            continue
        claimed.append(folder)
        for file in clips:
            named = word_from_filename(file)
            if named is not None and canonical_word(named) != word:
                mismatched.append((folder.name, file.name))
            samples.append((file, label))
    return samples, mismatched, unknown


def scan_test_files(root: Path) -> tuple:
    samples, unknown = [], []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in AUDIO_EXTS:
            continue
        named = word_from_filename(file)
        label = WORD_TO_INDEX.get(canonical_word(named)) if named else None
        if label is None:
            unknown.append(file.name)
            continue
        samples.append((file, label))
    return samples, unknown


def report_inventory(samples: list, mismatched: list, unknown: list) -> None:
    counts = np.zeros(len(WORD_NAMES), dtype=np.int32)
    for _, label in samples:
        counts[label] += 1
    print("📁 word counts: " + ", ".join(
        f"{INDEX_TO_WORD[c]}={int(counts[c])}" for c in range(len(WORD_NAMES))))
    print(f"   {len(samples)} clips, chance level {100.0 / max(1, len(WORD_NAMES)):.2f}%")
    missing = [INDEX_TO_WORD[c] for c in range(len(WORD_NAMES)) if counts[c] == 0]
    if missing:
        print(f"⚠️  no clips found for: {', '.join(missing)}")
    if unknown:
        total = sum(count for _, count in unknown)
        print(f"⚠️  {total} clip(s) in folders that are not in WORD_NAMES "
              f"(add the word to WORD_NAMES to include them):")
        for folder, count in unknown[:10]:
            print(f"      {folder.name}/  ({count} clips)")
    if mismatched:
        print(f"⚠️  {len(mismatched)} file(s) sit in a folder for a different word "
              f"than their name. The FOLDER name is used as the label:")
        for folder_name, file_name in mismatched[:20]:
            print(f"      {folder_name}/{file_name}")
        if len(mismatched) > 20:
            print(f"      ... and {len(mismatched) - 20} more")


# ==============================================================================
# EMBEDDING EXTRACTOR
# ==============================================================================
@contextlib.contextmanager
def permissive_torch_load(torch):
    """torch>=2.6 defaults weights_only=True; fairseq checkpoints need False."""
    original = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


def extract_chunk(encoder, chunk, layer: int):
    """One forward pass, tolerating the two extract_features signatures in fairseq.

    HuBERT-style encoders (which the authors' snippet targets) take
    source=/output_layer=; older Wav2Vec2Model versions take the tensors
    positionally. Both return (features, padding_mask) or just features.
    """
    try:
        out = encoder.extract_features(source=chunk, padding_mask=None,
                                       mask=False, output_layer=layer)
    except TypeError:
        try:
            out = encoder.extract_features(chunk, padding_mask=None,
                                           mask=False, output_layer=layer)
        except TypeError:
            out = encoder.extract_features(chunk, None, False, False, layer)
    return out[0] if isinstance(out, tuple) else out


def _load_encoder(model_path: Path, device: str, layer: int, max_chunk: int):
    try:
        import torch
        import torch.nn.functional as nnF
        import fairseq
    except ImportError as exc:
        raise SystemExit(
            "❌ Dog2vec needs fairseq and torch, which are not importable here.\n"
            f"   Missing: {exc.name}\n"
            "   fairseq 0.12.2 only installs on Python 3.10 - see the header of this\n"
            "   file for the environment commands, then run: python dog2vec_words.py check"
        )

    def loader():
        return fairseq.checkpoint_utils.load_model_ensemble_and_task([str(model_path)])

    try:
        models, task_cfg, task = loader()
    except Exception:
        # Only the pickled checkpoint dict is affected; the weights are trusted
        # (this is the Zenodo release the paper points at).
        with permissive_torch_load(torch):
            models, task_cfg, task = loader()
        print("ℹ️  Loaded the checkpoint with torch.load(weights_only=False) after a "
              "first attempt failed (torch>=2.6 default).")

    encoder = models[0].eval().to(device)
    normalise = bool(getattr(getattr(task, "cfg", None), "normalize", False))
    return encoder, normalise, torch, nnF, layer, max_chunk


class Dog2VecExtractor:
    """Dog2vec -> one mean-pooled 768-dim vector per clip."""

    def __init__(self, model_path: Path, device: str = "cpu", layer: int = 9,
                 max_chunk: int = MAX_CHUNK):
        (self.encoder, self.normalise, self._torch, self._nnF,
         self.layer, self.max_chunk) = _load_encoder(model_path, device, layer, max_chunk)
        self._torch.manual_seed(0)
        self.device = device

    def frames(self, waveform: np.ndarray) -> np.ndarray:
        """Per-frame features, shape (T, 768) - for inspection, not for pooling."""
        torch, nnF = self._torch, self._nnF
        x = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).view(1, -1).to(self.device)
        with torch.no_grad():
            if self.normalise:
                x = nnF.layer_norm(x, x.shape)
            chunks = []
            for start in range(0, x.size(1), self.max_chunk):
                features = extract_chunk(self.encoder, x[:, start:start + self.max_chunk],
                                         self.layer)
                chunks.append(features.float())
            stacked = torch.cat(chunks, dim=1).squeeze(0)
        return stacked.cpu().numpy()

    def embed(self, waveform: np.ndarray) -> np.ndarray:
        return self.frames(waveform).mean(axis=0)


def pick_device(requested: str):
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ==============================================================================
# EMBEDDING CACHE
# ==============================================================================
def fingerprint(samples: list, cfg: Config) -> str:
    """Changes when any clip changes size, timestamp or label - trims refresh it."""
    digest = hashlib.md5(f"layer={cfg.layer};sr={cfg.sample_rate}".encode())
    for path, label in samples:
        try:
            stat = path.stat()
            stamp = f"{stat.st_size}:{int(stat.st_mtime)}"
        except OSError:
            stamp = "missing"
        digest.update(f"{path}|{stamp}|{label}".encode())
    return digest.hexdigest()[:12]


def cache_path(cfg: Config, tag: str) -> Path:
    return Path(cfg.out) / f"dog2vec_embeddings_{tag}.npz"


def build_embeddings(cfg: Config, samples: list, use_cache: bool = True,
                     extractor: Dog2VecExtractor | None = None) -> tuple:
    """Return (vectors float32 (N, D), labels int (N,), paths list[str])."""
    tag = fingerprint(samples, cfg)
    path = cache_path(cfg, tag)
    if use_cache and path.is_file():
        cached = np.load(path, allow_pickle=False)
        if len(cached["labels"]) == len(samples):
            print(f"📦 Using cached embeddings: {path.name}")
            return (cached["vectors"].astype(np.float32),
                    cached["labels"].astype(np.int64),
                    [str(p) for p in cached["paths"]])

    if extractor is None:
        model_path = resolve_model(cfg.model_path)
        device = pick_device(cfg.device)
        print(f"🧠 Loading Dog2vec: {model_path.name} ({model_path.stat().st_size / 1e9:.2f} GB) "
              f"on {device}, layer {cfg.layer}")
        extractor = Dog2VecExtractor(model_path, device=device, layer=cfg.layer,
                                     max_chunk=cfg.max_chunk)

    vectors, labels, paths, skipped = [], [], [], []
    started = time.time()
    for position, (file, label) in enumerate(samples, start=1):
        try:
            waveform = load_audio(file, cfg.sample_rate)
        except RuntimeError as exc:
            print(f"⚠️  {exc}")
            skipped.append(str(file))
            continue
        if waveform.size < 400:
            print(f"⚠️  Too short for the model, skipped: {file.name}")
            skipped.append(str(file))
            continue
        vectors.append(extractor.embed(waveform))
        labels.append(label)
        paths.append(str(file))
        if position % 25 == 0 or position == len(samples):
            elapsed = time.time() - started
            print(f"   {position}/{len(samples)} clips | {elapsed:5.1f}s "
                  f"({elapsed / position:.2f}s per clip)")

    if not vectors:
        raise SystemExit("❌ No clip could be embedded.")

    vectors = np.stack(vectors).astype(np.float32)
    labels = np.array(labels, dtype=np.int64)
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    np.savez(path, vectors=vectors, labels=labels,
             paths=np.array(paths), layer=cfg.layer, sample_rate=cfg.sample_rate)
    print(f"📦 Cached {len(vectors)} embeddings -> {path}")
    if skipped:
        print(f"⚠️  {len(skipped)} clip(s) skipped; they are not in the cache.")
    return vectors, labels, paths


# ==============================================================================
# EVALUATION  (leave-one-out nearest class mean, cosine)
# ==============================================================================
def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-8)


def loo_classmean_scores(vectors: np.ndarray, labels: np.ndarray,
                         num_classes: int) -> np.ndarray:
    """Cosine to each class mean computed without the clip being scored."""
    unit = l2_normalise(vectors.astype(np.float32))
    scores = np.full((len(labels), num_classes), -np.inf, dtype=np.float32)
    for index in range(len(labels)):
        for label in range(num_classes):
            members = np.where(labels == label)[0]
            members = members[members != index]
            if members.size == 0:
                continue   # a class with one clip cannot be scored out of sample
            mean = unit[members].mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm <= 0.0:
                continue
            scores[index, label] = float(unit[index] @ (mean / norm))
    return scores


def ranks_of(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty(len(labels), dtype=np.int64)
    for row in range(len(labels)):
        ranks[row] = int(np.where(order[row] == labels[row])[0][0]) + 1
    return ranks


def compute_metrics(y_true, y_pred, num_classes: int) -> dict:
    cm = [[0] * num_classes for _ in range(num_classes)]
    for actual, predicted in zip(y_true, y_pred):
        cm[actual][predicted] += 1

    total = max(1, len(y_true))
    per_class = {}
    for c in range(num_classes):
        tp = cm[c][c]
        support = sum(cm[c])
        predicted_positives = sum(cm[r][c] for r in range(num_classes))
        precision = tp / predicted_positives if predicted_positives else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1, "support": support}

    return {
        "accuracy": sum(cm[i][i] for i in range(num_classes)) / total,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / num_classes,
        "macro_precision": sum(v["precision"] for v in per_class.values()) / num_classes,
        "macro_recall": sum(v["recall"] for v in per_class.values()) / num_classes,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def format_report(stats: dict, num_classes: int, top: dict, title: str) -> str:
    chance = 100.0 / num_classes
    delta = (stats["accuracy"] - SPECTRO_BASELINE_LOO) * 100.0
    lines = [
        "",
        f"📊 {title}",
        f"   top-1 {stats['accuracy'] * 100:5.2f}%   balanced {stats['macro_recall'] * 100:5.2f}%   "
        + "   ".join(f"top-{k} {v * 100:5.2f}%" for k, v in sorted(top.items())),
        f"   chance {chance:5.2f}%   spectrogram LOO baseline {SPECTRO_BASELINE_LOO * 100:5.2f}%   "
        f"delta {delta:+.2f} points",
        f"   macro-F1 {stats['macro_f1'] * 100:5.2f}%   macro-P {stats['macro_precision'] * 100:5.2f}%",
        "",
        f"   {'class':<14}{'precision':>10}{'recall':>9}{'f1':>9}{'support':>9}",
    ]
    for c in range(num_classes):
        row = stats["per_class"][c]
        lines.append(
            f"   {INDEX_TO_WORD.get(c, str(c)):<14}"
            f"{row['precision'] * 100:>9.1f}%"
            f"{row['recall'] * 100:>8.1f}%"
            f"{row['f1'] * 100:>8.1f}%"
            f"{row['support']:>9d}"
        )

    cm = stats["confusion_matrix"]
    lines += ["", "   confusion matrix (rows = actual, cols = predicted)"]
    lines.append("   " + " " * 14 + "".join(f"{INDEX_TO_WORD.get(c, c)[:7]:>8}"
                                            for c in range(num_classes)))
    for r in range(num_classes):
        lines.append(
            f"   {INDEX_TO_WORD.get(r, str(r)):<14}"
            + "".join(f"{cm[r][c]:>8d}" for c in range(num_classes))
        )

    confusions = [(cm[r][c], r, c) for r in range(num_classes)
                  for c in range(num_classes) if r != c and cm[r][c] > 0]
    confusions.sort(reverse=True)
    if confusions:
        lines += ["", "   most frequent confusions"]
        for count, r, c in confusions[:5]:
            lines.append(f"   {INDEX_TO_WORD.get(r, r):<12} -> {INDEX_TO_WORD.get(c, c):<12} {count}")
    return "\n".join(lines)


def write_predictions_csv(path: Path, paths, y_true, y_pred, ranks, top_words, top_scores) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "actual", "predicted", "similarity", "correct", "rank",
                         "shortlist", "shortlist_similarity"])
        for file, actual, predicted, rank, words, scores in zip(
                paths, y_true, y_pred, ranks, top_words, top_scores):
            writer.writerow([
                Path(file).name,
                INDEX_TO_WORD.get(int(actual), actual),
                INDEX_TO_WORD.get(int(predicted), predicted),
                f"{float(scores[0]):.4f}",
                int(actual == predicted),
                int(rank),
                " | ".join(INDEX_TO_WORD.get(int(w), str(w)) for w in words),
                " | ".join(f"{float(s):.4f}" for s in scores),
            ])


# ==============================================================================
# COMMANDS
# ==============================================================================
def run_check(cfg: Config) -> None:
    print("🔎 Dog2vec environment")
    print(f"   python      : {sys.version.split()[0]} ({sys.platform})")
    if sys.version_info >= (3, 11):
        print("   ⚠️  fairseq 0.12.2 does not install on Python 3.11+; use a 3.10 "
              "environment for the model steps.")

    for name in ("numpy", "scipy", "soundfile", "torch", "torchaudio", "fairseq"):
        try:
            module = __import__(name)
            print(f"   {name:<10} : {getattr(module, '__version__', 'installed')}")
        except ImportError:
            optional = name in ("scipy", "soundfile")
            mark = " " if optional else "❌"
            print(f"   {mark} {name:<10} : not installed"
                  + (" (optional)" if optional else ""))

    try:
        import torch
        print(f"   device      : {pick_device(cfg.device)} "
              f"(cuda available: {torch.cuda.is_available()})")
    except ImportError:
        print("   device      : unknown (torch missing)")

    found = None
    if cfg.model_path is not None:
        found = Path(cfg.model_path).expanduser() if Path(cfg.model_path).expanduser().is_file() else None
    else:
        for candidate in MODEL_CANDIDATES:
            if Path(candidate).expanduser().is_file():
                found = Path(candidate).expanduser()
                break
    if found is not None:
        print(f"   checkpoint  : {found} ({found.stat().st_size / 1e9:.2f} GB)")
    else:
        print(f"   checkpoint  : not found - download {MODEL_FILENAME} from "
              f"https://zenodo.org/records/15494042")

    train_dir = resolve_dir(cfg.train_dir, TRAIN_CANDIDATES, "train", "--train-dir")
    print(f"   train dir   : {train_dir}")
    samples, mismatched, unknown = scan_word_folders(train_dir)
    report_inventory(samples, mismatched, unknown)

    try:
        test_dir = resolve_dir(cfg.test_dir, TEST_CANDIDATES, "test", "--test-dir")
    except SystemExit:
        print("ℹ️  no testing folder found; evaluate uses leave-one-out on the learning folder.")
    else:
        test_samples, test_unknown = scan_test_files(test_dir)
        print(f"   test dir    : {test_dir} ({len(test_samples)} labelled clips)")
        if test_unknown:
            print(f"   ⚠️  {len(test_unknown)} test file(s) do not start with a word "
                  f"from WORD_NAMES and are skipped.")


def run_embed(cfg: Config) -> None:
    train_dir = resolve_dir(cfg.train_dir, TRAIN_CANDIDATES, "train", "--train-dir")
    samples, mismatched, unknown = scan_word_folders(train_dir)
    if not samples:
        raise SystemExit(f"❌ No usable clips under {train_dir}")
    report_inventory(samples, mismatched, unknown)
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    vectors, labels, _ = build_embeddings(cfg, samples)
    print(f"✅ {vectors.shape[0]} x {vectors.shape[1]} embeddings in {cfg.out}")


def run_evaluate(cfg: Config) -> None:
    train_dir = resolve_dir(cfg.train_dir, TRAIN_CANDIDATES, "train", "--train-dir")
    samples, mismatched, unknown = scan_word_folders(train_dir)
    if not samples:
        raise SystemExit(f"❌ No usable clips under {train_dir}")
    report_inventory(samples, mismatched, unknown)

    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    vectors, labels, paths = build_embeddings(cfg, samples)
    num_classes = len(WORD_NAMES)
    present = [INDEX_TO_WORD[c] for c in range(num_classes) if (labels == c).any()]
    print(f"🧮 Leave-one-out over {len(labels)} clips, {len(present)} words: "
          f"{', '.join(present)}")

    scores = loo_classmean_scores(vectors, labels, num_classes)
    y_pred = np.argmax(scores, axis=1)
    ranks = ranks_of(scores, labels)
    stats = compute_metrics(labels.tolist(), y_pred.tolist(), num_classes)

    top = {k: float((ranks <= k).mean()) for k in range(2, cfg.top_k + 1)}
    print(format_report(stats, num_classes, top, "Dog2vec leave-one-out results"))

    # Cached embeddings are valid without the checkpoint (e.g. scored on another
    # machine), so a missing 1.1 GB file must not throw the report away.
    try:
        model_label = str(resolve_model(cfg.model_path))
    except SystemExit:
        model_label = str(cfg.model_path) if cfg.model_path else MODEL_FILENAME

    # Softmax over the class-mean cosines, only for a readable top-k column.
    order = np.argsort(-scores, axis=1)
    top_words = order[:, :cfg.top_k]
    top_scores = np.take_along_axis(scores, top_words, axis=1)

    metrics = {
        "model": model_label,
        "layer": cfg.layer,
        "clips": int(len(labels)),
        "words": present,
        "chance": 1.0 / num_classes,
        "spectro_baseline_loo": SPECTRO_BASELINE_LOO,
        "top_1": float(stats["accuracy"]),
        "top_k": top,
        **{k: v for k, v in stats.items()},
        "per_class": {INDEX_TO_WORD[c]: v for c, v in stats["per_class"].items()},
        "config": cfg_to_dict(cfg),
    }
    with open(Path(cfg.out) / "dog2vec_loo_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_predictions_csv(Path(cfg.out) / "dog2vec_predictions.csv",
                          paths, labels, y_pred, ranks, top_words, top_scores)

    unit = l2_normalise(vectors)
    means = np.stack([unit[labels == c].mean(axis=0) if (labels == c).any()
                      else np.zeros(unit.shape[1], dtype=np.float32)
                      for c in range(num_classes)])
    means = l2_normalise(means)
    np.savez(Path(cfg.out) / "dog2vec_class_means.npz", means=means,
             words=np.array(WORD_NAMES), layer=cfg.layer,
             fingerprint=fingerprint(samples, cfg))

    print(f"\n📝 Wrote dog2vec_loo_metrics.json, dog2vec_predictions.csv and "
          f"dog2vec_class_means.npz to {cfg.out}")


def run_predict(cfg: Config, audio: str, top_k: int, as_json: bool) -> None:
    path = Path(audio).expanduser()
    if not path.is_file():
        raise SystemExit(f"❌ Audio file not found: {path}")

    means_path = Path(cfg.out) / "dog2vec_class_means.npz"
    model_path = resolve_model(cfg.model_path)
    extractor = None

    if means_path.is_file():
        stored = np.load(means_path, allow_pickle=False)
        means = stored["means"].astype(np.float32)
        words = [str(w) for w in stored["words"]]
        if int(stored["layer"]) != cfg.layer:
            print(f"ℹ️  Class means were built at layer {int(stored['layer'])}, "
                  f"re-embedding at layer {cfg.layer}.")
            means = None
    else:
        print("ℹ️  No class means yet - run `python dog2vec_words.py evaluate` first for "
              "a fair comparison; building them now.")
        means = None

    if means is None:
        words = list(WORD_NAMES)
        train_dir = resolve_dir(cfg.train_dir, TRAIN_CANDIDATES, "train", "--train-dir")
        samples, _, _ = scan_word_folders(train_dir)
        if not samples:
            raise SystemExit(f"❌ No usable clips under {train_dir}")
        device = pick_device(cfg.device)
        extractor = Dog2VecExtractor(model_path, device=device, layer=cfg.layer,
                                     max_chunk=cfg.max_chunk)
        vectors, labels, _ = build_embeddings(cfg, samples, extractor=extractor)
        unit = l2_normalise(vectors)
        means = l2_normalise(np.stack([
            unit[labels == c].mean(axis=0) if (labels == c).any()
            else np.zeros(unit.shape[1], dtype=np.float32)
            for c in range(len(words))]))

    if extractor is None:
        extractor = Dog2VecExtractor(model_path, device=pick_device(cfg.device),
                                     layer=cfg.layer, max_chunk=cfg.max_chunk)

    waveform = load_audio(path, cfg.sample_rate)
    if waveform.size < 400:
        raise SystemExit(f"❌ {path.name} is too short for the model "
                         f"({waveform.size} samples at {cfg.sample_rate} Hz).")
    vector = extractor.embed(waveform)
    if not np.any(vector):
        raise SystemExit(f"❌ Empty embedding for {path.name}")
    similarity = means @ (vector / max(float(np.linalg.norm(vector)), 1e-8))

    order = np.argsort(-similarity)[:top_k]
    results = [(words[int(i)], float(similarity[i])) for i in order]
    if as_json:
        print(json.dumps({"file": str(path), "layer": cfg.layer,
                          "predictions": dict(results)}, indent=2))
        return

    print(f"\n🎧 {path.name}   ({waveform.size / cfg.sample_rate:.2f}s, dog2vec layer {cfg.layer})")
    for rank, (word, score) in enumerate(results, start=1):
        bar = "█" * max(0, int(round(score * 30)))
        print(f"   {rank}. {word:<14} {score:6.3f} cosine  {bar}")
    print("   (cosine to the class mean, not a probability - compare the ranking, "
          "not the absolute number)")


# ==============================================================================
# CLI
# ==============================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dog2vec canine word embeddings -> nearest class mean.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    def common(sub):
        sub.add_argument("--train-dir", type=str, default=None,
                         help="Learning folder; defaults to the Master Learning Folder.")
        sub.add_argument("--test-dir", type=str, default=None)
        sub.add_argument("--model", dest="model_path", type=str, default=None,
                         help="Path to dog2vec_130k_9.pt.")
        sub.add_argument("--out", type=str, default="runs/dog2vec_words")
        sub.add_argument("--layer", type=int, default=9,
                         help="Encoder output layer; the published model is layer 9 of 12.")
        sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        return sub

    common(subparsers.add_parser("check", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                 help="Report environment, checkpoint and folder inventory."))
    common(subparsers.add_parser("embed", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                 help="Extract and cache one embedding per clip."))
    common(subparsers.add_parser("evaluate", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                 help="Leave-one-out nearest class mean report."))

    predict_parser = common(subparsers.add_parser(
        "predict", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        help="Rank words for a single recording."))
    predict_parser.add_argument("audio", type=str)
    predict_parser.add_argument("--top-k", type=int, default=7)
    predict_parser.add_argument("--json", action="store_true")

    return parser


def config_from_args(args) -> Config:
    cfg = Config()
    for field in ("train_dir", "test_dir", "model_path", "out", "layer", "device"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(cfg, field, value)
    for field in ("train_dir", "test_dir", "model_path", "out"):
        value = getattr(cfg, field, None)
        if value:
            setattr(cfg, field, Path(value))
    return cfg


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return

    cfg = config_from_args(args)
    if args.command == "check":
        run_check(cfg)
    elif args.command == "embed":
        run_embed(cfg)
    elif args.command == "evaluate":
        run_evaluate(cfg)
    elif args.command == "predict":
        run_predict(cfg, args.audio, max(1, args.top_k), args.json)


if __name__ == "__main__":
    main()
