"""
Leave-One-Day-Out (LODO) Validation & Day-Leakage Audit for the Veesheeballa Project.

Why this exists:
Standard Leave-One-Out (LOO) cross-validation can test a clip from Day X while training
on other clips recorded on that exact same day—allowing the model to memorize daily
ambient noise, room acoustics, or mic distance.

This script:
1. Parses the Veesheeballa filename convention (`otter_260.wav` -> word='otter', day=26).
2. Audits existing `Learning/` and `testing/` folders for overlapping recording days.
3. Compares standard Leave-One-Out (LOO) vs. Leave-One-Day-Out (LODO) accuracy using
   the exact 150Hz–2000Hz bandpass preprocessing from `Wav2Vec2Translator.py`.
4. Optionally generates a zero-day-overlap `Learning/` and `testing/` split so full
   fine-tuning scripts (`Wav2Vec2Translator.py`) can be evaluated without day leakage.
"""

import argparse
import glob
import os
import re
import shutil
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel


TARGET_SAMPLE_RATE = 16000

INDEX_TO_WORD = {
    0: "veesheeballa",
    1: "otter",
    2: "window",
    3: "squirrel",
    4: "pantera",
    5: "groundhog",
    6: "armadillo",
}
WORD_TO_INDEX = {v: k for k, v in INDEX_TO_WORD.items()}


def parse_day(filename: str):
    """
    Extracts the recording day from the Veesheeballa naming scheme:
      - 'otter_260.wav'        -> day 26 (1st sample on day 26)
      - 'squirrel_52.wav'      -> day 5  (3rd sample on day 5)
      - 'veesheeballa_007.wav' -> day 0  (old video archive)
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    match = re.search(r"_(\d+)$", stem)
    if not match:
        return None
    num_str = match.group(1)
    if num_str.startswith("0") or len(num_str) == 1:
        return 0
    return int(num_str[:-1])


def collect_dataset(data_dir: str):
    """Collects all .wav files from Learning/0..6 and testing/ along with word & day metadata."""
    train_dir = os.path.join(data_dir, "Learning")
    test_dir = os.path.join(data_dir, "testing")
    records = []

    for folder_idx, word in INDEX_TO_WORD.items():
        folder_path = os.path.join(train_dir, str(folder_idx))
        if not os.path.isdir(folder_path):
            continue
        for fp in sorted(glob.glob(os.path.join(folder_path, "*.wav"))):
            day = parse_day(fp)
            if day is not None:
                records.append({"path": fp, "word": word, "day": day, "split": "train"})

    if os.path.isdir(test_dir):
        for fp in sorted(glob.glob(os.path.join(test_dir, "*.wav"))):
            word = os.path.basename(fp).split("_")[0].lower()
            day = parse_day(fp)
            if word in WORD_TO_INDEX and day is not None:
                records.append({"path": fp, "word": word, "day": day, "split": "test"})

    return records


def audit_day_overlap(records):
    """Checks whether recording days appear in both Learning/ and testing/."""
    train_days = {r["day"] for r in records if r["split"] == "train"}
    test_days = {r["day"] for r in records if r["split"] == "test"}
    overlap = sorted(train_days.intersection(test_days))

    print("=" * 64)
    print("1. TRAIN / TEST RECORDING-DAY AUDIT")
    print("=" * 64)
    print(f"Total valid .wav files : {len(records)}")
    print(f"Unique days in Learning: {len(train_days)}")
    print(f"Unique days in testing : {len(test_days)}")
    print(f"Overlapping days       : {len(overlap)} / {len(test_days)} test days")
    if overlap:
        print(f"Shared Day IDs         : {overlap}")
    print("=" * 64 + "\n")


def extract_embeddings(records, model_name: str, device: torch.device):
    """Extracts mean-pooled audio embeddings using the repo's exact bandpass filter."""
    print(f"Loading backbone '{model_name}' on {device}...")
    extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    X_list, y_list, days_list = [], [], []

    with torch.no_grad():
        for rec in tqdm(records, desc="Extracting audio embeddings"):
            try:
                waveform, sr = torchaudio.load(rec["path"])
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)
                if sr != TARGET_SAMPLE_RATE:
                    waveform = torchaudio.transforms.Resample(sr, TARGET_SAMPLE_RATE)(waveform)

                # Exact 150Hz–2000Hz bandpass filter from Wav2Vec2Translator.py
                waveform = F.highpass_biquad(waveform, TARGET_SAMPLE_RATE, cutoff_freq=150.0, Q=0.707)
                waveform = F.lowpass_biquad(waveform, TARGET_SAMPLE_RATE, cutoff_freq=2000.0, Q=0.707)
                waveform = waveform.squeeze().numpy()

                inputs = extractor(waveform, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
                outputs = model(inputs.input_values.to(device))
                embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

                X_list.append(embedding)
                y_list.append(rec["word"])
                days_list.append(rec["day"])
            except Exception as exc:
                print(f"Warning: skipped {os.path.basename(rec['path'])} ({exc})")

    return np.array(X_list), np.array(y_list), np.array(days_list)


def run_loo_vs_lodo(X, y, days):
    """Runs Leave-One-Out vs. Leave-One-Day-Out and prints the ambient leakage gap."""
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )

    # Standard Leave-One-Out (LOO)
    loo_preds = np.empty_like(y)
    for train_idx, test_idx in LeaveOneOut().split(X):
        clf.fit(X[train_idx], y[train_idx])
        loo_preds[test_idx] = clf.predict(X[test_idx])
    loo_acc = accuracy_score(y, loo_preds)

    # Strict Leave-One-Day-Out (LODO)
    lodo_preds = np.empty_like(y)
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups=days):
        clf.fit(X[train_idx], y[train_idx])
        lodo_preds[test_idx] = clf.predict(X[test_idx])
    lodo_acc = accuracy_score(y, lodo_preds)

    print("\n" + "=" * 64)
    print(f"2. LOO vs. LODO VALIDATION ({len(y)} samples | {len(np.unique(days))} unique days)")
    print("=" * 64)
    print(f"Standard Leave-One-Out (LOO) Accuracy : {loo_acc * 100:.2f}%")
    print(f"Leave-One-Day-Out (LODO) Accuracy     : {lodo_acc * 100:.2f}%")
    print(f"Ambient Leakage Gap (LOO - LODO)      : {(loo_acc - lodo_acc) * 100:.2f}%")
    print("=" * 64)

    print("\nPer-Word Leave-One-Day-Out Classification Report:")
    print(classification_report(y, lodo_preds, zero_division=0))

    labels = [INDEX_TO_WORD[i] for i in range(len(INDEX_TO_WORD))]
    cm = confusion_matrix(y, lodo_preds, labels=labels)
    print("LODO Confusion Matrix (Rows = Actual, Cols = Predicted):")
    header = "actual \\ pred | " + " ".join(f"{w[:6]:>6}" for w in labels)
    print(header)
    print("-" * len(header))
    for label, row in zip(labels, cm):
        print(f"{label:<13} | " + " ".join(f"{val:>6}" for val in row))


def export_leak_free_split(records, output_dir: str, test_size: float = 0.2):
    """
    Creates a new Learning/ and testing/ directory structure where zero recording
    days are shared between train and test, ready for `Wav2Vec2Translator.py`.
    """
    X_dummy = np.arange(len(records))
    y_words = np.array([r["word"] for r in records])
    days = np.array([r["day"] for r in records])
    all_classes = set(WORD_TO_INDEX.keys())

    chosen_split = None
    for seed in range(42, 242):
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X_dummy, y_words, groups=days))
        if set(y_words[train_idx]) == all_classes and set(y_words[test_idx]) == all_classes:
            chosen_split = (train_idx, test_idx)
            break

    if chosen_split is None:
        raise RuntimeError("Could not find a day-grouped split containing all 7 words in both sets.")

    train_idx, test_idx = chosen_split
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    for folder_idx in INDEX_TO_WORD:
        os.makedirs(os.path.join(output_dir, "Learning", str(folder_idx)), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "testing"), exist_ok=True)

    for idx in train_idx:
        rec = records[idx]
        class_id = str(WORD_TO_INDEX[rec["word"]])
        dst = os.path.join(output_dir, "Learning", class_id, os.path.basename(rec["path"]))
        shutil.copy2(rec["path"], dst)

    for idx in test_idx:
        rec = records[idx]
        dst = os.path.join(output_dir, "testing", os.path.basename(rec["path"]))
        shutil.copy2(rec["path"], dst)

    print(f"\nExported zero-day-overlap dataset to: {output_dir}")
    print(f"  Learning samples: {len(train_idx)} ({len(set(days[train_idx]))} unique days)")
    print(f"  testing samples : {len(test_idx)} ({len(set(days[test_idx]))} unique days)")


def main():
    parser = argparse.ArgumentParser(description="Leave-One-Day-Out validation for Veesheeballa.")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to 'Learning and Testing words' directory.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="facebook/wav2vec2-base",
        help="Hugging Face audio backbone (default: facebook/wav2vec2-base).",
    )
    parser.add_argument(
        "--export-clean-split",
        type=str,
        default=None,
        help="Optional output path to export a zero-day-overlap Learning/ & testing/ split.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = collect_dataset(args.data_dir)
    if not records:
        raise FileNotFoundError(f"No valid .wav files found inside '{args.data_dir}'.")

    audit_day_overlap(records)
    X, y, days = extract_embeddings(records, args.model_name, device)
    run_loo_vs_lodo(X, y, days)

    if args.export_clean_split:
        export_leak_free_split(records, args.export_clean_split)


if __name__ == "__main__":
    main()
