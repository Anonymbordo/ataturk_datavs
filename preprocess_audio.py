from __future__ import annotations

import argparse
import csv
import os
import re
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / ".cache"
MPL_CACHE_DIR = CACHE_DIR / "matplotlib"
NUMBA_CACHE_DIR = CACHE_DIR / "numba"

MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RAW_DATA_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PROCESSED_AUDIO_DIR = OUTPUT_DIR / "processed_audio"
PLOT_DIR = OUTPUT_DIR / "plots"
SEGMENT_DIR = OUTPUT_DIR / "dataset_segments"
SUMMARY_CSV = OUTPUT_DIR / "preprocessing_summary.csv"
DATASET_METADATA_CSV = OUTPUT_DIR / "dataset_metadata.csv"


def ensure_directories() -> None:
    PROCESSED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    SEGMENT_DIR.mkdir(parents=True, exist_ok=True)


def slugify(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value)
    return normalized.strip("_").lower()


def load_audio(file_path: Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    audio, sample_rate = librosa.load(file_path, sr=target_sr, mono=True)
    return audio, sample_rate


def reduce_noise(audio: np.ndarray, sr: int, noise_seconds: float = 0.5) -> np.ndarray:
    """Apply a simple spectral gating strategy using the first noise_seconds."""
    noise_samples = max(1, int(noise_seconds * sr))
    noise_clip = audio[:noise_samples]

    n_fft = 2048
    hop_length = 512
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = np.abs(stft), np.angle(stft)

    noise_stft = librosa.stft(noise_clip, n_fft=n_fft, hop_length=hop_length)
    noise_profile = np.mean(np.abs(noise_stft), axis=1, keepdims=True)

    threshold = noise_profile * 1.5
    cleaned_magnitude = np.maximum(magnitude - threshold, 0.0)
    cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
    cleaned_audio = librosa.istft(cleaned_stft, hop_length=hop_length, length=len(audio))

    return cleaned_audio.astype(np.float32)


def normalize_audio(audio: np.ndarray, target_peak: float = 0.99) -> np.ndarray:
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio
    return (audio / peak * target_peak).astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    resampled = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    return resampled.astype(np.float32), target_sr


def remove_silence(
    audio: np.ndarray,
    sr: int,
    top_db: int = 25,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    intervals = librosa.effects.split(
        audio,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    if len(intervals) == 0:
        return audio
    return np.concatenate([audio[start:end] for start, end in intervals]).astype(np.float32)


def extract_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 13) -> np.ndarray:
    return librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)


def save_wav(file_path: Path, audio: np.ndarray, sr: int) -> None:
    pcm16 = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    with wave.open(str(file_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(pcm16.tobytes())


def plot_pipeline_waveforms(stages: list[tuple[str, np.ndarray, int]], stem: str) -> None:
    fig, axes = plt.subplots(len(stages), 1, figsize=(14, 11), sharex=False)

    for ax, (label, audio, sr) in zip(axes, stages):
        librosa.display.waveshow(audio, sr=sr, ax=ax, color="steelblue")
        ax.set_title(f"{label} Waveform")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{stem}_pipeline_waveforms.png", dpi=300)
    plt.close(fig)


def plot_waveforms(raw_audio: np.ndarray, processed_audio: np.ndarray, raw_sr: int, processed_sr: int, stem: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)

    librosa.display.waveshow(raw_audio, sr=raw_sr, ax=axes[0], color="steelblue")
    axes[0].set_title("Raw Audio Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    librosa.display.waveshow(processed_audio, sr=processed_sr, ax=axes[1], color="darkred")
    axes[1].set_title("Processed Audio Waveform")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{stem}_waveform_comparison.png", dpi=300)
    plt.close(fig)


def plot_spectrograms(raw_audio: np.ndarray, processed_audio: np.ndarray, raw_sr: int, processed_sr: int, stem: str) -> None:
    raw_spec = librosa.amplitude_to_db(np.abs(librosa.stft(raw_audio)), ref=np.max)
    processed_spec = librosa.amplitude_to_db(np.abs(librosa.stft(processed_audio)), ref=np.max)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    img1 = librosa.display.specshow(raw_spec, sr=raw_sr, x_axis="time", y_axis="hz", ax=axes[0], cmap="magma")
    axes[0].set_title("Raw Audio Spectrogram")
    fig.colorbar(img1, ax=axes[0], format="%+2.0f dB")

    img2 = librosa.display.specshow(processed_spec, sr=processed_sr, x_axis="time", y_axis="hz", ax=axes[1], cmap="magma")
    axes[1].set_title("Processed Audio Spectrogram")
    fig.colorbar(img2, ax=axes[1], format="%+2.0f dB")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{stem}_spectrogram_comparison.png", dpi=300)
    plt.close(fig)


def plot_mfcc(mfcc: np.ndarray, sr: int, stem: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    img = librosa.display.specshow(mfcc, x_axis="time", sr=sr, ax=ax, cmap="viridis")
    ax.set_title("MFCC Features")
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{stem}_mfcc.png", dpi=300)
    plt.close(fig)


def plot_feature_overview(audio: np.ndarray, sr: int, stem: str) -> None:
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(audio)
    spectrogram = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

    img1 = librosa.display.specshow(spectrogram, sr=sr, x_axis="time", y_axis="log", ax=axes[0], cmap="magma")
    axes[0].set_title("Processed Spectrogram")
    fig.colorbar(img1, ax=axes[0], format="%+2.0f dB")

    img2 = librosa.display.specshow(chroma, x_axis="time", y_axis="chroma", sr=sr, ax=axes[1], cmap="coolwarm")
    axes[1].set_title("Chroma Features")
    fig.colorbar(img2, ax=axes[1])

    axes[2].plot(zcr[0], color="darkgreen")
    axes[2].set_title("Zero Crossing Rate")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Rate")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{stem}_feature_overview.png", dpi=300)
    plt.close(fig)


def plot_processing_metrics(summary_rows: list[dict[str, float | str]]) -> None:
    labels = [row["file"] for row in summary_rows]
    raw_durations = [float(row["raw_duration_sec"]) for row in summary_rows]
    processed_durations = [float(row["processed_duration_sec"]) for row in summary_rows]
    raw_sample_rates = [int(row["raw_sr"]) for row in summary_rows]
    processed_sample_rates = [int(row["processed_sr"]) for row in summary_rows]

    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    axes[0].bar(x - width / 2, raw_durations, width, label="Raw", color="steelblue")
    axes[0].bar(x + width / 2, processed_durations, width, label="Processed", color="darkred")
    axes[0].set_title("Duration Comparison")
    axes[0].set_ylabel("Seconds")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right")
    axes[0].legend()

    axes[1].bar(x - width / 2, raw_sample_rates, width, label="Raw", color="slategray")
    axes[1].bar(x + width / 2, processed_sample_rates, width, label="Processed", color="orange")
    axes[1].set_title("Sample Rate Comparison")
    axes[1].set_ylabel("Hz")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "dataset_processing_metrics.png", dpi=300)
    plt.close(fig)


def write_csv(rows: list[dict[str, float | str]], output_file: Path) -> None:
    if not rows:
        return
    with output_file.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def create_dataset_segments(
    data_dir: Path,
    clip_duration: int,
    clips_per_file: int,
    segment_sr: int = 16000,
) -> list[dict[str, float | str]]:
    metadata_rows: list[dict[str, float | str]] = []
    for audio_file in find_audio_files(data_dir):
        raw_audio, raw_sr = load_audio(audio_file)
        stem = slugify(audio_file.stem)
        total_samples = len(raw_audio)
        clip_samples = int(raw_sr * clip_duration)
        if total_samples <= clip_samples:
            start_positions = [0]
        else:
            max_start = total_samples - clip_samples
            start_positions = np.linspace(0, max_start, num=clips_per_file, dtype=int).tolist()

        for saved, start in enumerate(start_positions, start=1):
            end = min(start + clip_samples, total_samples)
            clip = raw_audio[start:end]
            clip_resampled, _ = resample_audio(clip, raw_sr, segment_sr)
            clip_name = f"{stem}_clip_{saved:02d}.wav"
            clip_path = SEGMENT_DIR / clip_name
            save_wav(clip_path, normalize_audio(clip_resampled), segment_sr)

            metadata_rows.append(
                {
                    "clip_name": clip_name,
                    "source_file": audio_file.name,
                    "clip_index": saved,
                    "start_sec": round(start / raw_sr, 2),
                    "end_sec": round(end / raw_sr, 2),
                    "duration_sec": round(len(clip_resampled) / segment_sr, 2),
                    "sample_rate": segment_sr,
                }
            )

    write_csv(metadata_rows, DATASET_METADATA_CSV)
    return metadata_rows


def process_file(file_path: Path, target_sr: int = 16000) -> dict[str, float | str]:
    raw_audio, raw_sr = load_audio(file_path)
    denoised = reduce_noise(raw_audio, raw_sr)
    normalized = normalize_audio(denoised)
    resampled, new_sr = resample_audio(normalized, raw_sr, target_sr=target_sr)
    trimmed = remove_silence(resampled, new_sr)
    mfcc = extract_mfcc(trimmed, new_sr)

    stem = slugify(file_path.stem)
    processed_file = PROCESSED_AUDIO_DIR / f"{stem}_processed.wav"
    save_wav(processed_file, trimmed, new_sr)

    plot_pipeline_waveforms(
        [
            ("Raw", raw_audio, raw_sr),
            ("Denoised", denoised, raw_sr),
            ("Normalized", normalized, raw_sr),
            ("Resampled", resampled, new_sr),
            ("Silence Removed", trimmed, new_sr),
        ],
        stem,
    )
    plot_waveforms(raw_audio, trimmed, raw_sr, new_sr, stem)
    plot_spectrograms(raw_audio, trimmed, raw_sr, new_sr, stem)
    plot_mfcc(mfcc, new_sr, stem)
    plot_feature_overview(trimmed, new_sr, stem)

    return {
        "file": file_path.name,
        "raw_sr": raw_sr,
        "processed_sr": new_sr,
        "raw_duration_sec": round(len(raw_audio) / raw_sr, 2),
        "processed_duration_sec": round(len(trimmed) / new_sr, 2),
        "mfcc_shape": f"{mfcc.shape[0]} x {mfcc.shape[1]}",
    }


def find_audio_files(data_dir: Path) -> list[Path]:
    return sorted(data_dir.glob("*.wav"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audio preprocessing pipeline for Ataturk speech recordings.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory containing raw .wav files.",
    )
    parser.add_argument(
        "--target-sr",
        type=int,
        default=16000,
        help="Target sample rate after resampling.",
    )
    parser.add_argument(
        "--create-dataset",
        action="store_true",
        help="Create short dataset clips from long speech files before preprocessing.",
    )
    parser.add_argument(
        "--clip-duration",
        type=int,
        default=45,
        help="Clip duration in seconds when creating dataset segments.",
    )
    parser.add_argument(
        "--clips-per-file",
        type=int,
        default=3,
        help="Number of clips to create from each source audio file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()

    working_dir = args.data_dir
    if args.create_dataset:
        create_dataset_segments(
            args.data_dir,
            clip_duration=args.clip_duration,
            clips_per_file=args.clips_per_file,
            segment_sr=args.target_sr,
        )
        working_dir = SEGMENT_DIR

    audio_files = find_audio_files(working_dir)
    if not audio_files:
        raise FileNotFoundError(f"No .wav files found in {working_dir}")

    print("Processing files:")
    summary_rows: list[dict[str, float | str]] = []
    for audio_file in audio_files:
        summary = process_file(audio_file, target_sr=args.target_sr)
        summary_rows.append(summary)
        print(summary)

    write_csv(summary_rows, SUMMARY_CSV)
    plot_processing_metrics(summary_rows)


if __name__ == "__main__":
    main()
