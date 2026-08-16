#!/usr/bin/env python3
"""
Batch Speech-to-Text Subtitle Generator (Audio & Video -> .srt)
Powered by faster-whisper (CTranslate2 + Silero VAD)

Usage:
    uv run main.py
    uv run main.py --root-dir "C:/path/to/media"
    uv run main.py --model medium.en
    uv run main.py --force  # re-transcribe existing .srt files
"""

import sys
import time
import argparse
from pathlib import Path
from datetime import timedelta
from faster_whisper import WhisperModel
from tqdm import tqdm


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into standard SRT timestamp: HH:MM:SS,mmm"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def get_optimal_device_and_compute():
    """Detect CUDA availability and select optimal compute precision."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            supported = ctranslate2.get_supported_compute_types("cuda")
            if "float16" in supported:
                return "cuda", "float16"
            elif "int8_float16" in supported:
                return "cuda", "int8_float16"
            return "cuda", "default"
    except Exception:
        pass
    return "cpu", "int8"


def transcribe_media_to_srt(
    model: WhisperModel,
    media_path: Path,
    srt_path: Path,
    language: str | None = None,
    beam_size: int = 5
) -> bool:
    """Transcribe a single audio or video file to .srt with VAD filtering and real-time progress."""
    temp_srt = srt_path.with_suffix(".srt.tmp")
    try:
        segments, info = model.transcribe(
            str(media_path),
            beam_size=beam_size,
            language=language,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            word_timestamps=False
        )

        duration = max(1.0, info.duration)
        detected_lang = info.language
        lang_prob = info.language_probability

        tqdm.write(
            f"  [>] Detected language: {detected_lang} (confidence: {lang_prob*100:.1f}%) | "
            f"Duration: {timedelta(seconds=int(duration))}"
        )

        with open(temp_srt, "w", encoding="utf-8") as f:
            idx = 1
            with tqdm(
                total=int(duration),
                desc="  Transcribing",
                unit="s",
                bar_format="{desc}: |{bar:35}| {percentage:3.0f}% [{elapsed}<{remaining}, {rate_fmt}]",
                leave=False
            ) as pbar:
                last_end = 0.0
                for segment in segments:
                    start_ts = format_srt_timestamp(segment.start)
                    end_ts = format_srt_timestamp(segment.end)
                    text = segment.text.strip()

                    f.write(f"{idx}\n{start_ts} --> {end_ts}\n{text}\n\n")
                    f.flush()

                    idx += 1
                    inc = max(0, int(segment.end - last_end))
                    pbar.update(inc)
                    last_end = segment.end
                pbar.update(max(0, int(duration - last_end)))

        # Rename temporary file to final target
        if temp_srt.exists():
            temp_srt.replace(srt_path)
        return True

    except Exception as exc:
        tqdm.write(f"  [!] ERROR transcribing {media_path.name}: {exc}")
        if temp_srt.exists():
            try:
                temp_srt.unlink()
            except Exception:
                pass
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Fast & Stable Speech-to-Text Subtitle Generator for Audio & Video Files"
    )
    parser.add_argument(
        "--dir",
        "--root-dir",
        "-d",
        type=str,
        default=".",
        help="Root directory to search for audio and video files (default: current workspace)."
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="large-v3-turbo",
        help="Model: 'large-v3-turbo' (recommended), 'large-v3', 'medium', 'small', 'base', 'tiny' (default: 'large-v3-turbo')."
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default=None,
        help="Language code ('en', 'vi', etc.) or leave unset for automatic detection."
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-transcribing files even if .srt already exists."
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Force compute device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--extensions",
        "-e",
        nargs="+",
        default=[
            "mp4", "mkv", "mov", "avi", "webm", "flv", "wmv", "m4v",
            "mp3", "wav", "m4a", "aac", "flac", "ogg", "opus", "wma"
        ],
        help="Media extensions to process (default: all common video and audio formats)."
    )

    args = parser.parse_args()

    # Normalize allowed extensions
    valid_exts = {f".{ext.lower().lstrip('.')}" for ext in args.extensions}

    root_path = Path(args.dir).resolve()
    print("=" * 70)
    print("  AUDIO & VIDEO SPEECH-TO-TEXT (.srt) BATCH GENERATOR")
    print(f"  Root Directory : {root_path}")
    print("=" * 70)

    # 1. Discover all media files (audio + video)
    if root_path.is_file():
        media_files = [root_path] if root_path.suffix.lower() in valid_exts else []
    else:
        media_files = sorted(
            [p for p in root_path.rglob("*") if p.is_file() and p.suffix.lower() in valid_exts]
        )

    if not media_files:
        print(f"No matching audio/video files found in {root_path}")
        return

    # 2. Check resume status
    to_process = []
    already_done = []

    for media in media_files:
        srt = media.with_suffix(".srt")
        if srt.exists() and not args.force:
            already_done.append((media, srt))
        else:
            to_process.append((media, srt))

    total_files = len(media_files)
    print(f"Total media files found: {total_files}")
    print(f"Already completed      : {len(already_done)} (auto-skipping)")
    print(f"Pending transcription  : {len(to_process)}")
    print("-" * 70)

    if not to_process:
        print("All media files already have subtitles generated! Nothing to do.")
        print("Tip: Use '--force' if you want to re-transcribe all files.")
        return

    # 3. Detect Device & Compute Type
    if args.device:
        device = args.device
        compute_type = "float16" if device == "cuda" else "int8"
    else:
        device, compute_type = get_optimal_device_and_compute()

    print(f"Hardware Engine        : {device.upper()} (precision: {compute_type})")
    print(f"Whisper Model          : {args.model}")
    print(f"VAD Silence Filtering  : Enabled (Silero VAD - zero hallucination)")
    print("-" * 70)

    # 4. Load Model
    print(f"Loading Whisper model '{args.model}' into memory...")
    t0_load = time.time()
    try:
        model = WhisperModel(args.model, device=device, compute_type=compute_type)
    except Exception as e:
        if device == "cuda":
            print(f"CUDA initialization failed ({e}). Falling back to CPU...")
            device, compute_type = "cpu", "int8"
            model = WhisperModel(args.model, device=device, compute_type=compute_type)
        else:
            raise e

    print(f"Model ready in {time.time() - t0_load:.2f}s.\n")

    # 5. Process Batch with Overall Progress Bar
    total_start = time.time()
    success_count = 0

    with tqdm(
        total=len(to_process),
        desc="Overall Progress",
        unit="file",
        bar_format="{desc}: |{bar:40}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
    ) as overall_pbar:
        for idx, (media_path, srt_path) in enumerate(to_process, 1):
            rel_path = media_path.relative_to(root_path) if root_path in media_path.parents else media_path.name
            tqdm.write(f"\n[{idx}/{len(to_process)}] Processing: {rel_path}")

            v_start = time.time()
            ok = transcribe_media_to_srt(
                model=model,
                media_path=media_path,
                srt_path=srt_path,
                language=args.language
            )
            v_elapsed = time.time() - v_start

            if ok:
                success_count += 1
                tqdm.write(f"  [+] Saved -> {srt_path.name} (finished in {v_elapsed:.1f}s)")
            else:
                tqdm.write(f"  [-] FAILED -> {media_path.name}")

            overall_pbar.update(1)

    # 6. Summary Report
    total_duration = time.time() - total_start
    print("\n" + "=" * 70)
    print("  BATCH TRANSCRIPTION COMPLETE")
    print(f"  Processed : {success_count}/{len(to_process)} successful")
    print(f"  Total time: {timedelta(seconds=int(total_duration))}")
    print("=" * 70)


if __name__ == "__main__":
    main()
