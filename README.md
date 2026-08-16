# batch-whisper-srt

> **Fast, GPU-accelerated batch audio and video subtitle (.srt) generator with auto-resume, VAD, and transcript merging powered by faster-whisper.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-green.svg)](https://docs.astral.sh/uv/)
[![faster-whisper](https://img.shields.io/badge/engine-faster--whisper-orange.svg)](https://github.com/SYSTRAN/faster-whisper)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Features

- **Fast Performance**: Powered by `faster-whisper` (CTranslate2 runtime + Tensor Core FP16 optimization), running 35x to 50x faster than real-time on NVIDIA RTX GPUs.
- **Audio & Video Support**: Transcribes all video (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.flv`, `.wmv`, `.m4v`) and audio (`.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`) files.
- **Auto-Resume**: Automatically skips media files that already have `.srt` subtitles generated. Safe to cancel (`Ctrl+C`) and restart at any time.
- **Zero Hallucinations (Silero VAD)**: Integrated Voice Activity Detection filters out silent pauses, slide transitions, and background noise, eliminating repetitive hallucination loops and timestamp drift.
- **Recursive Discovery**: Traverses nested folders and saves `.srt` files directly adjacent to each media file.
- **Dual Progress Bars**: Real-time `tqdm` progress tracking for both overall queue and per-file second-by-second transcription.
- **Transcript Combiner (`combine.py`)**: Merge all generated `.srt` files into a single unified markdown/text document with naturally sorted section headers and timestamps.
- **Atomic Writes**: Writes to `.srt.tmp` first and renames upon 100% completion to prevent corrupt or partial subtitle files.

---

## Quick Start

### 1. Prerequisites
- **Python**: 3.10, 3.11, or 3.12
- **uv** (recommended fast package manager) or standard `pip`
- **ffmpeg** installed and accessible in system `PATH`
- *(Optional)* NVIDIA GPU with CUDA support for maximum speed (falls back to CPU `int8` automatically).

### 2. Clone & Setup
```bash
git clone https://github.com/quanhua92/batch-whisper-srt.git
cd batch-whisper-srt

# Install dependencies with uv
uv sync
```

---

## Usage

### 1. Generate Subtitles (`main.py`)

#### Default (Current Directory)
```bash
uv run main.py
```

#### Specify a Target Folder (`--root-dir` / `--dir`)
```bash
uv run main.py --root-dir "C:/path/to/my/videos"
```

#### Common CLI Options
```bash
# Use a specific Whisper model (default: large-v3-turbo)
uv run main.py --model medium.en --root-dir "/path/to/lectures"

# Force re-transcription of all files (overwrite existing .srt)
uv run main.py --force --root-dir "/path/to/lectures"

# Filter to specific media extensions
uv run main.py --extensions mp3 wav --root-dir "/path/to/audio"

# Specify audio language (default: auto-detect)
uv run main.py --language en --root-dir "/path/to/lectures"

# Force CPU execution
uv run main.py --device cpu --root-dir "/path/to/lectures"
```

---

### 2. Merge Transcripts (`combine.py`)

Merge all generated `.srt` files into a single master document in natural numerical order:

```bash
# 1. Clean format (default): Readable text with timestamp markers [HH:MM:SS]
uv run combine.py --root-dir "C:/path/to/my/videos"

# 2. Plain text format: Clean prose without timestamps (optimal for LLM / RAG)
uv run combine.py --format plain --output combined_plain.txt --root-dir "/path/to/videos"

# 3. Raw format: Unmodified SRT subtitle blocks
uv run combine.py --format raw --output combined_raw.txt --root-dir "/path/to/videos"
```

---

## Supported Whisper Models

| Model | Parameters | VRAM (FP16) | Speed Relative to Real-time | Recommended Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`large-v3-turbo`** *(Default)* | 809M | ~1.8 GB | **~35x - 50x** | **Best balance of top-tier accuracy and speed** |
| **`large-v3`** | 1550M | ~4.5 GB | ~15x - 20x | Maximum accuracy for complex multi-lingual audio |
| **`medium`** / **`medium.en`** | 769M | ~2.5 GB | ~25x - 30x | Fast English transcription on lower-end GPUs |
| **`small`** / **`small.en`** | 244M | ~1.0 GB | ~40x - 60x | Low memory environments |
| **`base`** / **`tiny`** | 39M - 74M | < 500 MB | ~80x+ | Fast draft previews |

---

## License

MIT License (c) 2026 quanhua92
