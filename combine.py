#!/usr/bin/env python3
"""
Combine all generated .srt subtitle files into a single unified .txt file.

Usage:
    uv run combine.py
    uv run combine.py --format plain     # Plain text only (no timestamps, perfect for LLM context / RAG)
    uv run combine.py --format clean     # Clean readable text with timestamp markers [00:01:23] (default)
    uv run combine.py --format raw       # Raw complete SRT blocks
    uv run combine.py --output all_transcripts.txt
"""

import argparse
import re
from pathlib import Path


def natural_sort_key(path: Path):
    """Sort paths numerically/naturally (e.g., '1.', '2.', ... '10.')."""
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", str(path))
    ]


def parse_srt(srt_content: str, fmt: str) -> str:
    """Parse SRT content according to desired format ('clean', 'plain', 'raw')."""
    if fmt == "raw":
        return srt_content.strip()

    # Split into subtitle blocks (separated by blank lines)
    blocks = re.split(r"\n\s*\n", srt_content.strip())
    extracted = []

    for block in blocks:
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        if not lines:
            continue

        # Look for the timestamp line (e.g. "00:00:00,850 --> 00:00:06,650")
        ts_match = None
        text_lines = []

        for line in lines:
            if "-->" in line:
                ts_match = line
            elif not line.isdigit():  # skip the index line
                text_lines.append(line)

        text = " ".join(text_lines).strip()
        if not text:
            continue

        if fmt == "plain":
            extracted.append(text)
        elif fmt == "clean":
            if ts_match:
                start_time = ts_match.split("-->")[0].strip().split(",")[0]  # HH:MM:SS
                extracted.append(f"[{start_time}] {text}")
            else:
                extracted.append(text)

    if fmt == "plain":
        return " ".join(extracted)
    else:
        return "\n".join(extracted)


def main():
    parser = argparse.ArgumentParser(
        description="Combine all .srt files into a single master .txt file."
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="combined_transcripts.txt",
        help="Output .txt file name in root directory (default: 'combined_transcripts.txt').",
    )
    parser.add_argument(
        "--format",
        "-f",
        type=str,
        choices=["clean", "plain", "raw"],
        default="clean",
        help="Format: 'clean' (readable text with [HH:MM:SS] markers), 'plain' (pure text for LLM/RAG), 'raw' (raw SRT blocks).",
    )
    parser.add_argument(
        "--dir",
        "--root-dir",
        "-d",
        type=str,
        default=".",
        help="Root directory to search (default: current directory).",
    )

    args = parser.parse_args()
    root_path = Path(args.dir).resolve()
    output_file = root_path / args.output

    srt_files = sorted(
        list(root_path.rglob("*.srt")) + list(root_path.rglob("*.vtt")),
        key=natural_sort_key,
    )

    if not srt_files:
        print(f"No .srt files found in {root_path}")
        return

    print("=" * 70)
    print("  COMBINE TRANSCRIPTS (.srt -> .txt)")
    print(f"  Found .srt files: {len(srt_files)}")
    print(f"  Format Mode     : {args.format}")
    print(f"  Output File     : {output_file.name}")
    print("=" * 70)

    total_words = 0
    total_chars = 0

    with open(output_file, "w", encoding="utf-8") as out:
        # Header overview
        out.write(f"# Unified Transcripts\n")
        out.write(f"# Total Files: {len(srt_files)}\n")
        out.write(f"# Format: {args.format}\n\n")

        for idx, srt_path in enumerate(srt_files, 1):
            rel_path = srt_path.relative_to(root_path).as_posix()
            print(f"[{idx:02d}/{len(srt_files):02d}] Combining: {rel_path}")

            try:
                content = srt_path.read_text(encoding="utf-8")
                parsed_text = parse_srt(content, args.format)

                words = len(parsed_text.split())
                chars = len(parsed_text)
                total_words += words
                total_chars += chars

                # File separator banner
                out.write("=" * 80 + "\n")
                out.write(f"FILE: {rel_path}\n")
                out.write("=" * 80 + "\n\n")
                out.write(parsed_text + "\n\n")

            except Exception as e:
                print(f"  [!] Error reading {rel_path}: {e}")

    print("\n" + "=" * 70)
    print(f"  SUCCESSFULLY GENERATED: {output_file.name}")
    print(f"  Total Files Merged    : {len(srt_files)}")
    print(f"  Total Words           : ~{total_words:,}")
    print(f"  Total Characters      : ~{total_chars:,}")
    print(
        f"  Output Size           : {output_file.stat().st_size / (1024 * 1024):.2f} MB"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
