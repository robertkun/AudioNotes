#!/usr/bin/env python3
"""CLI: transcribe one local audio/video file with AudioNotes FunASR.

Usage:
  .venv/bin/python scripts/transcribe_file.py /path/to/media.mp4
  .venv/bin/python scripts/transcribe_file.py /path/to/media.mp4 --json

Stdout is plain text by default, or a JSON object with --json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe media with AudioNotes FunASR")
    parser.add_argument("media", type=Path, help="Local audio or video path")
    parser.add_argument(
        "--output-type",
        choices=("txt", "srt"),
        default="txt",
        help="ASR output format",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON {ok,text,error} instead of plain text",
    )
    args = parser.parse_args()
    media = args.media.expanduser().resolve()
    if not media.is_file():
        payload = {"ok": False, "error": f"文件不存在: {media}"}
        print(json.dumps(payload, ensure_ascii=False) if args.json else payload["error"])
        return 1

    try:
        from app.services.asr_funasr import NoSpeechDetectedError, funasr
    except Exception as exc:  # noqa: BLE001
        payload = {"ok": False, "error": f"无法加载 AudioNotes ASR: {exc}"}
        print(json.dumps(payload, ensure_ascii=False) if args.json else payload["error"])
        return 2

    try:
        text = funasr.transcribe(str(media), output_type=args.output_type)
    except NoSpeechDetectedError as exc:
        payload = {"ok": False, "error": str(exc) or "未检测到有效语音"}
        print(json.dumps(payload, ensure_ascii=False) if args.json else payload["error"])
        return 3
    except Exception as exc:  # noqa: BLE001
        payload = {"ok": False, "error": f"识别失败: {exc}"}
        print(json.dumps(payload, ensure_ascii=False) if args.json else payload["error"])
        return 4

    text = (text or "").strip()
    if args.json:
        print(json.dumps({"ok": True, "text": text, "path": str(media)}, ensure_ascii=False))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
