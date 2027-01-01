#!/usr/bin/env python3
"""Generate gold-label rationale traces with the Gemini API.

Input is the prompt JSONL produced by build_ms_swift_rationale_dataset.py.
Output is compatible with prepare_leads_ms_swift_format_sft_with_rationales.py:
each row contains at least "audios" and "response".
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "gemini-3.5-flash"


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}") from exc


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def example_key(example: dict[str, Any], id_key: str, audio_key: str) -> str:
    example_id = example.get(id_key)
    if example_id is not None:
        return f"id:{example_id}"
    audios = example.get(audio_key) or []
    if audios:
        return f"audio:{Path(audios[0]).name}"
    raise KeyError(f"Example has neither {id_key!r} nor {audio_key!r}.")


def load_completed_keys(path: Path, id_key: str, audio_key: str) -> set[str]:
    if not path.exists():
        return set()

    completed = set()
    for record in read_jsonl(path):
        if record.get("error"):
            continue
        try:
            completed.add(example_key(record, id_key, audio_key))
        except KeyError:
            continue
    return completed


def get_message_content(messages: list[dict[str, str]], role: str) -> str | None:
    for message in messages:
        if message.get("role") == role:
            return message.get("content", "")
    return None


def build_request_parts(example: dict[str, Any], audio_key: str) -> tuple[Path, str, str | None]:
    audios = example.get(audio_key) or []
    if not audios:
        raise ValueError(f"Missing non-empty {audio_key!r}.")

    audio_path = Path(audios[0]).expanduser()
    messages = example.get("messages") or []
    user_prompt = get_message_content(messages, "user")
    if not user_prompt:
        raise ValueError("Missing user message content.")

    system_prompt = get_message_content(messages, "system")
    return audio_path, user_prompt, system_prompt


def sleep_before_retry(attempt: int, base_seconds: float) -> None:
    delay = base_seconds * (2 ** max(attempt - 1, 0))
    delay += random.uniform(0.0, base_seconds)
    time.sleep(delay)


def generate_response(
    client: Any,
    types: Any,
    model: str,
    audio_path: Path,
    user_prompt: str,
    system_prompt: str | None,
    temperature: float,
    max_output_tokens: int,
) -> str:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    uploaded_audio = client.files.upload(file=str(audio_path))

    config_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if system_prompt:
        config_kwargs["system_instruction"] = system_prompt

    response = client.models.generate_content(
        model=model,
        contents=[user_prompt, uploaded_audio],
        config=types.GenerateContentConfig(**config_kwargs),
    )

    text = getattr(response, "text", None)
    if text:
        return text.strip()

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
        joined = "".join(getattr(part, "text", "") for part in parts)
        if joined.strip():
            return joined.strip()

    raise RuntimeError("Gemini response did not contain text.")


def import_google_genai():
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise SystemExit(
            "Missing Gemini SDK. Install it with: pip install google-genai"
        ) from exc
    return genai, types


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Call Gemini to generate rationale traces for MS-SWIFT JSONL examples."
    )
    parser.add_argument("--input_jsonl", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--audio_key", default="audios")
    parser.add_argument("--id_key", default="id")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds between successful calls.")
    parser.add_argument("--retry_sleep", type=float, default=5.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_output_tokens", type=int, default=4096)
    parser.add_argument(
        "--save_errors",
        action="store_true",
        help="Write failed examples with an error field instead of aborting.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate all examples and overwrite output_jsonl.",
    )
    args = parser.parse_args()

    genai, types = import_google_genai()
    client = genai.Client()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        args.output_jsonl.write_text("", encoding="utf-8")
        completed = set()
    else:
        completed = load_completed_keys(args.output_jsonl, args.id_key, args.audio_key)

    written = 0
    skipped = 0
    for index, example in enumerate(read_jsonl(args.input_jsonl)):
        if args.limit is not None and written >= args.limit:
            break

        key = example_key(example, args.id_key, args.audio_key)
        if key in completed:
            skipped += 1
            continue

        audio_path, user_prompt, system_prompt = build_request_parts(example, args.audio_key)

        response_text = None
        error_message = None
        for attempt in range(1, args.max_retries + 2):
            try:
                response_text = generate_response(
                    client=client,
                    types=types,
                    model=args.model,
                    audio_path=audio_path,
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=args.temperature,
                    max_output_tokens=args.max_output_tokens,
                )
                break
            except Exception as exc:  # Gemini SDK exceptions vary by version.
                error_message = repr(exc)
                if attempt > args.max_retries:
                    break
                print(
                    f"[retry {attempt}/{args.max_retries}] {key}: {error_message}",
                    file=sys.stderr,
                )
                sleep_before_retry(attempt, args.retry_sleep)

        output_record = {
            "id": example.get(args.id_key),
            "audios": [str(audio_path)],
            "gold_label": example.get("gold_label") or example.get("solution"),
            "transcript": example.get("transcript"),
            "model": args.model,
            "response": response_text or "",
        }

        if response_text is None:
            if not args.save_errors:
                raise RuntimeError(f"Failed after retries for {key}: {error_message}")
            output_record["error"] = error_message

        append_jsonl(args.output_jsonl, output_record)
        completed.add(key)
        written += 1

        status = "error" if response_text is None else "ok"
        print(f"[{status}] {index + 1}: {key}", flush=True)
        if args.sleep > 0 and response_text is not None:
            time.sleep(args.sleep)

    print(f"Wrote {written} new records to {args.output_jsonl} (skipped {skipped}).")


if __name__ == "__main__":
    main()
