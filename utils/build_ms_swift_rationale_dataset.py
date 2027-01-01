#!/usr/bin/env python3
# build_ms_swift_rationale_dataset.py

import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(transcript, gold_label, labels):
    label_str = ", ".join(labels)

    return f"""<audio>
You are given an audio recording, its transcript, and the gold cognitive-status label.

Your task is not to classify from scratch. Instead, explain why the provided gold label is appropriate based only on observable evidence from the audio and transcript.

Focus on evidence such as:
- word-finding difficulty
- vague or empty references
- semantic substitutions
- repetitions or perseveration
- disorganized narrative structure
- missing story elements
- fluency or hesitation patterns
- acoustic/prosodic cues, only if clearly present

Do not contradict the gold label.
Do not invent unsupported symptoms.
Do not diagnose beyond the provided label.
Do not mention the gold label in the explanation.

Transcript:
{transcript}

Gold label: {gold_label}
Allowed labels: {label_str}

Output exactly in this format:
<think>
Linguistic evidence: transcript-level observations relevant to the provided status, without naming the status.
Acoustic/prosodic evidence: audible speech observations; if no reliable acoustic cue is present, write "no clear acoustic cue."
Overall: one concise sentence summarizing why the observations are consistent with the provided status, without naming the status.
</think>
<answer>{gold_label}</answer>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--audio_key", default="audios")
    parser.add_argument("--transcript_key", default="messages")
    parser.add_argument("--label_key", default="solution")
    parser.add_argument("--id_key", default="id")
    parser.add_argument(
        "--labels",
        default="control,dementia,non_ad_cognitive_impairment",
        help="Comma-separated allowed labels.",
    )
    args = parser.parse_args()

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    rows = []

    for ex in read_jsonl(args.input_jsonl):
        audio_path = str(Path(ex[args.audio_key][0]).expanduser())
        assert ex[args.transcript_key][1]['role'] == 'user'
        transcript = ex[args.transcript_key][1]['content'].split('\n')[1].replace('Transcript: ', '')
        gold_label = ex[args.label_key]

        prompt = build_prompt(
            transcript=transcript,
            gold_label=gold_label,
            labels=labels,
        )

        row = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a dementia speech analysis assistant. "
                        "You write concise evidence-based rationales."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "audios": [audio_path],
            "id": ex.get(args.id_key),
            "gold_label": gold_label,
            "transcript": transcript,
        }

        rows.append(row)

    write_jsonl(args.output_jsonl, rows)
    print(f"Wrote {len(rows)} examples to {args.output_jsonl}")


if __name__ == "__main__":
    main()
