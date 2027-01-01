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
You are given an audio recording, its transcript.

Your task is to classify the cognitive status of the speaker, and explain why the predicted label is appropriate based only on observable evidence from the audio and transcript.

Focus on evidence such as:
- word-finding difficulty
- vague or empty references
- semantic substitutions or incorrect word choices
- repetitions, perseveration, or self-corrections
- disorganized or incomplete narrative structure
- missing or distorted story elements
- fluency, pauses, hesitation, or false starts
- acoustic/prosodic cues, only if clearly audible

Important constraints:
- Do not invent symptoms or infer evidence that is not present.
- Do not rely on demographic assumptions.
- Do not over-diagnose beyond the allowed labels.
- If the transcript and audio provide limited evidence, say so in the reasoning.

Transcript:
{transcript}

Allowed labels: {label_str}

Output exactly in this format:
<think>
Linguistic evidence: transcript-level observations relevant to the provided status, without naming the status.
Acoustic/prosodic evidence: audible speech observations; if no reliable acoustic cue is present, write "no clear acoustic cue."
Overall: one concise sentence summarizing why the observations are consistent with the provided status, without naming the status.
</think>
<answer>predcted label</answer>"""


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
