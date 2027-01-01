#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path


SAMPLE_RATE = 16000.0


def _utterance_start_end_sec(fn: str) -> tuple[float, float]:
    """
    Assumes filename stem ends with: ..._<start_sample>_<end_sample>
    Example:
        speaker_xxx_12320_45600.wav
    """
    parts = Path(fn).stem.split("_")
    if len(parts) < 3:
        raise ValueError(
            f"Cannot parse start/end samples from filename: {fn}. "
            "Expected filename ending with _<start>_<end>."
        )

    try:
        start = float(parts[-2]) / SAMPLE_RATE
        end = float(parts[-1]) / SAMPLE_RATE
    except ValueError as e:
        raise ValueError(
            f"Cannot parse numeric start/end samples from filename: {fn}"
        ) from e

    return start, end


def _speaker_from_path(fn: str) -> str:
    return Path(fn).name.split("_")[0]


def load_tsv(tsv_path: str | Path, root_dir: str | Path) -> list[str]:
    """
    TSV format:
        line 0: root directory, ignored here because root_dir is provided
        line 1+: wav filename / relative path
    """
    tsv_path = Path(tsv_path)
    root_dir = Path(root_dir)

    with tsv_path.open("r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]

    if len(lines) < 2:
        raise ValueError(
            f"{tsv_path} should contain a root directory header and at least one wav filename."
        )

    wav_files = lines[1:]

    mel_paths = []
    for wav in wav_files:
        wav = wav.strip().split("\t")[0]
        mel_path = root_dir / f"{Path(wav).stem}.png"
        mel_paths.append(str(mel_path))

    return mel_paths


def load_text(tsv_path: str, text_path: str):
    """
    Text format: 
        filename+'\t'+text per line
    """
    fns = []
    with open(tsv_path, 'r') as f:
        wav_fns = f.read().strip().split('\n')
        _ = wav_fns.pop(0)

    texts = []
    with open(text_path, "r") as f:
        lines = f.read().strip().split("\n")
        
        for wav_fn, l in zip(wav_fns, lines):
            text = l.strip().split('\t')[-1]
            texts.append(text)
            fns.append(wav_fn)

        spks = [_speaker_from_path(fn) for fn in fns]
        start_ends = [_utterance_start_end_sec(fn) for fn in fns]

        data_dict = defaultdict(list)
        for fn, spk, text, (start, end) in zip(fns, spks, texts, start_ends):
            data_dict[spk].append([start, end, text])
    
    new_data_dict = merge(data_dict)
    return new_data_dict


def merge(data_dict: dict[str, list[list]]) -> dict[str, str]:
    """
    Merge all utterance-level transcripts belonging to the same speaker/session key.
    """
    new_data_dict = {}

    for spk in sorted(data_dict):
        flist = sorted(data_dict[spk], key=lambda x: x[0])
        text = " ".join(item[2] for item in flist if item[2])
        new_data_dict[spk] = text

    return new_data_dict


def label_to_str(raw_label: float) -> str:
    if raw_label == 0:
        return "control"
    if raw_label == 1:
        return "alzheimers_disease"
    if raw_label == 2:
        return "non_ad_cognitive_impairment"
    raise ValueError(f"Unexpected label value: {raw_label}")


def load_lbl(lbl_path: str | Path) -> list[str]:
    """
    LBL format:
        one integer/float label per line

    Mapping:
        0 -> control
        1 -> alzheimers_disease
        2 -> non_ad_cognitive_impairment
    """
    lbl_path = Path(lbl_path)
    labels = []

    with lbl_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                raw_label = float(line.split()[0])
            except ValueError as e:
                raise ValueError(
                    f"Malformed label on line {line_num} in {lbl_path}: {line!r}"
                ) from e

            labels.append(label_to_str(raw_label))

    return labels


def convert_to_ms_swift(
    root_dir: str | Path,
    tsv_path: str | Path,
    text_path: str | Path,
    lbl_path: str | Path,
    output_jsonl: str | Path,
    use_transcript: bool = True,
):
    root_dir = Path(root_dir)
    output_jsonl = Path(output_jsonl)

    mel_paths = load_tsv(tsv_path, root_dir)
    text_dict = load_text(tsv_path, text_path)
    labels = load_lbl(lbl_path)

    if len(mel_paths) != len(labels):
        raise ValueError(
            f"Number of mel files and labels do not match: "
            f"{len(mel_paths)} mels vs {len(labels)} labels"
        )

    system_prompt = (
        "You are a dementia speech classification model. "
        "Classify the input speech into exactly one of the allowed labels. "
        "Output only one label: alzheimers_disease or control."
    )

    if use_transcript:
        user_prompt = (
            "<image>\n"
            "Transcript: {transcript}\n"
            "Allowed labels: alzheimers_disease, control\n\n"
            "Label:"
        )
    else:
        user_prompt = (
            "<image>\n"
            "Allowed labels: alzheimers_disease, control\n\n"
            "Label:"
        )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    n_missing_text = 0

    with output_jsonl.open("w", encoding="utf-8") as fout:
        for mel_path, label in zip(mel_paths, labels):
            spk = _speaker_from_path(mel_path)
            text = text_dict.get(spk, "")

            if use_transcript and not text:
                n_missing_text += 1

            example = {
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt.format(transcript=text),
                    },
                    {
                        "role": "assistant",
                        "content": label,
                    },
                ],
                "images": [mel_path],
            }

            fout.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(labels)} examples to {output_jsonl}")

    if n_missing_text > 0:
        print(
            f"Warning: {n_missing_text} examples had no matching transcript in {text_path}."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--fold_dir", type=str, required=True)
    parser.add_argument(
        "--no_transcript",
        action="store_true",
        help="Do not include transcript text in the user prompt.",
    )
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    fold = Path(args.fold_dir)

    for split in ["train", "test"]:
        tsv_path = fold / f"{split}.tsv"
        text_path = fold / f"{split}.wrd"
        lbl_path = fold / f"{split}.label"
        out_path = fold / f"{split}_2class_vision_sft.jsonl"

        convert_to_ms_swift(
            root_dir=root_dir,
            tsv_path=tsv_path,
            text_path=text_path,
            lbl_path=lbl_path,
            output_jsonl=out_path,
            use_transcript=not args.no_transcript,
        )


if __name__ == "__main__":
    main()
