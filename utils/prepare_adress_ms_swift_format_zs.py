#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

#{"messages":[{"role":"system","content":"You are a dementia speech classification model. Classify the input speech into exactly one of the allowed labels. Output only one label: dementia or control."},{"role":"user","content":[{"type":"audio","audio":"data/audio/utt_001.wav"},{"type":"text","text":"Allowed labels: dementia, control. Label:"}]}],"id":"utt_001"}
def _utterance_duration_sec(fn: str) -> float:
    parts = Path(fn).stem.split("_")
    if len(parts) >= 3:
        return float(parts[-2]) / 16000.0, float(parts[-1]) / 16000.0


def _speaker_from_path(fn: str) -> str:
    return Path(fn).name.split("_")[0]


def load_tsv(tsv_path: str, root_dir: str):
    """
    TSV format:
        line 0: root directory
        line 1+: wav filename / relative path

    Example:
        /path/to/wavs
        sample_001.wav
        sample_002.wav
    """
    with open(tsv_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]

    if len(lines) < 2:
        raise ValueError(f"{tsv_path} should contain a root directory header and at least one wav filename.")

    wav_files = lines[1:]

    wav_paths = []
    for wav in wav_files:
        wav = wav.strip().split("\t")[0]  # robust if there are extra TSV columns
        wav_path = Path(wav)

        if not wav_path.is_absolute():
            wav_path = root_dir / wav_path

        wav_paths.append(str(wav_path))

    return wav_paths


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
        start_ends = [_utterance_duration_sec(fn) for fn in fns]

        data_dict = defaultdict(list)
        for fn, spk, text, (start, end) in zip(fns, spks, texts, start_ends):
            data_dict[spk].append([start, end, text])
    
    new_data_dict = merge(data_dict)
    return new_data_dict


def merge(data_dict):
    new_data_dict = defaultdict(str)
    for id_date in tqdm(list(sorted(data_dict))):
        flist = sorted(data_dict[id_date], key=lambda x:x[0])
        print('flist[:5]:', flist[:5])
        start, _, _ = flist[0]
        end = flist[-1][1]
        text = ' '.join([item[2] for item in flist])
        new_data_dict[id_date] = text
    return new_data_dict 


def load_lbl(lbl_path: str):
    """
    LBL format:
        one integer/float label per line

    Mapping:
        label == 0 -> control
        label > 0  -> cognitive_impairment
    """
    labels = []

    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            raw_label = float(line.split()[0])

            if raw_label > 0:
                labels.append("cognitive_impairment")
            elif raw_label == 0:
                labels.append("control")
            else:
                raise ValueError(f"Unexpected negative label: {raw_label}")

    return labels


def convert_to_ms_swift_zs(
    root_dir: str,
    tsv_path: str,
    text_path: str,
    lbl_path: str,
    output_jsonl: str,
    use_transcript: bool = False,
    modality: str = 'A+T',
):
    wav_paths = load_tsv(tsv_path, root_dir)
    text_dict = load_text(tsv_path, text_path)
    labels = load_lbl(lbl_path)

    if len(wav_paths) != len(labels):
        raise ValueError(
            f"Number of wav files and labels do not match: "
            f"{len(wav_paths)} wavs vs {len(labels)} labels"
        )

    system_prompt = (
        "You are a dementia speech classification model. "
        "Classify the input speech into exactly one of the allowed labels. "
        "Output only one label: cognitive_impairment or control."
    )

    if modality == 'A+T':
        user_prompt = (
            "<audio>\nTranscript: {}\n"
            "Allowed labels: cognitive_impairment, control\n\n"
            "Label: "
        )
    elif modality == 'T':
        user_prompt = (
            "Transcript: {}\n"
            "Allowed labels: cognitive_impairment, control\n\n"
            "Label: "
        )
    else:
        user_prompt = (
            "<audio>\n"
            "Allowed labels: cognitive_impairment, control\n\n"
            "Label: "
        )

    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for wav_path, label in zip(wav_paths, labels):
            spk = _speaker_from_path(wav_path)
            text = text_dict[spk] 
            example = {
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt.format(text),
                    },
                ],
                "audios": [wav_path],
            }

            fout.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(labels)} examples to {output_jsonl}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert TSV + LBL dementia classification data to MS-SWIFT GRPO JSONL."
    )
    parser.add_argument("--root_dir", required=True, help="Path to wav root.")
    parser.add_argument("--tsv", required=True, help="Path to TSV file. First line should be root directory.")
    parser.add_argument("--text", required=True, help="Path to text file.")
    parser.add_argument("--lbl", required=True, help="Path to label file. 0=control, >0=cognitive_impairment.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--modality", default="A+T")
    args = parser.parse_args()

    convert_to_ms_swift_zs(
        root_dir=args.root_dir,
        tsv_path=args.tsv,
        text_path=args.text,
        lbl_path=args.lbl,
        output_jsonl=args.output,
        modality=args.modality,
    )


if __name__ == '__main__':
    main()
