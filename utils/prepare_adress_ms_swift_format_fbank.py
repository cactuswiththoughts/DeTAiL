#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchaudio
import torchaudio.functional as F
from torchaudio.transforms import MelSpectrogram
from tqdm import tqdm


SR = 16000
FRAME_SIZE = 320
LOG_OFFSET = 1e-5


def _utterance_duration_sec(fn: str):
    parts = Path(fn).stem.split("_")
    if len(parts) >= 3:
        return float(parts[-2]) / 16000.0, float(parts[-1]) / 16000.0


def _speaker_from_path(fn: str) -> str:
    return Path(fn).name.split("_")[0]


def save_plot(tensor, savepath):
    """Save mel spectrogram as image (same style as hierber_xeus_cosyvoice/utils/utils.py)."""
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(12, 3))
    im = ax.imshow(tensor, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    fig.canvas.draw()
    plt.savefig(savepath)
    plt.close()


class MelFbankConverter:
    def __init__(self, data_statistics: str | None = None):
        self.sr = SR
        self.frame_size = FRAME_SIZE
        self.mel_transform = MelSpectrogram(
            sample_rate=self.sr,
            n_fft=1280,
            win_length=1280,
            hop_length=self.frame_size,
            f_min=0,
            f_max=8000,
            n_mels=80,
            window_fn=torch.hann_window,
        )
        self.mel_mean = None
        self.mel_std = None
        if data_statistics is not None:
            with open(data_statistics, "r", encoding="utf-8") as f:
                stats = json.load(f)
            self.mel_mean = stats["mel_mean"]
            self.mel_std = stats["mel_std"]

    def wav_to_mel(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """Return log-mel of shape (n_mels, T)."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if sr != self.sr:
            wav = F.resample(wav, sr, self.sr)
        mel = self.mel_transform(wav)  # (1, n_mels, T)
        mel = torch.log(mel + LOG_OFFSET).squeeze(0).t()  # (T, n_mels)
        if self.mel_mean is not None and self.mel_std is not None:
            mel = (mel - self.mel_mean) / (self.mel_std + 1e-8)
        return mel.permute(1, 0)  # (n_mels, T)


def load_tsv(tsv_path: str, root_dir: Path):
    with open(tsv_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]

    if len(lines) < 2:
        raise ValueError(
            f"{tsv_path} should contain a root directory header and at least one wav filename."
        )

    wav_paths = []
    for wav in lines[1:]:
        wav = wav.strip().split("\t")[0]
        wav_path = Path(wav)
        if not wav_path.is_absolute():
            wav_path = root_dir / wav_path
        wav_paths.append(wav_path)

    return wav_paths


def load_text(tsv_path: str, text_path: str):
    fns = []
    with open(tsv_path, 'r') as f:
        wav_fns = f.read().strip().split('\n')
        _ = wav_fns.pop(0)

    texts = []
    with open(text_path, "r", encoding="utf-8") as f:
        lines = f.read().strip().split("\n")

        for wav_fn, line in zip(wav_fns, lines):
            text = line.strip().split("\t")[-1]
            texts.append(text)
            fns.append(wav_fn)

        spks = [_speaker_from_path(fn) for fn in fns]
        start_ends = [_utterance_duration_sec(fn) for fn in fns]

        data_dict = defaultdict(list)
        for fn, spk, text, (start, end) in zip(fns, spks, texts, start_ends):
            data_dict[spk].append([start, end, text])

    return merge(data_dict)


def merge(data_dict):
    new_data_dict = defaultdict(str)
    for id_date in tqdm(list(sorted(data_dict)), desc="merge transcripts"):
        flist = sorted(data_dict[id_date], key=lambda x: x[0])
        text = " ".join([item[2] for item in flist])
        new_data_dict[id_date] = text
    return new_data_dict


def load_lbl(lbl_path: str):
    labels = []
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_label = float(line.split()[0])
            if raw_label == 0:
                labels.append("control")
            elif raw_label == 1:
                labels.append("alzheimers_disease")
            elif raw_label == 2:
                labels.append("non_ad_cognitive_impairment")
            else:
                raise ValueError(f"Unexpected label: {raw_label}")
    return labels


def wav_to_fbank_image(
    wav_path: Path,
    fbank_path: Path,
    converter: MelFbankConverter,
    skip_existing: bool = False,
) -> Path:
    fbank_path.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and fbank_path.exists():
        return fbank_path

    wav, sr = torchaudio.load(str(wav_path))
    wav = wav[0]
    mel = converter.wav_to_mel(wav, sr)
    save_plot(mel.detach().cpu(), str(fbank_path))
    return fbank_path


def fbank_path_for_wav(wav_path: Path, fbank_dir: Path) -> Path:
    return fbank_dir / f"{wav_path.stem}.png"


def convert_to_ms_swift_grpo_fbank(
    root_dir: str,
    tsv_path: str,
    text_path: str,
    lbl_path: str,
    fbank_dir: str,
    output_jsonl: str,
    data_statistics: str | None = None,
    skip_existing: bool = False,
):
    root = Path(root_dir)
    fbank_root = Path(fbank_dir)
    print(fbank_root, flush=True)
    fbank_root.mkdir(parents=True, exist_ok=True)

    wav_paths = load_tsv(tsv_path, root)
    text_dict = load_text(tsv_path, text_path)
    labels = load_lbl(lbl_path)

    if len(wav_paths) != len(labels):
        raise ValueError(
            f"Number of wav files and labels do not match: "
            f"{len(wav_paths)} wavs vs {len(labels)} labels"
        )

    converter = MelFbankConverter(data_statistics=data_statistics)

    system_prompt = (
        "You are a dementia speech classification model. "
        "Classify the input speech into exactly one of the allowed labels. "
        "Output only one label: alzheimers_disease or control."
    )

    user_prompt = (
        "<image>\nTranscript: {}\n"
        "Allowed labels: alzheimers_disease, control\n\n"
        "Output exactly in this format:\n"
        "<think>one concise sentence explaining the relevant evidence</think>\n"
        "<answer>alzheimers_disease, control</answer>"
    )

    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for wav_path, label in tqdm(
            zip(wav_paths, labels),
            total=len(labels),
            desc="convert wav to fbank",
        ):
            if not wav_path.exists():
                raise FileNotFoundError(f"Wav file not found: {wav_path}")

            fbank_path = fbank_path_for_wav(wav_path, fbank_root)
            wav_to_fbank_image(
                wav_path,
                fbank_path,
                converter,
                skip_existing=skip_existing,
            )

            spk = _speaker_from_path(str(wav_path))
            text = text_dict[spk]
            example = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt.format(text)},
                ],
                "images": [str(fbank_path)],
                "solution": label,
            }
            fout.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(labels)} examples to {output_jsonl}")
    print(f"Fbank images saved under {fbank_root}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert TSV + LBL dementia classification data to MS-SWIFT GRPO JSONL "
            "with mel-spectrogram fbank images."
        )
    )
    parser.add_argument("--root_dir", required=True, help="Path to wav root.")
    parser.add_argument("--tsv", required=True, help="Path to TSV file.")
    parser.add_argument("--text", required=True, help="Path to text file.")
    parser.add_argument("--lbl", required=True, help="Path to label file.")
    parser.add_argument(
        "--fbank_dir",
        required=True,
        help="Directory to save mel-spectrogram PNG images.",
    )
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument(
        "--data_statistics",
        default=None,
        help="Optional JSON file with mel_mean and mel_std for normalization.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip fbank PNG generation if the output image already exists.",
    )

    args = parser.parse_args()

    convert_to_ms_swift_grpo_fbank(
        root_dir=args.root_dir,
        tsv_path=args.tsv,
        text_path=args.text,
        lbl_path=args.lbl,
        fbank_dir=args.fbank_dir,
        output_jsonl=args.output,
        data_statistics=args.data_statistics,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
