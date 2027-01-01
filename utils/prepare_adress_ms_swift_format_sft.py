#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def lbl_to_str(line: str):
    line = line.strip()
    if not line:
        return None
    v = float(line.split()[0])
    if v == 0:
        return "control"
    if v == 1:
        return "alzheimers_disease"
    if v == 2:
        return "non_ad_cognitive_impairment"
    raise ValueError(f"Unexpected label value: {v}")

parser = argparse.ArgumentParser()
parser.add_argument("--fold_dir", type=str, required=True)
parser.add_argument("--zs_path", default="{}_2class_zs.jsonl")
parser.add_argument("--out_path", default="{}_2class_sft.jsonl")
args = parser.parse_args()

fold = Path(args.fold_dir)
for split in ["train", "test"]:
    zs_path = fold / args.zs_path.format(split)
    lbl_path = fold / f"{split}.label"
    out_path = fold / args.out_path.format(split)
    labels = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        s = lbl_to_str(line)
        if s is None:
            continue
        labels.append(s)

    lines = [ln for ln in zs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(labels) != len(lines):
        raise SystemExit(f"label count {len(labels)} != jsonl rows {len(lines)}")

    with out_path.open("w", encoding="utf-8") as fout:
        for lbl, ln in zip(labels, lines):
            ex = json.loads(ln)
            ex.setdefault("messages", []).append({"role": "assistant", "content": lbl})
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path} ({len(lines)} examples)")
