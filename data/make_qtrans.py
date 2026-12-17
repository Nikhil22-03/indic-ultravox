"""Phase 2d data: data/phase2_v2 plus transcription items made from the spoken-QUESTION audio.

With a transcription prompt and question audio, the Phase 2c bridge sometimes answers the
question instead of writing it down. Here the original question items stay as they are (no
prompt: answer it), and copies of the same audio are added with a transcription prompt whose
target is the exact question text. The model sees both and has to follow the prompt.

  python data/make_qtrans.py --src data/phase2_v2 --dst data/phase2_v3 --blind 0.7 --aware 0.3
"""
import argparse
import collections
import json
import random
import shutil
from pathlib import Path

BLIND = [  # the same three phrasings as data/make_blind.py
    "Repeat the following text, without any explanation: ",
    "Repeat the following text as it is, without any explanation: ",
    "Write down exactly what is said, without any explanation: ",
]
AWARE = "Repeat the following text, which is written in {L}, as it is without any explanation: "

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/phase2_v2")
ap.add_argument("--dst", default="data/phase2_v3")
ap.add_argument("--blind", type=float, default=0.7, help="share of question items copied as transcribe_blind")
ap.add_argument("--aware", type=float, default=0.3, help="share of question items copied as transcribe (language named)")
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()
src, dst = Path(args.src), Path(args.dst)
dst.mkdir(parents=True, exist_ok=False)
rng = random.Random(args.seed)

stats = {}
for name in ("train.jsonl", "val.jsonl"):
    c = collections.Counter()
    with open(src / name, encoding="utf-8") as fi, open(dst / name, "w", encoding="utf-8") as fo:
        for line in fi:
            it = json.loads(line)
            fo.write(line if line.endswith("\n") else line + "\n")
            c[it["task"]] += 1
            if it["task"] != "question":
                continue
            base = {k: v for k, v in it.items() if k not in ("task", "prefix", "suffix", "response", "finished")}
            if rng.random() < args.blind:
                fo.write(json.dumps(base | {"id": it["id"] + "-qtb", "task": "transcribe_blind", "prefix": rng.choice(BLIND),
                                            "suffix": "", "response": it["transcript"], "finished": True},
                                    ensure_ascii=False) + "\n")
                c["+qtrans_blind"] += 1
            if rng.random() < args.aware:
                fo.write(json.dumps(base | {"id": it["id"] + "-qta", "task": "transcribe",
                                            "prefix": AWARE.format(L=it["lang"].capitalize()),
                                            "suffix": "", "response": it["transcript"], "finished": True},
                                    ensure_ascii=False) + "\n")
                c["+qtrans_aware"] += 1
    stats[name] = dict(c)
    print(name, dict(c))
for extra in ("sources.json", "select_args.json", "merge_stats.json", "blind_stats.json"):
    if (src / extra).exists():
        shutil.copy(src / extra, dst / extra)
(dst / "qtrans_stats.json").write_text(json.dumps({"args": vars(args), "counts": stats}, indent=1))
