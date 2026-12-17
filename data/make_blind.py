"""Phase 2c data: copy data/phase2_v1 and switch half of the transcribe items to a
language-blind prompt (task "transcribe_blind"; target = the exact transcript).

  python data/make_blind.py --src data/phase2_v1 --dst data/phase2_v2 --frac 0.5
"""
import argparse, collections, json, random, shutil
from pathlib import Path

BLIND = [
    "Repeat the following text, without any explanation: ",          # the eval's blind prompt
    "Repeat the following text as it is, without any explanation: ",
    "Write down exactly what is said, without any explanation: ",
]

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/phase2_v1")
ap.add_argument("--dst", default="data/phase2_v2")
ap.add_argument("--frac", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=11)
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
            if it["task"] == "transcribe":
                assert it["response"] == it["transcript"], it["id"]
                if rng.random() < args.frac:
                    it["task"] = "transcribe_blind"
                    it["prefix"] = rng.choice(BLIND)
                    it["suffix"] = ""
                    it["finished"] = True
            c[it["task"]] += 1
            fo.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats[name] = dict(c)
    print(name, dict(c))
for extra in ("sources.json", "select_args.json", "merge_stats.json"):
    if (src / extra).exists():
        shutil.copy(src / extra, dst / extra)
(dst / "blind_stats.json").write_text(json.dumps({"args": vars(args), "prompts": BLIND, "counts": stats}, indent=1))
