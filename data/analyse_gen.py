"""Echo/paraphrase check on generated Phase 2 responses: does Krutrim continue/answer, or just repeat the text?"""
import collections
import json
import sys
from pathlib import Path


def chrf(hyp, ref, n=6, beta=2.0):
    h, r = "".join(hyp.split()), "".join(ref.split())
    if not h or not r:
        return 0.0
    P, R = [], []
    for k in range(1, n + 1):
        hc = collections.Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = collections.Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        m = sum((hc & rc).values())
        P.append(m / sum(hc.values()))
        R.append(m / sum(rc.values()))
    if not P:
        return 0.0
    p, rr = sum(P) / len(P), sum(R) / len(R)
    return 0.0 if p + rr == 0 else 100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


d = Path(sys.argv[1])
items = {json.loads(l)["id"]: json.loads(l) for l in open(d / "items.jsonl", encoding="utf-8")}
resp = [json.loads(l) for l in open(d / "responses.jsonl", encoding="utf-8")]
stats = collections.defaultdict(list)
for r in resp:
    it = items[r["id"]]
    t = it["transcript"]
    c = chrf(r["response"], t)  # similarity of the reply to the spoken text
    new_len = max(0, len(r["response"]) - len(t))
    echo = c > 60 and new_len < 0.5 * len(t)  # mostly the same text, little new content
    stats[it["task"]].append((echo, r["finished"], r["n_tokens"], c))
for task, v in stats.items():
    print(f"{task:<10} n={len(v):<3} echo/paraphrase={sum(e for e, *_ in v):<3} finished={sum(f for _, f, *_ in v):<3} "
          f"median_tokens={sorted(n for *_, n, _ in v)[len(v) // 2]}")
print()
for r in resp[:64:6]:
    it = items[r["id"]]
    print(f"[{it['lang']}/{it['task']}] chrF-to-input {chrf(r['response'], it['transcript']):.0f} finished={r['finished']}")
    print("   IN :", it["transcript"][:100])
    print("   OUT:", r["response"][:160].replace("\n", " "))
