"""Which 'continue' prompt makes Krutrim write NEW text instead of repeating the input?

The 64-item test showed the Ultravox-style prompt gives an echo/paraphrase for ~half of the replies, which would
teach the bridge to transcribe again. This runs every template in phase2_data.py's CONTINUE_TEMPLATES (plus the bare
'direct' prompt) on the same transcripts, with the same sampling settings, and reports per template and language:
echo rate, wrong-script rate, finished rate, median length. GPU, offline, ~10-15 min.

  python data/prompt_lab.py --items data/phase2_smoke/items.jsonl --per-lang 16
"""
import argparse
import collections
import json
import os
import random
import re
import subprocess
import time
import unicodedata
from pathlib import Path

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
PROJ = Path(os.environ.get("UVX_HOME", str(Path.home()))) / "indic_ultravox"
KRUTRIM = PROJ / "offline_cache" / "Krutrim-1-instruct"

ap = argparse.ArgumentParser()
ap.add_argument("--items", default=str(PROJ / "data" / "phase2_smoke" / "items.jsonl"))
ap.add_argument("--langs", default="hindi,marathi,bengali,tamil,telugu,malayalam,punjabi,english")
ap.add_argument("--per-lang", type=int, default=16)
ap.add_argument("--max-new-tokens", type=int, default=96)
ap.add_argument("--out", default=str(PROJ / "data" / "prompt_lab"))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

# the templates are read from phase2_data.py itself, so this always tests what generation would use
src = (PROJ / "data" / "phase2_data.py").read_text(encoding="utf-8")
block = re.search(r"^CONTINUE_TEMPLATES = (\{.*?^\})", src, re.S | re.M).group(1)
TEMPLATES = eval(block)  # noqa: S307  (our own file: a dict of string pairs)
TEMPLATES["direct"] = ("", "")
LANGS = eval(re.search(r"^LANGS = (\{.*?^\})", src, re.S | re.M).group(1))  # noqa: S307

try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout.strip().splitlines()
    os.environ["CUDA_VISIBLE_DEVICES"] = max((r.split(",") for r in q), key=lambda r: int(r[1]))[0].strip()
except Exception:  # noqa: BLE001
    pass
import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402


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


def script_share(text, script):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    ok = 0
    for c in letters:
        try:
            ok += unicodedata.name(c).startswith(script)
        except ValueError:
            pass
    return ok / len(letters)


# transcripts: real speech only (Kathbath / LibriSpeech), any task, so every template sees the same texts
items = [json.loads(l) for l in open(args.items, encoding="utf-8")]
by_lang = collections.defaultdict(list)
for it in items:
    if not it["id"].startswith("tts-") and it.get("transcript"):
        by_lang[it["lang"]].append(it["transcript"])
texts = []
for lang in args.langs.split(","):
    pool = sorted(set(by_lang[lang]))
    random.Random(lang).shuffle(pool)
    texts += [(lang, t) for t in pool[: args.per_lang]]
print(f"{len(texts)} transcripts, {len(TEMPLATES)} templates", flush=True)

tok = AutoTokenizer.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
cfg = AutoConfig.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(KRUTRIM, config=cfg, torch_dtype=torch.float16, trust_remote_code=True,
                                             local_files_only=True).to("cuda").eval()

rows = []
for name, (pre, suf) in TEMPLATES.items():
    t0 = time.time()
    torch.manual_seed(0)
    for i in range(0, len(texts), 32):
        batch = texts[i: i + 32]
        prompts = [f"<|USER|> {pre.format(L=LANGS[l][0])}{t}{suf.format(L=LANGS[l][0])}\n<|RESPONSE|>\n" for l, t in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        enc.pop("token_type_ids", None)
        with torch.no_grad():
            out = model.generate(use_cache=True,  # Krutrim generation_config.json sets use_cache=false
                       **enc, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        for (lang, t), ids in zip(batch, out[:, enc.input_ids.shape[1]:].tolist()):
            fin = tok.eos_token_id in ids
            ids = [x for x in (ids[: ids.index(tok.eos_token_id)] if fin else ids) if x != tok.pad_token_id]
            resp = tok.decode(ids, skip_special_tokens=True).strip()
            c = chrf(resp, t)
            rows.append({"template": name, "lang": lang, "input": t, "response": resp, "finished": fin, "n_tokens": len(ids),
                         "chrf_input": c, "echo": c > 60 and len(resp) - len(t) < 0.5 * len(t),
                         "wrong_script": lang != "english" and script_share(resp, LANGS[lang][1]) < 0.5})
    print(f"{name}: {time.time() - t0:.0f}s", flush=True)

with open(OUT / "responses.jsonl", "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def table(key):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["template"], r[key] if key else "ALL")].append(r)
    return groups


lines = [f"{'template':<10}{'lang':<11}{'n':>4}{'echo':>7}{'wrong-script':>14}{'finished':>10}{'median tok':>12}{'chrF-in':>9}"]
for (tpl, lang), rs in sorted(table(None).items()) + sorted(table("lang").items()):
    toks = sorted(r["n_tokens"] for r in rs)
    lines.append(f"{tpl:<10}{lang:<11}{len(rs):>4}{100 * sum(r['echo'] for r in rs) / len(rs):>6.0f}%"
                 f"{100 * sum(r['wrong_script'] for r in rs) / len(rs):>13.0f}%{100 * sum(r['finished'] for r in rs) / len(rs):>9.0f}%"
                 f"{toks[len(toks) // 2]:>12}{sum(r['chrf_input'] for r in rs) / len(rs):>9.1f}")
lines.append("\nexamples (first Hindi and Tamil transcript, every template):")
for lang in ("hindi", "tamil"):
    first = next((t for l, t in texts if l == lang), None)
    for r in rows:
        if r["input"] == first:
            lines.append(f"[{r['template']}/{lang}] {r['response'][:200]}")
txt = "\n".join(lines)
(OUT / "summary.txt").write_text(txt + "\n", encoding="utf-8")
print(txt, flush=True)
