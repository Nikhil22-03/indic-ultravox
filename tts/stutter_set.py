"""Synthetic stuttered-speech test set (IndicF5 voice cloning), for checking how the model handles stuttering.

Every stuttered clip has a FLUENT CONTROL: the same sentence, same voice, no stutter. So the effect of the stutter is
measured directly (stuttered vs control), separately from how hard the sentence or voice is. Each clip records both
transcripts:
  fluent   : what the speaker means          मुझे पानी चाहिए
  verbatim : what was actually said           मु- मु- मुझे पानी चाहिए
Stutter types (one event per clip, mostly near the start of the sentence, where real stutters cluster):
  part_word : first syllable repeated 2-3 times before the word  (मु… मु… मुझे)
  word_rep  : the whole word said 2-3 times                      (मुझे, मुझे, मुझे)
  filler    : interjection before the word                       (अं… मुझे)
  block     : 0.6-1.2 s of silence inside the sentence, before the word (spoken as two segments in the same voice)
Prolongations (सssssूरज) are left out: a text-to-speech model cannot be made to produce them reliably from text.
Sentences: Kathbath *validation* transcripts not in the eval_phase1/eval_phase2 sample (statements, test transcription)
and val-split spoken questions from tts_indicf5 questions.jsonl (test answering). Neither is trained on.

  python tts/stutter_set.py build                              # CPU, login node: picks sentences, writes plan.jsonl
  envs/indicf5/bin/python tts/stutter_set.py synth            # GPU: writes audio + manifest.jsonl
"""
import argparse
import glob
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path(os.environ.get("UVX_HOME", str(Path.home())))
PROJ = HOME / "indic_ultravox"
HF_DATA = HOME / "hf_data"
TTS = PROJ / "data" / "tts_indicf5"
OUT = PROJ / "data" / "stutter_v1"
LANGS = ["hindi", "marathi", "bengali", "gujarati", "punjabi", "tamil", "telugu", "kannada", "malayalam"]
FILLER = {"hindi": "अं", "marathi": "अं", "bengali": "উম", "gujarati": "અં", "punjabi": "ਅੰ", "tamil": "ம்ம்",
          "telugu": "అం", "kannada": "ಅಂ", "malayalam": "ഉം"}
TYPES = ["part_word", "word_rep", "filler", "block"]

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["build", "synth"])
ap.add_argument("--statements", type=int, default=32, help="per language (transcription test)")
ap.add_argument("--questions", type=int, default=20, help="per language (answering test)")
ap.add_argument("--eval-seed", type=int, default=1234, help="eval_phase1/2 seed: their 100 rows are excluded")
ap.add_argument("--seed", type=int, default=5)
args = ap.parse_args()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def first_syllable(word):
    """First akshara: consonant (+ virama + consonant)* + vowel signs/marks; e.g. मुझे -> मु, प्रश्न -> प्र."""
    if not word:
        return ""
    out, i = word[0], 1
    while i < len(word):
        c = word[i]
        cat = unicodedata.category(c)
        if "VIRAMA" in unicodedata.name(c, "") and i + 1 < len(word) and unicodedata.category(word[i + 1]) == "Lo":
            out += c + word[i + 1]
            i += 2
        elif cat in ("Mn", "Mc"):
            out += c
            i += 1
        else:
            break
    return out


def words_of(t):
    return t.split()


def is_word(w):
    core = w.strip(".,?!।॥:;\"'()")
    return len(core) >= 2 and all(unicodedata.category(c)[0] in "LM" for c in core)


def make_event(text, kind, lang, rng):
    """Return (tts_segments, verbatim, info) for one stutter event; tts_segments = list of (text, silence_after_s)."""
    ws = words_of(text)
    cand = [i for i, w in enumerate(ws) if is_word(w)]
    if not cand:
        return None
    first_half = [i for i in cand if i <= len(ws) // 2] or cand
    if kind == "block":
        first_half = [i for i in first_half if i > 0] or [i for i in cand if i > 0]
        if not first_half:
            return None
    i = cand[0] if (kind != "block" and rng.random() < 0.5) else rng.choice(first_half)
    w = ws[i].strip(".,?!।॥:;\"'()")
    pre, post = " ".join(ws[:i]), " ".join(ws[i:])
    n = rng.choice([2, 3])
    if kind == "part_word":
        syl = first_syllable(w)
        if len(syl) >= len(w):  # one-syllable word: a part-word repeat would equal a word repeat
            return None
        spoken = " ".join([pre] + [f"{syl}…"] * n + [post]).strip()
        verbatim = " ".join([pre] + [f"{syl}-"] * n + [post]).strip()
        info = {"word": w, "fragment": syl, "repeats": n}
    elif kind == "word_rep":
        spoken = " ".join([pre] + [f"{w},"] * (n - 1) + [post]).strip()
        verbatim = " ".join([pre] + [w] * (n - 1) + [post]).strip()
        info = {"word": w, "fragment": w, "repeats": n}
    elif kind == "filler":
        f = FILLER[lang]
        spoken = " ".join([pre, f"{f}…", post]).strip()
        verbatim = " ".join([pre, f, post]).strip()
        info = {"word": w, "fragment": f, "repeats": 1}
    else:  # block: speak the two halves separately, silence between
        gap = round(rng.uniform(0.6, 1.2), 2)
        return [(pre, gap), (post, 0.0)], text, {"word": w, "fragment": "", "repeats": 0, "silence_s": gap}
    return [(spoken, 0.0)], verbatim, info


# ─────────────────────────── build ───────────────────────────
def stage_build():
    from datasets import Dataset, concatenate_datasets
    rng = random.Random(args.seed)
    qs = [json.loads(l) for l in open(TTS / "questions.jsonl", encoding="utf-8")]
    plan = []
    for lang in LANGS:
        root = HF_DATA / "ai4bharat___kathbath" / lang
        fs = sorted(glob.glob(str(root / "**" / "*valid*.arrow"), recursive=True))
        newest = max({Path(f).parent for f in fs}, key=lambda p: p.stat().st_mtime)
        ds = concatenate_datasets([Dataset.from_file(f) for f in fs if Path(f).parent == newest])
        excluded = set(random.Random(f"{args.eval_seed}-{lang}").sample(range(len(ds)), min(100, len(ds))))
        texts = ds.select_columns(["text"])["text"]
        pool = [re.sub(r"\s+", " ", t).strip() for i, t in enumerate(texts)
                if i not in excluded and 5 <= len(t.split()) <= 14]
        rng.shuffle(pool)
        qpool = [q["text"] for q in qs if q["lang"] == lang and q["split"] == "val" and 4 <= len(q["text"].split()) <= 16]
        rng.shuffle(qpool)
        made = Counter()
        for kind, src, want in (("statement", pool, args.statements), ("question", qpool, args.questions)):
            k = 0
            for text in src:
                if made[kind] >= want:
                    break
                stype = TYPES[k % len(TYPES)]
                ev = make_event(text, stype, lang, rng)
                if ev is None:
                    continue
                segs, verbatim, info = ev
                sid = f"{lang}-{kind[0]}{made[kind]}"
                common = {"lang": lang, "kind": kind, "fluent": text, "pair": sid}
                plan.append({**common, "id": f"{sid}-{stype}", "stype": stype, "segments": segs,
                             "verbatim": verbatim, **info})
                plan.append({**common, "id": f"{sid}-control", "stype": "control", "segments": [(text, 0.0)],
                             "verbatim": text})
                made[kind] += 1
                k += 1
        log(f"{lang}: {dict(made)} ({len(pool)} statement / {len(qpool)} question candidates)")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "plan.jsonl", "w", encoding="utf-8") as fh:
        for p in plan:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    log(f"wrote {len(plan)} planned clips ({dict(Counter(p['stype'] for p in plan))})")
    for p in plan[:8]:
        log(f"  [{p['stype']}] {p['verbatim']}   | spoken: {' / '.join(s for s, _ in p['segments'])}")


# ─────────────────────────── synth ───────────────────────────
def stage_synth():
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()
        os.environ["CUDA_VISIBLE_DEVICES"] = max((r.split(",") for r in q), key=lambda r: int(r[1]))[0].strip()
    except Exception as e:  # noqa: BLE001
        log("nvidia-smi failed:", e)
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as TAF
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModel

    plan = [json.loads(l) for l in open(OUT / "plan.jsonl", encoding="utf-8")]
    refs = defaultdict(list)
    for r in json.load(open(TTS / "refs.json", encoding="utf-8")):
        refs[r["lang"]].append(r)
    model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
    # same fix as tts_indicf5.py: transformers 4.44 renames gamma/beta keys on load, re-load without renaming
    sd = load_file(str(Path(snapshot_download("ai4bharat/IndicF5", local_files_only=True)) / "model.safetensors"))
    res = model.load_state_dict(sd, strict=False)
    if res.unexpected_keys or any(k.endswith(("gamma", "beta")) for k in res.missing_keys):
        raise SystemExit(f"IndicF5 checkpoint mismatch: {res.unexpected_keys[:3]} {res.missing_keys[:3]}")
    model = model.to("cuda")

    def speak(text, ref):
        with torch.inference_mode():
            a = np.asarray(model(text, ref_audio_path=ref["wav"], ref_text=ref["text"]))
        if a.dtype == np.int16:
            a = a.astype(np.float32) / 32768.0
        a = a.astype(np.float32).reshape(-1)
        if a.size < 2400:
            return None
        return TAF.resample(torch.from_numpy(a), 24000, 16000).numpy()

    rng = random.Random(args.seed)
    voice = {}  # the stuttered clip and its control share one voice
    bad = Counter()
    t0 = time.time()
    rows = []
    for n, p in enumerate(plan, 1):
        ref = voice.setdefault(p["pair"], rng.choice(refs[p["lang"]]))
        parts = []
        for text, gap in p["segments"]:
            w = speak(text, ref) if text else np.zeros(0, dtype=np.float32)
            if w is None:
                parts = None
                break
            parts += [w, np.zeros(int(gap * 16000), dtype=np.float32)]
        if parts is None:
            bad["empty"] += 1
            continue
        wav = np.concatenate(parts)
        dur = len(wav) / 16000
        if dur > 25 or float(np.sqrt(np.mean(wav ** 2))) < 1e-3:
            bad["bad_duration_or_silent"] += 1
            continue
        path = OUT / "audio" / p["lang"] / f"{p['id']}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.clip(wav, -1, 1), 16000, subtype="PCM_16")
        rows.append({k: v for k, v in p.items() if k != "segments"} |
                    {"audio_path": str(path), "duration": round(dur, 2), "ref_speaker": ref["speaker_id"]})
        if n % 50 == 0:
            log(f"  {n}/{len(plan)}  {(time.time() - t0) / n:.2f}s/clip  rejected {dict(bad)}")
    # keep only complete pairs (a stuttered clip without its control cannot be compared)
    ok_pairs = {p for p, c in Counter(r["pair"] for r in rows).items() if c == 2}
    rows = [r for r in rows if r["pair"] in ok_pairs]
    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"done: {len(rows)} clips in {len(ok_pairs)} pairs; rejected {dict(bad)}; {(time.time() - t0) / 60:.1f} min")


{"build": stage_build, "synth": stage_synth}[args.stage]()
