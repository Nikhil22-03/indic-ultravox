"""Spoken questions in many real-sounding voices with IndicF5 (voice cloning), for Phase 2.

Replaces the single-voice MMS-TTS clips. Each question is spoken in the voice of a real Kathbath
speaker: IndicF5 takes a short reference clip plus its exact transcript (Kathbath gives both) and
speaks new text in that voice. Kathbath clips are phone recordings, so the clones keep some of that
real-world channel, which is the point.

Stages (all offline after setup_indicf5.sh):
  refs       CPU (login node OK). Picks reference speakers/clips from Kathbath train, gender-balanced,
             writes 16 kHz wavs + refs.json.  (~60 speakers x 9 languages, ~80 MB)
  questions  CPU (login node OK). Collects short user prompts per language from the cached Aya dataset
             (+ indic-instruct anudesh for Hindi), filters to clean single-script text, writes questions.jsonl.
  synth      GPU. Speaks every question with a randomly chosen reference voice, checks duration sanity,
             writes 16 kHz wavs + manifest.jsonl (format read by data/phase2_data.py --extra-tts).

  python tts/tts_indicf5.py refs
  python tts/tts_indicf5.py questions --per-lang 1500
  envs/indicf5/bin/python tts/tts_indicf5.py synth [--limit 20]     # needs the indicf5 venv
IndicF5 covers as, bn, gu, hi, kn, ml, mr, or, pa, ta, te: no English (English questions stay MMS).
"""
import argparse
import glob
import io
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
OUT = PROJ / "data" / "tts_indicf5"
AYA = PROJ / "offline_cache" / "CohereForAI___aya_dataset"
ANUDESH_HI = PROJ / "phase2_source_data" / "hin_pairs.json"

# kathbath subset -> (Aya language name(s), Unicode script prefix)
LANGS = {
    "hindi": (["Hindi"], "DEVANAGARI"), "marathi": (["Marathi"], "DEVANAGARI"),
    "bengali": (["Bengali"], "BENGALI"), "gujarati": (["Gujarati"], "GUJARATI"),
    "punjabi": (["Panjabi", "Punjabi"], "GURMUKHI"), "tamil": (["Tamil"], "TAMIL"),
    "telugu": (["Telugu"], "TELUGU"), "kannada": (["Kannada"], "KANNADA"),
    "malayalam": (["Malayalam"], "MALAYALAM"),
}

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["refs", "questions", "synth"])
ap.add_argument("--speakers-per-lang", type=int, default=60)
ap.add_argument("--ref-min-sec", type=float, default=4.0)
ap.add_argument("--ref-max-sec", type=float, default=9.0)
ap.add_argument("--per-lang", type=int, default=1500, help="questions per language")
ap.add_argument("--min-chars", type=int, default=12)
ap.add_argument("--max-chars", type=int, default=200)
ap.add_argument("--val-share", type=float, default=0.05)
ap.add_argument("--limit", type=int, default=0, help="synth: only this many clips (smoke test)")
ap.add_argument("--seed", type=int, default=11)
args = ap.parse_args()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def newest_files(root, name_part):
    files = [Path(f) for f in glob.glob(str(root / "**" / "*.arrow"), recursive=True) if name_part in Path(f).name]
    by_dir = defaultdict(list)
    for f in files:
        by_dir[f.parent].append(f)
    d = max(by_dir, key=lambda p: p.stat().st_mtime)
    return [str(f) for f in sorted(by_dir[d])]


def script_purity(text, script):
    """Share of letters/marks belonging to `script`; Latin letters count against it."""
    chars = [c for c in text if unicodedata.category(c)[0] in "LM"]
    if not chars:
        return 0.0
    ok = 0
    for c in chars:
        try:
            ok += unicodedata.name(c).startswith(script)
        except ValueError:
            pass
    return ok / len(chars)


# ─────────────────────────── refs ───────────────────────────
def stage_refs():
    import numpy as np
    import soundfile as sf
    from datasets import Audio, Dataset, concatenate_datasets
    rng = random.Random(args.seed)
    refs = []
    for lang in LANGS:
        files = newest_files(HF_DATA / "ai4bharat___kathbath" / lang, "train")
        ds = concatenate_datasets([Dataset.from_file(f) for f in files])
        meta = ds.select_columns(["speaker_id", "gender", "duration", "text"])
        spk = meta["speaker_id"]
        gen = meta["gender"]
        dur = meta["duration"]
        by_spk = defaultdict(list)
        for i, (s, d) in enumerate(zip(spk, dur)):
            if args.ref_min_sec <= d <= args.ref_max_sec:
                by_spk[s].append(i)
        # gender-balanced choice of speakers
        by_gender = defaultdict(list)
        for s in by_spk:
            by_gender[gen[by_spk[s][0]]].append(s)
        for g in by_gender:
            rng.shuffle(by_gender[g])
        chosen, gi = [], 0
        gkeys = sorted(by_gender)
        while len(chosen) < args.speakers_per_lang and any(by_gender[g] for g in gkeys):
            g = gkeys[gi % len(gkeys)]
            if by_gender[g]:
                chosen.append(by_gender[g].pop())
            gi += 1
        audio = ds.select_columns(["audio_filepath"]).cast_column("audio_filepath", Audio(decode=False))
        outdir = OUT / "refs" / lang
        outdir.mkdir(parents=True, exist_ok=True)
        for s in chosen:
            row = rng.choice(by_spk[s])
            a = audio[row]["audio_filepath"]
            arr, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32") if a.get("bytes") else sf.read(a["path"], dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                import torch
                import torchaudio.functional as TAF
                arr = TAF.resample(torch.from_numpy(arr), sr, 16000).numpy()
            # IndicF5's reference should end in a little silence; pad 0.3 s
            arr = np.concatenate([arr, np.zeros(int(0.3 * 16000), dtype=np.float32)])
            p = outdir / f"{lang}_spk{s}_{row}.wav"
            sf.write(p, arr, 16000, subtype="PCM_16")
            refs.append({"lang": lang, "speaker_id": s, "gender": gen[row], "row": row,
                         "wav": str(p), "text": re.sub(r"\s+", " ", meta[row]["text"]).strip(), "duration": dur[row]})
        log(f"{lang}: {len(by_spk)} speakers with {args.ref_min_sec}-{args.ref_max_sec}s clips, chose {len(chosen)} "
            f"({dict(Counter(gen[by_spk[s][0]] for s in chosen))})")
    json.dump(refs, open(OUT / "refs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"wrote {len(refs)} reference voices to {OUT / 'refs.json'}")


# ─────────────────────────── questions ───────────────────────────
BAD_START = re.compile(r"^(translate|अनुवाद|summari[sz]e|rewrite)", re.I)


# "Question:" labels that Aya prompts often start with; spoken aloud they are noise, so strip them
LABEL = re.compile(r"^\s*(?:question|q|प्रश्न|प्रश्नः|सवाल|প্রশ্ন|પ્રશ્ન|ਪ੍ਰਸ਼ਨ|ਸਵਾਲ|கேள்வி|ప్రశ్న|ಪ್ರಶ್ನೆ|ചോദ്യം)\s*[:：.-]\s*",
                   re.IGNORECASE)


def clean_prompt(t):
    t = LABEL.sub("", t.strip())
    t = re.sub(r"\?\s*\.\s*$", "?", t)  # "…எழுதுக?." -> "…எழுதுக?"
    if "\n" in t or "http" in t or "```" in t or "|" in t:
        return None
    t = re.sub(r"\s+", " ", t)
    if not (args.min_chars <= len(t) <= args.max_chars):
        return None
    if BAD_START.search(t):
        return None
    return t


def stage_questions():
    from datasets import Dataset, concatenate_datasets
    rng = random.Random(args.seed)
    fs = sorted(glob.glob(str(AYA / "**" / "*train*.arrow"), recursive=True))
    aya = concatenate_datasets([Dataset.from_file(f) for f in fs]).select_columns(["language", "inputs"])
    by_lang = defaultdict(list)
    for lang_name, text in zip(aya["language"], aya["inputs"]):
        by_lang[lang_name].append(text)
    if ANUDESH_HI.exists():
        by_lang["anudesh-hindi"] = [p["prompt"] for p in json.load(open(ANUDESH_HI, encoding="utf-8"))]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, report = [], {}
    for lang, (aya_names, script) in LANGS.items():
        pool = [t for n in aya_names for t in by_lang.get(n, [])]
        if lang == "hindi":
            pool += by_lang.get("anudesh-hindi", [])
        seen, kept = set(), []
        for t in pool:
            c = clean_prompt(t or "")
            if c and c not in seen and script_purity(c, script) >= 0.97:
                seen.add(c)
                kept.append(c)
        rng.shuffle(kept)
        kept = kept[: args.per_lang]
        report[lang] = {"pool": len(pool), "kept": len(kept)}
        for i, q in enumerate(kept):
            rows.append({"qid": f"{lang}-q{i}", "lang": lang, "text": q,
                         "split": "val" if rng.random() < args.val_share else "train"})
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(json.dumps(report, ensure_ascii=False))
    for lang in LANGS:
        ex = [r["text"] for r in rows if r["lang"] == lang][:2]
        log(f"  {lang}: {ex}")
    log(f"wrote {len(rows)} questions")


# ─────────────────────────── synth ───────────────────────────
def stage_synth():
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()
        best = max((r.split(",") for r in q), key=lambda r: int(r[1]))
        os.environ["CUDA_VISIBLE_DEVICES"] = best[0].strip()
        log(f"using GPU {best[0].strip()} ({best[1].strip()} MiB free)")
    except Exception as e:  # noqa: BLE001
        log("nvidia-smi failed:", e)
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as TAF
    from transformers import AutoModel

    refs = json.load(open(OUT / "refs.json", encoding="utf-8"))
    refs_by_lang = defaultdict(list)
    for r in refs:
        refs_by_lang[r["lang"]].append(r)
    qs = [json.loads(l) for l in open(OUT / "questions.jsonl", encoding="utf-8")]
    man_path = OUT / "manifest.jsonl"
    done = set()
    if man_path.exists():
        for l in open(man_path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["qid"])
            except json.JSONDecodeError:
                pass
    todo = [q for q in qs if q["qid"] not in done]
    if args.limit:
        # smoke test: spread over languages
        per = max(1, args.limit // len(LANGS))
        todo = [q for lang in LANGS for q in [x for x in todo if x["lang"] == lang][:per]]
    log(f"{len(done)} done, {len(todo)} to synthesize")
    model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
    # transformers 4.44 renames checkpoint keys ending in gamma/beta to weight/bias while loading (IndicF5 was
    # saved with 4.49, which does not), so the text-encoder GRN and the Vocos layer-scale parameters are left
    # randomly initialised. Load the checkpoint again with plain load_state_dict, which renames nothing.
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    sd = load_file(str(Path(snapshot_download("ai4bharat/IndicF5", local_files_only=True)) / "model.safetensors"))
    res = model.load_state_dict(sd, strict=False)
    log(f"re-loaded {len(sd)} checkpoint tensors; missing {len(res.missing_keys)} {res.missing_keys[:3]}, "
        f"unexpected {len(res.unexpected_keys)} {res.unexpected_keys[:3]}")
    if res.unexpected_keys or any(k.endswith(("gamma", "beta")) for k in res.missing_keys):
        raise SystemExit("IndicF5 checkpoint still does not match the model; not synthesising with random weights")
    if hasattr(model, "to"):
        model = model.to("cuda")
    rng = random.Random(args.seed)
    rejected = Counter()
    t0 = time.time()
    with open(man_path, "a", encoding="utf-8") as fh:
        for n, q in enumerate(todo, 1):
            ref = rng.choice(refs_by_lang[q["lang"]])
            try:
                with torch.inference_mode():
                    audio = model(q["text"], ref_audio_path=ref["wav"], ref_text=ref["text"])
            except Exception as e:  # noqa: BLE001
                rejected["error"] += 1
                log(f"  error on {q['qid']}: {str(e)[:160]}")
                continue
            audio = np.asarray(audio)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            audio = audio.astype(np.float32).reshape(-1)
            if audio.size < 2400:  # empty or <0.1 s: IndicF5 sometimes returns nothing
                rejected["empty"] += 1
                continue
            wav16 = TAF.resample(torch.from_numpy(audio), 24000, 16000).numpy()
            dur = len(wav16) / 16000
            # sanity: speaking rate must be plausible for the text length (catches runaway/empty outputs)
            sec_per_char = dur / max(1, len(q["text"]))
            rms = float(np.sqrt(np.mean(wav16 ** 2))) if len(wav16) else 0.0
            if dur > 20 or not (0.03 <= sec_per_char <= 0.25) or rms < 1e-3:
                rejected["bad_duration_or_silent"] += 1
                continue
            p = OUT / "audio" / q["lang"] / f"{q['qid']}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, np.clip(wav16, -1, 1), 16000, subtype="PCM_16")
            fh.write(json.dumps({"qid": q["qid"], "lang": q["lang"], "split": q["split"], "prompt_text": q["text"],
                                 "audio_path": str(p), "duration": round(dur, 2), "engine": "indicf5",
                                 "ref_speaker": ref["speaker_id"], "ref_gender": ref["gender"]},
                                ensure_ascii=False) + "\n")
            fh.flush()
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                log(f"  {n}/{len(todo)}  {el / n:.2f}s/clip  ETA {(len(todo) - n) * el / n / 60:.0f} min  rejected {dict(rejected)}")
    log(f"synth done; rejected {dict(rejected)}")


{"refs": stage_refs, "questions": stage_questions, "synth": stage_synth}[args.stage]()
