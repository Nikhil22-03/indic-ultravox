"""Phase 2 data for Indic Ultravox, following the Ultravox recipe (frozen LLM, KL distillation).

Every item pairs an audio clip with a USER message in which the audio stands in for some text:

    teacher sees:  <|USER|> {prefix}{transcript}{suffix}\n<|RESPONSE|>\n{response}</s>
    student sees:  <|USER|> {prefix}[AUDIO EMBEDDINGS]{suffix}\n<|RESPONSE|>\n{response}</s>

and training pushes the student's next-token distribution over {response} towards the teacher's.
{response} is written by Krutrim itself from the text (as Ultravox does with Llama-3 and Shuka does
with Llama3), except for transcription items, where the response is the transcript.

Tasks:
  transcribe  "Repeat the following text, which is written in {L}, as it is without any explanation: " + audio
  continue    "Continue the following text, which is written in {L}, using less than 50 words: " + audio
  direct      the audio alone is the whole user message (the actual goal: audio as the prompt)
  question    a spoken question (Phase 2 TTS clips) alone as the user message

Audio is NOT copied: items point at rows of the arrow files in ~/hf_data (opened with
Dataset.from_file, never load_dataset, so no cache copy is made) or at the TTS wav paths.

Stages:
  select    CPU only, safe on the login node. Samples clips, assigns tasks, writes items.jsonl.
  generate  GPU, offline. Krutrim writes {response} for continue/direct/question items,
            batched, resumable; writes responses.jsonl.
  merge     CPU. Joins the two, applies quality filters, writes train.jsonl / val.jsonl + stats.

  python phase2_data.py select   --out data/phase2_v1
  python phase2_data.py generate --out data/phase2_v1 [--limit 64]
  python phase2_data.py merge    --out data/phase2_v1
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

HOME = Path(os.environ.get("UVX_HOME", str(Path.home())))
PROJ = HOME / "indic_ultravox"
HF_DATA = HOME / "hf_data"
KRUTRIM = PROJ / "offline_cache" / "Krutrim-1-instruct"
TTS_MANIFEST = PROJ / "phase2_synthetic_data" / "phase2_manifest.json"
MMS_VOCAB = {"hin": PROJ / "offline_cache" / "models--facebook--mms-tts-hin",
             "eng": PROJ / "offline_cache" / "models--facebook--mms-tts-eng"}

# Kathbath subset -> (display name, Unicode script name used for the response-language check)
LANGS = {
    "hindi": ("Hindi", "DEVANAGARI"), "marathi": ("Marathi", "DEVANAGARI"), "bengali": ("Bengali", "BENGALI"),
    "gujarati": ("Gujarati", "GUJARATI"), "punjabi": ("Punjabi", "GURMUKHI"), "tamil": ("Tamil", "TAMIL"),
    "telugu": ("Telugu", "TELUGU"), "kannada": ("Kannada", "KANNADA"), "malayalam": ("Malayalam", "MALAYALAM"),
    "english": ("English", "LATIN"),
}
CONTINUE_TEMPLATES = {  # (prefix, suffix) around the spoken text; compared with data/prompt_lab.py
    "ultravox": ("Continue the following text, which is written in {L}, using less than 50 words: ", ""),
    "next": ("Here is the beginning of a {L} text: \"", "\"\nWrite the next two or three sentences in {L}. Do not repeat the beginning."),
    "story": ("{L} text: ", "\n\nWhat comes next? Continue in {L} with new sentences only, under 50 words."),
    "respond": ("", "\n\nRespond to the above in {L}."),
}
TEMPLATES = {
    "transcribe": ("Repeat the following text, which is written in {L}, as it is without any explanation: ", ""),
    "continue": None,  # set from --continue-template below
    "direct": ("", ""),
    "question": ("", ""),
}
EVAL_SEED = 1234        # eval_phase1.py samples Kathbath/LibriSpeech *validation* rows with this seed
EVAL_PER_LANG = 100     # those rows are excluded from our val split so the two never overlap

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["select", "generate", "merge"])
ap.add_argument("--out", default=str(PROJ / "data" / "phase2_v1"))
ap.add_argument("--per-lang", type=int, default=8000, help="training clips per language (9 Kathbath + English)")
ap.add_argument("--val-per-lang", type=int, default=150)
ap.add_argument("--mix", default="transcribe=0.3,continue=0.4,direct=0.3", help="task shares for real-speech clips")
ap.add_argument("--max-sec", type=float, default=20.0)
ap.add_argument("--min-sec", type=float, default=1.0)
ap.add_argument("--tts-max-unspeakable", type=float, default=0.02,
                help="drop TTS questions whose text has more than this share of characters MMS cannot speak")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--extra-tts", nargs="*", default=[str(PROJ / "data" / "tts_indicf5" / "manifest.jsonl")],
                help="manifest.jsonl files from tts/tts_indicf5.py (voice-cloned questions); missing files are skipped")
ap.add_argument("--no-mms", action="store_true", help="leave out the old single-voice MMS-TTS questions")
# generate
ap.add_argument("--batch-size", type=int, default=48)
ap.add_argument("--max-new-tokens", type=int, default=96, help="cut-off replies are kept (no </s> in training)")
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top-p", type=float, default=0.9)
ap.add_argument("--limit", type=int, default=0, help="generate only this many items (smoke test)")
ap.add_argument("--continue-template", choices=list(CONTINUE_TEMPLATES), default="next",
                help="next: lowest echo + wrong-script rate in data/prompt_lab.py (14 Dec); ultravox echoed 43%%")
ap.add_argument("--echo-chrf", type=float, default=60.0, help="merge: drop replies this similar to the input that add little")
args = ap.parse_args()
OUT = Path(args.out)
TEMPLATES["continue"] = CONTINUE_TEMPLATES[args.continue_template]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def newest_files(root, name_part):
    files = [Path(f) for f in glob.glob(str(root / "**" / "*.arrow"), recursive=True) if name_part in Path(f).name]
    if not files:
        raise FileNotFoundError(f"no *{name_part}*.arrow under {root}")
    by_dir = defaultdict(list)
    for f in files:
        by_dir[f.parent].append(f)
    d = max(by_dir, key=lambda p: p.stat().st_mtime)
    return [str(f) for f in sorted(by_dir[d])]


def source_files(lang, split):
    if lang == "english":
        part = {"train": "train.", "valid": "validation"}[split]  # train.100 + train.360 (clean)
        return newest_files(HF_DATA / "openslr___librispeech_asr", part)
    return newest_files(HF_DATA / "ai4bharat___kathbath" / lang, split)


def asr_text(text, lang):
    t = re.sub(r"\s+", " ", text).strip()
    if lang == "english":  # LibriSpeech is upper-case without punctuation; give the teacher normal casing
        t = t.lower()
        t = t[:1].upper() + t[1:]
        t = re.sub(r"\bi\b", "I", t)
    return t


def script_share(text, script):
    """Share of letters in `text` that belong to `script` (e.g. DEVANAGARI); digits/punctuation ignored."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    hit = 0
    for c in letters:
        try:
            hit += unicodedata.name(c).startswith(script)
        except ValueError:
            pass
    return hit / len(letters)


def chat_prompt(user_text):
    # Krutrim-1-instruct's own template (see the notebook's sanity-check cell); no BOS (tokenizer adds none)
    return f"<|USER|> {user_text}\n<|RESPONSE|>\n"


# ─────────────────────────────── select ───────────────────────────────
def durations(ds, lang, rows):
    if "duration" in ds.column_names:
        col = ds.select(rows).select_columns(["duration"])["duration"]
        return [float(x) for x in col]
    # LibriSpeech: no duration column; read the header of each sampled clip's encoded bytes
    import io
    import soundfile as sf
    from datasets import Audio
    sub = ds.select(rows).select_columns(["audio"]).cast_column("audio", Audio(decode=False))
    out = []
    for a in sub["audio"]:
        try:
            out.append(sf.info(io.BytesIO(a["bytes"])).duration if a.get("bytes") else sf.info(a["path"]).duration)
        except Exception:  # noqa: BLE001
            out.append(-1.0)
    return out


def stage_select():
    from datasets import Dataset, concatenate_datasets
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mix = {k: float(v) for k, v in (x.split("=") for x in args.mix.split(","))}
    assert abs(sum(mix.values()) - 1) < 1e-6 and set(mix) <= {"transcribe", "continue", "direct"}, mix
    sources, items = {}, []
    for lang, (L, _) in LANGS.items():
        for split, n_want in (("train", args.per_lang), ("valid", args.val_per_lang)):
            files = source_files(lang, split)
            key = f"{lang}-{split}"
            sources[key] = files
            ds = concatenate_datasets([Dataset.from_file(f) for f in files])
            pool = list(range(len(ds)))
            if split == "valid":  # keep eval_phase1.py's rows out of our val split
                held = set(random.Random(f"{EVAL_SEED}-{lang}").sample(range(len(ds)), min(EVAL_PER_LANG, len(ds))))
                pool = [i for i in pool if i not in held]
            # oversample, then drop clips outside [min_sec, max_sec]
            cand = sorted(rng.sample(pool, min(len(pool), int(n_want * 1.3) + 50)))
            durs = durations(ds, lang, cand)
            texts = ds.select(cand).select_columns(["text"])["text"]
            spk = ds.select(cand).select_columns(["speaker_id"])["speaker_id"] if "speaker_id" in ds.column_names else [None] * len(cand)
            kept = [(r, d, t, s) for r, d, t, s in zip(cand, durs, texts, spk)
                    if args.min_sec <= d <= args.max_sec and t and t.strip()]
            rng.shuffle(kept)
            kept = kept[:n_want]
            tasks = list(mix)
            for r, d, t, s in kept:
                task = rng.choices(tasks, weights=[mix[x] for x in tasks])[0]
                pre, suf = TEMPLATES[task]
                items.append({
                    "id": f"{key}-{r}", "split": "val" if split == "valid" else "train", "lang": lang, "task": task,
                    "audio": {"src": key, "row": r}, "duration": round(d, 2), "speaker_id": s,
                    "transcript": asr_text(t, lang), "prefix": pre.format(L=L), "suffix": suf.format(L=L),
                })
            log(f"{key}: {len(ds)} rows, {len(kept)} kept ({Counter(x['task'] for x in items if x['audio']['src'] == key)})")
    # spoken questions from the Phase 2 MMS-TTS clips, minus prompts TTS could not actually speak
    tts = [] if args.no_mms else json.load(open(TTS_MANIFEST, encoding="utf-8"))
    dropped = Counter()
    for x in tts:
        lang = {"hin": "hindi", "eng": "english"}[x["language"]]
        vocab_files = glob.glob(str(MMS_VOCAB[x["language"]] / "snapshots" / "*" / "vocab.json"))
        vocab = set(json.load(open(vocab_files[0], encoding="utf-8")))
        q = re.sub(r"\s+", " ", x["prompt_text"]).strip()
        # only letters, vowel signs and digits matter; punctuation is not voiced anyway
        chars = [c for c in q.lower() if unicodedata.category(c)[0] in "LMN"]
        bad = sum(c not in vocab for c in chars) / max(1, len(chars))
        if bad > args.tts_max_unspeakable:
            dropped["unspeakable"] += 1
            continue
        if len(q) > 250:
            dropped["too_long_for_tts"] += 1
            continue
        if not os.path.exists(x["audio_path"]):
            dropped["missing_wav"] += 1
            continue
        items.append({
            "id": "tts-" + Path(x["audio_path"]).stem, "split": "val" if rng.random() < 0.05 else "train",
            "lang": lang, "task": "question", "audio": {"wav": x["audio_path"]}, "duration": None, "speaker_id": "mms",
            "transcript": q, "prefix": "", "suffix": "",
        })
    log(f"MMS tts questions: {sum(1 for i in items if i['task'] == 'question')} kept, dropped {dict(dropped)}")
    for mpath in args.extra_tts:
        if not os.path.exists(mpath):
            log(f"extra tts manifest not found, skipped: {mpath}")
            continue
        n0 = len(items)
        for l in open(mpath, encoding="utf-8"):
            x = json.loads(l)
            if not os.path.exists(x["audio_path"]):
                continue
            items.append({
                "id": f"{x.get('engine', 'tts')}-{x['qid']}", "split": x.get("split", "train"), "lang": x["lang"],
                "task": "question", "audio": {"wav": x["audio_path"]}, "duration": x.get("duration"),
                "speaker_id": f"{x.get('engine', 'tts')}:{x.get('ref_speaker')}",
                "transcript": re.sub(r"\s+", " ", x["prompt_text"]).strip(), "prefix": "", "suffix": "",
            })
        log(f"{mpath}: {len(items) - n0} voice-cloned questions added")
    with open(OUT / "items.jsonl", "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump(sources, open(OUT / "sources.json", "w"), indent=1)
    json.dump(vars(args), open(OUT / "select_args.json", "w"), indent=1)
    c = Counter((i["split"], i["task"]) for i in items)
    log(f"wrote {len(items)} items: {dict(sorted(c.items()))}")
    log(f"to generate: {sum(1 for i in items if i['task'] != 'transcribe')}")


# ─────────────────────────────── generate ───────────────────────────────
def stage_generate():
    import subprocess
    try:  # shared node, GPUs not isolated by PBS: take the one with the most free memory
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()
        best = max((r.split(",") for r in q), key=lambda r: int(r[1]))
        os.environ["CUDA_VISIBLE_DEVICES"] = best[0].strip()
        log(f"using GPU {best[0].strip()} ({best[1].strip()} MiB free)")
    except Exception as e:  # noqa: BLE001
        log("nvidia-smi failed:", e)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    items = [json.loads(l) for l in open(OUT / "items.jsonl", encoding="utf-8")]
    todo = [i for i in items if i["task"] != "transcribe"]
    done_path = OUT / "responses.jsonl"
    done = set()
    if done_path.exists():
        for l in open(done_path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except json.JSONDecodeError:
                pass  # a line cut off by a killed job; that item is simply redone
    todo = [i for i in todo if i["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    log(f"{len(done)} already generated, {len(todo)} to go")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(KRUTRIM, config=cfg, torch_dtype=torch.float16,
                                                 trust_remote_code=True, local_files_only=True).to("cuda").eval()
    log(f"Krutrim loaded, {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    def prompt_of(it):
        return chat_prompt(it["prefix"] + it["transcript"] + it["suffix"])

    # sort by prompt length so each batch pads little; fixed sampling seed for reproducibility
    todo.sort(key=lambda it: len(tok(prompt_of(it)).input_ids))
    torch.manual_seed(args.seed)
    t0, n = time.time(), 0
    bs = args.batch_size
    with open(done_path, "a", encoding="utf-8") as fh:
        i = 0
        while i < len(todo):
            batch = todo[i: i + bs]
            enc = tok([prompt_of(it) for it in batch], return_tensors="pt", padding=True).to("cuda")
            enc.pop("token_type_ids", None)
            try:
                with torch.no_grad():
                    out = model.generate(use_cache=True,  # Krutrim generation_config.json sets use_cache=false
                       **enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                         temperature=args.temperature, top_p=args.top_p,
                                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                log(f"OOM: batch size -> {bs}")
                continue
            new = out[:, enc.input_ids.shape[1]:]
            for it, ids in zip(batch, new):
                ids = ids.tolist()
                finished = tok.eos_token_id in ids
                if finished:
                    ids = ids[: ids.index(tok.eos_token_id)]
                ids = [t for t in ids if t != tok.pad_token_id]
                fh.write(json.dumps({"id": it["id"], "response": tok.decode(ids, skip_special_tokens=True).strip(),
                                     "finished": finished, "n_tokens": len(ids)}, ensure_ascii=False) + "\n")
            fh.flush()
            i += len(batch)
            n += len(batch)
            if (i // len(batch)) % 20 == 0 or i >= len(todo):
                el = time.time() - t0
                log(f"  {n}/{len(todo)}  {n / el:.2f} items/s  ETA {(len(todo) - n) / max(n / el, 1e-9) / 60:.0f} min  bs={bs}")
    log("generate done")


# ─────────────────────────────── merge ───────────────────────────────
def chrf(hyp, ref, n=6, beta=2.0):
    h, r = "".join(hyp.split()), "".join(ref.split())
    if not h or not r:
        return 0.0
    P, R = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        m = sum((hc & rc).values())
        P.append(m / sum(hc.values()))
        R.append(m / sum(rc.values()))
    if not P:
        return 0.0
    p, rr = sum(P) / len(P), sum(R) / len(R)
    return 0.0 if p + rr == 0 else 100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


def stage_merge():
    items = [json.loads(l) for l in open(OUT / "items.jsonl", encoding="utf-8")]
    resp = {}
    if (OUT / "responses.jsonl").exists():
        for l in open(OUT / "responses.jsonl", encoding="utf-8"):
            try:
                r = json.loads(l)
                resp[r["id"]] = r
            except json.JSONDecodeError:
                pass
    stats, drop = Counter(), Counter()
    outs = {"train": [], "val": []}
    for it in items:
        if it["task"] == "transcribe":
            it["response"] = it["transcript"]
        else:
            r = resp.get(it["id"])
            if r is None:
                drop["not_generated"] += 1
                continue
            if not r["response"]:
                drop["empty"] += 1
                continue
            # the reply should be in the language that was spoken (Krutrim sometimes switches to English)
            if it["lang"] != "english" and script_share(r["response"], LANGS[it["lang"]][1]) < 0.5:
                drop[f"wrong_script_{it['task']}"] += 1
                continue
            # a reply that is mostly the input again teaches the bridge to transcribe: drop it
            new_chars = len(r["response"]) - len(it["transcript"])
            if chrf(r["response"], it["transcript"]) > args.echo_chrf and new_chars < 0.5 * len(it["transcript"]):
                drop[f"echo_{it['task']}"] += 1
                continue
            it["response"] = r["response"]
            it["finished"] = r["finished"]  # cut-off replies are kept; training adds </s> only if finished
        it.setdefault("finished", True)  # transcription targets are complete
        outs[it["split"]].append(it)
        stats[(it["split"], it["task"])] += 1
    for split, rows in outs.items():
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for it in rows:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    report = {"kept": {f"{a}/{b}": v for (a, b), v in sorted(stats.items())}, "dropped": dict(drop),
              "per_lang_train": dict(Counter(i["lang"] for i in outs["train"]))}
    json.dump(report, open(OUT / "merge_stats.json", "w"), indent=1)
    log(json.dumps(report, indent=1))
    ex = [i for i in outs["train"] if i["task"] in ("continue", "direct", "question")]
    random.Random(0).shuffle(ex)
    for it in ex[:6]:
        log(f"[{it['lang']}/{it['task']}] USER: {it['prefix']}{it['transcript'][:120]}")
        log(f"   RESPONSE: {it['response'][:200]}")


{"select": stage_select, "generate": stage_generate, "merge": stage_merge}[args.stage]()
