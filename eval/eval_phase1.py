"""Phase 1 bridge evaluation: free-running vs teacher-forced WER/CER, real speech vs MMS-TTS speech.

Runs fully offline on the GPU node. Reads Kathbath (9 languages) and LibriSpeech validation
arrow files from ~/hf_data in place (Dataset.from_file: no cache copy), plus a sample of the
Phase 2 MMS-TTS clips. Writes per-utterance rows to samples.jsonl as it goes and a summary at the end.

  python eval_phase1.py --out eval/out_YYYYMMDD           # full run
  python eval_phase1.py --data-only --per-lang 2          # login-node check: data loading only, no models
"""
import argparse
import glob
import importlib
import io
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

HOME = Path(os.environ.get("UVX_HOME", str(Path.home())))
PROJ = HOME / "indic_ultravox"
HF_DATA = HOME / "hf_data"
KRUTRIM = PROJ / "offline_cache" / "Krutrim-1-instruct"
CONFORMER_DIR = PROJ / "indic_conformer_extracted"
BRIDGE = PROJ / "indic_ultravox_bridge_krutrim.pt"
TTS_MANIFEST = PROJ / "phase2_synthetic_data" / "phase2_manifest.json"
MMS_VOCAB = {
    "hin": PROJ / "offline_cache" / "models--facebook--mms-tts-hin",
    "eng": PROJ / "offline_cache" / "models--facebook--mms-tts-eng",
}
KATHBATH_LANGS = ["hindi", "bengali", "marathi", "telugu", "tamil", "gujarati", "kannada", "malayalam", "punjabi"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(PROJ / "eval" / "out"))
ap.add_argument("--per-lang", type=int, default=100, help="utterances per real-speech language")
ap.add_argument("--tts-per-lang", type=int, default=100, help="MMS-TTS clips per language (hin, eng)")
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--extra-manifest", help="jsonl with audio_path, prompt_text, lang (e.g. data/tts_indicf5/manifest.jsonl); "
                "evaluated as sets f5-<lang>")
ap.add_argument("--data-only", action="store_true", help="load and decode the samples, no models (login-node check)")
args = ap.parse_args()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── GPU choice: the node is shared and PBS does not isolate GPUs, so take the one with most free memory ──
if not args.data_only:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total,name", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()
        rows = [[x.strip() for x in r.split(",")] for r in q]
        for r in rows:
            log(f"GPU {r[0]} {r[3]}: {r[1]} MiB free of {r[2]}")
        best = max(rows, key=lambda r: int(r[1]))
        os.environ["CUDA_VISIBLE_DEVICES"] = best[0]
        log(f"using GPU {best[0]} ({best[1]} MiB free)")
        if int(best[1]) < 22000:
            log("WARNING: under ~22 GB free; Krutrim fp16 + encoder may not fit")
    except Exception as e:  # noqa: BLE001
        log("nvidia-smi failed:", e)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

random.seed(args.seed)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


# ── data ──
def to_16k_mono(arr, sr):
    x = torch.as_tensor(np.asarray(arr), dtype=torch.float32)
    if x.ndim > 1:
        x = x.mean(dim=-1) if x.shape[-1] <= 2 else x.mean(dim=0)
    if sr != 16000:
        import torchaudio.functional as TAF
        x = TAF.resample(x, orig_freq=sr, new_freq=16000)
    return x


def decode_audio(a):
    if isinstance(a, dict) and a.get("array") is not None:
        return to_16k_mono(a["array"], a.get("sampling_rate", 16000))
    if isinstance(a, dict) and a.get("bytes"):
        arr, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        return to_16k_mono(arr, sr)
    if isinstance(a, dict) and a.get("path") and os.path.exists(a["path"]):
        arr, sr = sf.read(a["path"], dtype="float32")
        return to_16k_mono(arr, sr)
    raise ValueError(f"cannot decode audio entry of type {type(a)}")


def newest_files(root, name_part):
    files = [Path(f) for f in glob.glob(str(root / "**" / "*.arrow"), recursive=True) if name_part in Path(f).name]
    if not files:
        raise FileNotFoundError(f"no *{name_part}*.arrow under {root}")
    by_dir = {}
    for f in files:
        by_dir.setdefault(f.parent, []).append(f)
    d = max(by_dir, key=lambda p: p.stat().st_mtime)
    return sorted(by_dir[d])


def sample_arrow(files, n, tag):
    from datasets import Dataset, concatenate_datasets
    ds = concatenate_datasets([Dataset.from_file(str(f)) for f in files])
    idx = sorted(random.Random(f"{args.seed}-{tag}").sample(range(len(ds)), min(n, len(ds))))
    acol = "audio_filepath" if "audio_filepath" in ds.column_names else "audio"
    items = []
    for i in idx:
        row = ds[i]
        items.append({"set": "real", "lang": tag, "id": f"{tag}-{i}", "ref": row["text"].strip(),
                      "wav": decode_audio(row[acol])})
    log(f"{tag}: {len(ds)} validation rows, sampled {len(items)}")
    return items


def mms_vocab(lang):
    fs = glob.glob(str(MMS_VOCAB[lang] / "snapshots" / "*" / "vocab.json"))
    return set(json.load(open(fs[0], encoding="utf-8"))) if fs else None


def unspeakable_share(text, vocab):
    chars = [c for c in text.lower() if not c.isspace()]
    return sum(c not in vocab for c in chars) / max(1, len(chars)) if vocab else float("nan")


def sample_tts(n):
    m = json.load(open(TTS_MANIFEST, encoding="utf-8"))
    items = []
    for lang in ("hin", "eng"):
        vocab = mms_vocab(lang)
        pool = [x for x in m if x["language"] == lang and os.path.exists(x["audio_path"])]
        for x in random.Random(f"{args.seed}-tts-{lang}").sample(pool, min(n, len(pool))):
            arr, sr = sf.read(x["audio_path"], dtype="float32")
            share = unspeakable_share(x["prompt_text"], vocab)
            items.append({"set": "tts", "lang": f"tts-{lang}", "id": Path(x["audio_path"]).stem,
                          "ref": x["prompt_text"].strip(), "wav": to_16k_mono(arr, sr),
                          "unspeakable_share": share})
        log(f"tts-{lang}: {len(pool)} clips in manifest, sampled {sum(1 for i in items if i['lang'] == f'tts-{lang}')}")
    return items


log("loading samples...")
samples = []
if args.per_lang > 0:
    for lang in KATHBATH_LANGS:
        samples += sample_arrow(newest_files(HF_DATA / "ai4bharat___kathbath" / lang, "valid"), args.per_lang, lang)
    samples += sample_arrow(newest_files(HF_DATA / "openslr___librispeech_asr", "validation"), args.per_lang, "english")
if args.tts_per_lang > 0:
    samples += sample_tts(args.tts_per_lang)
if args.extra_manifest:
    for l in open(args.extra_manifest, encoding="utf-8"):
        x = json.loads(l)
        p = Path(x["audio_path"]) if Path(x["audio_path"]).is_absolute() else PROJ / x["audio_path"]
        arr, sr = sf.read(p, dtype="float32")
        samples.append({"set": "f5", "lang": f"f5-{x['lang']}", "id": p.stem, "ref": x["prompt_text"].strip(),
                        "wav": to_16k_mono(arr, sr)})
    log(f"extra manifest: {sum(s['set'] == 'f5' for s in samples)} clips")
log(f"total samples: {len(samples)}; audio seconds: {sum(s['wav'].shape[0] for s in samples) / 16000:.0f}")

if args.data_only:
    for s in samples[:: max(1, len(samples) // 6)]:
        log(f"  {s['lang']:<10} {s['wav'].shape[0] / 16000:5.1f}s  ref={s['ref'][:70]!r}")
    log("data-only check OK")
    sys.exit(0)

device = torch.device("cuda:0")

# ── IndicConformer encoder + preprocessor (same construction as the notebook, no re-extraction) ──
import huggingface_hub  # noqa: E402
if not hasattr(huggingface_hub, "ModelFilter"):
    huggingface_hub.ModelFilter = type("ModelFilter", (), {})
if not hasattr(huggingface_hub, "HfFolder"):
    huggingface_hub.HfFolder = type("HfFolder", (), {})
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

log("loading IndicConformer...")
cfg = yaml.safe_load(open(next(CONFORMER_DIR.glob("*.yaml"))))
mcfg = cfg.get("model", cfg)


def build(c):
    mod, cls = c["_target_"].rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls).from_config_dict(OmegaConf.create(c))


encoder = build(mcfg["encoder"])
preproc = build(mcfg["preprocessor"])
sd = torch.load(next(CONFORMER_DIR.glob("*.ckpt")), map_location="cpu")
sd = sd.get("state_dict", sd)
enc_sd = {k.replace("encoder.", ""): v for k, v in sd.items() if k.startswith("encoder.")}
res = encoder.load_state_dict(enc_sd, strict=False)
log(f"encoder weights: {len(enc_sd)} tensors, missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)}")
if res.missing_keys:
    log("  first missing:", res.missing_keys[:5])
encoder.to(device).float().eval()
preproc.to(device).float().eval()
del sd, enc_sd


# ── bridge (identical to the notebook's UltravoxBridge) ──
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps))


class SwiGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x


class UltravoxBridge(nn.Module):
    def __init__(self, in_dim=1024, llm_dim=4608, stack_factor=2):
        super().__init__()
        self.stack_factor = stack_factor
        hidden = llm_dim * 4
        self.pre_norm = nn.LayerNorm(in_dim * stack_factor)
        self.proj_1 = nn.Linear(in_dim * stack_factor, hidden, bias=False)
        self.act = SwiGLU()
        self.mid_norm = RMSNorm(hidden // 2)
        self.proj_2 = nn.Linear(hidden // 2, llm_dim, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        r = t % self.stack_factor
        if r:
            x = F.pad(x, (0, 0, 0, self.stack_factor - r))
            t += self.stack_factor - r
        x = x.view(b, t // self.stack_factor, d * self.stack_factor)
        return self.proj_2(self.mid_norm(self.act(self.proj_1(self.pre_norm(x)))))


bridge = UltravoxBridge()
bridge.load_state_dict(torch.load(BRIDGE, map_location="cpu", weights_only=True), strict=True)
bridge.to(device).float().eval()
log("bridge loaded:", BRIDGE.name)

# ── Krutrim ──
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

log("loading Krutrim-1-instruct...")
tok = AutoTokenizer.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
kcfg = AutoConfig.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
llm = AutoModelForCausalLM.from_pretrained(KRUTRIM, config=kcfg, torch_dtype=torch.float16,
                                           trust_remote_code=True, local_files_only=True).to(device).eval()
for p in llm.parameters():
    p.requires_grad = False
embed = llm.get_input_embeddings()
log(f"Krutrim loaded; GPU memory allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB")


@torch.no_grad()
def audio_embeds(wav):
    sig = wav.unsqueeze(0).to(device)
    ln = torch.tensor([wav.shape[0]], device=device)
    with torch.autocast("cuda", enabled=False):
        ps, pl = preproc(input_signal=sig, length=ln)
        out = encoder(audio_signal=ps, length=pl)
        st = out[0] if isinstance(out, tuple) else out
        if st.shape[1] == 1024:
            st = st.transpose(1, 2)
        return bridge(st).to(torch.float16)


@torch.no_grad()
def run_one(s):
    a = audio_embeds(s["wav"])
    # Phase 1 training format: [audio] + tokenizer(transcript + eos). Krutrim's tokenizer adds NO BOS,
    # so training scored ids[1:] and the first transcript token was never a target.
    ids = tok(s["ref"] + tok.eos_token, return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
    # teacher-forced, exactly as the notebook's Cell 7.7 measured it: prediction and reference both from ids[1:]
    logits = llm(inputs_embeds=torch.cat([a, embed(ids)], dim=1)).logits
    A = a.shape[1]
    pred = logits[0, A:-1].argmax(-1)
    tgt = ids[0, 1:]
    eos_pos = (tgt == tok.eos_token_id).nonzero()
    end = int(eos_pos[0]) if len(eos_pos) else len(tgt)
    hyp_tf = tok.decode(pred[:end], skip_special_tokens=True).strip()
    ref_tf = tok.decode(tgt[:end], skip_special_tokens=True).strip()
    # free-running greedy decode from [audio] + <s>, as the notebook's working inference cell (Cell 10) does
    prefix = torch.tensor([[tok.bos_token_id]], device=device)
    inp = torch.cat([a, embed(prefix)], dim=1)
    gen = llm.generate(use_cache=True,  # Krutrim generation_config.json sets use_cache=false
                       inputs_embeds=inp, attention_mask=torch.ones(inp.shape[:2], dtype=torch.long, device=device),
                       max_new_tokens=min(256, 2 * ids.shape[1] + 16), do_sample=False,
                       eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    hyp_free = tok.decode(gen[0], skip_special_tokens=True).strip()
    return hyp_tf, ref_tf, hyp_free, int(gen.shape[1])


import jiwer  # noqa: E402

base = [jiwer.ToLowerCase(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.RemovePunctuation()]
wer_tf = jiwer.Compose(base + [jiwer.ReduceToListOfListOfWords()])
cer_tf = jiwer.Compose(base + [jiwer.ReduceToListOfListOfChars()])


def rates(refs, hyps):
    pairs = [(r, h if h.strip() else "<empty>") for r, h in zip(refs, hyps) if r.strip()]
    if not pairs:
        return float("nan"), float("nan")
    R, H = zip(*pairs)
    w = jiwer.process_words(list(R), list(H), reference_transform=wer_tf, hypothesis_transform=wer_tf).wer
    c = jiwer.process_characters(list(R), list(H), reference_transform=cer_tf, hypothesis_transform=cer_tf).cer
    return w, c


log(f"evaluating {len(samples)} utterances...")
rows = []
t0 = time.time()
with open(OUT / "samples.jsonl", "w", encoding="utf-8") as fh:
    for i, s in enumerate(samples):
        try:
            hyp_tf, ref_tf, hyp_free, ntok = run_one(s)
            err = None
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            hyp_tf = ref_tf = hyp_free = ""
            ntok, err = 0, f"OOM: {e}"[:200]
        row = {k: v for k, v in s.items() if k != "wav"}
        row.update(audio_sec=round(s["wav"].shape[0] / 16000, 2), ref_tf=ref_tf, hyp_tf=hyp_tf, hyp_free=hyp_free, gen_tokens=ntok, error=err)
        rows.append(row)
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            log(f"  {i + 1}/{len(samples)} done, {el / (i + 1):.2f}s/utt, ETA {(len(samples) - i - 1) * el / (i + 1) / 60:.0f} min")

# ── summary ──
groups = {}
for r in rows:
    groups.setdefault(r["lang"], []).append(r)
    if r["set"] == "tts" and r.get("unspeakable_share", 1) <= 0.10:
        groups.setdefault(r["lang"] + "-clean", []).append(r)
summary = {}
for g, rs in groups.items():
    ok = [r for r in rs if not r["error"]]
    wt, ct = rates([r["ref_tf"] for r in ok], [r["hyp_tf"] for r in ok])
    wf, cf = rates([r["ref"] for r in ok], [r["hyp_free"] for r in ok])
    summary[g] = {"n": len(ok), "errors": len(rs) - len(ok), "wer_teacher_forced": wt, "cer_teacher_forced": ct,
                  "wer_free": wf, "cer_free": cf, "empty_free": sum(1 for r in ok if not r["hyp_free"])}
json.dump({"bridge": str(BRIDGE), "seed": args.seed, "per_lang": args.per_lang, "summary": summary},
          open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

lines = [f"{'set':<14}{'n':>5}{'WER-tf':>9}{'CER-tf':>9}{'WER-free':>10}{'CER-free':>10}{'empty':>7}"]
for g in sorted(summary, key=lambda g: (g.startswith("tts"), g)):
    s = summary[g]
    lines.append(f"{g:<14}{s['n']:>5}{100 * s['wer_teacher_forced']:>8.1f}%{100 * s['cer_teacher_forced']:>8.1f}%"
                 f"{100 * s['wer_free']:>9.1f}%{100 * s['cer_free']:>9.1f}%{s['empty_free']:>7}")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines), flush=True)
log(f"done in {(time.time() - t0) / 60:.1f} min; outputs in {OUT}")
