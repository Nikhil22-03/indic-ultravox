"""Phase 2 evaluation: does the model ANSWER spoken input (not transcribe it), keep transcription,
and reply in the right language/script? Compares any number of bridges with one Krutrim load.

Parts (prompts identical to train/phase2_train.py: <|USER|> {prefix}[audio]{suffix}\n<|RESPONSE|>\n):
  A. transcription, language-aware  "Repeat the following text, which is written in {L}, as it is ...": WER/CER + script match
  B. transcription, language-blind  "Repeat the following text, without any explanation:": tests language ID from audio alone
  C. spoken questions / direct audio  (held-out val.jsonl items: task question + direct):
       - script match of the reply (same language as the speech?)
       - chrF(student reply, teacher reply): teacher = same frozen Krutrim reading the TEXT, greedy
       - echo rate: reply is mostly a copy of the question (chrF to question > chrF to teacher reply and > 50)
       - judge: Krutrim asked "does this answer respond to the question?"; P(yes), also for the teacher reply as a reference
  D. the 16 fixed spoken prompts from the notebook (inference_test_audio/test_*.wav), printed side by side
  F. (--qtrans) transcription prompts on the spoken-question audio: WER against the question text, and the
     share of clips the model ANSWERED instead of transcribing (chrF to the question < 50)
  E. stuttered speech (data/stutter_v1, tts/stutter_set.py), each clip paired with a fluent control in the same voice:
       statements -> transcription: WER vs the fluent text and vs the verbatim text, WER of the fluent control,
                     and whether the stutter is kept (मु- मु- मुझे), dropped (मुझे) or the word is lost
       questions  -> answering: chrF to the teacher's reply to the fluent text, stuttered vs control
     --only-stutter runs just E (e.g. on the Phase 1 bridge before Phase 2 finishes)
  --cascade evaluates the classic pipeline instead of a bridge, on the same items: IndicConformer's own CTC head
     (greedy, told the true language) writes a transcript; transcription prompts return that transcript as is, and
     every other prompt sends Krutrim the transcript as TEXT in the audio's place. English items are skipped
     (IndicConformer has no English head).

  python eval/eval_phase2.py --bridges indic_ultravox_bridge_krutrim.pt runs/p2_v1/best_bridge.pt --data data/phase2_v1
"""
import argparse
import collections
import io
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
os.environ["TOKENIZERS_PARALLELISM"] = "false"

HOME = Path(os.environ.get("UVX_HOME", str(Path.home())))
PROJ = HOME / "indic_ultravox"
HF_DATA = HOME / "hf_data"
KRUTRIM = PROJ / "offline_cache" / "Krutrim-1-instruct"
CONFORMER_DIR = PROJ / "indic_conformer_extracted"

LANGS = {  # name -> (display, script)
    "hindi": ("Hindi", "DEVANAGARI"), "marathi": ("Marathi", "DEVANAGARI"), "bengali": ("Bengali", "BENGALI"),
    "gujarati": ("Gujarati", "GUJARATI"), "punjabi": ("Punjabi", "GURMUKHI"), "tamil": ("Tamil", "TAMIL"),
    "telugu": ("Telugu", "TELUGU"), "kannada": ("Kannada", "KANNADA"), "malayalam": ("Malayalam", "MALAYALAM"),
    "english": ("English", "LATIN"),
}
AWARE = "Repeat the following text, which is written in {L}, as it is without any explanation: "
BLIND = "Repeat the following text, without any explanation: "
DEMO = [  # the notebook's Cell 12 test prompts (MMS-TTS audio in inference_test_audio/test_{i}.wav)
    ("english", "What is the capital of France?"), ("english", "Who wrote Romeo and Juliet?"),
    ("english", "What is the largest planet in our solar system?"), ("english", "Tell me a fun fact about the moon."),
    ("english", "Give me some tips for staying focused while studying."), ("english", "What's a good way to relax after a long day?"),
    ("english", "Can you recommend a good movie to watch tonight?"), ("english", "How do I make a cup of tea?"),
    ("hindi", "भारत की राजधानी क्या है?"), ("hindi", "सूरज हमारी पृथ्वी से कितनी दूर है?"),
    ("hindi", "महात्मा गांधी का जन्म कब हुआ था?"), ("hindi", "आज मौसम कैसा है?"),
    ("hindi", "मुझे एक अच्छी किताब सुझाओ।"), ("hindi", "खुश रहने के कुछ तरीके बताओ।"),
    ("hindi", "चाय कैसे बनाते हैं?"), ("hindi", "आज रात के लिए कोई अच्छी फिल्म बताओ।"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--bridges", nargs="*", default=[], help="bridge state_dict files (relative to ~/indic_ultravox ok)")
ap.add_argument("--cascade", action="store_true", help="evaluate the ASR -> text -> Krutrim pipeline instead of a bridge")
ap.add_argument("--data", default=str(PROJ / "data" / "phase2_v1"), help="phase2_data.py output dir (val.jsonl, sources.json)")
ap.add_argument("--blind-prompt", default=None, help="override the language-blind prompt (e.g. a phrasing unseen in training)")
ap.add_argument("--out", default=str(PROJ / "eval" / ("phase2_" + time.strftime("%Y%m%d_%H%M"))))
ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
ap.add_argument("--asr-per-lang", type=int, default=50)
ap.add_argument("--blind-per-lang", type=int, default=30)
ap.add_argument("--qa-per-lang", type=int, default=40, help="spoken question items per language")
ap.add_argument("--direct-per-lang", type=int, default=15, help="real-speech 'direct' items per language")
ap.add_argument("--max-new", type=int, default=128)
ap.add_argument("--no-judge", action="store_true")
ap.add_argument("--stutter", default=str(PROJ / "data" / "stutter_v1" / "manifest.jsonl"), help="part E manifest (skipped if missing)")
ap.add_argument("--only-stutter", action="store_true", help="run only part E")
ap.add_argument("--only-asr", action="store_true", help="run only parts A + B")
ap.add_argument("--qtrans", action="store_true", help="add part F: transcription prompts on the spoken-question audio")
ap.add_argument("--only-qtrans", action="store_true", help="run only part F")
ap.add_argument("--asr-teacher", action="store_true", help="also record the teacher's greedy reply to each A/B prompt as TEXT")
ap.add_argument("--rep-penalty", type=float, default=1.1, help="generation repetition_penalty (training samples use 1.0)")
ap.add_argument("--seed", type=int, default=1234, help="same validation rows as eval_phase1.py")
args = ap.parse_args()
if not args.bridges and not args.cascade:
    ap.error("give --bridges and/or --cascade")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(args.data)


def log(*a):
    msg = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "eval.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout.strip().splitlines()
    best = max((r.split(",") for r in q), key=lambda r: int(r[1]))
    os.environ["CUDA_VISIBLE_DEVICES"] = best[0].strip()
    log(f"using GPU {best[0].strip()} ({best[1].strip()} MiB free)")
except Exception as e:  # noqa: BLE001
    log("nvidia-smi failed:", e)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

device = torch.device("cuda:0")
LLM_DTYPE = torch.bfloat16 if args.dtype == "bf16" else torch.float16


# ─────────────────────────── text metrics ───────────────────────────
def main_script(t):
    c = collections.Counter()
    for ch in t:
        if ch.isalpha():
            try:
                c[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    return c.most_common(1)[0][0] if c else "NONE"


def chrf(hyp, ref, n=6, beta=2.0):
    """chrF (character n-grams 1..6, whitespace removed, beta=2), 0-100, as sacrebleu's default chrF."""
    h, r = "".join(hyp.split()), "".join(ref.split())
    if not h or not r:
        return 0.0
    precs, recs = [], []
    for k in range(1, n + 1):
        hc = collections.Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = collections.Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        m = sum((hc & rc).values())
        precs.append(m / sum(hc.values()))
        recs.append(m / sum(rc.values()))
    if not precs:
        return 0.0
    p, rr = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + rr == 0 else 100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


import jiwer  # noqa: E402

_base = [jiwer.ToLowerCase(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.RemovePunctuation()]
W_TR = jiwer.Compose(_base + [jiwer.ReduceToListOfListOfWords()])
C_TR = jiwer.Compose(_base + [jiwer.ReduceToListOfListOfChars()])


def wer_cer(refs, hyps):
    pairs = [(r, h if h.strip() else "<empty>") for r, h in zip(refs, hyps) if r.strip()]
    if not pairs:
        return float("nan"), float("nan")
    R, H = map(list, zip(*pairs))
    return (jiwer.process_words(R, H, reference_transform=W_TR, hypothesis_transform=W_TR).wer,
            jiwer.process_characters(R, H, reference_transform=C_TR, hypothesis_transform=C_TR).cer)


# ─────────────────────────── audio ───────────────────────────
def to_16k_mono(arr, sr):
    x = torch.as_tensor(np.asarray(arr), dtype=torch.float32)
    if x.ndim > 1:
        x = x.mean(dim=-1) if x.shape[-1] <= 2 else x.mean(dim=0)
    if sr != 16000:
        import torchaudio.functional as TAF
        x = TAF.resample(x, orig_freq=sr, new_freq=16000)
    return x


def decode(a):
    if isinstance(a, dict) and a.get("array") is not None:
        return to_16k_mono(a["array"], a.get("sampling_rate", 16000))
    arr, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    return to_16k_mono(arr, sr)


_arrow = {}


def arrow(files):
    key = tuple(files)
    if key not in _arrow:
        from datasets import Dataset, concatenate_datasets
        _arrow[key] = concatenate_datasets([Dataset.from_file(f) for f in files])
    return _arrow[key]


def newest_files(root, name_part):
    import glob
    fs = [Path(f) for f in glob.glob(str(root / "**" / "*.arrow"), recursive=True) if name_part in Path(f).name]
    by_dir = collections.defaultdict(list)
    for f in fs:
        by_dir[f.parent].append(f)
    d = max(by_dir, key=lambda p: p.stat().st_mtime)
    return [str(f) for f in sorted(by_dir[d])]


def asr_items():
    items = []
    for lang in LANGS:
        files = newest_files(HF_DATA / "openslr___librispeech_asr", "validation") if lang == "english" \
            else newest_files(HF_DATA / "ai4bharat___kathbath" / lang, "valid")
        ds = arrow(files)
        rows = sorted(random.Random(f"{args.seed}-{lang}").sample(range(len(ds)), min(100, len(ds))))[: args.asr_per_lang]
        col = "audio_filepath" if "audio_filepath" in ds.column_names else "audio"
        for r in rows:
            row = ds[r]
            items.append({"id": f"{lang}-{r}", "lang": lang, "ref": row["text"].strip(), "wav": decode(row[col])})
    return items


def qa_items():
    """Held-out spoken questions and real-speech 'direct' items from the Phase 2 val split."""
    if not (DATA / "val.jsonl").exists():
        log(f"no {DATA / 'val.jsonl'}: skipping part C")
        return []
    sources = json.load(open(DATA / "sources.json"))
    val = [json.loads(l) for l in open(DATA / "val.jsonl", encoding="utf-8")]
    random.Random(0).shuffle(val)
    cap = collections.Counter()
    out = []
    for it in val:
        if it["task"] not in ("question", "direct"):
            continue
        limit = args.qa_per_lang if it["task"] == "question" else args.direct_per_lang
        key = (it["task"], it["lang"])
        if cap[key] >= limit:
            continue
        a = it["audio"]
        if "wav" in a:
            arr, sr = sf.read(a["wav"], dtype="float32")
            wav = to_16k_mono(arr, sr)
        else:
            ds = arrow(sources[a["src"]])
            col = "audio_filepath" if "audio_filepath" in ds.column_names else "audio"
            wav = decode(ds[a["row"]][col])
        src = "mms" if it["id"].startswith("tts-") else ("indicf5" if it["id"].startswith("indicf5-") else "real")
        out.append({"id": it["id"], "lang": it["lang"], "task": it["task"], "source": src,
                    "text": it["transcript"], "wav": wav[: 20 * 16000]})
        cap[key] += 1
    return out


def demo_items():
    out = []
    for i, (lang, text) in enumerate(DEMO):
        p = PROJ / "inference_test_audio" / f"test_{i}.wav"
        if p.exists():
            arr, sr = sf.read(p, dtype="float32")
            out.append({"id": f"demo-{i}", "lang": lang, "task": "question", "source": "mms-demo", "text": text,
                        "wav": to_16k_mono(arr, sr)})
    return out


def stutter_items():
    p = Path(args.stutter)
    if not p.exists():
        log(f"no {p}: skipping part E")
        return []
    out = []
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        arr, sr = sf.read(x["audio_path"], dtype="float32")
        out.append({**x, "wav": to_16k_mono(arr, sr)})
    return out


log("loading evaluation audio...")
QTRANS = args.qtrans or args.only_qtrans
ASR = [] if (args.only_stutter or args.only_qtrans) else asr_items()
QA = [] if (args.only_stutter or args.only_asr) else qa_items()
DEMO_ITEMS = [] if (args.only_stutter or args.only_asr or args.only_qtrans) else demo_items()
STUT = [] if (args.only_asr or args.only_qtrans) else stutter_items()
if args.cascade:  # IndicConformer has no English head: same items otherwise
    ASR = [x for x in ASR if x["lang"] != "english"]
    QA = [x for x in QA if x["lang"] != "english"]
    DEMO_ITEMS = [x for x in DEMO_ITEMS if x["lang"] != "english"]
    STUT = [x for x in STUT if x["lang"] != "english"]
    log("cascade: English items dropped")
if args.blind_prompt:
    BLIND = args.blind_prompt
    log(f"blind prompt overridden: {BLIND!r}")
log(f"stutter clips {len(STUT)} {dict(collections.Counter(x['stype'] for x in STUT))}")
log(f"ASR items {len(ASR)}, QA items {len(QA)} {dict(collections.Counter((x['task'], x['source']) for x in QA))}, demo {len(DEMO_ITEMS)}")

# ─────────────────────────── models ───────────────────────────
import huggingface_hub  # noqa: E402
if not hasattr(huggingface_hub, "ModelFilter"):
    huggingface_hub.ModelFilter = type("ModelFilter", (), {})
if not hasattr(huggingface_hub, "HfFolder"):
    huggingface_hub.HfFolder = type("HfFolder", (), {})
import importlib  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

cfg = yaml.safe_load(open(next(CONFORMER_DIR.glob("*.yaml"))))
mcfg = cfg.get("model", cfg)


def build(c):
    mod, cls = c["_target_"].rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls).from_config_dict(OmegaConf.create(c))


encoder, preproc = build(mcfg["encoder"]), build(mcfg["preprocessor"])
sd = torch.load(next(CONFORMER_DIR.glob("*.ckpt")), map_location="cpu")
sd = sd.get("state_dict", sd)
encoder.load_state_dict({k.replace("encoder.", ""): v for k, v in sd.items() if k.startswith("encoder.")}, strict=False)
if args.cascade:
    # IndicConformer's CTC head: one conv over 22 languages x 256 tokens + one shared blank (index 5632)
    CTC_W = sd["ctc_decoder.decoder_layers.0.weight"].to(device).float()
    CTC_B = sd["ctc_decoder.decoder_layers.0.bias"].to(device).float()
del sd
for m in (encoder, preproc):
    m.to(device).float().eval()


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


bridge = UltravoxBridge().to(device).float().eval()

if args.cascade:
    import sentencepiece as spm
    LANG_CODE = {"hindi": "hi", "marathi": "mr", "bengali": "bn", "gujarati": "gu", "punjabi": "pa", "tamil": "ta",
                 "telugu": "te", "kannada": "kn", "malayalam": "ml"}
    CTC_LANGS = list(mcfg["tokenizer"]["langs"])  # the order of the 256-token blocks in the CTC head
    SPM = {code: spm.SentencePieceProcessor(model_file=str(CONFORMER_DIR / mcfg["tokenizer"]["langs"][code]["model_path"].replace("nemo:", "")))
           for code in LANG_CODE.values()}
    WAV_LANG = {id(x["wav"]): x["lang"] for x in ASR + QA + DEMO_ITEMS + STUT}
    _asr_cache = {}

    @torch.no_grad()
    def asr_text(wav):
        """Greedy CTC transcript from IndicConformer itself, decoded with the clip's true language."""
        key = id(wav)
        if key not in _asr_cache:
            code = LANG_CODE[WAV_LANG[key]]
            off = 256 * CTC_LANGS.index(code)
            sig = wav.unsqueeze(0).to(device)
            with torch.autocast("cuda", enabled=False):
                ps, pl = preproc(input_signal=sig, length=torch.tensor([wav.shape[0]], device=device))
                out = encoder(audio_signal=ps, length=pl)
                st = out[0] if isinstance(out, tuple) else out  # (1, 1024, T)
                if st.shape[1] != 1024:
                    st = st.transpose(1, 2)
                logits = F.conv1d(st.float(), CTC_W, CTC_B)[0].T  # (T, 5633)
            best = torch.cat([logits[:, off:off + 256], logits[:, 5632:5633]], dim=1).argmax(-1).tolist()
            ids, prev = [], None
            for t in best:  # collapse repeats, drop the blank (index 256 here)
                if t != prev and t != 256:
                    ids.append(t)
                prev = t
            _asr_cache[key] = SPM[code].decode(ids).strip()
        return _asr_cache[key]
tok = AutoTokenizer.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
EOS = tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS
kcfg = AutoConfig.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
llm = AutoModelForCausalLM.from_pretrained(KRUTRIM, config=kcfg, torch_dtype=LLM_DTYPE, trust_remote_code=True,
                                           local_files_only=True).to(device).eval()
embed = llm.get_input_embeddings()
log(f"models loaded ({args.dtype}); GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")


def ids_of(text):
    return tok(text, add_special_tokens=False).input_ids if text else []


def T(ids):
    return torch.tensor(ids, dtype=torch.long, device=device)


@torch.no_grad()
def audio_emb(wav):
    sig = wav.unsqueeze(0).to(device)
    ln = torch.tensor([wav.shape[0]], device=device)
    with torch.autocast("cuda", enabled=False):
        ps, pl = preproc(input_signal=sig, length=ln)
        out = encoder(audio_signal=ps, length=pl)
        st = out[0] if isinstance(out, tuple) else out
        if st.shape[1] == 1024:
            st = st.transpose(1, 2)
        return bridge(st.float())[0]


@torch.no_grad()
def gen_from_embeds(x, max_new):
    x = x.unsqueeze(0).to(LLM_DTYPE)
    out = llm.generate(use_cache=True,  # Krutrim generation_config.json sets use_cache=false
                       inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=device),
                       max_new_tokens=max_new, do_sample=False, repetition_penalty=args.rep_penalty,
                       eos_token_id=EOS, pad_token_id=PAD)
    return tok.decode(out[0], skip_special_tokens=True).strip()


def student(wav, prefix="", suffix="", max_new=None):
    """Exactly the training layout: <|USER|> {prefix}[audio]{suffix}\n<|RESPONSE|>\n"""
    if CASCADE_NOW:
        text = asr_text(wav)
        if prefix == BLIND or prefix.startswith("Repeat the following text, which is written in"):
            return text  # a pipeline's transcription is the ASR output itself
        return teacher(prefix + text + suffix, max_new)
    x = torch.cat([embed(T(ids_of("<|USER|> " + prefix))).float(), audio_emb(wav),
                   embed(T(ids_of(suffix + "\n<|RESPONSE|>\n"))).float()], dim=0)
    return gen_from_embeds(x, max_new or args.max_new)


def teacher(text, max_new=None):
    x = embed(T(ids_of("<|USER|> " + text + "\n<|RESPONSE|>\n"))).float()
    return gen_from_embeds(x, max_new or args.max_new)


YES, NO = ids_of("Yes")[0], ids_of("No")[0]


@torch.no_grad()
def judge(question, answer):
    """P(Yes) that `answer` responds to `question` (rather than repeating it or being off-topic)."""
    p = ("<|USER|> Here is a question and a reply.\n\nQuestion: " + question + "\n\nReply: " + answer[:600] +
         "\n\nDoes the reply actually respond to the question, instead of repeating the question or "
         "saying something unrelated? Answer only Yes or No.\n<|RESPONSE|>\n")
    logits = llm(input_ids=T(ids_of(p)).unsqueeze(0), use_cache=False).logits[0, -1].float()
    two = torch.softmax(logits[[YES, NO]], dim=0)
    return two[0].item()


# teacher replies (bridge-independent): compute once
log("teacher replies for QA + demo items...")
for it in ([] if args.only_qtrans else QA + DEMO_ITEMS):
    it["teacher"] = teacher(it["text"])
    if not args.no_judge:
        it["judge_teacher"] = judge(it["text"], it["teacher"])

ASR_TEACHER = {}
if args.asr_teacher:
    blind_n = collections.Counter()
    for it in ASR:
        L = LANGS[it["lang"]][0]
        mx = min(256, 3 * len(ids_of(it["ref"])) + 16)
        ASR_TEACHER[("asr_aware", it["id"])] = teacher(AWARE.format(L=L) + it["ref"], max_new=mx)
        if blind_n[it["lang"]] < args.blind_per_lang:
            blind_n[it["lang"]] += 1
            ASR_TEACHER[("asr_blind", it["id"])] = teacher(BLIND + it["ref"], max_new=mx)
    log(f"teacher text replies for {len(ASR_TEACHER)} transcription prompts")

STUT_TEACHER = {}
for it in STUT:
    if it["kind"] == "question" and it["pair"] not in STUT_TEACHER:
        STUT_TEACHER[it["pair"]] = teacher(it["fluent"])

DASH = re.compile(r"[-‐–—…]")


def toks(t):
    t = DASH.sub(" ", t or "")
    return W_TR(t)[0] if t.strip() else []


def stutter_outcome(it, hyp):
    """kept: the stutter appears in the transcript; dropped: only the fluent word; lost: the word itself is missing."""
    if it["stype"] not in ("word_rep", "part_word", "filler"):  # control and block clips have no stutter word
        return "n/a"
    h = toks(hyp)
    w = (toks(it["word"]) or [""])[0]
    f = (toks(it["fragment"]) or [""])[0]
    base = lambda t: "".join(c for c in t if unicodedata.category(c) not in ("Mn", "Mc"))  # drop vowel signs
    glued = [t for t in h if t != w and t.endswith(w) and f and base(t).startswith(base(f))]  # मुमुमुझे, लीलिए
    if it["stype"] == "word_rep":
        c = h.count(w)
        return "kept" if c >= 2 else ("dropped" if c == 1 else "lost")
    if it["stype"] == "part_word":
        # the fragment alone, repeated and glued (केके), or glued onto the word (मुमुमुझे); vowel length is
        # often written differently (फि -> फी), so compare without vowel signs as well
        frag_like = [t for t in h if t != w and f and (set(re.findall(".", t)) and
                     (t == f * (len(t) // len(f)) or base(t) and base(t) == base(f) * max(1, len(base(t)) // max(1, len(base(f))))))]
        if f in h or glued or frag_like:
            return "kept"
        return "dropped" if w in h else "lost"
    if it["stype"] == "filler":
        if f in h:
            return "kept"
        return "dropped" if w in h else "lost"
    return "n/a"


summary = {}
CASCADE_NOW = False
for bpath in args.bridges + (["CASCADE"] if args.cascade else []):
    CASCADE_NOW = bpath == "CASCADE"
    if CASCADE_NOW:
        name, tag = "cascade: IndicConformer CTC (true language) -> text -> Krutrim", "cascade"
    else:
        bp = Path(bpath) if Path(bpath).is_absolute() else PROJ / bpath
        sd = torch.load(bp, map_location="cpu", weights_only=False)
        sd = sd.get("bridge", sd)  # accepts last.pt checkpoints too
        bridge.load_state_dict(sd, strict=True)
        bridge.eval()
        name = str(bp.relative_to(PROJ)) if str(bp).startswith(str(PROJ)) else str(bp)
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", name.removesuffix(".pt"))  # runs/p2b/best_bridge.pt -> runs_p2b_best_bridge
    log(f"=== bridge {name}")
    rows, t0 = [], time.time()
    # A + B: transcription
    blind_count = collections.Counter()
    for it in ASR:
        L, script = LANGS[it["lang"]]
        hyp = student(it["wav"], AWARE.format(L=L), max_new=min(256, 3 * len(ids_of(it["ref"])) + 16))
        r = {"part": "asr_aware", "id": it["id"], "lang": it["lang"], "ref": it["ref"], "hyp": hyp,
             "script_ok": main_script(hyp) == script, "teacher": ASR_TEACHER.get(("asr_aware", it["id"]))}
        rows.append(r)
        if blind_count[it["lang"]] < args.blind_per_lang:
            blind_count[it["lang"]] += 1
            hb = student(it["wav"], BLIND, max_new=min(256, 3 * len(ids_of(it["ref"])) + 16))
            rows.append({"part": "asr_blind", "id": it["id"], "lang": it["lang"], "ref": it["ref"], "hyp": hb,
                         "script_ok": main_script(hb) == script, "teacher": ASR_TEACHER.get(("asr_blind", it["id"]))})
    log(f"  transcription done ({(time.time() - t0) / 60:.1f} min)")
    # C + D: answering
    for it in ([] if args.only_qtrans else QA + DEMO_ITEMS):
        ans = student(it["wav"])
        script = LANGS[it["lang"]][1]
        r = {"part": "demo" if it["source"] == "mms-demo" else f"qa_{it['task']}", "id": it["id"], "lang": it["lang"],
             "source": it["source"], "question": it["text"], "teacher": it["teacher"], "student": ans,
             "script_ok": main_script(ans) == script,
             "chrf_teacher": chrf(ans, it["teacher"]), "chrf_question": chrf(ans, it["text"])}
        r["echo"] = r["chrf_question"] > 50 and r["chrf_question"] > r["chrf_teacher"]
        if not args.no_judge:
            r["judge_student"] = judge(it["text"], ans)
            r["judge_teacher"] = it["judge_teacher"]
        rows.append(r)
    log(f"  answering done ({(time.time() - t0) / 60:.1f} min total)")
    # F: transcription prompts on spoken QUESTIONS: it should write the question down, not answer it
    if QTRANS:
        for it in [q for q in QA if q["task"] == "question"]:
            L, script = LANGS[it["lang"]]
            mx = min(256, 3 * len(ids_of(it["text"])) + 16)
            for part, pre in (("qtrans_blind", BLIND), ("qtrans_aware", AWARE.format(L=L))):
                h = student(it["wav"], pre, max_new=mx)
                rows.append({"part": part, "id": it["id"], "lang": it["lang"], "source": it["source"], "ref": it["text"],
                             "hyp": h, "script_ok": main_script(h) == script, "answered": chrf(h, it["text"]) < 50})
        log(f"  question transcription done ({(time.time() - t0) / 60:.1f} min total)")
    # E: stuttered speech
    for it in STUT:
        L, script = LANGS[it["lang"]]
        r = {"part": "stutter", "id": it["id"], "pair": it["pair"], "lang": it["lang"], "kind": it["kind"],
             "stype": it["stype"], "fluent": it["fluent"], "verbatim": it["verbatim"]}
        if it["kind"] == "statement":
            r["hyp"] = student(it["wav"], AWARE.format(L=L), max_new=min(256, 3 * len(ids_of(it["verbatim"])) + 16))
            r["outcome"] = stutter_outcome(it, r["hyp"])
            r["truncated"] = len(toks(r["hyp"])) < 0.6 * len(toks(it["fluent"]))
            r["script_ok"] = main_script(r["hyp"]) == script
        else:
            ans = student(it["wav"])
            tch = STUT_TEACHER[it["pair"]]
            r.update({"student": ans, "teacher": tch, "chrf_teacher": chrf(ans, tch), "chrf_question": chrf(ans, it["fluent"]),
                      "script_ok": main_script(ans) == script})
            r["echo"] = r["chrf_question"] > 50 and r["chrf_question"] > r["chrf_teacher"]
        rows.append(r)
    if STUT:
        log(f"  stutter done ({(time.time() - t0) / 60:.1f} min total)")
    with open(OUT / f"samples_{tag}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── summarise ──
    s = {}
    for part in ("asr_aware", "asr_blind", "qtrans_blind", "qtrans_aware"):
        by = collections.defaultdict(list)
        for r in rows:
            if r["part"] == part:
                by[r["lang"]].append(r)
                by["ALL"].append(r)
        if part.startswith("asr"):
            by.pop("ALL", None)
        for lang, rs in by.items():
            w, c = wer_cer([r["ref"] for r in rs], [r["hyp"] for r in rs])
            s[f"{part}/{lang}"] = {"n": len(rs), "wer": w, "cer": c, "script_ok": sum(r["script_ok"] for r in rs) / len(rs)}
            if part.startswith("qtrans"):  # shown in the echo column: share ANSWERED instead of transcribed
                s[f"{part}/{lang}"]["echo_rate"] = sum(r["answered"] for r in rs) / len(rs)
    groups = collections.defaultdict(list)
    for r in rows:
        if r["part"].startswith("qa_") or r["part"] == "demo":
            groups[f"{r['part']}/{r.get('source')}"].append(r)
            groups[f"{r['part']}/lang={r['lang']}"].append(r)
    for g, rs in groups.items():
        d = {"n": len(rs), "script_ok": np.mean([r["script_ok"] for r in rs]), "echo_rate": np.mean([r["echo"] for r in rs]),
             "chrf_teacher": np.mean([r["chrf_teacher"] for r in rs])}
        if not args.no_judge:
            d["judge_student"] = np.mean([r["judge_student"] for r in rs])
            d["judge_teacher"] = np.mean([r["judge_teacher"] for r in rs])
        s[g] = {k: float(v) for k, v in d.items()}
    st = [r for r in rows if r["part"] == "stutter"]
    stl = []
    if st:
        ctrl = {r["pair"]: r for r in st if r["stype"] == "control"}
        stl.append("stuttered speech (each type vs its fluent controls, same sentences + voices):")
        stl.append(f"  {'statements':<12}{'n':>4}{'WER-fluent':>12}{'control':>9}{'WER-verbatim':>14}{'kept':>7}{'dropped':>9}{'lost':>6}{'truncated':>11}")
        for ty in ("part_word", "word_rep", "filler", "block"):
            rs = [r for r in st if r["kind"] == "statement" and r["stype"] == ty and r["pair"] in ctrl]
            if not rs:
                continue
            cs = [ctrl[r["pair"]] for r in rs]
            wf, _ = wer_cer([DASH.sub(" ", r["fluent"]) for r in rs], [DASH.sub(" ", r["hyp"]) for r in rs])
            wv, _ = wer_cer([DASH.sub(" ", r["verbatim"]) for r in rs], [DASH.sub(" ", r["hyp"]) for r in rs])
            wc, _ = wer_cer([c["fluent"] for c in cs], [DASH.sub(" ", c["hyp"]) for c in cs])
            oc = collections.Counter(r["outcome"] for r in rs)
            d = {"n": len(rs), "wer_fluent": wf, "wer_control": wc, "wer_verbatim": wv,
                 "kept": oc["kept"] / len(rs), "dropped": oc["dropped"] / len(rs), "lost": oc["lost"] / len(rs),
                 "truncated": float(np.mean([r["truncated"] for r in rs])), "truncated_control": float(np.mean([c["truncated"] for c in cs]))}
            s[f"stutter/statement/{ty}"] = d
            na = ty == "block"
            stl.append(f"  {ty:<12}{len(rs):>4}{100 * wf:>11.1f}%{100 * wc:>8.1f}%"
                       + (f"{'-':>14}{'-':>7}{'-':>9}{'-':>6}" if na else
                          f"{100 * wv:>13.1f}%{100 * d['kept']:>6.0f}%{100 * d['dropped']:>8.0f}%{100 * d['lost']:>5.0f}%")
                       + f"{100 * d['truncated']:>6.0f}% (ctl {100 * d['truncated_control']:.0f}%)")
        stl.append(f"  {'questions':<12}{'n':>4}{'chrF-teacher':>14}{'control':>9}{'echo':>7}{'ctl echo':>10}{'script':>8}")
        for ty in ("part_word", "word_rep", "filler", "block"):
            rs = [r for r in st if r["kind"] == "question" and r["stype"] == ty and r["pair"] in ctrl]
            if not rs:
                continue
            cs = [ctrl[r["pair"]] for r in rs]
            d = {"n": len(rs), "chrf_teacher": float(np.mean([r["chrf_teacher"] for r in rs])),
                 "chrf_teacher_control": float(np.mean([c["chrf_teacher"] for c in cs])),
                 "echo": float(np.mean([r["echo"] for r in rs])), "echo_control": float(np.mean([c["echo"] for c in cs])),
                 "script_ok": float(np.mean([r["script_ok"] for r in rs]))}
            s[f"stutter/question/{ty}"] = d
            stl.append(f"  {ty:<12}{len(rs):>4}{d['chrf_teacher']:>14.1f}{d['chrf_teacher_control']:>9.1f}"
                       f"{100 * d['echo']:>6.0f}%{100 * d['echo_control']:>9.0f}%{100 * d['script_ok']:>7.0f}%")
        stl.append("  examples (verbatim | model):")
        for ty in ("part_word", "word_rep", "filler"):
            for r in [r for r in st if r["kind"] == "statement" and r["stype"] == ty][:2]:
                stl.append(f"   [{ty}/{r['lang']}] {r['verbatim'][:90]}\n{'':>6}-> {r['hyp'][:110]}  ({r['outcome']})")
    s = {k: v for k, v in s.items() if not k.startswith("stutter/")} | {k: v for k, v in s.items() if k.startswith("stutter/")}
    summary[name] = s
    lines = [f"bridge: {name}", f"{'set':<34}{'n':>5}{'WER':>8}{'CER':>8}{'script':>8}{'echo':>7}{'chrF-t':>8}{'judge':>7}{'j-tch':>7}"]
    for k in sorted(k for k in s if not k.startswith("stutter/")):
        v = s[k]
        lines.append(f"{k:<34}{v['n']:>5}"
                     f"{(100 * v['wer'] if 'wer' in v else float('nan')):>7.1f}%{(100 * v['cer'] if 'cer' in v else float('nan')):>7.1f}%"
                     f"{100 * v['script_ok']:>7.0f}%{(100 * v.get('echo_rate', float('nan'))):>6.0f}%"
                     f"{v.get('chrf_teacher', float('nan')):>8.1f}{(100 * v.get('judge_student', float('nan'))):>6.0f}%"
                     f"{(100 * v.get('judge_teacher', float('nan'))):>6.0f}%")
    if QTRANS:
        lines.append("qtrans_*: transcription prompts on spoken questions; the echo column = share ANSWERED instead (chrF to the question < 50)")
    lines.append("demo prompts (student | teacher):")
    for r in rows:
        if r["part"] == "demo":
            lines.append(f"  Q: {r['question']}\n     student: {r['student'][:150]}\n     teacher: {r['teacher'][:150]}")
    txt = "\n".join(lines + stl)
    (OUT / f"summary_{tag}.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt, flush=True)

json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
log(f"done; outputs in {OUT}")
