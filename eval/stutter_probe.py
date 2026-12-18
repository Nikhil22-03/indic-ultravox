"""Does stutter information reach the LLM? Linear probes on what each pipeline hands to Krutrim.

Uses the 908 TTS clips of data/stutter_v1 (454 stuttered + 454 fluent controls; each stuttered clip has a
fluent control with the same sentence and voice). For every clip it extracts:
  enc         IndicConformer encoder output (12.5 vectors/s, 1024-d)
  bridge:X    bridge output = what Krutrim reads instead of text (6.25 vectors/s, 4608-d), per bridge
  llmL:X      Krutrim's hidden state at layer L over the audio positions, per bridge
  cascade     IndicConformer's own CTC transcript (true language), i.e. all a cascaded pipeline gives the LLM
  duration    clip length in seconds (a trivial baseline: stuttered clips are longer)
Vector features are mean+std pooled over time (so length is not given directly); the transcript is
probed with character 1-4-gram TF-IDF. Each probe is a logistic regression (C picked by inner CV),
scored with 5-fold cross-validation GROUPED BY PAIR: a sentence/voice is never in train and test at once.

Tasks
  stutter vs fluent   all 908 clips (chance 50%); also "pairwise": for each pair, is the stuttered clip
                      scored as more stuttered than its own control (chance 50%)
  stutter type        the 454 stuttered clips: part-word / word repetition / filler / block (chance 25%)
"""
import argparse
import collections
import json
import os
import subprocess
import time
from pathlib import Path

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

HOME = Path(os.environ.get("UVX_HOME", str(Path.home())))
PROJ = HOME / "indic_ultravox"
KRUTRIM = PROJ / "offline_cache" / "Krutrim-1-instruct"
CONFORMER_DIR = PROJ / "indic_conformer_extracted"
LANG_CODE = {"hindi": "hi", "marathi": "mr", "bengali": "bn", "gujarati": "gu", "punjabi": "pa", "tamil": "ta",
             "telugu": "te", "kannada": "kn", "malayalam": "ml"}

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(PROJ / "data" / "stutter_v1" / "manifest.jsonl"))
ap.add_argument("--bridges", nargs="+", default=["indic_ultravox_bridge_krutrim.pt", "runs/p2d/best_bridge.pt"])
ap.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 32])
ap.add_argument("--out", default=str(PROJ / "eval" / "stutter_probe"))
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def log(*a):
    msg = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "probe.log", "a", encoding="utf-8") as fh:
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

import huggingface_hub  # noqa: E402
if not hasattr(huggingface_hub, "ModelFilter"):
    huggingface_hub.ModelFilter = type("ModelFilter", (), {})
if not hasattr(huggingface_hub, "HfFolder"):
    huggingface_hub.HfFolder = type("HfFolder", (), {})
import importlib  # noqa: E402
import sentencepiece as spm  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

items = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
items = [x for x in items if x["lang"] in LANG_CODE]
log(f"{len(items)} clips {dict(collections.Counter(x['stype'] for x in items))}")


def load_wav(p):
    arr, sr = sf.read(p, dtype="float32")
    x = torch.as_tensor(arr)
    if x.ndim > 1:
        x = x.mean(dim=-1)
    if sr != 16000:
        import torchaudio.functional as TAF
        x = TAF.resample(x, orig_freq=sr, new_freq=16000)
    return x


# ── models ──
cfg = yaml.safe_load(open(next(CONFORMER_DIR.glob("*.yaml"))))
mcfg = cfg.get("model", cfg)


def build(c):
    mod, cls = c["_target_"].rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls).from_config_dict(OmegaConf.create(c))


encoder, preproc = build(mcfg["encoder"]), build(mcfg["preprocessor"])
sd = torch.load(next(CONFORMER_DIR.glob("*.ckpt")), map_location="cpu")
sd = sd.get("state_dict", sd)
encoder.load_state_dict({k.replace("encoder.", ""): v for k, v in sd.items() if k.startswith("encoder.")}, strict=False)
CTC_W = sd["ctc_decoder.decoder_layers.0.weight"].to(device).float()
CTC_B = sd["ctc_decoder.decoder_layers.0.bias"].to(device).float()
del sd
for m in (encoder, preproc):
    m.to(device).float().eval()
CTC_LANGS = list(mcfg["tokenizer"]["langs"])
SPM = {c: spm.SentencePieceProcessor(model_file=str(CONFORMER_DIR / mcfg["tokenizer"]["langs"][c]["model_path"].replace("nemo:", "")))
       for c in LANG_CODE.values()}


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
tok = AutoTokenizer.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
kcfg = AutoConfig.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
llm = AutoModelForCausalLM.from_pretrained(KRUTRIM, config=kcfg, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                           local_files_only=True).to(device).eval()
embed = llm.get_input_embeddings()
blocks = max((m for m in llm.modules() if isinstance(m, nn.ModuleList)), key=len)  # the 32 transformer blocks
log(f"models loaded; {len(blocks)} LLM blocks; GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
HID = {}
for i, blk in enumerate(blocks, start=1):
    if i in args.layers:
        blk.register_forward_hook(lambda m, inp, out, i=i: HID.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach()))
PRE = tok("<|USER|> ", add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)
SUF = tok("\n<|RESPONSE|>\n", add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)


def pool(h):  # (T, D) -> mean and std over time
    h = h.float()
    return torch.cat([h.mean(0), h.std(0, unbiased=False)]).cpu().numpy()


# ── features ──
feats = collections.defaultdict(list)
texts, dur = [], []
t0 = time.time()
with torch.no_grad():
    for n, it in enumerate(items):
        wav = load_wav(it["audio_path"])
        dur.append(wav.shape[0] / 16000)
        with torch.autocast("cuda", enabled=False):
            ps, pl = preproc(input_signal=wav.unsqueeze(0).to(device), length=torch.tensor([wav.shape[0]], device=device))
            out = encoder(audio_signal=ps, length=pl)
            st = out[0] if isinstance(out, tuple) else out
            if st.shape[1] == 1024:
                st = st.transpose(1, 2)  # (1, T, 1024)
            st = st.float()
            # cascade: greedy CTC with the clip's true language
            code = LANG_CODE[it["lang"]]
            off = 256 * CTC_LANGS.index(code)
            lg = F.conv1d(st.transpose(1, 2), CTC_W, CTC_B)[0].T
            best = torch.cat([lg[:, off:off + 256], lg[:, 5632:5633]], dim=1).argmax(-1).tolist()
            ids, prev = [], None
            for t in best:
                if t != prev and t != 256:
                    ids.append(t)
                prev = t
            texts.append(SPM[code].decode(ids).strip())
        feats["enc"].append(pool(st[0]))
        it["_enc"] = st
        if n % 100 == 0:
            log(f"  encoder {n}/{len(items)} ({(time.time() - t0) / 60:.1f} min)")
    for bpath in args.bridges:
        bp = Path(bpath) if Path(bpath).is_absolute() else PROJ / bpath
        s = torch.load(bp, map_location="cpu", weights_only=False)
        bridge.load_state_dict(s.get("bridge", s), strict=True)
        name = "p1" if "krutrim" in bp.name else bp.parent.name
        for it in items:
            a = bridge(it["_enc"])[0]  # (T/2, 4608)
            feats[f"bridge:{name}"].append(pool(a))
            x = torch.cat([embed(PRE), a.to(torch.bfloat16), embed(SUF)], dim=0).unsqueeze(0)
            HID.clear()
            llm(inputs_embeds=x, use_cache=False)
            for L in args.layers:
                feats[f"llm{L}:{name}"].append(pool(HID[L][0, len(PRE):len(PRE) + a.shape[0]]))
        log(f"  bridge {name} done ({(time.time() - t0) / 60:.1f} min)")
for it in items:
    it.pop("_enc", None)
with open(OUT / "cascade_transcripts.jsonl", "w", encoding="utf-8") as fh:
    for it, t in zip(items, texts):
        fh.write(json.dumps({"id": it["id"], "stype": it["stype"], "verbatim": it["verbatim"], "asr": t}, ensure_ascii=False) + "\n")

# ── probes ──
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

groups = np.array([it["pair"] for it in items])
y_bin = np.array([int(it["stype"] != "control") for it in items])
stypes = np.array([it["stype"] for it in items])
reps = {k: np.stack(v) for k, v in feats.items()}
reps["duration"] = np.array(dur)[:, None]


def probe(X, y, g, text=False):
    """Out-of-fold class probabilities, 5-fold grouped by pair, C tuned by an inner grouped 3-fold CV."""
    proba = np.zeros((len(y), len(set(y))))
    for tr, te in GroupKFold(5).split(X, y, g):
        pre = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True) if text else StandardScaler()
        pipe = make_pipeline(pre, LogisticRegression(max_iter=3000))
        gs = GridSearchCV(pipe, {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}, cv=GroupKFold(3), n_jobs=4)
        gs.fit(X[tr], y[tr], groups=g[tr])
        proba[te] = gs.predict_proba(X[te])
    return proba


rows = {}
stut = y_bin == 1
types = sorted(set(stypes[stut]))
y_type = np.array([types.index(s) for s in stypes[stut]])
for name in ["duration", "cascade", "enc"] + [k for k in reps if k.startswith(("bridge:", "llm"))]:
    X = np.array(texts, dtype=object) if name == "cascade" else reps[name]
    pb = probe(X, y_bin, groups, text=name == "cascade")[:, 1]
    acc = float(((pb > 0.5) == y_bin).mean())
    # pairwise: stuttered clip scored above its own control (statements: 1 control per pair, questions too)
    ctrl = {it["pair"]: pb[i] for i, it in enumerate(items) if it["stype"] == "control"}
    pw = [float(pb[i] > ctrl[it["pair"]]) for i, it in enumerate(items) if it["stype"] != "control" and it["pair"] in ctrl]
    pt = probe(X[stut], y_type, groups[stut], text=name == "cascade")
    tacc = float((pt.argmax(1) == y_type).mean())
    per_type = {t: float((pt.argmax(1)[y_type == j] == j).mean()) for j, t in enumerate(types)}
    det = {t: float(((pb > 0.5) == y_bin)[stypes == t].mean()) for t in types + ["control"]}
    rows[name] = {"stutter_acc": acc, "pairwise": float(np.mean(pw)), "type_acc": tacc,
                  "type_recall": per_type, "detect_by_type": det, "dim": int(X.shape[1]) if name != "cascade" else None}
    log(f"{name:<14} stutter-vs-fluent {100 * acc:5.1f}%  pairwise {100 * np.mean(pw):5.1f}%  type {100 * tacc:5.1f}%")

json.dump(rows, open(OUT / "probe.json", "w"), indent=1)
lines = ["Linear probes: can a classifier read stuttering from what each stage produces?",
         f"{len(items)} TTS clips ({int(stut.sum())} stuttered, {int((~stut).sum())} fluent controls, same sentences + voices), "
         "5-fold CV grouped by sentence/voice pair.",
         "stutter = stuttered vs fluent (chance 50%); pairwise = stuttered clip scored above its own control (chance 50%);",
         f"type = which of {', '.join(types)} (chance 25%); detect columns = share of clips of that type classified correctly.", "",
         f"{'representation':<16}{'stutter':>9}{'pairwise':>10}{'type':>7}  " + "".join(f"{t[:9]:>10}" for t in types + ["control"])]
for name, r in rows.items():
    lines.append(f"{name:<16}{100 * r['stutter_acc']:>8.1f}%{100 * r['pairwise']:>9.1f}%{100 * r['type_acc']:>6.1f}%  "
                 + "".join(f"{100 * r['detect_by_type'][t]:>9.0f}%" for t in types + ["control"]))
txt = "\n".join(lines)
(OUT / "summary.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
log("done")
