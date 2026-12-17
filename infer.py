"""Indic Ultravox inference: speak to Krutrim-1-instruct.

    audio (any rate, mono or stereo) -> IndicConformer-600M -> bridge -> Krutrim-1-instruct

The prompt layout is the one the bridge was trained on:

    <|USER|> {prefix}[audio]{suffix}\n<|RESPONSE|>\n

Examples
    # answer a spoken question or instruction (no text prompt at all)
    python infer.py question.wav

    # transcribe, letting the model work out the language from the audio
    python infer.py --task transcribe clip1.wav clip2.wav

    # transcribe, naming the language (slightly more accurate)
    python infer.py --task transcribe --lang Hindi clip.wav

    # any text before / after the audio
    python infer.py --prefix "Summarise this in one line: " clip.wav

Models
    --bridge     hub id (default Nikhil-kumar22/indic-ultravox-bridge, the Phase 2d bridge),
                 a .safetensors file, or a training checkpoint (best_bridge.pt / last.pt)
    --krutrim    local folder or hub id (default krutrim-ai-labs/Krutrim-1-instruct)
    --conformer  IndicConformer.nemo, a folder with model_config.yaml + model_weights.ckpt,
                 or a hub id (default ai4bharat/IndicConformer, a gated repo: accept its terms
                 on the hub and log in with `huggingface-cli login` first)
    Pass --offline to use only files already on disk.

Needs one GPU with about 20 GB free (Krutrim in bf16 plus the encoder in fp32).
"""
import argparse
import importlib
import json
import os
import sys
import tarfile
from pathlib import Path

LANGUAGES = ["Hindi", "Bengali", "Gujarati", "Marathi", "Punjabi", "Kannada", "Telugu", "Malayalam", "Tamil"]
TRANSCRIBE_AWARE = "Repeat the following text, which is written in {L}, as it is without any explanation: "
TRANSCRIBE_BLIND = "Repeat the following text, without any explanation: "

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("audio", nargs="+", help="audio files (wav, flac, mp3, ...)")
ap.add_argument("--bridge", default="Nikhil-kumar22/indic-ultravox-bridge",
                help="hub id, a .safetensors file, or a training checkpoint (best_bridge.pt / last.pt)")
ap.add_argument("--task", choices=["answer", "transcribe"], default="answer",
                help="answer: the audio is the whole prompt; transcribe: ask for an exact transcript")
ap.add_argument("--lang", choices=LANGUAGES, help="with --task transcribe: name the language in the prompt")
ap.add_argument("--prefix", help="custom text before the audio (overrides --task)")
ap.add_argument("--suffix", default="", help="custom text after the audio")
ap.add_argument("--krutrim", default="krutrim-ai-labs/Krutrim-1-instruct")
ap.add_argument("--conformer", default="ai4bharat/IndicConformer")
ap.add_argument("--offline", action="store_true", help="never touch the network")
ap.add_argument("--max-new", type=int, default=256, help="maximum tokens to generate")
ap.add_argument("--rep-penalty", type=float, default=1.1, help="repetition penalty (the evaluation used 1.1)")
ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="Krutrim weights; the bridge stays fp32")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--json", action="store_true", help="print one JSON object per file instead of plain text")
args = ap.parse_args()

if args.offline:
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[k] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# NeMo 1.23 imports names that newer huggingface_hub releases removed.
import huggingface_hub  # noqa: E402
for _name in ("ModelFilter", "HfFolder"):
    if not hasattr(huggingface_hub, _name):
        setattr(huggingface_hub, _name, type(_name, (), {}))
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

device = torch.device(args.device)
LLM_DTYPE = torch.bfloat16 if args.dtype == "bf16" else torch.float16


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ─────────────────────────── IndicConformer encoder ───────────────────────────
def conformer_files(spec):
    """Return (model_config.yaml, model_weights.ckpt) from a folder, a .nemo file or a hub id."""
    p = Path(spec).expanduser()
    if p.is_dir():
        return next(p.glob("*.yaml")), next(p.glob("*.ckpt"))
    if not p.is_file():  # hub id
        p = Path(huggingface_hub.hf_hub_download(spec, "IndicConformer.nemo", local_files_only=args.offline))
    out = Path(os.environ.get("UVX_CACHE", Path.home() / ".cache" / "indic_ultravox")) / "conformer"
    yml, ckpt = out / "model_config.yaml", out / "model_weights.ckpt"
    if not (yml.exists() and ckpt.exists()):
        log(f"extracting the encoder from {p} into {out} (once)")
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(p) as tf:
            for m in tf.getmembers():
                name = Path(m.name).name
                if name in (yml.name, ckpt.name) and m.isfile():
                    with tf.extractfile(m) as src, open(out / name, "wb") as dst:
                        while chunk := src.read(1 << 24):
                            dst.write(chunk)
    return yml, ckpt


def build(c):
    mod, cls = c["_target_"].rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls).from_config_dict(OmegaConf.create(c))


yml, ckpt = conformer_files(args.conformer)
cfg = yaml.safe_load(open(yml, encoding="utf-8"))
mcfg = cfg.get("model", cfg)
encoder, preproc = build(mcfg["encoder"]), build(mcfg["preprocessor"])
sd = torch.load(ckpt, map_location="cpu", weights_only=False)
sd = sd.get("state_dict", sd)
missing, _ = encoder.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")},
                                     strict=False)
if missing:
    raise SystemExit(f"encoder weights incomplete: {len(missing)} missing, e.g. {missing[:3]}")
del sd
for m in (encoder, preproc):
    m.to(device).float().eval()


# ─────────────────────────── bridge (same definition as in training) ───────────────────────────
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


def bridge_state(spec):
    p = Path(spec).expanduser()
    if not p.is_file():  # hub id
        p = Path(huggingface_hub.hf_hub_download(spec, "model.safetensors", local_files_only=args.offline))
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p))
    sd = torch.load(p, map_location="cpu", weights_only=False)  # a training checkpoint: trusted local file only
    return sd.get("bridge", sd)  # also accepts a training last.pt


bridge = UltravoxBridge()
bridge.load_state_dict(bridge_state(args.bridge), strict=True)
bridge.to(device).float().eval()

# ─────────────────────────── Krutrim-1-instruct ───────────────────────────
tok = AutoTokenizer.from_pretrained(args.krutrim, trust_remote_code=True, local_files_only=args.offline)
EOS = tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS
kcfg = AutoConfig.from_pretrained(args.krutrim, trust_remote_code=True, local_files_only=args.offline)
llm = AutoModelForCausalLM.from_pretrained(args.krutrim, config=kcfg, torch_dtype=LLM_DTYPE, trust_remote_code=True,
                                           local_files_only=args.offline).to(device).eval()
embed = llm.get_input_embeddings()
log(f"models loaded; GPU memory {torch.cuda.memory_allocated(device) / 2**30:.1f} GiB")


# ─────────────────────────── inference ───────────────────────────
def load_audio(path):
    """Mono float32 at 16 kHz."""
    try:
        arr, sr = sf.read(path, dtype="float32", always_2d=True)
        arr = arr.mean(axis=1)
    except Exception:  # noqa: BLE001  (formats libsndfile cannot read)
        import librosa
        arr, sr = librosa.load(path, sr=None, mono=True)
    x = torch.as_tensor(np.asarray(arr), dtype=torch.float32)
    if sr != 16000:
        import torchaudio.functional as TAF
        x = TAF.resample(x, orig_freq=sr, new_freq=16000)
    return x


def ids_of(text):
    return tok(text, add_special_tokens=False).input_ids if text else []  # Krutrim adds no BOS


def text_emb(text):
    return embed(torch.tensor(ids_of(text), dtype=torch.long, device=device)).float()


@torch.no_grad()
def audio_emb(wav):
    sig = wav.unsqueeze(0).to(device)
    ln = torch.tensor([wav.shape[0]], device=device)
    with torch.autocast(device.type, enabled=False):
        feats, flen = preproc(input_signal=sig, length=ln)
        out = encoder(audio_signal=feats, length=flen)
        states = out[0] if isinstance(out, tuple) else out
        if states.shape[1] == 1024:  # (B, D, T) -> (B, T, D)
            states = states.transpose(1, 2)
        return bridge(states.float())[0]


@torch.no_grad()
def respond(wav, prefix, suffix):
    x = torch.cat([text_emb("<|USER|> " + prefix), audio_emb(wav), text_emb(suffix + "\n<|RESPONSE|>\n")], dim=0)
    x = x.unsqueeze(0).to(LLM_DTYPE)
    out = llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=device),
                       use_cache=True,  # Krutrim's generation_config.json sets use_cache=false: 10x slower
                       max_new_tokens=args.max_new, do_sample=False, repetition_penalty=args.rep_penalty,
                       eos_token_id=EOS, pad_token_id=PAD)
    return tok.decode(out[0], skip_special_tokens=True).strip()


if args.prefix is not None:
    prefix = args.prefix
elif args.task == "transcribe":
    prefix = TRANSCRIBE_AWARE.format(L=args.lang) if args.lang else TRANSCRIBE_BLIND
else:
    if args.lang:
        log("note: --lang only changes the prompt with --task transcribe")
    prefix = ""

for path in args.audio:
    wav = load_audio(path)
    reply = respond(wav, prefix, args.suffix)
    if args.json:
        print(json.dumps({"file": path, "seconds": round(wav.shape[0] / 16000, 2), "prompt": prefix + "[audio]" + args.suffix,
                          "reply": reply}, ensure_ascii=False), flush=True)
    else:
        print(f"=== {path}\n{reply}\n", flush=True)
