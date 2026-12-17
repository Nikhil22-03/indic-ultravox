"""Phase 2 training for Indic Ultravox: frozen Krutrim, bridge-only, KL distillation (the Ultravox recipe).

One frozen Krutrim serves as both models:
  teacher (no grad):  <|USER|> {prefix}{transcript}{suffix}\n<|RESPONSE|>\n{response}</s>
  student:            <|USER|> {prefix}[bridge(encoder(audio))]{suffix}\n<|RESPONSE|>\n{response}</s>
Loss = KL(teacher || student) over the response tokens (incl. </s>) at temperature T, as in
fixie-ai/ultravox UltravoxModel._compute_kl_loss. Only the bridge gets gradients; it starts from
the Phase 1 weights. The IndicConformer encoder and preprocessor stay frozen.

Data: train.jsonl / val.jsonl / sources.json written by data/phase2_data.py (audio is read in place
from the ~/hf_data arrow files or the TTS wavs).

  python train/phase2_train.py --data data/phase2_v1 --run runs/p2_v1
  python train/phase2_train.py --data data/phase2_smoke --run runs/p2_smoke --max-steps 20 --eval-every 10   # smoke
Resumable: re-running with the same --run continues from runs/.../last.pt.
"""
import argparse
import io
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HOME = Path(os.environ.get("UVX_HOME", str(Path.home())))
PROJ = HOME / "indic_ultravox"
KRUTRIM = PROJ / "offline_cache" / "Krutrim-1-instruct"
CONFORMER_DIR = PROJ / "indic_conformer_extracted"
PHASE1_BRIDGE = PROJ / "indic_ultravox_bridge_krutrim.pt"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(PROJ / "data" / "phase2_v1"))
ap.add_argument("--run", default=str(PROJ / "runs" / "p2_v1"))
ap.add_argument("--init-bridge", default=str(PHASE1_BRIDGE))
ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="Krutrim weights; bridge stays fp32")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--min-lr-ratio", type=float, default=0.1)
ap.add_argument("--warmup", type=int, default=300, help="optimizer steps")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; overrides --epochs if > 0")
ap.add_argument("--kl-temperature", type=float, default=2.0)
ap.add_argument("--ce-weight", type=float, default=0.0, help="optional extra CE on the response tokens (Ultravox: 0)")
ap.add_argument("--hard-tasks", default="", help="comma list of tasks (e.g. transcribe) whose response tokens are trained with "
                "cross-entropy on the exact target instead of KL to the teacher: Krutrim reading text does not obey "
                "'repeat as it is' (it adds 'The text reads:' and translations), so KL teaches the bridge to do the same")
ap.add_argument("--max-audio-sec", type=float, default=20.0)
ap.add_argument("--max-response-tokens", type=int, default=192)
ap.add_argument("--eval-every", type=int, default=250, help="optimizer steps")
ap.add_argument("--val-items", type=int, default=400)
ap.add_argument("--gen-samples", type=int, default=8, help="val items to generate from at each eval")
ap.add_argument("--num-workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
HARD = {t for t in args.hard_tasks.split(",") if t}

RUN = Path(args.run)
RUN.mkdir(parents=True, exist_ok=True)
DATA = Path(args.data)


def log(*a):
    msg = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(RUN / "train.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


try:  # shared node, GPUs not isolated by PBS: take the one with most free memory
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
from torch.utils.data import DataLoader, Dataset as TorchDataset  # noqa: E402

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
device = torch.device("cuda:0")
LLM_DTYPE = torch.bfloat16 if args.dtype == "bf16" else torch.float16

# ─────────────────────────── tokenizer + data ───────────────────────────
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
EOS = tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS


def ids_of(text):
    return tok(text, add_special_tokens=False).input_ids if text else []


def to_16k_mono(arr, sr):
    x = torch.as_tensor(np.asarray(arr), dtype=torch.float32)
    if x.ndim > 1:
        x = x.mean(dim=-1) if x.shape[-1] <= 2 else x.mean(dim=0)
    if sr != 16000:
        import torchaudio.functional as TAF
        x = TAF.resample(x, orig_freq=sr, new_freq=16000)
    return x


class Phase2Set(TorchDataset):
    """Tokenizes on access; opens the hf_data arrow files lazily in each worker (memory-mapped)."""

    def __init__(self, path, limit=0, shuffle_seed=None):
        self.items = [json.loads(l) for l in open(path, encoding="utf-8")]
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(self.items)
        if limit:
            self.items = self.items[:limit]
        self.sources = json.load(open(DATA / "sources.json"))
        self._ds = {}

    def __len__(self):
        return len(self.items)

    def _arrow(self, src):
        if src not in self._ds:
            from datasets import Dataset, concatenate_datasets
            self._ds[src] = concatenate_datasets([Dataset.from_file(f) for f in self.sources[src]])
        return self._ds[src]

    def audio(self, it):
        a = it["audio"]
        if "wav" in a:
            arr, sr = sf.read(a["wav"], dtype="float32")
            return to_16k_mono(arr, sr)
        ds = self._arrow(a["src"])
        col = "audio_filepath" if "audio_filepath" in ds.column_names else "audio"
        x = ds[a["row"]][col]
        if isinstance(x, dict) and x.get("array") is not None:
            return to_16k_mono(x["array"], x.get("sampling_rate", 16000))
        arr, sr = sf.read(io.BytesIO(x["bytes"]), dtype="float32")
        return to_16k_mono(arr, sr)

    def __getitem__(self, i):
        it = self.items[i]
        wav = self.audio(it)[: int(args.max_audio_sec * 16000)]
        # </s> only when the teacher reply really ended (cut-off generations are kept without it, as in Ultravox)
        resp = ids_of(it["response"])[: args.max_response_tokens] + ([EOS] if it.get("finished", True) else [])
        head = ids_of("<|USER|> " + it["prefix"])
        tail = ids_of(it["suffix"] + "\n<|RESPONSE|>\n")
        teacher_prompt = ids_of("<|USER|> " + it["prefix"] + it["transcript"] + it["suffix"] + "\n<|RESPONSE|>\n")
        return {"id": it["id"], "task": it["task"], "lang": it["lang"], "wav": wav,
                "head": head, "tail": tail, "resp": resp, "teacher": teacher_prompt + resp,
                "teacher_resp_start": len(teacher_prompt)}


def collate(batch):
    return batch  # variable-length pieces are assembled on the GPU


# ─────────────────────────── models ───────────────────────────
import huggingface_hub  # noqa: E402
if not hasattr(huggingface_hub, "ModelFilter"):
    huggingface_hub.ModelFilter = type("ModelFilter", (), {})
if not hasattr(huggingface_hub, "HfFolder"):
    huggingface_hub.HfFolder = type("HfFolder", (), {})
import importlib  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

cfg = yaml.safe_load(open(next(CONFORMER_DIR.glob("*.yaml"))))
mcfg = cfg.get("model", cfg)


def build(c):
    mod, cls = c["_target_"].rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls).from_config_dict(OmegaConf.create(c))


encoder, preproc = build(mcfg["encoder"]), build(mcfg["preprocessor"])
sd = torch.load(next(CONFORMER_DIR.glob("*.ckpt")), map_location="cpu")
sd = sd.get("state_dict", sd)
res = encoder.load_state_dict({k.replace("encoder.", ""): v for k, v in sd.items() if k.startswith("encoder.")}, strict=False)
log(f"encoder loaded (missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)})")
del sd
for m in (encoder, preproc):
    m.to(device).float().eval()
    for p in m.parameters():
        p.requires_grad = False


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


class UltravoxBridge(nn.Module):  # identical to the notebook / Phase 1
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


bridge = UltravoxBridge().to(device).float()

kcfg = AutoConfig.from_pretrained(KRUTRIM, trust_remote_code=True, local_files_only=True)
llm = AutoModelForCausalLM.from_pretrained(KRUTRIM, config=kcfg, torch_dtype=LLM_DTYPE,
                                           trust_remote_code=True, local_files_only=True).to(device).eval()
for p in llm.parameters():
    p.requires_grad = False
embed = llm.get_input_embeddings()

# Krutrim's MPT code has no gradient_checkpointing_enable(); wrap each block by hand (as the notebook did).
# Only active when grad is enabled, i.e. for the student pass; teacher and eval passes run plain.
import torch.utils.checkpoint as ckpt  # noqa: E402


def _ckpt(block):
    fwd = block.forward

    def f(*a, **kw):
        if torch.is_grad_enabled():
            return ckpt.checkpoint(fwd, *a, use_reentrant=False, **kw)
        return fwd(*a, **kw)
    return f


for blk in llm.transformer.blocks:
    blk.forward = _ckpt(blk)
log(f"Krutrim loaded ({args.dtype}), {len(llm.transformer.blocks)} blocks checkpointed; "
    f"GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")


def encode_audio(wavs):
    """List of 1-D waveforms -> list of [T_i, D] bridge outputs (fp32, with grad through the bridge)."""
    lens = torch.tensor([w.shape[0] for w in wavs], device=device)
    sig = torch.nn.utils.rnn.pad_sequence([w.to(device) for w in wavs], batch_first=True)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        ps, pl = preproc(input_signal=sig, length=lens)
        out = encoder(audio_signal=ps, length=pl)
        states, slen = (out[0], out[1]) if isinstance(out, tuple) else (out, pl // 8)
        if states.shape[1] == 1024:
            states = states.transpose(1, 2)
    emb = bridge(states.float())
    n = torch.ceil(slen.float() / bridge.stack_factor).long().tolist()
    return [emb[i, : n[i]] for i in range(len(wavs))]


def pad_embeds(seqs):
    """List of [L_i, D] -> right-padded [B, L, D] + attention mask."""
    L = max(s.shape[0] for s in seqs)
    D = seqs[0].shape[1]
    out = torch.zeros(len(seqs), L, D, device=device, dtype=LLM_DTYPE)
    mask = torch.zeros(len(seqs), L, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s.to(LLM_DTYPE)
        mask[i, : s.shape[0]] = 1
    return out, mask


def T(ids):
    return torch.tensor(ids, dtype=torch.long, device=device)


def response_logits(logits, starts, lengths):
    """Rows of logits that predict each response token: positions start-1 .. start+len-2."""
    idx = [torch.arange(s - 1, s - 1 + n, device=device) for s, n in zip(starts, lengths)]
    return torch.cat([logits[i, ix] for i, ix in enumerate(idx)], dim=0)


def step_loss(batch, train=True):
    with torch.set_grad_enabled(train):
        audio = encode_audio([b["wav"] for b in batch])
        seqs, starts = [], []
        for b, a in zip(batch, audio):
            head, tail = embed(T(b["head"])), embed(T(b["tail"] + b["resp"]))
            seqs.append(torch.cat([head.float(), a, tail.float()], dim=0))
            starts.append(len(b["head"]) + a.shape[0] + len(b["tail"]))
        x, m = pad_embeds(seqs)
        s_logits = llm(inputs_embeds=x, attention_mask=m, use_cache=False).logits
        lengths = [len(b["resp"]) for b in batch]
        s_rows = response_logits(s_logits, starts, lengths).float()
    with torch.no_grad():
        t_seqs = [embed(T(b["teacher"])) for b in batch]
        tx, tm = pad_embeds(t_seqs)
        t_logits = llm(inputs_embeds=tx, attention_mask=tm, use_cache=False).logits
        t_rows = response_logits(t_logits, [b["teacher_resp_start"] for b in batch], lengths).float()
    Tk = args.kl_temperature
    # per response token: KL(teacher || student); "batchmean" over these rows equals kl_rows.mean()
    kl_rows = F.kl_div(F.log_softmax(s_rows / Tk, dim=-1), F.softmax(t_rows / Tk, dim=-1), reduction="none").sum(-1)
    targets = torch.cat([T(b["resp"]) for b in batch])
    hard = torch.cat([torch.full((n,), b["task"] in HARD, device=device) for b, n in zip(batch, lengths)])
    soft = ~hard
    kl = kl_rows[soft].mean() if soft.any() else kl_rows.new_zeros(())
    with torch.no_grad():
        s_acc = (s_rows.argmax(-1) == targets).float().mean().item()
        t_acc = (t_rows.argmax(-1) == targets).float().mean().item()
        agree = (s_rows.argmax(-1) == t_rows.argmax(-1)).float().mean().item()
    ce_rows = F.cross_entropy(s_rows, targets, reduction="none")
    # hard-task tokens learn the exact target; every other token follows the teacher (unchanged when HARD is empty)
    loss = torch.where(hard, ce_rows, kl_rows).mean()
    ce = None
    if args.ce_weight > 0:
        ce = ce_rows.mean()
        loss = loss + args.ce_weight * ce
    ce_hard = ce_rows[hard].mean().item() if hard.any() else float("nan")
    return loss, {"kl": kl.item(), "ce": ce.item() if ce is not None else None, "loss": loss.item(),
                  "ce_hard": ce_hard, "n_hard": int(hard.sum().item()),
                  "student_acc": s_acc, "teacher_acc": t_acc, "argmax_agree": agree, "n_tok": len(targets)}


@torch.no_grad()
def generate(b, max_new=96):
    a = encode_audio([b["wav"]])[0]
    x = torch.cat([embed(T(b["head"])).float(), a, embed(T(b["tail"])).float()], dim=0).unsqueeze(0).to(LLM_DTYPE)
    out = llm.generate(use_cache=True,  # Krutrim generation_config.json sets use_cache=false
                       inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=device),
                       max_new_tokens=max_new, do_sample=False, eos_token_id=EOS, pad_token_id=PAD)
    return tok.decode(out[0], skip_special_tokens=True).strip()


# ─────────────────────────── training ───────────────────────────
train_set = Phase2Set(DATA / "train.jsonl")
val_set = Phase2Set(DATA / "val.jsonl", limit=args.val_items, shuffle_seed=0)
loader_kw = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=args.num_workers,
                 persistent_workers=args.num_workers > 0)
steps_per_epoch = math.ceil(len(train_set) / (args.batch_size * args.grad_accum))
total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
log(f"train items {len(train_set)}, val items {len(val_set)}, {steps_per_epoch} optimizer steps/epoch, "
    f"training {total_steps} steps (batch {args.batch_size} x accum {args.grad_accum})")

opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98))


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, total_steps - args.warmup)
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


state = {"step": 0, "best_val_kl": float("inf"), "epoch_seed": args.seed}
last = RUN / "last.pt"
if last.exists():
    ck = torch.load(last, map_location="cpu", weights_only=False)
    bridge.load_state_dict(ck["bridge"])
    opt.load_state_dict(ck["opt"])
    state = ck["state"]
    log(f"resumed from {last} at step {state['step']}")
else:
    bridge.load_state_dict(torch.load(args.init_bridge, map_location="cpu", weights_only=True))
    log(f"bridge initialised from {args.init_bridge}")
json.dump(vars(args), open(RUN / "args.json", "w"), indent=1)


def save(path):
    torch.save({"bridge": bridge.state_dict(), "opt": opt.state_dict(), "state": state, "args": vars(args)}, path)


def evaluate():
    bridge.eval()
    tot, n = {"kl": 0.0, "loss": 0.0, "student_acc": 0.0, "teacher_acc": 0.0, "argmax_agree": 0.0}, 0
    hard_ce, hard_n = 0.0, 0
    per_task = {}
    vl = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    for batch in vl:
        _, st = step_loss(batch, train=False)
        w = st["n_tok"]
        for k in tot:
            tot[k] += st[k] * w
        n += w
        if st["n_hard"]:
            hard_ce += st["ce_hard"] * st["n_hard"]
            hard_n += st["n_hard"]
        task = batch[0]["task"]
        per_task.setdefault(task, []).append(st["kl"])
    res = {k: v / max(1, n) for k, v in tot.items()}
    res["kl_by_first_task"] = {k: sum(v) / len(v) for k, v in per_task.items()}
    res["ce_hard"] = hard_ce / hard_n if hard_n else None
    samples = []
    for b in [val_set[i] for i in range(min(args.gen_samples, len(val_set)))]:
        it = next(x for x in val_set.items if x["id"] == b["id"])
        samples.append({"id": b["id"], "task": b["task"], "user": it["prefix"] + it["transcript"],
                        "teacher_response": it["response"][:300], "student_response": generate(b)[:300]})
    bridge.train()
    return res, samples


bridge.train()
t0 = time.time()
micro = 0
accum = {"kl": 0.0, "student_acc": 0.0, "argmax_agree": 0.0, "n": 0}
done = state["step"] >= total_steps
while not done:
    g = torch.Generator().manual_seed(state["epoch_seed"])
    order = torch.randperm(len(train_set), generator=g).tolist()
    n_batches = math.ceil(len(order) / args.batch_size)
    skip = (state["step"] * args.grad_accum) % max(1, n_batches)  # resume mid-epoch without re-reading audio
    tl = DataLoader(train_set, sampler=order[skip * args.batch_size:], **loader_kw)
    for batch in tl:
        try:
            loss, st = step_loss(batch, train=True)
            (loss / args.grad_accum).backward()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log(f"OOM on a batch (ids {[b['id'] for b in batch][:3]}...), skipped")
            micro = 0
            continue
        for k in ("kl", "student_acc", "argmax_agree"):
            accum[k] += st[k]
        accum["n"] += 1
        micro += 1
        if micro % args.grad_accum:
            continue
        for gr in opt.param_groups:
            gr["lr"] = lr_at(state["step"])
        gn = torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        state["step"] += 1
        s = state["step"]
        if s % 10 == 0 or s == 1:
            n = max(1, accum["n"])
            el = time.time() - t0
            log(f"step {s}/{total_steps} kl {accum['kl'] / n:.4f} acc {accum['student_acc'] / n:.3f} "
                f"agree {accum['argmax_agree'] / n:.3f} gnorm {gn:.2f} lr {lr_at(s):.2e} "
                f"{el / s:.1f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
            with open(RUN / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps({"step": s, "kl": accum["kl"] / n, "student_acc": accum["student_acc"] / n,
                                     "argmax_agree": accum["argmax_agree"] / n, "gnorm": gn, "lr": lr_at(s)}) + "\n")
            accum = {"kl": 0.0, "student_acc": 0.0, "argmax_agree": 0.0, "n": 0}
        if s % args.eval_every == 0 or s == total_steps:
            res, samples = evaluate()
            log(f"EVAL step {s}: val kl {res['kl']:.4f} loss {res['loss']:.4f} ce_hard {res['ce_hard']} "
                f"student_acc {res['student_acc']:.3f} teacher_acc {res['teacher_acc']:.3f} agree {res['argmax_agree']:.3f}")
            for smp in samples:
                log(f"  [{smp['task']}] USER: {smp['user'][:120]}")
                log(f"     teacher: {smp['teacher_response'][:160]}")
                log(f"     student: {smp['student_response'][:160]}")
            with open(RUN / "eval.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": s, **res, "samples": samples}, ensure_ascii=False) + "\n")
            crit = res["loss"] if HARD else res["kl"]  # with hard tasks the KL alone ignores the transcription tokens
            if crit < state["best_val_kl"]:
                state["best_val_kl"] = crit
                torch.save(bridge.state_dict(), RUN / "best_bridge.pt")
                log("  new best -> best_bridge.pt")
            save(last)
        if s >= total_steps:
            done = True
            break
    else:
        state["epoch_seed"] += 1  # next epoch, new shuffle
save(last)
torch.save(bridge.state_dict(), RUN / "final_bridge.pt")
log(f"finished at step {state['step']}; best val kl {state['best_val_kl']:.4f}; {(time.time() - t0) / 3600:.2f} h")
