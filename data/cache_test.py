"""Krutrim generate(): use_cache=True vs the default (generation_config.json has use_cache=false).
Checks identical greedy output (left-padded input_ids batch, and inputs_embeds) and times both."""
import os, time
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
K = os.path.expanduser("~/indic_ultravox/offline_cache/Krutrim-1-instruct")
tok = AutoTokenizer.from_pretrained(K, trust_remote_code=True, local_files_only=True)
tok.padding_side = "left"
cfg = AutoConfig.from_pretrained(K, trust_remote_code=True, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(K, config=cfg, torch_dtype=torch.float16, trust_remote_code=True, local_files_only=True).cuda().eval()
P = ["<|USER|> भारत की राजधानी क्या है?\n<|RESPONSE|>\n", "<|USER|> What is the capital of France? Answer in one long paragraph.\n<|RESPONSE|>\n",
     "<|USER|> Here is the beginning of a Tamil text: \"கடும் வெயில் காலத்தில்\"\nWrite the next two or three sentences in Tamil.\n<|RESPONSE|>\n",
     "<|USER|> Hi\n<|RESPONSE|>\n"] * 8
enc = tok(P, return_tensors="pt", padding=True).to("cuda"); enc.pop("token_type_ids", None)
kw = dict(max_new_tokens=96, do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
res = {}
for uc in (False, True):
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        out = m.generate(**enc, use_cache=uc, **kw)
    torch.cuda.synchronize(); res[uc] = (out[:, enc.input_ids.shape[1]:], time.time() - t)
    print(f"input_ids batch 32, use_cache={uc}: {res[uc][1]:.1f}s", flush=True)
a, b = res[False][0], res[True][0]
n = min(a.shape[1], b.shape[1])
print("identical tokens:", torch.equal(a[:, :n], b[:, :n]), "rows identical:", sum(torch.equal(x[:n], y[:n]) for x, y in zip(a, b)), "/", len(a))
print("sample:", tok.decode(b[0], skip_special_tokens=True)[:120])
# inputs_embeds path (as the eval scripts use), single row
ids = tok(P[2], return_tensors="pt").input_ids.cuda()
e = m.get_input_embeddings()(ids)
outs = {}
for uc in (False, True):
    t = time.time()
    with torch.no_grad():
        outs[uc] = m.generate(inputs_embeds=e, attention_mask=torch.ones_like(ids), use_cache=uc, **kw)
    print(f"inputs_embeds, use_cache={uc}: {time.time() - t:.1f}s")
n = min(outs[False].shape[1], outs[True].shape[1])
print("embeds identical:", torch.equal(outs[False][:, :n], outs[True][:, :n]), "|", tok.decode(outs[True][0], skip_special_tokens=True)[:120])
print("peak GiB", torch.cuda.max_memory_allocated() / 2**30)
