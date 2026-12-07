"""Verify that Kimodo's LLM2Vec text encoder really carries its LoRA adapters.

transformers 5.1 prints "MISSING lora_*" when it first loads the mntp repo,
because the adapter file's keys start with base_model.model.; LLM2Vec then
loads the adapter again through peft. This script checks the end result:

  merged layer-0 q_proj  ==  base Llama q_proj  +  (alpha/r) * B @ A   (mntp, merged)
  supervised LoRA B/A in the PeftModel  ==  the adapter file's B/A    (not merged)

Run on a GPU node (needs ~17 GB):
  srun -A $ACCOUNT --gpus-per-node=A40:1 -t 0:15:00 apptainer exec --nv \
      --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1 $SIF python gpu/check_encoder.py
"""
import json

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimodo.model import LLM2VecEncoder

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"
MNTP = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUP = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
LAYER = "layers.0.self_attn.q_proj"


def local(repo, filename):
    return hf_hub_download(repo, filename, local_files_only=True)


def base_weight():
    idx = json.load(open(local(BASE, "model.safetensors.index.json")))
    key = f"model.{LAYER}.weight"
    with safe_open(local(BASE, idx["weight_map"][key]), "pt") as f:
        return f.get_tensor(key).float()


def lora(repo):
    cfg = json.load(open(local(repo, "adapter_config.json")))
    with safe_open(local(repo, "adapter_model.safetensors"), "pt") as f:
        keys = [k for k in f.keys() if LAYER in k]
        a = f.get_tensor(next(k for k in keys if "lora_A" in k)).float()
        b = f.get_tensor(next(k for k in keys if "lora_B" in k)).float()
    return a, b, cfg["lora_alpha"] / cfg["r"]


def main():
    enc = LLM2VecEncoder(MNTP, SUP, "bfloat16", 4096, device="cuda")
    params = dict(enc.model.model.named_parameters())
    w_key = next(k for k in params if LAYER in k and (k.endswith("base_layer.weight") or k.endswith("q_proj.weight")))
    w = params[w_key].detach().float().cpu()
    print("model param:", w_key, "| model type:", type(enc.model.model).__name__)

    w0 = base_weight()
    a, b, s = lora(MNTP)
    want = s * (b @ a)
    got = w - w0
    rel = (got - want).norm() / want.norm()
    print(f"mntp: |expected delta| {want.norm():.4f}  |actual delta| {got.norm():.4f}  rel.err {rel:.3f}")
    mntp_ok = rel < 0.2 and got.norm() > 0.5 * want.norm()   # bf16 rounding of w swamps small deltas a bit

    sa, sb, _ = lora(SUP)
    ka = next((k for k in params if LAYER in k and "lora_A" in k), None)
    kb = next((k for k in params if LAYER in k and "lora_B" in k), None)
    if ka and kb:
        ea = (params[ka].detach().float().cpu() - sa).norm() / sa.norm()
        eb = (params[kb].detach().float().cpu() - sb).norm() / sb.norm()
        print(f"supervised: lora_A rel.err {ea:.4f}  lora_B rel.err {eb:.4f}  |B| file {sb.norm():.4f}")
        sup_ok = ea < 0.02 and eb < 0.02
    else:
        print("supervised: no unmerged LoRA tensors found on the model")
        sup_ok = False

    e = enc(["A person waves."])
    e = e[0] if isinstance(e, (tuple, list)) else e
    print("embedding:", tuple(e.shape), "norm", float(e.float().norm()))
    print("RESULT:", "OK" if (mntp_ok and sup_ok) else "BROKEN", f"(mntp {'ok' if mntp_ok else 'missing'}, supervised {'ok' if sup_ok else 'missing'})")


if __name__ == "__main__":
    main()
