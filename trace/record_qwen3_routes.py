#!/usr/bin/env python3
"""Record real MoE routing decisions (expert IDs + weights) from Qwen3-MoE.

Each request is run alone (batch = 1); batches are formed later in C++ replay.
A forward hook on every layer's router (`mlp.gate`) captures the top-k expert
IDs and the (renormalized) weights the model itself used.

PEPT trace format, version 1. Little-endian, no padding.
  Header (32 bytes)
    0   char[4]  magic        "PEPT"
    4   u32      version      1
    8   u32      num_layers
    12  u32      num_experts  (must be <= 256: IDs stored as u8)
    16  u32      top_k
    20  u32      num_requests
    24  u64      num_tokens   (sum over requests)
  Request table: num_requests x 12 bytes
    0   u32      num_tokens   tokens of this request that passed through the model
    4   u32      prompt_len   first prompt_len tokens = prefill, rest = decode
    8   u8       domain       0 coding, 1 math, 2 chat, 3 uniform
    9   u8       split        0 calibration, 1 eval
    10  u16      reserved     0
  token_ids:   u32 [num_tokens]
  expert_ids:  u8  [num_tokens][num_layers][top_k]
  weights:     f16 [num_tokens][num_layers][top_k]
Requests are stored back to back; request r starts at sum(num_tokens[:r]).
Note: the last generated token is never fed back through the model, so a
request that generates G tokens records prompt_len + G - 1 tokens.

Usage:
  python record_qwen3_routes.py --tiny --out /tmp/tiny.pept          # CPU self-test
  python record_qwen3_routes.py --model Qwen/Qwen3-30B-A3B \
      --prompts prompts.jsonl --out traces/coding_calib.pept
prompts.jsonl lines: {"domain": "coding", "split": "calibration", "prompt": "..."}

Each finished request is saved in <out>.parts/. After a crash, run the same command
again: finished requests are skipped. The folder is removed once <out> is complete.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct

import numpy as np
import torch

DOMAINS = {"coding": 0, "math": 1, "chat": 2, "uniform": 3}
SPLITS = {"calibration": 0, "eval": 1}
MAGIC, VERSION = b"PEPT", 1


class RouteRecorder:
    """Hooks every MoE router and collects (ids, weights) per layer per call."""

    def __init__(self, model):
        self.gates = [layer.mlp.gate for layer in model.model.layers if hasattr(layer.mlp, "gate")]
        self.top_k = model.config.num_experts_per_tok
        self.chunks = [[] for _ in self.gates]
        for i, gate in enumerate(self.gates):
            gate.register_forward_hook(self._make_hook(i))

    def _make_hook(self, layer):
        def hook(_module, _inputs, out):
            if isinstance(out, tuple):          # transformers >= 5: (logits, weights, ids)
                ids, w = out[2], out[1]
            else:                               # older: gate is a plain Linear -> logits
                ids, w = self._route_from_logits(out)
            self.chunks[layer].append((ids.detach().to("cpu", torch.int64),
                                       w.detach().to("cpu", torch.float32)))
        return hook

    def _route_from_logits(self, logits):
        top, ids = torch.topk(logits.float(), self.top_k, dim=-1)
        return ids, torch.softmax(top, dim=-1)  # == softmax-all, keep k, renormalize

    def take(self):
        """Return ids [T, L, K] u8 and weights [T, L, K] f16 for the finished request."""
        ids = torch.stack([torch.cat([c[0] for c in ch]) for ch in self.chunks], dim=1)
        w = torch.stack([torch.cat([c[1] for c in ch]) for ch in self.chunks], dim=1)
        self.chunks = [[] for _ in self.gates]
        return ids.numpy().astype(np.uint8), w.numpy().astype(np.float16)


def tiny_model():
    """Random-weight Qwen3-MoE with unit-test shapes (NOT the real geometry)."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    cfg = Qwen3MoeConfig(vocab_size=512, hidden_size=64, intermediate_size=128,
                         moe_intermediate_size=32, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         num_experts=16, num_experts_per_tok=4, norm_topk_prob=True)
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(cfg).eval(), None


def tiny_requests(n):
    g = torch.Generator().manual_seed(1) 
    # is a private random number machine 
    names = list(DOMAINS)
    for r in range(n):
        ids = torch.randint(0, 512, (int(torch.randint(5, 20, (1,), generator=g)),), generator=g)
        yield {"domain": names[r % 3], "split": "calibration" if r % 2 == 0 else "eval"}, ids


def check_prompts(path):
    """Fail fast on bad names, before the expensive model load."""
    with open(path) as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            req = json.loads(line)
            if req["domain"] not in DOMAINS:
                raise ValueError(f"line {number}: unknown domain {req['domain']!r}")
            if req["split"] not in SPLITS:
                raise ValueError(f"line {number}: unknown split {req['split']!r}")


def file_requests(path, tok, thinking):
    with open(path) as f:
        for line in f:
            if line.strip():
                req = json.loads(line)
                msgs = [{"role": "user", "content": req["prompt"]}]
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              enable_thinking=thinking, return_tensors="pt")
                ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
                yield req, ids[0]


def write_trace(path, cfg, top_k, requests):
    num_tokens = sum(len(r["token_ids"]) for r in requests)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIIIQ", MAGIC, VERSION, cfg.num_hidden_layers,
                            cfg.num_experts, top_k, len(requests), num_tokens))
        for r in requests:
            f.write(struct.pack("<IIBBH", len(r["token_ids"]), r["prompt_len"],
                                DOMAINS[r["domain"]], SPLITS[r["split"]], 0))
        for key, dtype in (("token_ids", "<u4"), ("ids", "u1"), ("weights", "<f2")):
            for r in requests:
                np.ascontiguousarray(r[key], dtype=dtype).tofile(f)
    return num_tokens


def open_parts(folder, settings):
    """Create the progress folder, or resume it if it was made with the same settings."""
    path = os.path.join(folder, "settings.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != settings:
            raise ValueError(f"{folder} was made with different settings: {old} != {settings}. "
                             "Use another --out, or delete that folder to start over.")
        return
    os.makedirs(folder, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(settings, f)
    os.replace(path + ".tmp", path)


def save_part(path, token_ids, ids, weights):
    """Write under a temporary name, then rename: a part is either complete or absent."""
    with open(path + ".tmp", "wb") as f:
        np.savez(f, token_ids=token_ids, ids=ids, weights=weights)
    os.replace(path + ".tmp", path)


def load_part(path):
    with np.load(path) as z:
        return z["token_ids"], z["ids"], z["weights"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--prompts", help="JSONL file of requests")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking mode")
    ap.add_argument("--tiny", action="store_true", help="CPU self-test with a random tiny model")
    args = ap.parse_args()

    prompts_hash = None
    if not args.tiny:
        check_prompts(args.prompts)
        with open(args.prompts, "rb") as f:
            prompts_hash = hashlib.sha256(f.read()).hexdigest()
    import transformers
    settings = {"model": "tiny-random" if args.tiny else args.model,
                "transformers": transformers.__version__, "max_new_tokens": args.max_new_tokens,
                "thinking": args.thinking, "prompts_sha256": prompts_hash}
    parts = args.out + ".parts"
    open_parts(parts, settings)

    if args.tiny:
        model, tok = tiny_model()
        source = tiny_requests(6)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     device_map="auto").eval()
        source = file_requests(args.prompts, tok, args.thinking)

    cfg = model.config
    assert cfg.num_experts <= 256, "expert IDs are stored as u8"
    print(f"layers={cfg.num_hidden_layers} experts={cfg.num_experts} "
          f"top_k={cfg.num_experts_per_tok} norm_topk_prob={cfg.norm_topk_prob}")
    rec = RouteRecorder(model)
    assert len(rec.gates) == cfg.num_hidden_layers, "every layer must be MoE"

    requests = []
    with torch.inference_mode():
        for r, (meta, prompt) in enumerate(source):
            part = os.path.join(parts, f"{r:06d}.npz")
            resumed = os.path.exists(part)
            if resumed:
                token_ids, ids, w = load_part(part)
            else:
                out = model.generate(prompt.unsqueeze(0).to(model.device),
                                     max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=getattr(tok, "eos_token_id", None) or 0)
                ids, w = rec.take()
                token_ids = out[0, :-1].cpu().numpy()  # last token never went through the model
                assert ids.shape[0] == len(token_ids), (ids.shape, len(token_ids))
                save_part(part, token_ids, ids, w)
            requests.append({**meta, "token_ids": token_ids, "prompt_len": len(prompt),
                             "ids": ids, "weights": w})
            print(f"  req {r}: {meta['domain']}/{meta['split']} prompt={len(prompt)} "
                  f"total={len(token_ids)}{' (resumed)' if resumed else ''}", flush=True)

    n = write_trace(args.out + ".tmp", cfg, cfg.num_experts_per_tok, requests)
    with open(args.out + ".json", "w") as f:            # sidecar: provenance for benchmarks
        json.dump({**settings, "norm_topk_prob": cfg.norm_topk_prob}, f, indent=2)
    os.replace(args.out + ".tmp", args.out)
    shutil.rmtree(parts)                                # only after the final file is in place
    print(f"wrote {args.out}: {len(requests)} requests, {n} tokens")


if __name__ == "__main__":
    main()
