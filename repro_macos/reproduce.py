"""Score the released MiniOneRec Industrial checkpoint on the released test data."""
import argparse
from ast import literal_eval
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


RESPONSE = "### Response:\n"
INSTRUCTION = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request. "
    "\n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"
)
CATEGORY = "Industrial_and_Scientific"
KS = (5, 10, 20, 50)


def prompt_ids(tokenizer, history):
    # Preserve upstream EvalSidDataset's two-part Qwen instruction format.
    question = (
        "Can you predict the next possible item the user may expect, given the "
        "following chronological interaction history: " + ", ".join(history)
    )
    first = tokenizer.encode(INSTRUCTION, add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        first.insert(0, tokenizer.bos_token_id)
    return first + tokenizer.encode(
        f"### User Input: \n{question}\n\n{RESPONSE}", add_special_tokens=False,
    )


def catalog_trie(tokenizer, mapping):
    response = tokenizer.encode(RESPONSE, add_special_tokens=False)
    children = defaultdict(set)
    terminal = {}
    for sid in mapping:
        ids = tokenizer.encode(RESPONSE + sid + "\n", add_special_tokens=False)
        if ids[:len(response)] != response:
            raise ValueError(f"Unexpected tokenizer boundary for {sid}")
        seq = tuple(ids[len(response):] + [tokenizer.eos_token_id])
        if seq in terminal:
            raise ValueError(f"Two SID strings encode to the same token sequence: {sid}")
        terminal[seq] = sid
        for depth, token in enumerate(seq):
            children[seq[:depth]].add(token)
    lengths = {len(seq) for seq in terminal}
    if len(lengths) != 1:
        raise ValueError("This evaluator expects the fixed-length Industrial SID catalog")
    return {p: tuple(sorted(tokens)) for p, tokens in children.items()}, terminal, lengths.pop()


def pad(inputs, eos, device):
    width = max(map(len, inputs))
    ids = torch.tensor([[eos] * (width - len(ids)) + ids for ids in inputs], device=device)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in inputs], device=device)
    return ids, mask


@torch.inference_mode()
def beam_search(model, ids, mask, children, terminal, depth, width):
    """Fixed-length constrained beam search, with one prefill per prompt."""
    device = ids.device
    batch = ids.shape[0]
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    result = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True, logits_to_keep=1)
    cache = result.past_key_values
    beams = [(owner, (), 0.0) for owner in range(batch)]
    by_owner = [[] for _ in range(batch)]
    for step in range(depth):
        row_ids, token_ids = [], []
        for row, (_, prefix, _) in enumerate(beams):
            tokens = children[prefix]
            row_ids.extend([row] * len(tokens))
            token_ids.extend(tokens)
        logits = result.logits[:, -1].float().log_softmax(dim=-1)
        scores = logits[torch.tensor(row_ids, device=device), torch.tensor(token_ids, device=device)].tolist()
        if not all(map(math.isfinite, scores)):
            raise RuntimeError(f"Non-finite logits at SID step {step}")
        by_owner = [[] for _ in range(batch)]
        for row, token, score in zip(row_ids, token_ids, scores, strict=True):
            owner, prefix, cumulative = beams[row]
            by_owner[owner].append((cumulative + score, row, token, prefix + (token,)))
        for group in by_owner:
            group.sort(key=lambda x: x[0], reverse=True)
            del group[width:]
        if step + 1 == depth:
            break

        flat = [(owner, score, row, token, prefix) for owner, group in enumerate(by_owner)
                for score, row, token, prefix in group]
        parents = torch.tensor([row for _, _, row, _, _ in flat], device=device)
        next_ids = torch.tensor([[token] for _, _, _, token, _ in flat], device=device)
        cache.reorder_cache(parents)
        mask = mask.index_select(0, parents)
        positions = mask.sum(-1, keepdim=True)
        mask = torch.cat((mask, mask.new_ones((len(flat), 1))), dim=-1)
        result = model(input_ids=next_ids, attention_mask=mask, position_ids=positions,
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        beams = [(owner, prefix, score) for owner, score, _, _, prefix in flat]
    return [[terminal[prefix] for _, _, _, prefix in group] for group in by_owner]


@torch.inference_mode()
def reference_beam(model, ids, mask, children, terminal, depth, width, eos):
    start = ids.shape[1]

    def allowed(_row, tokens):
        return list(children[tuple(tokens[start:].tolist())])

    result = model.generate(
        input_ids=ids, attention_mask=mask, do_sample=False, num_beams=width,
        num_return_sequences=width, length_penalty=0.0, max_new_tokens=depth,
        eos_token_id=eos, pad_token_id=eos, prefix_allowed_tokens_fn=allowed,
    )
    return [[terminal[tuple(row[start:].tolist())] for row in result[i:i+width]]
            for i in range(0, len(result), width)]


def metrics(outputs, targets):
    ranks = [pred.index(target) + 1 if target in pred else math.inf
             for pred, target in zip(outputs, targets, strict=True)]
    n = len(ranks)
    return {f"{name}@{k}": sum((1.0 if name == "hr" else 1 / math.log2(rank + 1))
                                for rank in ranks if rank <= k) / n
            for k in KS for name in ("hr", "ndcg")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=128, help="0 uses the full official test split")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beam-width", type=int, choices=[10, 20, 50], default=50)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--check-beam", action="store_true", help="Compare first two prompts with HF beam search")
    args = ap.parse_args()
    if args.limit < 0 or args.batch_size <= 0:
        ap.error("--limit must be nonnegative and --batch-size must be positive")

    data = args.repo / "data" / "Amazon"
    test_file = next((data / "test").glob(f"{CATEGORY}*.csv"))
    train_file = next((data / "train").glob(f"{CATEGORY}*.csv"))
    info_file = next((data / "info").glob(f"{CATEGORY}*.txt"))
    mapping = defaultdict(set)
    for line in info_file.read_text(encoding="utf-8").splitlines():
        sid, _, product = line.split("\t", 2)
        mapping[sid].add(product)
    with test_file.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with train_file.open(encoding="utf-8", newline="") as f:
        counts = Counter(row["item_sid"] for row in csv.DictReader(f) if row["item_sid"] in mapping)
    indices = list(range(len(rows)))
    if args.limit and args.limit < len(rows):
        indices = sorted(random.Random(args.seed).sample(indices, args.limit))
    samples = [rows[i] for i in indices]
    for row in samples:
        if row["item_id"] not in mapping[row["item_sid"]]:
            raise ValueError("Test ID and SID disagree with catalog")
    targets = [row["item_sid"] for row in samples]

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    children, terminal, depth = catalog_trie(tokenizer, mapping)
    prompts = [prompt_ids(tokenizer, literal_eval(row["history_item_sid"])) for row in samples]
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    torch.set_num_threads(6)
    started = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=dtype, local_files_only=True, attn_implementation="eager",
    ).to(device).eval()
    load_seconds = perf_counter() - started
    print(f"Loaded {device}/{dtype}, test={len(rows)}, selected={len(samples)}, "
          f"catalog={len(terminal)} SID, depth={depth}, beam={args.beam_width}", flush=True)

    check = None
    if args.check_beam:
        ids, mask = pad(prompts[:2], tokenizer.eos_token_id, device)
        ours = beam_search(model, ids, mask, children, terminal, depth, args.beam_width)
        try:
            reference = reference_beam(model, ids, mask, children, terminal, depth, args.beam_width, tokenizer.eos_token_id)
            check = [{"same_top10": a[:10] == b[:10], "top10_overlap": len(set(a[:10]) & set(b[:10]))}
                     for a, b in zip(ours, reference, strict=True)]
        except KeyError as error:
            check = {"error": "Reference generate returned a non-catalog sequence", "tokens": str(error)}
        print(f"Beam check: {check}", flush=True)

    outputs = []
    start_eval = perf_counter()
    for start in range(0, len(prompts), args.batch_size):
        ids, mask = pad(prompts[start:start + args.batch_size], tokenizer.eos_token_id, device)
        outputs.extend(beam_search(model, ids, mask, children, terminal, depth, args.beam_width))
        print(f"{len(outputs)}/{len(prompts)} done in {perf_counter() - start_eval:.1f}s", flush=True)
    seconds = perf_counter() - start_eval
    if any(len(pred) != args.beam_width or len(set(pred)) != len(pred) for pred in outputs):
        raise RuntimeError("Beam output count or uniqueness check failed")
    popular = [sid for sid, _ in sorted(counts.items(), key=lambda p: (-p[1], p[0]))[:args.beam_width]]
    report = {
        "checkpoint_source": "https://huggingface.co/kkknight/MiniOneRec/tree/main/Industrial_ckpt",
        "data_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "dataset": CATEGORY, "full_test_rows": len(rows), "evaluated_rows": len(samples), "seed": args.seed,
        "device": device, "dtype": str(dtype), "torch": torch.__version__, "transformers": transformers.__version__,
        "beam_width": args.beam_width, "batch_size": args.batch_size,
        "catalog_products": sum(map(len, mapping.values())), "catalog_unique_sids": len(mapping),
        "ambiguous_catalog_sids": sum(len(v)>1 for v in mapping.values()),
        "test_targets_with_ambiguous_sid": sum(len(mapping[t])>1 for t in targets),
        "predicted_sids": sum(map(len, outputs)),
        "invalid_sids": sum(sid not in mapping for preds in outputs for sid in preds),
        "checkpoint_load_seconds": round(load_seconds, 2), "evaluation_seconds": round(seconds, 2),
        "metrics": {k:v for k,v in metrics(outputs,targets).items() if int(k.split("@")[1])<=args.beam_width},
        "train_target_popularity_baseline": {
            k:v for k,v in metrics([popular]*len(targets),targets).items() if int(k.split("@")[1])<=args.beam_width},
        "hf_beam_check": check,
        "predictions": [{"row": i, "target_sid": t, "prediction": pred}
                        for i,t,pred in zip(indices, targets, outputs, strict=True)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "predictions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
