"""Does training on OpenMathInstruct-2 solutions avoid the accuracy drop seen with MATH reference solutions?

Same problems, same recipe; only the solution text differs. Dense Qwen3 base models, LoRA r=32 on all linear layers.
"""
import json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, concatenate_datasets, get_dataset_config_names, load_dataset
from math_verify import parse, verify
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

OUT = Path("/data/exp/ablation"); OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"dense-8B": "Qwen/Qwen3-8B-Base", "dense-4B": "Qwen/Qwen3-4B-Base"}
N_PROBLEMS, STEPS, EVAL_AT, N_TEST, MAX_NEW = 1280, 40, [10, 20, 40], 200, 1024
BATCH, ACCUM, LR, RANK = 8, 4, 1e-4, 32
PROMPT = ("Problem:\n{problem}\n\nSolve the problem step by step. Put the final answer in \\boxed{{}}.\n\n"
          "Solution:\n")

tok = AutoTokenizer.from_pretrained(MODELS["dense-8B"])

# --- data: the same MATH training problems with two kinds of solutions
subjects = get_dataset_config_names("EleutherAI/hendrycks_math")
math_train = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", s, split="train") for s in subjects])
gold = {r["problem"].strip(): r["solution"] for r in math_train}
omi_path = OUT / "omi2_math.json"
if omi_path.exists():
    omi = json.loads(omi_path.read_text())
else:
    omi = {}
    stream = load_dataset("nvidia/OpenMathInstruct-2", split="train", streaming=True)
    t0 = time.time()
    for i, r in enumerate(stream):
        if r["problem_source"] == "math":
            p = r["problem"].strip()
            if p in gold and p not in omi:
                omi[p] = {"solution": r["generated_solution"], "answer": r["expected_answer"]}
        if i % 1_000_000 == 0:
            print(f"scanned {i:,} rows, {len(omi):,} MATH problems matched, {time.time() - t0:.0f}s", flush=True)
        if len(omi) >= 4000:
            break
    omi_path.write_text(json.dumps(omi))
print(f"OpenMathInstruct-2 solutions for {len(omi):,} MATH training problems")

math500 = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(N_TEST))
assert not set(p.strip() for p in math500["problem"]) & set(omi), "test leak"
problems = sorted(omi)
random.Random(0).shuffle(problems)
problems = problems[:N_PROBLEMS]


def fmt_omi(s, a):
    return s if "\\boxed" in s else f"{s.rstrip()}\n\nThe final answer is $\\boxed{{{a}}}$."


DATA = {
    "gold": Dataset.from_list([{"prompt": PROMPT.format(problem=p), "completion": gold[p]} for p in problems]),
    "omi2": Dataset.from_list([{"prompt": PROMPT.format(problem=p), "completion": fmt_omi(omi[p]["solution"], omi[p]["answer"])}
                               for p in problems]),
}
for k, d in DATA.items():
    n = [len(tok(x)["input_ids"]) for x in d["completion"]]
    print(f"{k}: mean completion {np.mean(n):.0f} tokens, median {np.median(n):.0f}")
test_prompts = [PROMPT.format(problem=p) for p in math500["problem"]]
test_gold = [parse(f"${a}$") for a in math500["answer"]]


@torch.no_grad()
def evaluate(model):
    tok.padding_side = "left"
    order = sorted(range(len(test_prompts)), key=lambda i: -len(test_prompts[i]))
    outs = [None] * len(order)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(order), 100):
            ids = order[s:s + 100]
            enc = tok([test_prompts[i] for i in ids], return_tensors="pt", padding=True).to("cuda")
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                               pad_token_id=tok.pad_token_id, stop_strings=["\nProblem:"], tokenizer=tok)
            for i, row in zip(ids, g[:, enc["input_ids"].shape[1]:]):
                outs[i] = tok.decode(row, skip_special_tokens=True).split("\nProblem:")[0]
    correct = [int(bool(verify(gd, parse(o)))) for gd, o in zip(test_gold, outs)]
    lens = [len(tok(o)["input_ids"]) for o in outs]
    return {"acc": float(np.mean(correct)), "mean_len": float(np.mean(lens)),
            "boxed": float(np.mean(["\\boxed" in o for o in outs])), "truncated": float(np.mean([l >= MAX_NEW - 2 for l in lens])),
            "correct": correct, "sample": outs[0][:800]}


class EvalCB(TrainerCallback):
    def __init__(self, res): self.res = res

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step in EVAL_AT:
            model.eval(); r = evaluate(model); model.train()
            self.res[state.global_step] = r
            print(f"  step {state.global_step}: acc {r['acc']:.3f} len {r['mean_len']:.0f} boxed {r['boxed']:.2f}", flush=True)


for name, mid in MODELS.items():
    step0 = None
    for data_name, ds in DATA.items():
        path = OUT / f"{name}__{data_name}.json"
        if path.exists():
            print("skip", path); step0 = step0 or json.loads(path.read_text())["curve"]["0"]; continue
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map={"": 0})
        model.config.use_cache = False
        res = {}
        if step0 is None:
            model.eval(); step0 = evaluate(model)
        res[0] = step0
        print(f"{name} {data_name} step 0: acc {step0['acc']:.3f} len {step0['mean_len']:.0f}", flush=True)
        model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for p in model.parameters():
            if p.requires_grad: p.data = p.data.float()
        tr = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, callbacks=[EvalCB(res)], args=SFTConfig(
            output_dir=str(OUT / "tmp"), max_steps=STEPS, per_device_train_batch_size=BATCH, gradient_accumulation_steps=ACCUM,
            learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=0.03, max_length=2048, bf16=True,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
            save_strategy="no", report_to="none", seed=0))
        tr.train()
        losses = [h["loss"] for h in tr.state.log_history if "loss" in h]
        path.write_text(json.dumps({"model": name, "data": data_name, "curve": res, "train_loss": losses}))
        print(f"{name} {data_name}: " + " | ".join(f"step {s}: {r['acc']:.3f}" for s, r in res.items()), flush=True)
        del tr, model; torch.cuda.empty_cache()
print("DONE")
