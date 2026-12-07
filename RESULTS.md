# Results — fine-tuning a task-pruned MoE vs a dense model of the same size

Run of `notebooks/pruned_vs_dense_finetuning.ipynb` on one H100 80 GB, 2026-12-05 04:59–14:45 UTC. Figure: `results/main/learning_curves.png`; summary table: `results/main/summary.csv`; per-run curves: `results/main/runs/*.json`.

## Setup in one paragraph

`Qwen/Qwen3-30B-A3B-Base` was pruned with REAP (calibrated on 512 MATH training problems + its own answers) to the total size of `Qwen/Qwen3-8B-Base` (29 of 128 experts, 8.11 B vs 8.19 B) and of `Qwen/Qwen3-4B-Base` (11 of 128 experts, 4.03 B vs 4.02 B). Every arm was fine-tuned with the same recipe: LoRA on attention and MLP/expert projections (trainable parameters matched: 87 M vs 89 M at 8 B, 66 M vs 67 M at 4 B; router frozen), 2 epochs (432 steps, batch 32) on 6,882 MATH training problems with OpenMathInstruct-2 solutions, learning rate chosen per arm by validation loss (all arms chose 4e-4), 3 seeds. Evaluation: MATH-500 with `math-verify` (all 500 problems at the start and the end, a fixed 200-problem subset at 5, 10, 25, 50 and 75 % of training), MMLU (500 questions) before and after, all with vLLM.

## Main numbers (MATH-500, all 500 problems, mean of 3 seeds)

| Arm | Total / active params | Before fine-tuning | After fine-tuning | Seed range (final) |
|---|---|---|---|---|
| Unpruned Qwen3-30B-A3B-Base (reference, not trained) | 30.5 B / 3.3 B | 0.686 | — | — |
| Dense Qwen3-8B-Base | 8.2 B / 8.2 B | 0.574 | **0.714** | 0.710–0.718 |
| Pruned MoE, 29 of 128 experts | 8.1 B / 3.3 B | 0.320 | **0.653** | 0.648–0.656 |
| Dense Qwen3-4B-Base | 4.0 B / 4.0 B | 0.612 | **0.667** | 0.666–0.668 |
| Pruned MoE, 11 of 128 experts | 4.0 B / 3.3 B | 0.018 | **0.361** | 0.354–0.364 |

## Answers to the three questions

Differences are dense minus pruned, with 95 % paired-bootstrap confidence intervals over the 500 problems (correctness averaged over seeds).

| Question | 8 B point | 4 B point |
|---|---|---|
| **Q1. Is the pruned model better at the start?** | No. Dense +0.254 [+0.208, +0.300], McNemar p = 5e-24 | No. Dense +0.594 [+0.550, +0.638], p = 2e-86 |
| **Q2. Does it converge faster?** | No. Area under the accuracy curve: dense +0.070 [+0.043, +0.100]. The pruned model gains more in absolute terms early (+0.237 in the first 22 steps vs +0.057), but needs more steps to reach 90 % of its own final accuracy (58 vs 29) and never reaches the dense model's final accuracy | No. Area under the curve: dense +0.347 [+0.305, +0.390]. Steps to 90 % of own final: 252 vs 15 |
| **Q3. Is it better at the end?** | No. Dense +0.061 [+0.035, +0.089] | No. Dense +0.306 [+0.272, +0.340] |

**Answer: at the same total size, fine-tuning the dense model is better at the start, along the whole curve, and at the end, at both size points.** Fine-tuning recovers much of what pruning removed (8 B: 0.320 → 0.653, close to the unpruned MoE's 0.686; 4 B: 0.018 → 0.361), but the gap to the dense model does not close within 432 steps. The pruned 8 B MoE ends level with dense Qwen3-4B, a model half its size (dense 4 B minus pruned 8 B: +0.014 [−0.013, +0.042]).

## Controls at 8 B (one seed each)

| Pruned arm (29 of 128 experts) | Before | After |
|---|---|---|
| REAP, MATH calibration (main arm) | 0.320 | 0.653 |
| REAP, generic C4 calibration | 0.058 | 0.386 |
| Random experts | 0.004 | 0.148 |

Which experts are kept still matters after fine-tuning: task-calibrated selection ends 27 points above C4-calibrated selection and 51 points above random selection. Fine-tuning does not wash out the pruning criterion at this scale of training (≈ 6 M tokens), in contrast with SlimQwen's continued pre-training result.

## Off-task ability (MMLU, 500 questions)

| Arm | Before | After |
|---|---|---|
| Unpruned MoE | 0.778 | — |
| Dense 8 B | 0.714 | 0.715 |
| Pruned 8 B | 0.372 | 0.381 |
| Dense 4 B | 0.712 | 0.704 |
| Pruned 4 B | 0.196 | 0.303 |

Task-specific pruning removes most general knowledge (0.778 → 0.372 at 8 B), as the pruning papers report; fine-tuning on math does not bring it back. Dense models keep MMLU unchanged.

## Cost

- **Training time per run** (432 steps, evaluation excluded): dense 8 B 0.39 h, pruned 8 B 0.41 h, dense 4 B 0.28 h, pruned 4 B 0.38 h. Despite 3.3 B active parameters, the pruned MoE is not cheaper to train with `transformers` + PEFT (expert dispatch and per-expert LoRA overhead).
- **Generation throughput** (vLLM, final evaluation): dense 8 B 9.8 k tok/s vs pruned 8 B 8.4 k; dense 4 B 13.0 k vs pruned 4 B 10.5 k. `transformers` batch 32: 440 vs 229 tok/s (8 B), 858 vs 332 (4 B). So the pruned MoE has no speed advantage in these engines either, even though it computes fewer parameters per token.
- **Memory**: equal by construction (peak training memory 27.6 vs 25.9 GB at 8 B).

## Caveats

- One model family (Qwen3) and one task (MATH). Two size points, both with aggressive pruning (23 % and 9 % of experts kept). Milder pruning (e.g. 50 % kept, ≈ 15.6 B, against a dense 14 B) is where a pruned MoE is most likely to compete and was not tested here.
- LoRA, not full fine-tuning; 432 steps (≈ 6 M tokens). Longer training or full fine-tuning may narrow the gap; [2609.06076](https://arxiv.org/abs/2609.06076) found full-parameter adjustment recovers more than restricted scopes.
- The learning-rate grid was capped at 4e-4 and every arm chose the cap; the pruned arms' validation loss was still improving with the rate (after 120 steps: pruned 8 B 0.472 / 0.455 / 0.442 / 0.435, pruned 4 B 0.751 / 0.682 / 0.633 / 0.601 for 5e-5 / 1e-4 / 2e-4 / 4e-4), so their optimum may be higher. This is conservative for the pruned arms.
- The router was frozen, because vLLM does not apply adapters on the router (checked against PEFT: per-token log-probability gap 0.101 nats with a router adapter vs 0.034 without); training it might help the pruned arms.
- Intermediate checkpoints use a 200-problem subset; start and end use all 500.
- Controls have one seed.

## Suggested next steps

1. A mild-pruning size point (keep 50–62 % of experts, against dense Qwen3-14B), where the pruned MoE starts much closer to the unpruned model.
2. Distillation from the unpruned MoE (logit KD) instead of SFT on external solutions; it targets exactly what pruning removed.
3. Full fine-tuning at the 4 B point (fits one H100 with an 8-bit optimizer), and a trained router (evaluated with merged weights for every arm).
4. A second, cheaper task (BANKING77, EN→PT translation, or MedMCQA) to test whether the result depends on the task.
