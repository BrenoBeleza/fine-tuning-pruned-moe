# Fine-tuning a task-pruned Mixture-of-Experts vs. a dense model of the same size

Given a parameter budget, is it better to fine-tune a pretrained dense model of that size, or a larger pretrained Mixture-of-Experts (MoE) model whose experts were pruned for the task down to the same size? This repository contains the code and results of a study that answers three questions on MATH:

1. Is the pruned MoE better before fine-tuning?
2. Does it converge faster?
3. Is it better after fine-tuning?

`Qwen/Qwen3-30B-A3B-Base` is pruned with REAP (router-weighted expert activation pruning), calibrated on MATH training problems, to the total size of `Qwen/Qwen3-8B-Base` (29 of 128 experts per layer) and of `Qwen/Qwen3-4B-Base` (11 of 128). Every model is fine-tuned with the same LoRA recipe (matched numbers of trainable parameters) on OpenMathInstruct-2 solutions and evaluated on MATH-500 throughout training, with three seeds.

## Results (MATH-500, mean of 3 seeds)

| Model | Total / active parameters | Before fine-tuning | After fine-tuning |
|---|---|---|---|
| Unpruned Qwen3-30B-A3B-Base (not fine-tuned) | 30.5 B / 3.3 B | 0.686 | — |
| Dense Qwen3-8B-Base | 8.2 B / 8.2 B | 0.574 | 0.714 |
| Pruned MoE, 29 of 128 experts | 8.1 B / 3.3 B | 0.320 | 0.653 |
| Dense Qwen3-4B-Base | 4.0 B / 4.0 B | 0.612 | 0.667 |
| Pruned MoE, 11 of 128 experts | 4.0 B / 3.3 B | 0.018 | 0.361 |

At both sizes the dense model is better at the start, along the whole learning curve, and at the end (paired-bootstrap 95 % confidence intervals exclude zero). Details, controls and caveats: [`RESULTS.md`](RESULTS.md).

## Repository structure

```
notebooks/
  pruned_vs_dense_finetuning.ipynb   main experiment: size matching, pruning, fine-tuning, evaluation, analysis
  task_specific_moe_pruning.ipynb    preliminary study: one-shot task-specific expert pruning without fine-tuning
results/
  main/                              main experiment
    runs/*.json                      one file per run: learning curve, per-problem correctness, validation loss,
                                     MMLU, timing; files ending in __sweep.json are learning-rate sweep runs
    summary.csv                      summary table produced by the notebook
    learning_curves.png              learning curves
    step0.json                       evaluation of every arm before fine-tuning
    moe_reference.json               evaluation of the unpruned MoE
    keep_sets/*.json                 experts kept per layer by each pruned model
  pilot/                             pilot run (20 training steps per arm) used to validate the pipeline
  training_data_test/                40-step test: MATH reference solutions vs OpenMathInstruct-2 solutions
scripts/
  training_data_test.py              script of the training-data test
RESULTS.md                           results summary
```

## Reproducing

Hardware: one GPU with 80 GB of memory (the unpruned MoE is 61 GB in bf16). The main notebook takes about 10 hours on one H100, most of it fine-tuning.

1. Training environment (Python 3.12): run the first cell of the notebook, or install `torch transformers trl peft datasets accelerate math-verify matplotlib scipy pandas`.
2. Evaluation environment: vLLM pins its own PyTorch version, so it goes into a separate environment, e.g. `python -m venv /data/venv-vllm && /data/venv-vllm/bin/pip install vllm peft math-verify datasets`. Set `VLLM_PYTHON` in the notebook's parameter cell to that interpreter.
3. Run all cells of `notebooks/pruned_vs_dense_finetuning.ipynb`. The parameter cell holds the configuration used for the results above. Runs are cached in `OUT_DIR`, so an interrupted execution resumes.

`scripts/training_data_test.py` writes to `/data/exp/ablation`; edit `OUT` at the top of the script to change it.

Software versions used for the results: PyTorch 2.15.0 (CUDA 13.2), Transformers 5.26.0, TRL 1.19.0, PEFT 0.22.0; evaluation with vLLM 0.34.0.

## License

Apache-2.0, see [`LICENSE`](LICENSE). The models and datasets used are subject to their own licenses.
