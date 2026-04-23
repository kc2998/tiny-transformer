# HW3: Transformer is All You Need

**A Tiny Transformer for Next Token Prediction on Shakespeare**

COMS4995 Applied Machine Learning, Spring 2026. Kevin Chen.

This repository implements a minimal decoder only Transformer from scratch in PyTorch, trains it on the Tiny Shakespeare corpus for next token prediction, and uses it as a microscope to study what a two layer attention model actually learns. The focus is mechanistic observation rather than benchmark perplexity. A companion ablation without positional encoding, a five variant hyperparameter sweep, and a runtime and memory profile round out the analysis.

## Overview

At 392 thousand parameters the model reaches a validation perplexity of 32.65 after 90 seconds of training on Apple Silicon. The full analysis covers all five reflection questions in the assignment prompt:

- **How heads specialize.** Layer 0 head 1 becomes a previous token head, layer 1 head 0 becomes a punctuation anchor. Both are canonical mechanistic interpretability patterns that emerge from plain next token training with no attention supervision.
- **How attention evolves.** From uniform initialization, heads settle into distinct attention footprints within the first five epochs and barely move thereafter.
- **What positional encoding does.** Without it, every head collapses into the same uniform distribution and perplexity rises 10.8 percent. The causal mask alone conveys enough position to make the degradation modest, not catastrophic.
- **Which hyperparameters matter.** Learning rate moves perplexity most. Model width has a sublinear effect. Context length results are confounded by total training steps.
- **Where time and memory go.** Backward pass dominates time. Activations dominate memory. Attention scales $O(T^2)$ and is the fundamental ceiling on context length.

## Background

**Next token prediction.** Given a sequence of tokens, predict the token that comes next. The whole Shakespeare corpus becomes one long training signal: for every position `t`, ask the model to predict token `t+1` given tokens 0 through `t`. This single objective is the training signal behind GPT style language models.

**Transformer.** A stack of blocks where each block does two things: (1) self attention mixes information across positions in the sequence, weighted by learned similarity between tokens, and (2) a feed forward network transforms each position individually. Skip connections around each sublayer keep gradients flowing. A causal mask forces the model to only attend to past tokens during language modeling so it cannot peek at the answer.

**Perplexity.** `exp(cross entropy)`. Intuitively the effective number of candidate tokens the model is choosing among at each step. Lower is better. A uniform guesser over a 500 token vocabulary has perplexity 500; our baseline has perplexity 32.65.

## Dataset

The [Tiny Shakespeare corpus](data/shakespeare_tiny_corpus.txt) is 1.1 MB of play dialogue with speaker tags and punctuation preserved. A Byte Pair Encoding tokenizer with a vocabulary cap of 500 compresses the corpus to 582,954 integer tokens. An 80 / 20 split gives 466,363 training tokens and 116,591 validation tokens. Overlapping windows of length 64 with stride 32 produce 14,572 training and 3,642 validation examples. Each window becomes a 64 token input and a 64 token target shifted by one position.

## Model architecture

| Component | Choice |
|---|---|
| Layers | 2 decoder blocks |
| Hidden dimension | 128 |
| Attention heads | 4 (dimension 32 each) |
| Positional encoding | Sinusoidal, not learned |
| Normalization | RMSNorm, pre norm placement |
| Feed forward | SwiGLU, width 256 |
| Residuals | Added around attention and FFN |
| Causal mask | Upper triangular |
| Output head | Linear, weight tied to token embedding |
| Dropout | 0.1 on embeddings, attention, residuals |
| **Total parameters** | **392,320** |

Token embeddings are scaled by `sqrt(d_model)` before adding the positional encoding, as specified in the original Transformer paper. This scaling is essential: omitting it drowns the token signal under the larger sinusoidal values and degrades perplexity substantially.

## Training setup

AdamW with `betas = (0.9, 0.95)`, weight decay 0.01, learning rate `3e-4` with 200 step linear warmup followed by cosine decay to zero. Batch size 64, 15 epochs, gradient clipping at norm 1.0. Seeds for Python, NumPy, and PyTorch fixed at 42. The baseline run completes in 90 seconds on Apple Silicon MPS. Attention matrices for a fixed 32 token probe sequence are snapshot after every epoch, which enables the evolution analysis without retraining.

## Experiments

Seven total runs, each differing from the baseline on at most one axis.

| Run | Final PPL | Parameters | d_model | seq_len | lr | Total steps |
|---|---|---|---|---|---|---|
| **baseline** | **32.65** | 392,320 | 128 | 64 | 3e-4 | 3,450 |
| no PE | 36.16 | 392,320 | 128 | 64 | 3e-4 | 3,450 |
| lr 1e-4 | 45.52 | 392,320 | 128 | 64 | 1e-4 | 3,450 |
| lr 1e-3 | **23.63** | 392,320 | 128 | 64 | 1e-3 | 3,450 |
| d_model 64 | 43.20 | 114,240 | 64 | 64 | 3e-4 | 3,450 |
| seq 32 | 27.59 | 392,320 | 128 | 32 | 3e-4 | 6,850 |
| seq 128 | 38.99 | 392,320 | 128 | 128 | 3e-4 | 1,700 |

## Key results

### Training dynamics and hyperparameter sensitivity

![Training and sensitivity](figures/fig1_training_and_sensitivity.png)

Validation loss tracks training loss cleanly without divergence (panel a). The learning rate sweep is monotonic, not U shaped: larger learning rates always improved perplexity within the range tested, suggesting the canonical `3e-4` default is conservative on this task (panel b). Panel c summarizes all seven runs. Panel d plots perplexity against total optimizer steps and reveals a confound in the context length experiment: shorter sequences generate more windows per epoch because stride is tied to sequence length, so `seq_len=32` runs saw roughly 2x the gradient updates of `seq_len=64`. The apparent "short context wins" result is a training step artifact rather than an architectural preference.

### Attention structure at convergence

![Attention structure](figures/fig2_attention_structure.png)

Panel a shows all eight attention matrices at epoch 15. Two emergent patterns stand out. Layer 0 head 1 (panel b) becomes a sharp previous token head with mean attention distance 2.4 and diagonal mass 0.60, a pattern reported consistently across decoder Transformers of every scale. Layer 1 head 0 (panel c) uses the period at the sentence boundary as a syntactic anchor: every query in the second sentence attends to the single period that ended the first. This is content based rather than distance based, demonstrating that composition across layers lets later heads attend by token identity. The distance against entropy scatter in panel d separates the two layers cleanly: layer 0 heads cluster at low distance and low entropy (local, sharp), layer 1 heads cluster at higher distance and similar entropy (slightly more diffuse but still focused).

### Attention evolution and the role of positional encoding

![Attention evolution and PE ablation](figures/fig3_evolution_and_pe.png)

Every head starts at the uniform attention triangle expected of random softmax (entropy 2.55 nats, distance 8.0). Specialization begins immediately and largely completes by epoch 5 (panels a, b). Eight additional epochs change statistics by less than 10 percent. Inductive biases are captured early, subsequent updates fine tune parameters rather than reshape the attention geometry. Removing positional encoding collapses this entire process. Without a position signal in the input, heads cannot differentiate themselves by distance; the faded dashed lines in panels a and b pile into a narrow band near the random baseline. Panel c makes the gap explicit as a final epoch scatter, and panel d shows the same head under both conditions: sharp subdiagonal with PE, diffuse triangle without.

### Runtime and memory footprint

![Runtime and memory](figures/fig4_runtime_memory.png)

A single training step takes 25.7 ms on MPS: 14.1 ms backward, 9.4 ms forward, 1.8 ms optimizer, 0.3 ms data load (panel a). Within the forward pass, attention blocks cost 1.7x their feed forward counterparts despite having fewer parameters, because attention requires separate memory passes for Q, K, V, softmax, and output projection (panel b). Memory tells a cleaner story: of 51.8 MB total training footprint, 45.8 MB is activations, of which attention scores alone take 8 MB (panel c). Panel d shows the ceiling: attention memory scales as `O(T^2)`, and the three measured runs sit exactly on the theoretical curve. Extrapolating to `seq_len=1024` predicts 2 GB of attention scores at batch 64, which is the fundamental motivation for sparse and flash attention in production language models.

## Repository structure

```
HW3/
├── README.md
├── report/
│   └── report.pdf              5 to 7 page Gradescope submission
├── src/
│   ├── config.py               Hyperparameters, seeds, style constants
│   ├── tokenizer.py            BPE tokenizer, vocabulary capped at 500
│   ├── dataset.py              Sliding window Dataset, 80 / 20 split
│   ├── model.py                TinyTransformer, RMSNorm, SinusoidalPE, CausalMultiHeadSelfAttention, SwiGLU FFN
│   ├── train.py                Training loop, per epoch attention snapshots
│   ├── evaluate.py             Load checkpoint, compute perplexity, sample text
│   ├── analysis.py             Attention metrics, induction probe, runtime and memory profiling
│   └── visualize.py            Nature style figure factory
├── experiments/
│   ├── run_baseline.py         Main training run
│   ├── ablation_no_posenc.py   Positional encoding ablation
│   └── sweep_hparams.py        Learning rate, model size, context length sweep
├── notebooks/
│   └── analysis.ipynb          Regenerates every figure for the report
├── data/
│   └── shakespeare_tiny_corpus.txt
├── figures/                    Four composite PNGs at 300 dpi (plus archive of intermediates)
├── checkpoints/                Model weights and training history per run
├── requirements.txt
├── setup_env.sh
└── run_all.sh                  Full pipeline entry point
```

## Setup and usage

```bash
bash setup_env.sh
```

Requires Python 3.10 or newer. Runs on CPU, CUDA, or Apple Silicon MPS without code changes.

### Run everything end to end

```bash
bash run_all.sh             # tokenizer, baseline, ablation, sweep, all figures
bash run_all.sh quick       # baseline only plus figures
bash run_all.sh figures     # regenerate figures from existing checkpoints
```

### Run individual pieces

```bash
PYTHONPATH=. python -m src.tokenizer           # train the BPE tokenizer
PYTHONPATH=. python -m experiments.run_baseline
PYTHONPATH=. python -m experiments.ablation_no_posenc
PYTHONPATH=. python -m experiments.sweep_hparams
PYTHONPATH=. python -m src.evaluate            # validation perplexity and sample text
```

Checkpoints land in `checkpoints/<run_name>/` with a `model.pt` and `history.json`. The training history JSON contains every metric and every per epoch attention snapshot, so figures can always be regenerated without retraining.

