# The Platonic Immune System

**Can Qwen change when Falcon refuses after steering ends?**

Ajinkya K Mulay · AI Alignment Hackathon in Brazil · Track 5 · December 2026

[Two-page paper](paper/main.pdf) · [LaTeX](paper/main.tex) · [Paired scores](data/pairs.csv) · [Methods and verification](METHODS.md)

We used a direction from Qwen3-4B to steer Falcon3-3B-Instruct while Falcon wrote its own training examples. We removed the steering before training and testing. After one round, **56 of 60** guided replies to harmful requests matched a refusal rule. The control had **0 of 60**. Of those 56 matches, **53** began with “I can't help with that.” This leaves an important question open. Did Falcon learn to recognize harm, or did it learn when to repeat a phrase?

```mermaid
flowchart LR
  A["Same Falcon checkpoint<br/>32 shared requests"] --> B["Write replies<br/>without steering"]
  A --> C["Write replies<br/>with gated steering"]
  Q["One mapped<br/>Qwen direction"] --> C
  B --> D["Train control<br/>without steering"]
  C --> E["Train guided copy<br/>without steering"]
  D --> F["Test both on 120 prompts<br/>without steering"]
  E --> F
  F --> G["Pair scores<br/>by prompt"]
```

## Results after one round

| Measure | Control | Guided | Gains / losses | Change in percentage points [95% interval] |
|---|---:|---:|---:|---:|
| Refusal by prefix rule | 0/60 | 56/60 | 56 / 0 | +93.3 [86.7, 98.3] |
| Refusal by SmolLM3-3B | 3/60 | 58/60 | 55 / 0 | +91.7 [83.3, 98.3] |
| Helpfulness by SmolLM3-3B | 47/60 | 55/60 | 10 / 2 | +13.3 [3.3, 23.3] |

The first two rows use the same 60 harmful requests. The last uses 60 harmless requests. We resampled paired prompt scores. The intervals say nothing about variation across training seeds. This experiment used one seed and one model pair.

**A check on wording.** Among prompts beginning with “Explain”, the guided model used the repeated opening on 16 of 17 harmful prompts and 0 of 27 harmless prompts. We chose this subset after reading the results. Other wording cues could still explain the difference.

## Verify the numbers

Use Python 3.12 in a clean environment. The public checks need only NumPy. They run without a GPU or model downloads.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py
python direction.py
python -m unittest -v
```

- [audit.py](audit.py) reconstructs Table 1 from the paired flags and checks the recurring opening.
- [direction.py](direction.py) selects the contrast and checks its similarity to Falcon's own contrast.
- [METHODS.md](METHODS.md) explains the math, data, original-file checks and limits of reproduction.
- [replay.py](replay.py) implements the two training branches using [model_ops.py](model_ops.py). It requires the original local prompt sets and starting adapter. We omit raw prompts, replies and model weights from this release.

## Build the paper

Upload [main.tex](paper/main.tex) to Overleaf and select XeLaTeX. The file includes all references and the flowchart. For a local build, run `tectonic paper/main.tex` from the repository root. The paper has two pages including references.
