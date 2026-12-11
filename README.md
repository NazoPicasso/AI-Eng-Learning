# Ground Up AI

> Learn AI engineering by building it. A curriculum written by a learner, for learners at the same stage.

![lessons](https://img.shields.io/badge/lessons%20written-1%2F48-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Read it on the site:** https://YOUR-USERNAME.github.io/ground-up-ai/

## Why this exists

Most AI material is written by people who forgot what it felt like to be confused. Here every lesson is written based on what I learned the topic, and every lesson has a "What confused me" section and a "Break it" experiment. The rule is simple: build the small version by hand first, then see what the production library does for you.

Inspired by the structure of [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch). All lessons here are written independently.

## How every lesson works

1. **The problem:** a concrete failure the lesson fixes.
2. **Intuition:** the idea in plain words, no code.
3. **Build it:** from scratch, no frameworks.
4. **Use it:** the same thing with a standard library, compared side by side.
5. **Break it:** one deliberate experiment that fails, and why.
6. **Keep it:** real command output and an artifact you made, so there is evidence it works.

A lesson only counts as done when it passes its [mastery gate](docs/mastery.md).

## Roadmap

```mermaid
flowchart TB
  P0["0 Foundations"] --> P1["1 Math for ML"]
  P1 --> P2["2 Classical ML"]
  P2 --> P3["3 Neural Networks"]
  P3 --> P4["4 Language Models"]
  P4 --> P5["5 Working with LLMs"]
  P5 --> P6["6 Agents"]
  P5 --> P7["7 Ship It"]
  P6 --> P7
  P0 -.applied track.-> P5
```

## Where to start

| Your background | Start at | Estimated time |
|---|---|---|
| New to programming | Phase 0 | ~420 h total |
| Know basic Python, new to ML | Phase 1 | ~380 h |
| Know ML, new to deep learning | Phase 3 | ~270 h |
| Just want to build with LLMs | Phase 0, then jump to Phase 5 | ~85 h |

## Curriculum

### Phase 0: Foundations (6 lessons, ~40 h)

*Python, the terminal, git and testing: the toolbox you will use every single week.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | [Python you actually need: stats from scratch](docs/phases/00-foundations/01-python-toolkit/index.md) | Build | Written |
| 02 | The terminal and git | Learn | Planned |
| 03 | Virtual environments and reproducibility | Build | Planned |
| 04 | NumPy: thinking in arrays | Build | Planned |
| 05 | Loading data and plotting it | Build | Planned |
| 06 | Testing and debugging with pytest | Build | Planned |

### Phase 1: Math for ML (6 lessons, ~50 h)

*Just enough linear algebra, calculus and probability to understand what the code is doing.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | Vectors and dot products | Learn | Planned |
| 02 | Matrices and transformations | Build | Planned |
| 03 | Derivatives and gradients | Learn | Planned |
| 04 | The chain rule | Build | Planned |
| 05 | Probability and distributions | Learn | Planned |
| 06 | Gradient descent | Build | Planned |

### Phase 2: Classical ML (7 lessons, ~60 h)

*The models that still power most production systems, and how to tell whether they work.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | What machine learning actually is | Learn | Planned |
| 02 | Linear regression from scratch | Build | Planned |
| 03 | Logistic regression and classification | Build | Planned |
| 04 | Decision trees | Build | Planned |
| 05 | Evaluating models: metrics and cross-validation | Build | Planned |
| 06 | Overfitting and bias vs variance | Learn | Planned |
| 07 | Your first end-to-end pipeline | Build | Planned |

### Phase 3: Neural Networks (7 lessons, ~70 h)

*Build a network, then an autograd engine, before touching a framework.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | The perceptron | Build | Planned |
| 02 | Multi-layer networks and the forward pass | Build | Planned |
| 03 | Backpropagation by hand | Build | Planned |
| 04 | Build a tiny autograd engine | Build | Planned |
| 05 | Loss functions and activations | Build | Planned |
| 06 | Optimizers and the training loop | Build | Planned |
| 07 | Rebuild it in PyTorch | Build | Planned |

### Phase 4: Language Models (7 lessons, ~75 h)

*From raw text to a small GPT you trained yourself.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | Text processing basics | Build | Planned |
| 02 | Build a BPE tokenizer | Build | Planned |
| 03 | Embeddings | Build | Planned |
| 04 | Attention from scratch | Build | Planned |
| 05 | The transformer block | Build | Planned |
| 06 | Train a tiny GPT | Build | Planned |
| 07 | Sampling and text generation | Build | Planned |

### Phase 5: Working with LLMs (6 lessons, ~45 h)

*Use hosted models well: prompts, structure, retrieval and, above all, evaluation.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | Calling an LLM API | Build | Planned |
| 02 | Prompting patterns | Build | Planned |
| 03 | Structured outputs | Build | Planned |
| 04 | Embeddings and vector search | Build | Planned |
| 05 | Retrieval-augmented generation | Build | Planned |
| 06 | Evaluating LLM apps | Build | Planned |

### Phase 6: Agents (5 lessons, ~40 h)

*Tools, loops, memory and the guardrails that keep them safe.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | Tool calling | Build | Planned |
| 02 | The agent loop, with no framework | Build | Planned |
| 03 | Memory and context management | Build | Planned |
| 04 | Guardrails and safety | Build | Planned |
| 05 | Model Context Protocol basics | Build | Planned |

### Phase 7: Ship It (4 lessons, ~40 h)

*Package, serve, monitor, and put something real online.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | Packaging and Docker | Build | Planned |
| 02 | Serving a model or app behind an API | Build | Planned |
| 03 | Monitoring, logging and cost | Build | Planned |
| 04 | Capstone | Build | Planned |

## Run the code

```bash
git clone https://github.com/YOUR-USERNAME/ground-up-ai.git
cd ground-up-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/verify_env.py
python docs/phases/00-foundations/01-python-toolkit/code/stats_toolkit.py
pytest docs -q
```

All commands run from the repository root.

## Contributing

Spotted a mistake or a confusing explanation? Open an issue. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT for code. Prose is MIT as well unless a page says otherwise.
