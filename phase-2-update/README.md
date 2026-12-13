# Ground Up AI

> A hands-on AI engineering curriculum with runnable code, tests and mastery gates, built in public by someone learning it for real.

![lessons](https://img.shields.io/badge/lessons%20written-19%2F48-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Read it on the site:** https://YOUR-USERNAME.github.io/ground-up-ai/

## Why this exists

I am learning AI engineering properly, from scratch, and building the curriculum I wish I had. Every lesson follows one rule: build the small version by hand first, then see what the production library does for you, then break it on purpose and explain why.

## How this content is made

Lesson drafts, code and tests are written with AI assistance (Claude, by Anthropic). Everything is run before it is published, the tests run in CI on every push, and the evidence blocks contain real output. The **What confused me** sections are my own first-hand notes from working through each lesson.

The content is original. Only the general idea of a build-first curriculum is borrowed from [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch).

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
| 02 | [The terminal and git](docs/phases/00-foundations/02-terminal-and-git/index.md) | Learn | Written |
| 03 | [Virtual environments and reproducibility](docs/phases/00-foundations/03-virtual-environments/index.md) | Build | Written |
| 04 | [NumPy: thinking in arrays](docs/phases/00-foundations/04-numpy-basics/index.md) | Build | Written |
| 05 | [Loading data and plotting it](docs/phases/00-foundations/05-data-and-plots/index.md) | Build | Written |
| 06 | [Testing and debugging with pytest](docs/phases/00-foundations/06-testing-and-debugging/index.md) | Build | Written |

### Phase 1: Math for ML (6 lessons, ~50 h)

*Just enough linear algebra, calculus and probability to understand what the code is doing.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | [Vectors and dot products](docs/phases/01-math/01-vectors-and-dot-products/index.md) | Learn | Written |
| 02 | [Matrices and transformations](docs/phases/01-math/02-matrices-and-transformations/index.md) | Build | Written |
| 03 | [Derivatives and gradients](docs/phases/01-math/03-derivatives-and-gradients/index.md) | Learn | Written |
| 04 | [The chain rule](docs/phases/01-math/04-chain-rule/index.md) | Build | Written |
| 05 | [Probability and distributions](docs/phases/01-math/05-probability-basics/index.md) | Learn | Written |
| 06 | [Gradient descent](docs/phases/01-math/06-gradient-descent/index.md) | Build | Written |

### Phase 2: Classical ML (7 lessons, ~60 h)

*The models that still power most production systems, and how to tell whether they work.*

| # | Lesson | Type | Status |
|---|--------|------|--------|
| 01 | [What machine learning actually is](docs/phases/02-classical-ml/01-what-is-ml/index.md) | Learn | Written |
| 02 | [Linear regression from scratch](docs/phases/02-classical-ml/02-linear-regression/index.md) | Build | Written |
| 03 | [Logistic regression and classification](docs/phases/02-classical-ml/03-logistic-regression/index.md) | Build | Written |
| 04 | [Decision trees](docs/phases/02-classical-ml/04-decision-trees/index.md) | Build | Written |
| 05 | [Evaluating models: metrics and cross-validation](docs/phases/02-classical-ml/05-evaluating-models/index.md) | Build | Written |
| 06 | [Overfitting and bias vs variance](docs/phases/02-classical-ml/06-overfitting-and-bias-variance/index.md) | Learn | Written |
| 07 | [Your first end-to-end pipeline](docs/phases/02-classical-ml/07-first-ml-pipeline/index.md) | Build | Written |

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

New to Python or git? Read [Getting started](https://YOUR-USERNAME.github.io/ground-up-ai/getting-started/) first.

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
