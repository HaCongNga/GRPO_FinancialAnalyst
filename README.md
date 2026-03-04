# 📈 Financial Analyst Signal Prediction with GRPO

Reinforcement fine-tuning of **Qwen2.5-0.5B** using **GRPO** (Group Relative Policy Optimization) to predict **BUY / SELL / NEUTRAL** equity signals like a financial analyst.

---

## Notebooks

| Notebook | Model | Task |
|----------|-------|------|
| `gpt_oss_(20B)_GRPO.ipynb` | GPT-OSS 20B | CUDA kernel optimization (original) |
| `Qwen2.5_(0.5B)_GRPO_FinancialAnalyst.ipynb` | Qwen2.5-0.5B | Financial analyst signal prediction ✅ |

---

## `Qwen2.5_(0.5B)_GRPO_FinancialAnalyst.ipynb` — What it does

This notebook is a **proof-of-concept validation** that a tiny 0.5B language model can learn to produce structured investment signals through reinforcement learning alone — without any supervised fine-tuning.

### Pipeline overview

```
Market data + news headline
        │
        ▼
  Prompt builder  ──►  Qwen2.5-0.5B-Instruct (4-bit LoRA)
                               │
                    ┌──────────▼──────────┐
                    │   GRPO training loop │
                    │  (group 4 outputs,   │
                    │   score via rewards) │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  <think> reasoning  │
                    │  <signal>BUY</signal>│
                    └─────────────────────┘
```

1. **Synthetic dataset** — 900 labelled examples (30 tickers × BUY / SELL / NEUTRAL × noise augmentation), each containing a news headline, 1-day price change %, volume ratio, and RSI-14.
2. **Structured output** — the model is forced to reason in a `<think>` block then emit exactly one token: `BUY`, `SELL`, or `NEUTRAL` inside a `<signal>` tag.
3. **4 reward functions** steer learning: format compliance → valid signal → correct signal → reasoning quality.
4. **GRPO loop** generates 4 completions per prompt, ranks them by cumulative reward, and reinforces the better ones — no labelled answers are fed directly into the loss.
5. **Evaluation** on a held-out test set reports per-class accuracy, F1, and a confusion matrix.

### Purpose of this notebook

> **This is a feasibility study, not a production system.**
>
> The goal is to answer one question: *can GRPO teach a 0.5B model to learn a consistent pattern from reward signals alone, with no direct supervision?*
> If the `reward_correct_signal` metric trends upward over training steps, the answer is yes — and that validates the RL loop before investing in higher-quality data and rewards.

---

## 🔭 Next Steps — Road to a Production Analyst

This proof-of-concept intentionally uses simple, synthetic data and heuristic rewards to keep iteration fast. The path to a genuinely useful analyst model requires three upgrades:

### 1. 🏷️ Better labelling
The current labels are hand-coded from intuition. Real analyst signals need a rigorous, reproducible labelling strategy:
- **Forward-return labelling** — label a sample as `BUY` if the stock outperforms the market by +X% over the next N days, `SELL` if it underperforms by −X%, and `NEUTRAL` otherwise.
- **Analyst consensus** — aggregate ratings from Bloomberg / Refinitiv as a proxy label.
- **Event-driven labelling** — align labels to earnings surprises, guidance changes, or M&A announcements.

### 2. 🎯 Redesign the reward functions
The current rewards are structural (format + correctness). Future rewards should capture **financial quality**:

| Reward | Idea |
|--------|------|
| `reward_alpha_generated` | Score based on simulated PnL from the predicted signal over a forward window |
| `reward_calibration` | Penalise overconfidence — reward consistent signals more than volatile flip-flopping |
| `reward_contrarian_balance` | Penalise if the model collapses to always predicting `BUY` (class imbalance correction) |
| `reward_reasoning_coherence` | Use an LLM-as-judge to score whether the `<think>` block actually justifies the signal |

### 3. 📊 Real data
Replace the synthetic dataset with real financial data pipelines:
- **News**: [Benzinga](https://www.benzinga.com/apis/), [NewsAPI](https://newsapi.org/), SEC 8-K filings.
- **Prices & technicals**: `yfinance`, Polygon.io, or a broker API for RSI, MACD, Bollinger Bands, earnings surprise.
- **Sentiment datasets**: [FinancialPhraseBank](https://huggingface.co/datasets/financial_phrasebank), [FiQA](https://huggingface.co/datasets/BeIR/fiqa), [StockTwits](https://stocktwits.com/).

---

## Why Qwen2.5-0.5B?

| | GPT-OSS 20B | Qwen2.5-0.5B |
|---|---|---|
| Parameters | 20B | 0.5B (40× smaller) |
| VRAM (4-bit) | ~14 GB | ~1.5 GB |
| Free T4 Colab | ❌ | ✅ |

## Quickstart

```bash
pip install unsloth trl datasets scikit-learn
```

Then open `Qwen2.5_(0.5B)_GRPO_FinancialAnalyst.ipynb` and run all cells.

## Output format

The model is trained to respond in a structured format:

```
<think>
Revenue beat and strong guidance suggest continued momentum.
</think>
<signal>BUY</signal>
```

## Reward functions

| Function | Description |
|----------|-------------|
| `reward_format` | Enforces `<think>` + `<signal>` tag structure |
| `reward_valid_signal` | Penalizes missing or invalid signal tokens |
| `reward_correct_signal` | +3 for correct BUY/SELL, +2 for correct NEUTRAL |
| `reward_reasoning_quality` | Rewards non-trivial reasoning in `<think>` block |

## References

- [Unsloth GRPO docs](https://unsloth.ai/docs/new/gpt-oss-reinforcement-learning)
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
