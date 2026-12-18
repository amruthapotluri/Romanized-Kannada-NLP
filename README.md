# How Well Do Language Models Handle Romanized Kannada?

**LIGN 167 · Deep Learning for Natural Language Understanding · Fall 2026**
**University of California, San Diego · Prof. Alex Warstadt**

## Authors
- Amrutha Potluri
- Tanya Bhat
- Anisha Ramesh
- Samuel Chae

## My role (Amrutha Potluri)

- Built the team's shared 1,500-sentence parallel dataset (native script plus 3 romanizations) from Dakshina.
- Led RQ3, back-transliteration (romanized to native script). Few-shot Sarvam-105B cut character error rate from 55% (dictionary baseline) to 6% on 300 held-out sentences, and stayed under 7.5% across all 3 romanization styles (95% bootstrap CIs). Code is in `rq3/`.

Copied from the team repo [tbhat-ops/LIGN_167_Project](https://github.com/tbhat-ops/LIGN_167_Project).

## Overview

Kannada speakers frequently type in Latin-script romanization rather than the native Kannada script, yet pretrained language models have seen little or no romanized Kannada during training. This project investigates the resulting performance gap across four research questions using the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Roark et al., 2020).

## Research Questions

| RQ | Question | Owner |
|----|----------|-------|
| **RQ1** | How does tokenizer design shape the token cost of romanized vs. native Kannada? | Samuel |
| **RQ2** | How much less probable do models find romanized Kannada, and does the gap track tokenization? | Tanya |
| **RQ3** | Can systems recover native script from romanized input, and what drives their errors? | Amrutha |
| **RQ4** | Do words that Kannada speakers romanize inconsistently cause more model difficulty? | Anisha |

## Repository Structure

```
LIGN_167_Project/
├── README.md
├── rq1/                        # Tokenization Analysis (Samuel)
│   ├── code/
│   └── data/
├── rq2/                        # Zero-Shot Surprisal Evaluation (Tanya)
│   ├── code/
│   └── data/
├── rq3/                        # Back-Transliteration (Amrutha)
│   ├── code/
│   └── data/
└── rq4/                        # Typist Variation (Anisha)
    ├── code/
    └── data/
```

## Models

We evaluate seven pretrained models spanning masked and causal architectures:

| Model | Type | Kannada Coverage |
|-------|------|-----------------|
| mBERT | MLM | 104 languages (incl. Kannada Wikipedia) |
| XLM-RoBERTa | MLM | 100 languages (CommonCrawl Kannada) |
| MuRIL | MLM | 17 Indian languages + Dakshina pairs |
| IndicBERT v2 | MLM | 24 Indian languages |
| kannada-bert | MLM | Kannada only |
| Sarvam-1 | CLM | 10 Indian languages + English |
| Ambari-7B | CLM | Kannada + English bilingual |

## Data

All experiments use a parallel sentence set derived from the Dakshina dataset, with four aligned versions of each sentence:

- **Native** — original Kannada script
- **Human** — crowdworker romanization from Dakshina
- **Deterministic** — rule-based transliteration (fixed akshara→Latin mapping)
- **Lexicon-sampled** — randomly sampled attested romanizations from the Dakshina lexicon

## Key Findings

- **H2a ✅** Every model assigns higher per-word surprisal to romanized text (gap: 5–26 bits/word)
- **H2c ⚠️** Contrary to our hypothesis, deterministic romanization is often *harder* for models than human romanization (4/7 models), possibly because human spellings overlap more with English patterns the models already know
- **RQ3:** Few-shot Sarvam-105B recovers native script at 6% character error rate, against 55% for a dictionary baseline

## Setup

```bash
pip install transformers minicons torch pandas numpy scipy
```

Causal models (Sarvam-1, Ambari-7B) are loaded in 4-bit quantization:
```bash
pip install bitsandbytes accelerate
```

## License

This project uses the Dakshina dataset (CC-BY-SA 4.0). All models are publicly available on HuggingFace.

## Acknowledgments

We thank Prof. Alex Warstadt for guidance throughout this project.
