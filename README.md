# CTC ASR Training with SpeechBrain

> Train end-to-end automatic speech recognition models using CTC loss with wav2vec2/WavLM feature extractors and the SpeechBrain toolkit.

## Overview

### What is this?

This workflow trains a speech recognition system that converts spoken audio into text. It uses modern self-supervised speech encoders (wav2vec2, WavLM) as powerful feature extractors, combined with a lightweight DNN head trained with Connectionist Temporal Classification (CTC) loss. The result is a model that can transcribe speech in any language supported by the pretrained encoder.

### Why use this?

Building ASR systems from scratch requires massive amounts of labeled data and compute. This workflow leverages pretrained speech representations that already encode rich acoustic and linguistic knowledge, allowing you to train accurate ASR models with relatively small datasets (tens to thousands of hours). The CTC approach provides a simple encoder-only architecture without requiring an explicit decoder, making it straightforward to train and deploy.

### When to use this?

Use this workflow when you:

- Have an audio speech corpus with transcriptions and need to build an ASR model
- Want a simple, streaming-friendly architecture without an autoregressive decoder
- Want to leverage pretrained wav2vec2 or WavLM representations
- Need to train ASR for a specific language or domain

**Example use cases:**

- Training an English ASR system on Mozilla CommonVoice
- Fine-tuning a multilingual speech encoder for a low-resource language
- Building domain-specific ASR (medical, legal, call center transcription)
- Benchmarking CTC-based ASR across multiple speech corpora

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ with CUDA support (GPU recommended; training on CPU is impractical)
- At least 16 GB GPU memory for WavLM-large (8 GB for wav2vec2-base)
- A CommonVoice dataset download (or compatible corpus)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-speechbrain-speechbrain-ctc-asr-training.git
cd workflow-speechbrain-speechbrain-ctc-asr-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train on English CommonVoice
python scripts/train.py config/default.yaml \
    --data_folder /path/to/CommonVoice/en

# Train on French with accent preservation
python scripts/train.py config/default.yaml \
    --data_folder /path/to/CommonVoice/fr \
    --language fr \
    --accented_letters True \
    --output_neurons 42

# Evaluate a trained model
python scripts/evaluate.py config/default.yaml \
    --data_folder /path/to/CommonVoice/en
```

---

## Project Structure

```
workflow-speechbrain-speechbrain-ctc-asr-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default hyperparameters (WavLM + CTC)
│   └── experiments/
│       └── train_fr_with_wav2vec.yaml  # French-specific overrides
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── prepare.py            # Dataset preparation (TSV -> CSV manifests)
│   │   └── dataset.py            # DynamicItemDataset pipeline construction
│   ├── models/
│   │   ├── __init__.py
│   │   └── asr_brain.py          # ASR Brain subclass (forward, loss, eval)
│   ├── training/
│   │   └── __init__.py
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Beam search setup, dataloader builders
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── evaluate.py               # Standalone evaluation script
└── tests/
    ├── __init__.py
    └── test_data_prepare.py      # Unit tests for data preparation
```

**Why this structure?** This is an ML training workflow, so the repository follows standard ML project conventions: configuration is separated from code, data processing is isolated from model logic, and entry-point scripts live in `scripts/`. The `src/` package groups code by responsibility (data, models, utils), making it easy to extend with new datasets, model architectures, or evaluation strategies.

---

## Configuration

All training parameters are defined in HyperPyYAML files under `config/`. HyperPyYAML extends standard YAML with Python object instantiation (`!new:`), cross-references (`!ref`), and function calls (`!apply:`).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `wav2vec2_hub` | HuggingFace model ID for the pretrained encoder | `microsoft/wavlm-large` |
| `number_of_epochs` | Total training epochs | `30` |
| `lr` | Learning rate for DNN layers | `1.0` |
| `lr_wav2vec` | Learning rate for pretrained encoder | `0.0001` |
| `warmup_steps` | Steps before unfreezing the encoder | `500` |
| `freeze_wav2vec` | Keep the encoder completely frozen | `False` |
| `output_neurons` | Vocabulary size (characters or BPE tokens) | `28` |
| `token_type` | Tokenization: `char`, `bpe`, or `unigram` | `char` |
| `dynamic_batching` | Use duration-based dynamic batching | `True` |
| `precision` | Training precision: `fp16`, `bf16`, or `fp32` | `fp16` |
| `language` | Target language code | `en` |

### Overriding Parameters

Pass overrides on the command line:

```bash
python scripts/train.py config/default.yaml \
    --number_of_epochs 50 \
    --lr_wav2vec 0.00005 \
    --warmup_steps 1000
```

Or create an experiment-specific YAML (see `config/experiments/` for examples).

---

## Detailed Usage

### Step-by-Step Guide

The training pipeline executes six sequential steps:

1. **Data Preparation** — Converts raw corpus files (CommonVoice TSV) into SpeechBrain CSV manifests with columns: ID, duration, wav path, speaker ID, transcription. Runs on the main process only to avoid race conditions.

2. **HyperPyYAML Configuration** — Loads the YAML config file, instantiating all Python objects (model layers, optimizers, schedulers, loss functions) as a single dictionary.

3. **Dataset Pipeline Construction** — Creates `DynamicItemDataset` instances with lazy audio (read + resample) and text (tokenize to BPE/char indices) processing pipelines.

4. **Brain Subclass Initialization** — Instantiates the `ASR` Brain with dual optimizers: AdamW for the pretrained encoder and Adadelta for the DNN layers. The encoder is frozen for the first `warmup_steps`.

5. **Training Loop** — `brain.fit()` iterates over epochs, running `compute_forward()` (wav2vec2 -> DNN -> CTC logits) and `compute_objectives()` (CTC loss + optional WER tracking). Learning rates anneal based on validation loss.

6. **Evaluation** — `brain.evaluate()` loads the best checkpoint (by WER), decodes with beam search, and reports WER/CER.

### Distributed Training

```bash
# Multi-GPU with DistributedDataParallel
torchrun --nproc_per_node=4 scripts/train.py config/default.yaml \
    --data_folder /path/to/data \
    --distributed_launch
```

### Using Different Pretrained Encoders

Change `wav2vec2_hub` to any compatible HuggingFace model:

```bash
# wav2vec2 base
python scripts/train.py config/default.yaml \
    --wav2vec2_hub facebook/wav2vec2-base \
    --wav2vec_output_dim 768 \
    --dnn_neurons 768

# XLS-R multilingual (300M)
python scripts/train.py config/default.yaml \
    --wav2vec2_hub facebook/wav2vec2-xls-r-300m
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions include docstrings with Args/Returns documentation.

---

## References

- [SpeechBrain](https://github.com/speechbrain/speechbrain) — The toolkit this workflow is built on
- [SpeechBrain Documentation](https://speechbrain.readthedocs.io) — Full API reference
- [CommonVoice Dataset](https://commonvoice.mozilla.org/) — Mozilla's open-source speech corpus
- [wav2vec 2.0 Paper](https://arxiv.org/abs/2006.11477) — Self-supervised speech representation learning
- [WavLM Paper](https://arxiv.org/abs/2110.13900) — Large-scale self-supervised pre-training for speech
- [CTC Paper](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — Connectionist Temporal Classification

---

## License

This project follows the SpeechBrain license (Apache 2.0). See the [SpeechBrain repository](https://github.com/speechbrain/speechbrain/blob/main/LICENSE) for details.
