#!/usr/bin/env python3
"""Train a CTC-based ASR system using wav2vec2/WavLM with SpeechBrain.

This script orchestrates the full training pipeline:
1. Parse configuration from HyperPyYAML
2. Prepare dataset manifests (CommonVoice format)
3. Build data pipelines with tokenization
4. Initialize the ASR Brain with dual optimizers
5. Train with CTC loss and LR annealing
6. Evaluate on test set with beam search decoding

Usage:
    python scripts/train.py config/default.yaml --data_folder /path/to/commonvoice/en
    python scripts/train.py config/default.yaml --data_folder /data/cv --language fr --accented_letters True

For distributed training:
    torchrun --nproc_per_node=4 scripts/train.py config/default.yaml --data_folder /data/cv
"""

import logging
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml
from speechbrain.tokenizers.SentencePiece import SentencePiece
from speechbrain.utils.distributed import run_on_main

from src.data.prepare import prepare_common_voice
from src.data.dataset import dataio_prepare
from src.models.asr_brain import ASR
from src.utils.helpers import build_dataloader_kwargs, setup_beam_searcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run the CTC ASR training pipeline."""

    # 1. Parse arguments and load HyperPyYAML config
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    logger.info("Configuration loaded from %s", hparams_file)

    # Initialize distributed training if requested
    sb.utils.distributed.ddp_init_group(run_opts)

    # Create experiment directory
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # 2. Data preparation (main process only to avoid race conditions)
    logger.info("Step 1/6: Preparing dataset manifests...")
    run_on_main(
        prepare_common_voice,
        kwargs={
            "data_folder": hparams["data_folder"],
            "save_folder": hparams["save_folder"],
            "train_tsv_file": hparams["train_tsv_file"],
            "dev_tsv_file": hparams["dev_tsv_file"],
            "test_tsv_file": hparams["test_tsv_file"],
            "accented_letters": hparams["accented_letters"],
            "language": hparams["language"],
            "skip_prep": hparams["skip_prep"],
        },
    )

    # 3. Initialize tokenizer
    logger.info("Step 2/6: Loading HyperPyYAML configuration and tokenizer...")
    tokenizer = SentencePiece(
        model_dir=hparams["save_folder"],
        vocab_size=hparams["output_neurons"],
        annotation_train=hparams["train_csv"],
        annotation_read="wrd",
        model_type=hparams["token_type"],
        character_coverage=hparams["character_coverage"],
    )

    # 4. Build data pipelines
    logger.info("Step 3/6: Constructing dataset pipelines...")
    train_data, valid_data, test_data, train_bsampler, valid_bsampler = dataio_prepare(
        hparams, tokenizer
    )

    # 5. Initialize Brain
    logger.info("Step 4/6: Initializing ASR Brain...")
    asr_brain = ASR(
        modules=hparams["modules"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )
    asr_brain.tokenizer = tokenizer

    # Setup beam search decoder for test
    test_searcher = setup_beam_searcher(hparams, tokenizer)
    hparams["test_searcher"] = test_searcher

    # Build dataloader options
    train_dataloader_opts, valid_dataloader_opts = build_dataloader_kwargs(
        hparams, train_bsampler, valid_bsampler
    )

    # 6. Training
    logger.info("Step 5/6: Starting training loop...")
    asr_brain.fit(
        asr_brain.hparams.epoch_counter,
        train_data,
        valid_data,
        train_loader_kwargs=train_dataloader_opts,
        valid_loader_kwargs=valid_dataloader_opts,
    )

    # 7. Evaluation
    logger.info("Step 6/6: Evaluating on test set...")
    asr_brain.evaluate(
        test_data,
        min_key="WER",
        test_loader_kwargs=hparams["test_dataloader_options"],
    )

    logger.info("Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
