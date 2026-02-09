#!/usr/bin/env python3
"""Evaluate a trained CTC ASR model on a test set.

Loads a trained checkpoint and runs evaluation with beam search decoding,
computing WER and CER metrics.

Usage:
    python scripts/evaluate.py config/default.yaml --data_folder /path/to/data --test_only
    python scripts/evaluate.py config/default.yaml --data_folder /data/cv --test_csv /data/cv/test.csv
"""

import logging
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml
from speechbrain.tokenizers.SentencePiece import SentencePiece

from src.data.dataset import dataio_prepare
from src.models.asr_brain import ASR
from src.utils.helpers import setup_beam_searcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run evaluation on a trained CTC ASR model."""

    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    logger.info("Loading configuration from %s", hparams_file)

    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Load tokenizer
    tokenizer = SentencePiece(
        model_dir=hparams["save_folder"],
        vocab_size=hparams["output_neurons"],
        annotation_train=hparams["train_csv"],
        annotation_read="wrd",
        model_type=hparams["token_type"],
        character_coverage=hparams["character_coverage"],
    )

    # Build datasets
    _, _, test_data, _, _ = dataio_prepare(hparams, tokenizer)

    # Initialize Brain and load best checkpoint
    asr_brain = ASR(
        modules=hparams["modules"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )
    asr_brain.tokenizer = tokenizer

    # Setup beam search
    test_searcher = setup_beam_searcher(hparams, tokenizer)
    hparams["test_searcher"] = test_searcher

    # Evaluate
    logger.info("Running evaluation with beam search decoding...")
    asr_brain.evaluate(
        test_data,
        min_key="WER",
        test_loader_kwargs=hparams["test_dataloader_options"],
    )

    logger.info("Evaluation complete. Results written to %s", hparams["test_wer_file"])


if __name__ == "__main__":
    main()
