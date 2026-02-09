"""
Utility functions for the CTC ASR training workflow.

Provides helper functions for configuration management, beam search setup,
and dataloader construction.
"""

import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def setup_beam_searcher(hparams: Dict[str, Any], tokenizer: Any) -> Any:
    """Initialize the CTC beam search decoder for test-time evaluation.

    Args:
        hparams: Hyperparameters dict containing ``test_beam_search`` config.
        tokenizer: SentencePiece tokenizer with .sp attribute.

    Returns:
        Configured CTCBeamSearcher instance.
    """
    from speechbrain.decoders.ctc import CTCBeamSearcher

    vocab_list = [
        tokenizer.sp.id_to_piece(i) for i in range(tokenizer.sp.vocab_size())
    ]

    return CTCBeamSearcher(
        **hparams["test_beam_search"],
        vocab_list=vocab_list,
    )


def build_dataloader_kwargs(
    hparams: Dict[str, Any],
    train_batch_sampler: Optional[Any],
    valid_batch_sampler: Optional[Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build DataLoader keyword arguments, handling dynamic batching.

    Args:
        hparams: Hyperparameters dict.
        train_batch_sampler: Dynamic batch sampler for training (or None).
        valid_batch_sampler: Dynamic batch sampler for validation (or None).

    Returns:
        Tuple of (train_dataloader_opts, valid_dataloader_opts).
    """
    train_dataloader_opts = hparams["dataloader_options"]
    valid_dataloader_opts = hparams["test_dataloader_options"]

    if train_batch_sampler is not None:
        collate_fn = train_dataloader_opts.get("collate_fn")
        train_dataloader_opts = {
            "batch_sampler": train_batch_sampler,
            "num_workers": hparams.get("num_workers", 4),
        }
        if collate_fn is not None:
            train_dataloader_opts["collate_fn"] = collate_fn

    if valid_batch_sampler is not None:
        collate_fn = valid_dataloader_opts.get("collate_fn")
        valid_dataloader_opts = {"batch_sampler": valid_batch_sampler}
        if collate_fn is not None:
            valid_dataloader_opts["collate_fn"] = collate_fn

    return train_dataloader_opts, valid_dataloader_opts
