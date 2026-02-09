"""
Dataset pipeline construction for CTC ASR training.

Builds SpeechBrain DynamicItemDataset instances with audio and text processing
pipelines using @takes/@provides decorators. Supports sorting strategies and
dynamic batching for efficient training.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torchaudio

import speechbrain as sb
from speechbrain.dataio.dataset import DynamicItemDataset

logger = logging.getLogger(__name__)


def dataio_prepare(
    hparams: Dict[str, Any],
    tokenizer: Any,
) -> Tuple[DynamicItemDataset, DynamicItemDataset, DynamicItemDataset, Any, Any]:
    """Build train/valid/test datasets with audio and text pipelines.

    Creates DynamicItemDataset instances from CSV manifests and attaches
    lazy-evaluated processing pipelines:
    - Audio pipeline: reads WAV, resamples to target sample rate
    - Text pipeline: tokenizes transcription into BPE/char indices

    Args:
        hparams: Hyperparameters dict from HyperPyYAML. Required keys:
            - data_folder: root data directory
            - train_csv, valid_csv, test_csv: paths to CSV manifests
            - sample_rate: target audio sample rate
            - sorting: one of "ascending", "descending", "random"
            - avoid_if_longer_than: max utterance duration in seconds
            - dataloader_options: DataLoader configuration
            - dynamic_batching: whether to use dynamic batch sampler
            - bos_index, eos_index: special token indices
        tokenizer: SentencePiece tokenizer instance with .sp attribute.

    Returns:
        Tuple of (train_data, valid_data, test_data,
        train_batch_sampler, valid_batch_sampler).
        Batch samplers are None if dynamic_batching is False.

    Example:
        >>> train, valid, test, train_bs, valid_bs = dataio_prepare(hparams, tokenizer)
    """
    data_folder = hparams["data_folder"]

    # 1. Load datasets from CSV
    train_data = DynamicItemDataset.from_csv(
        csv_path=hparams["train_csv"],
        replacements={"data_root": data_folder},
    )

    # Apply sorting strategy
    sorting = hparams.get("sorting", "random")
    max_duration = hparams.get("avoid_if_longer_than", 10.0)

    if sorting == "ascending":
        train_data = train_data.filtered_sorted(
            sort_key="duration",
            key_max_value={"duration": max_duration},
        )
        hparams["dataloader_options"]["shuffle"] = False
    elif sorting == "descending":
        train_data = train_data.filtered_sorted(
            sort_key="duration",
            reverse=True,
            key_max_value={"duration": max_duration},
        )
        hparams["dataloader_options"]["shuffle"] = False
    elif sorting == "random":
        pass
    else:
        raise ValueError(f"sorting must be 'random', 'ascending', or 'descending', got '{sorting}'")

    valid_data = DynamicItemDataset.from_csv(
        csv_path=hparams["valid_csv"],
        replacements={"data_root": data_folder},
    )
    valid_data = valid_data.filtered_sorted(sort_key="duration")

    test_data = DynamicItemDataset.from_csv(
        csv_path=hparams["test_csv"],
        replacements={"data_root": data_folder},
    )
    test_data = test_data.filtered_sorted(sort_key="duration")

    datasets = [train_data, valid_data, test_data]

    # 2. Define audio pipeline
    sample_rate = hparams["sample_rate"]

    @sb.utils.data_pipeline.takes("wav")
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline(wav: str) -> torch.Tensor:
        """Load audio and resample to target sample rate."""
        info = torchaudio.info(wav)
        sig = sb.dataio.dataio.read_audio(wav)
        if info.sample_rate != sample_rate:
            sig = torchaudio.transforms.Resample(
                info.sample_rate, sample_rate
            )(sig)
        return sig

    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline)

    # 3. Define text pipeline
    bos_index = hparams["bos_index"]
    eos_index = hparams["eos_index"]

    @sb.utils.data_pipeline.takes("wrd")
    @sb.utils.data_pipeline.provides("tokens_list", "tokens_bos", "tokens_eos", "tokens")
    def text_pipeline(wrd: str):
        """Tokenize transcription into token indices with BOS/EOS markers."""
        tokens_list = tokenizer.sp.encode_as_ids(wrd)
        yield tokens_list
        tokens_bos = torch.LongTensor([bos_index] + tokens_list)
        yield tokens_bos
        tokens_eos = torch.LongTensor(tokens_list + [eos_index])
        yield tokens_eos
        tokens = torch.LongTensor(tokens_list)
        yield tokens

    sb.dataio.dataset.add_dynamic_item(datasets, text_pipeline)

    # 4. Set output keys
    sb.dataio.dataset.set_output_keys(
        datasets,
        ["id", "sig", "tokens_bos", "tokens_eos", "tokens"],
    )

    # 5. Dynamic batching (optional)
    train_batch_sampler = None
    valid_batch_sampler = None

    if hparams.get("dynamic_batching", False):
        from speechbrain.dataio.sampler import DynamicBatchSampler

        train_batch_sampler = DynamicBatchSampler(
            train_data,
            length_func=lambda x: x["duration"],
            **hparams["dynamic_batch_sampler_train"],
        )
        valid_batch_sampler = DynamicBatchSampler(
            valid_data,
            length_func=lambda x: x["duration"],
            **hparams["dynamic_batch_sampler_valid"],
        )

    return train_data, valid_data, test_data, train_batch_sampler, valid_batch_sampler
