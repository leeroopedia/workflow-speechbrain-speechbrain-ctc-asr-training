"""
CTC ASR Brain subclass for SpeechBrain.

Implements the ASR training and evaluation logic as a Brain subclass, including:
- Forward pass through wav2vec2/WavLM encoder + DNN + CTC output
- CTC loss computation with optional augmentation label replication
- Dual-optimizer support (pretrained encoder vs. new DNN layers)
- Warmup-based encoder freezing
- WER/CER metric tracking and checkpoint management
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

import speechbrain as sb
from speechbrain.utils.data_utils import undo_padding
from speechbrain.utils.distributed import if_main_process

logger = logging.getLogger(__name__)


class ASR(sb.core.Brain):
    """CTC-based ASR Brain for wav2vec2/WavLM + DNN training.

    This Brain subclass implements the standard CTC ASR recipe pattern used
    across SpeechBrain. It supports:
    - Pretrained wav2vec2 or WavLM feature extraction
    - DNN encoder with batch normalization
    - CTC loss with greedy/beam search decoding
    - Dual optimizers with warmup-based encoder unfreezing
    - WER and CER metric computation

    The modules dictionary should contain:
        - wav2vec2: pretrained speech encoder
        - enc: DNN encoder layers
        - ctc_lin: linear CTC output layer
    """

    def compute_forward(
        self,
        batch: Any,
        stage: sb.Stage,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List]]:
        """Forward pass from waveforms to CTC log-probabilities.

        Args:
            batch: PaddedBatch with fields: sig (waveform), tokens_bos.
            stage: Current training stage (TRAIN, VALID, TEST).

        Returns:
            Tuple of (p_ctc, wav_lens, p_tokens) where:
                - p_ctc: log-probabilities [B, T, V]
                - wav_lens: relative lengths [B]
                - p_tokens: decoded tokens (None during training)
        """
        batch = batch.to(self.device)
        wavs, wav_lens = batch.sig

        # Apply waveform augmentation during training
        if stage == sb.Stage.TRAIN and hasattr(self.hparams, "wav_augment"):
            wavs, wav_lens = self.hparams.wav_augment(wavs, wav_lens)

        # Encoder pipeline: wav2vec2 -> DNN -> CTC linear -> log-softmax
        feats = self.modules.wav2vec2(wavs, wav_lens)
        x = self.modules.enc(feats)
        logits = self.modules.ctc_lin(x)
        p_ctc = self.hparams.log_softmax(logits)

        # Decode during validation and test
        p_tokens = None
        if stage == sb.Stage.VALID:
            p_tokens = sb.decoders.ctc_greedy_decode(
                p_ctc, wav_lens, blank_id=self.hparams.blank_index
            )
        elif stage == sb.Stage.TEST:
            p_tokens = self.hparams.test_searcher(p_ctc, wav_lens)

        return p_ctc, wav_lens, p_tokens

    def compute_objectives(
        self,
        predictions: Tuple[torch.Tensor, torch.Tensor, Optional[List]],
        batch: Any,
        stage: sb.Stage,
    ) -> torch.Tensor:
        """Compute CTC loss and track error rate metrics.

        Args:
            predictions: Output of compute_forward.
            batch: PaddedBatch with fields: id, tokens, tokens_eos, tokens_lens.
            stage: Current training stage.

        Returns:
            CTC loss tensor.
        """
        p_ctc, wav_lens, p_tokens = predictions

        ids = batch.id
        tokens, tokens_lens = batch.tokens

        # Replicate labels for augmented samples during training
        if stage == sb.Stage.TRAIN and hasattr(self.hparams, "wav_augment"):
            tokens = self.hparams.wav_augment.replicate_labels(tokens)
            tokens_lens = self.hparams.wav_augment.replicate_labels(tokens_lens)

        loss = self.hparams.ctc_cost(p_ctc, tokens, wav_lens, tokens_lens)

        if stage == sb.Stage.VALID:
            predicted_words = self.tokenizer(p_tokens, task="decode_from_list")
        elif stage == sb.Stage.TEST:
            predicted_words = [hyp[0].text.split(" ") for hyp in p_tokens]

        if stage != sb.Stage.TRAIN:
            target_words = undo_padding(tokens, tokens_lens)
            target_words = self.tokenizer(target_words, task="decode_from_list")
            self.wer_metric.append(ids, predicted_words, target_words)
            self.cer_metric.append(ids, predicted_words, target_words)

        return loss

    def on_stage_start(self, stage: sb.Stage, epoch: int) -> None:
        """Initialize metrics at the start of each evaluation stage."""
        if stage != sb.Stage.TRAIN:
            self.cer_metric = self.hparams.cer_computer()
            self.wer_metric = self.hparams.error_rate_computer()

    def on_stage_end(
        self,
        stage: sb.Stage,
        stage_loss: float,
        epoch: int,
    ) -> None:
        """Log stats, anneal LR, and save checkpoints at epoch end.

        Args:
            stage: Completed stage.
            stage_loss: Average loss for the stage.
            epoch: Current epoch number.
        """
        stage_stats: Dict[str, Any] = {"loss": stage_loss}

        if stage == sb.Stage.TRAIN:
            self.train_stats = stage_stats
        else:
            stage_stats["CER"] = self.cer_metric.summarize("error_rate")
            stage_stats["WER"] = self.wer_metric.summarize("error_rate")

        if stage == sb.Stage.VALID:
            # Anneal learning rates based on validation loss
            old_lr_model, new_lr_model = self.hparams.lr_annealing_model(
                stage_stats["loss"]
            )
            old_lr_wav2vec, new_lr_wav2vec = self.hparams.lr_annealing_wav2vec(
                stage_stats["loss"]
            )
            sb.nnet.schedulers.update_learning_rate(
                self.model_optimizer, new_lr_model
            )
            if not self.hparams.wav2vec2.freeze:
                sb.nnet.schedulers.update_learning_rate(
                    self.wav2vec_optimizer, new_lr_wav2vec
                )

            self.hparams.train_logger.log_stats(
                stats_meta={
                    "epoch": epoch,
                    "lr_model": old_lr_model,
                    "lr_wav2vec": old_lr_wav2vec,
                },
                train_stats=self.train_stats,
                valid_stats=stage_stats,
            )
            self.checkpointer.save_and_keep_only(
                meta={"WER": stage_stats["WER"]},
                min_keys=["WER"],
            )

        elif stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                stats_meta={"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=stage_stats,
            )
            if if_main_process():
                with open(self.hparams.test_wer_file, "w", encoding="utf-8") as w:
                    self.wer_metric.write_stats(w)

    def init_optimizers(self) -> None:
        """Initialize separate optimizers for wav2vec2 encoder and DNN model.

        Creates two optimizer groups:
        - wav2vec_optimizer: for the pretrained encoder (if not frozen)
        - model_optimizer: for the DNN layers and CTC output
        """
        if not self.hparams.wav2vec2.freeze:
            self.wav2vec_optimizer = self.hparams.wav2vec_opt_class(
                self.modules.wav2vec2.parameters()
            )
            if self.checkpointer is not None:
                self.checkpointer.add_recoverable(
                    "wav2vec_opt", self.wav2vec_optimizer
                )

        self.model_optimizer = self.hparams.model_opt_class(
            self.hparams.model.parameters()
        )
        if self.checkpointer is not None:
            self.checkpointer.add_recoverable("modelopt", self.model_optimizer)

        if not self.hparams.wav2vec2.freeze:
            self.optimizers_dict = {
                "wav2vec_optimizer": self.wav2vec_optimizer,
                "model_optimizer": self.model_optimizer,
            }
        else:
            self.optimizers_dict = {"model_optimizer": self.model_optimizer}

    def freeze_optimizers(self, optimizers: Dict[str, Any]) -> Dict[str, Any]:
        """Conditionally freeze the wav2vec2 optimizer during warmup.

        The pretrained encoder remains frozen until ``warmup_steps`` optimizer
        steps have been completed, preventing catastrophic forgetting of
        pretrained representations during early training.

        Args:
            optimizers: Dictionary of named optimizers.

        Returns:
            Filtered dictionary containing only active optimizers.
        """
        valid_optimizers = {}
        if not self.hparams.wav2vec2.freeze:
            if self.optimizer_step >= self.hparams.warmup_steps:
                valid_optimizers["wav2vec_optimizer"] = optimizers["wav2vec_optimizer"]
        valid_optimizers["model_optimizer"] = optimizers["model_optimizer"]
        return valid_optimizers
