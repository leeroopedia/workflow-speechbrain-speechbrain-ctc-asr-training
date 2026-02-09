"""
Data preparation for CTC ASR training.

Converts raw audio corpora (e.g., Mozilla CommonVoice) into SpeechBrain-compatible
CSV manifests with columns: ID, duration, wav, spk_id, wrd.

This module handles dataset-specific parsing, text normalization, and idempotent
file generation. Preparation runs on the main process only to avoid race conditions
in distributed training.
"""

import csv
import functools
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def prepare_common_voice(
    data_folder: str,
    save_folder: str,
    train_tsv_file: Optional[str] = None,
    dev_tsv_file: Optional[str] = None,
    test_tsv_file: Optional[str] = None,
    accented_letters: bool = False,
    language: str = "en",
    skip_prep: bool = False,
) -> None:
    """Prepare CSV manifests from Mozilla CommonVoice TSV files.

    Reads the CommonVoice TSV format and produces CSV files suitable for
    SpeechBrain's DynamicItemDataset. Each output CSV contains columns:
    ID, duration, wav, spk_id, wrd.

    Args:
        data_folder: Path to the CommonVoice language directory
            (e.g., /datasets/CommonVoice/en/).
        save_folder: Directory where output CSV files will be written.
        train_tsv_file: Path to the train.tsv file. Defaults to
            ``{data_folder}/train.tsv``.
        dev_tsv_file: Path to the dev.tsv file. Defaults to
            ``{data_folder}/dev.tsv``.
        test_tsv_file: Path to the test.tsv file. Defaults to
            ``{data_folder}/test.tsv``.
        accented_letters: If True, keep accented characters as-is.
            If False, normalize to closest ASCII equivalents.
        language: Language code (e.g., "en", "fr", "de") for
            language-specific text normalization.
        skip_prep: If True, skip preparation entirely.

    Returns:
        None. Writes train.csv, dev.csv, test.csv to ``save_folder``.

    Example:
        >>> prepare_common_voice(
        ...     data_folder="/data/CommonVoice/en",
        ...     save_folder="output/manifests",
        ...     language="en",
        ... )
    """
    if skip_prep:
        return

    # Default TSV paths
    if train_tsv_file is None:
        train_tsv_file = os.path.join(data_folder, "train.tsv")
    if dev_tsv_file is None:
        dev_tsv_file = os.path.join(data_folder, "dev.tsv")
    if test_tsv_file is None:
        test_tsv_file = os.path.join(data_folder, "test.tsv")

    os.makedirs(save_folder, exist_ok=True)

    save_csv_train = os.path.join(save_folder, "train.csv")
    save_csv_dev = os.path.join(save_folder, "dev.csv")
    save_csv_test = os.path.join(save_folder, "test.csv")

    # Skip if all CSVs already exist (idempotent)
    if _skip(save_csv_train, save_csv_dev, save_csv_test):
        logger.info("CSV files already exist in %s, skipping preparation.", save_folder)
        return

    _check_commonvoice_folders(data_folder)

    for tsv_file, save_csv in zip(
        [train_tsv_file, dev_tsv_file, test_tsv_file],
        [save_csv_train, save_csv_dev, save_csv_test],
    ):
        _create_csv(tsv_file, save_csv, data_folder, accented_letters, language)


def _skip(save_csv_train: str, save_csv_dev: str, save_csv_test: str) -> bool:
    """Check if all output CSV files already exist."""
    return (
        os.path.isfile(save_csv_train)
        and os.path.isfile(save_csv_dev)
        and os.path.isfile(save_csv_test)
    )


def _check_commonvoice_folders(data_folder: str) -> None:
    """Verify the data folder has the expected CommonVoice structure."""
    clips_folder = os.path.join(data_folder, "clips")
    if not os.path.isdir(clips_folder):
        raise FileNotFoundError(
            f"Expected 'clips' directory inside {data_folder}. "
            "Please verify your CommonVoice download."
        )


def _create_csv(
    tsv_file: str,
    save_csv: str,
    data_folder: str,
    accented_letters: bool,
    language: str,
) -> None:
    """Create a single CSV manifest from a CommonVoice TSV file.

    Args:
        tsv_file: Path to the input CommonVoice TSV file.
        save_csv: Path to the output CSV file.
        data_folder: Root data folder for resolving audio paths.
        accented_letters: Whether to keep accented letters.
        language: Language code for text normalization.
    """
    if not os.path.isfile(tsv_file):
        logger.warning("TSV file not found: %s — skipping.", tsv_file)
        return

    logger.info("Creating %s from %s", save_csv, tsv_file)

    # Read TSV
    with open(tsv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)

    # Write CSV
    with open(save_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "duration", "wav", "spk_id", "wrd"])

        for row in rows:
            # Extract fields from CommonVoice TSV
            audio_path = row.get("path", "")
            sentence = row.get("sentence", "")
            client_id = row.get("client_id", "unknown")

            if not audio_path or not sentence:
                continue

            # Resolve full audio path
            wav_path = os.path.join(data_folder, "clips", audio_path)
            if not os.path.isfile(wav_path):
                continue

            # Normalize text
            sentence = _normalize_text(sentence, language, accented_letters)
            if not sentence.strip():
                continue

            # Generate unique ID from filename
            snt_id = Path(audio_path).stem

            # Duration placeholder — actual duration read at pipeline time
            # For manifests we use a default; real duration computed by SpeechBrain
            duration = 0.0
            try:
                import torchaudio

                info = torchaudio.info(wav_path)
                duration = info.num_frames / info.sample_rate
            except Exception:
                pass

            writer.writerow([snt_id, f"{duration:.2f}", wav_path, client_id, sentence])

    logger.info("Finished writing %s", save_csv)


def _normalize_text(text: str, language: str, accented_letters: bool) -> str:
    """Normalize transcription text.

    Args:
        text: Raw transcription string.
        language: Language code.
        accented_letters: Whether to preserve accented characters.

    Returns:
        Cleaned and normalized text string.
    """
    # Remove special characters
    text = re.sub(r"[\"'.,;:!?¡¿\-\(\)\[\]{}]", "", text)

    if not accented_letters:
        text = _strip_accents(text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text.lower()


def _strip_accents(text: str) -> str:
    """Remove accent marks from characters."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))
