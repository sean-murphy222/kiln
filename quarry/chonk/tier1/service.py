"""Live Tier 1 classification service.

The classifier (T-002) existed and was tested but never ran on a real upload.
This module gives the server a process-wide, lazily-bootstrapped instance:

- load a saved model from ``KILN_TIER1_MODEL`` or ``~/.kiln/tier1-classifier.joblib``
- otherwise train on the synthetic corpus once and cache it to that path

Classification is best-effort: any failure yields ``None`` and ingestion
continues with ``DocumentType.UNKNOWN`` (default enrichment profile and QA
rules), so a classifier problem can never block a document.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from chonk.tier1.classifier import ClassificationResult, DocumentClassifier
from chonk.tier1.fingerprinter import DocumentFingerprinter
from chonk.tier1.taxonomy import DocumentType
from chonk.tier1.training_data import generate_training_corpus

logger = logging.getLogger(__name__)

ENV_MODEL_PATH = "KILN_TIER1_MODEL"
DEFAULT_MODEL_PATH = Path.home() / ".kiln" / "tier1-classifier.joblib"
DEFAULT_SAMPLES_PER_TYPE = 40

_lock = threading.Lock()
_classifier: DocumentClassifier | None = None


def model_path() -> Path:
    """Where the trained classifier is persisted."""
    return Path(os.environ.get(ENV_MODEL_PATH) or DEFAULT_MODEL_PATH)


def reset_classifier() -> None:
    """Forget the cached instance (tests, or after replacing the model file)."""
    global _classifier
    with _lock:
        _classifier = None


def get_classifier(
    samples_per_type: int = DEFAULT_SAMPLES_PER_TYPE,
    **classifier_kwargs: Any,
) -> DocumentClassifier:
    """Return the process-wide classifier, loading or bootstrapping it.

    Args:
        samples_per_type: Synthetic samples per document type when training.
        classifier_kwargs: Passed to ``DocumentClassifier`` when training.

    Returns:
        A trained ``DocumentClassifier``.
    """
    global _classifier
    with _lock:
        if _classifier is not None:
            return _classifier

        path = model_path()
        if path.exists():
            try:
                _classifier = DocumentClassifier.load(path)
                logger.info("Loaded Tier 1 classifier from %s", path)
                return _classifier
            except Exception as exc:  # corrupt or incompatible file: retrain
                logger.warning("Could not load Tier 1 classifier at %s: %s", path, exc)

        classifier = DocumentClassifier(**classifier_kwargs)
        corpus = generate_training_corpus(samples_per_type=samples_per_type, random_seed=42)
        report = classifier.train(corpus)
        logger.info(
            "Bootstrapped Tier 1 classifier on %d synthetic samples (accuracy %.2f)",
            getattr(report, "sample_count", samples_per_type * len(DocumentType)),
            getattr(report, "accuracy", float("nan")),
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            classifier.save(path)
        except Exception as exc:  # read-only home, etc.: keep the in-memory model
            logger.debug("Could not persist Tier 1 classifier to %s: %s", path, exc)
        _classifier = classifier
        return classifier


def classify_pdf(path: Path | str) -> ClassificationResult | None:
    """Fingerprint a PDF and classify its document type.

    Args:
        path: PDF on disk.

    Returns:
        The classification, or ``None`` when fingerprinting or prediction failed.
    """
    try:
        fingerprint = DocumentFingerprinter().extract(path)
        return get_classifier().predict(fingerprint)
    except Exception as exc:
        logger.warning("Tier 1 classification skipped: %s", exc)
        return None


def effective_document_type(result: ClassificationResult | None) -> DocumentType:
    """Document type to drive enrichment and QA rules.

    Low-confidence or failed classifications fall back to ``UNKNOWN`` so the
    default profile applies rather than a wrong specialized one.
    """
    if result is None or result.is_unknown:
        return DocumentType.UNKNOWN
    return result.document_type
