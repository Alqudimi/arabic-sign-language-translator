"""Data acquisition layer: registry, downloads, extraction, unified dataset.

The package is layered so each stage is independently usable and testable::

    sources.py      what to download (provenance, licences, citations)
    downloaders.py  how to fetch it (Kaggle / Hugging Face)
    ingest.py       how to walk the physical layout of each archive
    landmarks.py    MediaPipe hand-landmark extraction with a robust cascade
    features.py     normalisation, mirroring, augmentation -> model features
    unify.py        one canonical, deduplicated landmark dataset
"""
