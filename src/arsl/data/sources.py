"""Registry of the public Arabic sign-language datasets used by this project.

Every source declares its provenance (licence, citation, homepage) so that the
unified dataset and the published model card can credit the original authors
correctly. Adding a source means adding one manifest here plus a layout
descriptor in :mod:`arsl.data.ingest`; nothing else in the pipeline changes.
"""

from __future__ import annotations

from dataclasses import dataclass

from arsl.exceptions import UnknownSourceError


@dataclass(frozen=True, slots=True)
class SourceManifest:
    """A single public dataset and everything needed to credit it."""

    #: Stable identifier used on the command line and in the ``source`` column.
    source_id: str
    #: Human-readable name for reports and model cards.
    name: str
    #: Download provider: ``kaggle`` or ``huggingface``.
    provider: str
    #: Provider-specific reference (dataset slug / ``user/repo`` id).
    reference: str
    #: Landing page of the dataset.
    homepage: str
    license_name: str
    license_url: str
    #: Approximate number of images the provider advertises.
    expected_images: int
    #: BibTeX (or plain-text) citation of the source paper.
    citation: str


_ARASL = SourceManifest(
    source_id="arasl",
    name="ArASL (ArSL2018, 54K grayscale)",
    provider="huggingface",
    reference="pain/ArASL_Database_Grayscale",
    homepage="https://huggingface.co/datasets/pain/ArASL_Database_Grayscale",
    license_name="CC BY 4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
    expected_images=54_049,
    citation=(
        "Latif, R., et al. (2019). An Arabic Sign Language Dataset (ArASL). "
        "Data in Brief, 23, 103777. https://doi.org/10.1016/j.dib.2019.103777"
    ),
)

_ARSL21L = SourceManifest(
    source_id="arsl21l",
    name="ArSL21L (letters, 50 signers)",
    provider="huggingface",
    reference="arbml/ArSL21L",
    homepage="https://huggingface.co/datasets/arbml/ArSL21L",
    license_name="CC BY 4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
    expected_images=14_202,
    citation=(
        "El-Bar, A., et al. (2022). ArSL21L: Arabic Sign Language Letter "
        "Dataset. Mendeley Data. https://doi.org/10.17632/8hrn3bvdvk.1"
    ),
)

_AASL = SourceManifest(
    source_id="aasl",
    name="AASL (RGB ArSL alphabets, 200+ signers)",
    provider="kaggle",
    reference="muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset",
    homepage="https://www.kaggle.com/datasets/muhammadalbrham/"
    "rgb-arabic-alphabets-sign-language-dataset",
    license_name="CC BY-SA 4.0",
    license_url="https://creativecommons.org/licenses/by-sa/4.0/",
    expected_images=7_857,
    citation=(
        "Al-Barham, M., et al. (2023). RGB Arabic Alphabets Sign Language "
        "Dataset. arXiv:2301.11932. https://arxiv.org/abs/2301.11932"
    ),
)

_ASLAD = SourceManifest(
    source_id="aslad",
    name="ASLAD-190K",
    provider="kaggle",
    reference="boulesnane/aslad-190k-arabic-sign-language-alphabet-dataset",
    homepage="https://data.mendeley.com/datasets/2fgpn5dwgc",
    license_name="CC BY 4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
    expected_images=190_000,
    citation=(
        "Boulesnane, A., Bellil, L., & Ghiri, M. G. (2024). ASLAD-190K: Arabic "
        "Sign Language Alphabet Dataset. Mendeley Data. "
        "https://doi.org/10.17632/2fgpn5dwgc.2"
    ),
)

#: All sources, ordered by descending size (largest corpus first).
_SOURCES: tuple[SourceManifest, ...] = (_ASLAD, _ARASL, _ARSL21L, _AASL)

_SOURCE_INDEX: dict[str, SourceManifest] = {
    manifest.source_id: manifest for manifest in _SOURCES
}


def all_sources() -> tuple[SourceManifest, ...]:
    """Every registered source manifest."""
    return _SOURCES


def get_source(source_id: str) -> SourceManifest:
    """Look up one source by id.

    Raises:
        UnknownSourceError: If ``source_id`` is not registered.
    """
    manifest = _SOURCE_INDEX.get(source_id)
    if manifest is None:
        raise UnknownSourceError(
            f"Unknown source '{source_id}'. Registered sources: "
            f"{', '.join(_SOURCE_INDEX)}"
        )
    return manifest
