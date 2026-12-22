"""Packaging metadata, CITATION.cff schema, and public API export verification."""
from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]
from pathlib import Path

import yaml

import pyeceri

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_citation_cff_schema_and_exact_publication_metadata() -> None:
    """Validate CITATION.cff against required CFF 1.2.0 fields and exact JSR 2026 record."""
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.exists()
    data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))

    assert data["cff-version"] == "1.2.0"
    assert data["type"] == "software"
    assert data["license"] == "MIT"
    assert data["version"] == pyeceri.__version__
    assert data["repository-code"] == "https://github.com/delubobo/pyeceri"
    assert isinstance(data["message"], str) and len(data["message"]) > 10

    authors = data["authors"]
    assert len(authors) == 2
    assert authors[0]["family-names"] == "Lan"
    assert authors[0]["given-names"] == "Roy U."
    assert authors[1]["family-names"] == "Awolusi"
    assert authors[1]["given-names"] == "Ibukun G."

    pref = data["preferred-citation"]
    assert pref["type"] == "article"
    assert pref["journal"] == "Journal of Safety Research"
    assert pref["volume"] == 97
    assert pref["start"] == 509
    assert pref["end"] == 532
    assert pref["year"] == 2026
    assert pref["doi"] == "10.1016/j.jsr.2026.04.014"
    assert pref["url"] == "https://doi.org/10.1016/j.jsr.2026.04.014"


def test_pyproject_version_and_public_api_sync() -> None:
    """Verify pyproject.toml version matches pyeceri.__version__ and __all__ is clean."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "pyeceri"
    assert pyproject["project"]["version"] == pyeceri.__version__ == "1.0.0"

    for symbol in pyeceri.__all__:
        assert hasattr(pyeceri, symbol), f"Exported symbol {symbol} missing from pyeceri."
