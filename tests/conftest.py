import pytest

from tdp import fronts


@pytest.fixture(autouse=True, scope="session")
def _fronts_cache(tmp_path_factory):
    """One fronts cache for the whole test session: pools dealt from the same seed and
    size (e.g. a search run twice to test resuming) are built once."""
    old = fronts.CACHE_DIR
    fronts.CACHE_DIR = str(tmp_path_factory.mktemp("fronts_cache"))
    yield
    fronts.CACHE_DIR = old
