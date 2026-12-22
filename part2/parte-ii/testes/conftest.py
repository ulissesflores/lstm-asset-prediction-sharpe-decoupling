"""Poe parte-ii/ no caminho de importacao e fornece series sinteticas (semente 7)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def passeio(n=900, semente=7, sd=0.01):
    """Passeio aleatorio positivo (semente 7)."""
    return 100 * np.exp(np.cumsum(sd * np.random.default_rng(semente).standard_normal(n)))


@pytest.fixture(scope="session")
def X():
    """Serie util sintetica (880 x 8)."""
    import series as S
    return S.matriz_util(passeio())
