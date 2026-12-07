import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml_common import load_xy  # noqa: E402


@pytest.fixture(scope="session")
def train_xy():
    return load_xy("train")


@pytest.fixture(scope="session")
def validation_xy():
    return load_xy("validation")


@pytest.fixture(scope="session")
def panel():
    from src.models.sequence_utils import build_feature_panel

    return build_feature_panel()
