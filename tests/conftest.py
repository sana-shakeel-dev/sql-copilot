import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest  # noqa: E402
from helpers import build  # noqa: E402


@pytest.fixture(scope="session")
def shop_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "shop.db"
    build(str(path))
    return str(path)
