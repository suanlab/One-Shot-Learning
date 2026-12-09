import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from practice_site import start  # noqa: E402


@pytest.fixture()
def site():
    s = start()
    yield s
    s.stop()
