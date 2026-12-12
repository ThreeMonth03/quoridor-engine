"""Select reference and optionally external QTP engines for tests."""

import os
import shlex
import sys

import pytest

from quoridor.qtp import Engine


@pytest.fixture(params=("reference", "external"))
def engine(request):
    if request.param == "reference":
        command = [sys.executable, "-m", "quoridor.reference.engine"]
    else:
        override = os.environ.get("QUORIDOR_ENGINE")
        if not override:
            pytest.skip("QUORIDOR_ENGINE is unset")
        command = shlex.split(override)
    with Engine(command) as client:
        yield client
