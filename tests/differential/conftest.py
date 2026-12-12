import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: requires QUORIDOR_SLOW_TESTS=1")
