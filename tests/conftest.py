"""Shared collection policy for source and installed-wheel acceptance."""

import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        if "gpu" in item.path.parts:
            item.add_marker(pytest.mark.gpu)
