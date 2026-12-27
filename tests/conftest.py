"""Shared fixtures: one small (--quick) pipeline run per test session, used by the API and storefront tests."""
import logging
import os
import shutil

import pytest


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    existing = os.getenv("QR_TEST_ARTIFACTS")
    if existing:    # copy, so persisted stock changes from an earlier run cannot leak into this one
        dst = tmp_path_factory.mktemp("art_copy") / "a"
        shutil.copytree(existing, dst)
        return dst
    from quickrank import pipeline
    out = tmp_path_factory.mktemp("art")
    logging.getLogger("quickrank.pipeline").setLevel(logging.WARNING)
    pipeline.run(out, quick=True)
    return out
