"""Tests for the explicit model download command."""

import sys
from unittest.mock import patch

import pytest

from scripts import download_model


@pytest.mark.parametrize("revision", ["main", "master", "latest"])
def test_rejects_moving_revision(revision):
    argv = [
        "download_model.py",
        "--model-id",
        "owner/model",
        "--revision",
        revision,
        "--output",
        "/tmp/model",
    ]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit):
        download_model.parse_args()


def test_downloads_exact_revision(tmp_path):
    output = tmp_path / "model"
    argv = [
        "download_model.py",
        "--model-id",
        "owner/model",
        "--revision",
        "0123456789abcdef",
        "--output",
        str(output),
    ]
    with patch.object(sys, "argv", argv), patch.object(
        download_model, "snapshot_download"
    ) as snapshot_download:
        download_model.main()

    snapshot_download.assert_called_once_with(
        repo_id="owner/model",
        revision="0123456789abcdef",
        local_dir=output.resolve(),
    )
    assert (output / ".ragbench-model-revision").read_text().splitlines() == [
        "owner/model",
        "0123456789abcdef",
    ]
