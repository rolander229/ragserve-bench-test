"""Tests for worker heartbeat probes."""

import os
import time

from scripts.check_heartbeat import heartbeat_is_recent


def test_heartbeat_is_recent_rejects_missing_and_stale_files(tmp_path):
    path = tmp_path / "worker.heartbeat"
    assert not heartbeat_is_recent(str(path), 30)

    path.touch()
    assert heartbeat_is_recent(str(path), 30)

    stale = time.time() - 60
    os.utime(path, (stale, stale))
    assert not heartbeat_is_recent(str(path), 30)
