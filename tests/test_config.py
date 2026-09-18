from __future__ import annotations

import json

from backend.config import Settings


def test_config_environment_path_is_honoured(tmp_path, monkeypatch):
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps({"agent": {"search_depth": 7}}), encoding="utf-8")
    monkeypatch.setenv("BUGBRAIN_CONFIG", str(config))
    assert Settings.load().agent.search_depth == 7
