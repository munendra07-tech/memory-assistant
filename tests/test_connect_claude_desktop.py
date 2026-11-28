import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import connect_claude_desktop as c  # noqa: E402


def test_config_path_per_os():
    home = Path("/home/u")
    assert c.config_path("Darwin", {}, home) == home / "Library/Application Support/Claude/claude_desktop_config.json"
    assert c.config_path("Linux", {}, home) == home / ".config/Claude/claude_desktop_config.json"
    win = c.config_path("Windows", {"APPDATA": "/appdata", "LOCALAPPDATA": "/no-such-local"}, home)
    assert win == Path("/appdata/Claude/claude_desktop_config.json")


def _win_env(tmp_path):
    return {"APPDATA": str(tmp_path / "Roaming"), "LOCALAPPDATA": str(tmp_path / "Local")}


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return path


def test_windows_store_install_config_is_found(tmp_path):
    # The Store build keeps its live config under %LOCALAPPDATA%\Claude-Data\claude_<id>\, not %APPDATA%.
    live = _touch(tmp_path / "Local" / "Claude-Data" / "claude_abc123" / "claude_desktop_config.json")
    (tmp_path / "Local" / "Claude-Data" / "README.txt").write_text("x", encoding="utf-8")  # files are ignored
    assert c.config_path("Windows", _win_env(tmp_path), tmp_path) == live


def test_windows_msix_localcache_config_is_found(tmp_path):
    live = _touch(tmp_path / "Local" / "Packages" / "Claude_abc123" / "LocalCache" / "Roaming" / "Claude"
                  / "claude_desktop_config.json")
    assert c.config_path("Windows", _win_env(tmp_path), tmp_path) == live


def test_windows_empty_store_folders_fall_back_to_appdata(tmp_path):
    # Folders without a config file (as on a fresh install) must not be chosen.
    (tmp_path / "Local" / "Claude-Data" / "claude_abc123").mkdir(parents=True)
    (tmp_path / "Local" / "Packages" / "Claude_abc123" / "LocalCache" / "Roaming" / "Claude").mkdir(parents=True)
    expected = tmp_path / "Roaming" / "Claude" / "claude_desktop_config.json"
    assert c.config_path("Windows", _win_env(tmp_path), tmp_path) == expected


def test_windows_existing_classic_config_is_kept(tmp_path):
    live = _touch(tmp_path / "Roaming" / "Claude" / "claude_desktop_config.json")
    assert c.config_path("Windows", _win_env(tmp_path), tmp_path) == live


def test_windows_two_configs_refuse_to_guess(tmp_path):
    _touch(tmp_path / "Roaming" / "Claude" / "claude_desktop_config.json")
    _touch(tmp_path / "Local" / "Claude-Data" / "claude_abc123" / "claude_desktop_config.json")
    with pytest.raises(ValueError, match="--config"):
        c.config_path("Windows", _win_env(tmp_path), tmp_path)


def test_entry_has_no_cwd_and_no_secrets():
    entry = c.build_entry("/usr/bin/python3", "hash", "/data/hash")
    assert entry == {"command": "/usr/bin/python3", "args": ["-m", "app.mcp_server"],
                     "env": {"EMBEDDER": "hash", "QDRANT_PATH": "/data/hash"}}
    assert "cwd" not in entry
    assert not any("key" in k.lower() or "token" in k.lower() for k in entry["env"])


def test_entry_with_a_qdrant_url_uses_the_server_not_a_folder():
    entry = c.build_entry("/usr/bin/python3", "hash", "/data/hash", "http://localhost:6333")
    assert entry["env"] == {"EMBEDDER": "hash", "QDRANT_URL": "http://localhost:6333"}


def test_merge_keeps_other_servers_and_settings():
    existing = json.dumps({"theme": "dark", "mcpServers": {"other": {"command": "x"}}})
    out = json.loads(c.merge_config(existing, c.build_entry("py", "hash", "/d")))
    assert out["theme"] == "dark" and out["mcpServers"]["other"] == {"command": "x"}
    assert out["mcpServers"]["memory-assistant"]["command"] == "py"


def test_merge_into_an_empty_or_new_file():
    assert json.loads(c.merge_config("", c.build_entry("py", "hash", "/d")))["mcpServers"]["memory-assistant"]
    assert json.loads(c.merge_config("   \n", c.build_entry("py", "hash", "/d")))["mcpServers"]["memory-assistant"]


def test_merge_replaces_an_old_entry_and_remove_deletes_only_ours():
    first = c.merge_config(json.dumps({"mcpServers": {"other": {"command": "x"}}}), c.build_entry("old", "hash", "/d"))
    second = json.loads(c.merge_config(first, c.build_entry("new", "fastembed", "/d2")))
    assert second["mcpServers"]["memory-assistant"]["command"] == "new"
    removed = json.loads(c.merge_config(first, None))
    assert list(removed["mcpServers"]) == ["other"]


@pytest.mark.parametrize("bad", ["{not json", "[1, 2]", '{"mcpServers": []}'])
def test_merge_refuses_files_it_does_not_understand(bad):
    with pytest.raises(ValueError):
        c.merge_config(bad, c.build_entry("py", "hash", "/d"))


def test_write_makes_a_backup_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "Claude" / "claude_desktop_config.json"
    assert c.write_with_backup(path, "one\n") is None  # nothing to back up the first time
    backup = c.write_with_backup(path, "two\n", now=datetime(2026, 11, 28, 9, 0, 0))
    assert backup.name == "claude_desktop_config.json.bak-20261128090000"
    assert backup.read_text() == "one\n" and path.read_text() == "two\n"
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, backup.name])


def test_main_dry_run_writes_nothing_and_a_bad_file_is_left_alone(tmp_path, capsys):
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{broken")
    assert c.main(["--config", str(cfg), "--skip-check"]) == 1
    assert cfg.read_text() == "{broken"
    cfg.write_text(json.dumps({"mcpServers": {}}))
    assert c.main(["--config", str(cfg), "--skip-check", "--dry-run"]) == 0
    assert json.loads(cfg.read_text()) == {"mcpServers": {}}
    assert "memory-assistant" in capsys.readouterr().out


def test_main_writes_then_removes(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    assert c.main(["--config", str(cfg), "--skip-check", "--data-dir", str(tmp_path / "mem")]) == 0
    written = json.loads(cfg.read_text())["mcpServers"]
    assert written["memory-assistant"]["env"]["QDRANT_PATH"] == str(tmp_path / "mem") and "other" in written
    assert c.main(["--config", str(cfg), "--skip-check", "--remove"]) == 0
    assert list(json.loads(cfg.read_text())["mcpServers"]) == ["other"]
    assert len(list(tmp_path.glob("cfg.json.bak-*"))) >= 1


def test_the_server_check_really_starts_the_server_and_round_trips():
    pytest.importorskip("mcp")
    assert c.check_server(sys.executable, "hash") == []


def test_the_server_check_reports_a_server_that_cannot_start():
    problems = c.check_server(sys.executable + "-does-not-exist", "hash")
    assert problems and "could not start" in problems[0]


def test_main_with_qdrant_url_writes_the_url(tmp_path):
    cfg = tmp_path / "cfg.json"
    assert c.main(["--config", str(cfg), "--skip-check", "--qdrant-url", "http://localhost:6333"]) == 0
    env = json.loads(cfg.read_text())["mcpServers"]["memory-assistant"]["env"]
    assert env == {"EMBEDDER": "hash", "QDRANT_URL": "http://localhost:6333"}
