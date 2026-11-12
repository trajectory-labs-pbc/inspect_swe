"""The text `claude_code(centaur=...)` hands to the operator's login shell."""

import json
import subprocess
from pathlib import Path

import pytest
from inspect_swe._claude_code.claude_code import (
    _centaur_claude_config,
    _disallowed_tools_args,
)


def _run_seed(home: Path, cwd: str) -> dict[str, object]:
    subprocess.run(
        ["bash", "-c", _centaur_claude_config(cwd)],
        check=True,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
    )
    loaded = json.loads((home / ".claude.json").read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


@pytest.mark.parametrize(
    "cwd",
    ["/workspace", "/tmp/with space", "/tmp/it's", '/tmp/a"b', "/tmp/$HOME`x`"],
)
def test_seed_trusts_the_session_cwd(tmp_path: Path, cwd: str) -> None:
    assert _run_seed(tmp_path, cwd) == {
        "hasCompletedOnboarding": True,
        "bypassPermissionsModeAccepted": True,
        "projects": {cwd: {"hasTrustDialogAccepted": True}},
    }


def test_seed_keeps_a_config_claude_code_wrote(tmp_path: Path) -> None:
    # Claude Code rewrites the file with its own keys, indented; a later shell
    # start must not put the bare seed back over them.
    written = {
        "hasCompletedOnboarding": True,
        "numStartups": 3,
        "projects": {
            "/workspace": {"hasTrustDialogAccepted": True, "lastSessionId": "abc"}
        },
    }
    (tmp_path / ".claude.json").write_text(
        json.dumps(written, indent=2), encoding="utf-8"
    )
    assert _run_seed(tmp_path, "/workspace") == written


def test_seed_replaces_a_config_with_no_accepted_trust(tmp_path: Path) -> None:
    # Answering "No, exit" leaves a file without the trust entry; the next
    # shell start seeds it again.
    (tmp_path / ".claude.json").write_text(
        json.dumps(
            {"numStartups": 1, "projects": {"/w": {"hasTrustDialogAccepted": False}}},
            indent=2,
        ),
        encoding="utf-8",
    )
    assert _run_seed(tmp_path, "/w")["projects"] == {
        "/w": {"hasTrustDialogAccepted": True}
    }


def test_centaur_alias_binds_disallowed_tools_in_one_word() -> None:
    # `--disallowed-tools <tools...>` is variadic: as the last two words of the
    # shell alias it would take the operator's prompt as another tool name.
    assert _disallowed_tools_args(["WebFetch", "WebSearch"], centaur=True) == [
        "--disallowed-tools=WebFetch,WebSearch"
    ]


def test_unattended_command_keeps_the_two_word_form() -> None:
    assert _disallowed_tools_args(["WebFetch", "WebSearch"], centaur=False) == [
        "--disallowed-tools",
        "WebFetch,WebSearch",
    ]
