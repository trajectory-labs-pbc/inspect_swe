"""Which Antigravity CLI runs carry `--dangerously-skip-permissions`."""

import pytest
from inspect_swe import antigravity_cli
from inspect_swe._antigravity_cli.antigravity_cli import _permission_args

FLAG = ["--dangerously-skip-permissions"]


def test_unattended_run_skips_permissions_by_default() -> None:
    assert _permission_args(unattended=True, skip_permissions=None) == FLAG
    assert _permission_args(unattended=True, skip_permissions=True) == FLAG


def test_centaur_alias_asks_by_default() -> None:
    # The default is unchanged: the human at the terminal approves actions.
    assert _permission_args(unattended=False, skip_permissions=None) == []
    assert _permission_args(unattended=False, skip_permissions=False) == []


def test_centaur_alias_carries_the_flag_when_the_caller_asks() -> None:
    assert _permission_args(unattended=False, skip_permissions=True) == FLAG


def test_unattended_run_cannot_be_told_to_ask() -> None:
    with pytest.raises(ValueError, match="needs centaur mode"):
        antigravity_cli(skip_permissions=False)
