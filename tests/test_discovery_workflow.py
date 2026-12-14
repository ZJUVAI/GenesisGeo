"""Unit tests for the plug-and-play Tier-1 + Tier-2 discovery workflow."""

import json

import pytest

from newclid.discovery_experimental.workflow import (
    DEFAULT_STEPS,
    format_step_table,
    resolve_steps,
    run_discovery_workflow,
)


def test_resolve_steps_plug_and_play():
    assert resolve_steps() == list(DEFAULT_STEPS)
    assert resolve_steps(steps=["tier2_compress,tier2_mine"]) == [
        "tier2_mine",
        "tier2_compress",
    ]
    assert resolve_steps(skip=["tier1_discover", "tier1_compress"]) == [
        "tier2_mine",
        "tier1_factor",
    ]
    assert resolve_steps(from_step="tier1_compress", until_step="tier1_factor") == [
        "tier1_compress",
        "tier2_mine",
        "tier1_factor",
    ]
    assert resolve_steps(
        steps=["tier1_discover", "soundness", "eval"], skip=["soundness"]
    ) == ["tier1_discover", "eval"]
    with pytest.raises(ValueError, match="Unknown step"):
        resolve_steps(steps=["bogus_step"])
    table = format_step_table()
    assert "tier1_discover" in table and "tier2_compress" in table and "eval" in table


def test_run_discovery_workflow_arbitrary_subset(tmp_path):
    executed = []

    def _make_handler(name):
        def _handler(state):
            executed.append(name)
            return {"step": name, "output_dir": str(state["output_dir"])}

        return _handler

    handlers = {
        name: _make_handler(name)
        for name in (
            "tier1_discover",
            "tier2_mine",
            "tier1_compress",
            "tier2_compress",
            "tier1_factor",
        )
    }
    summary = run_discovery_workflow(
        tmp_path / "wf_out",
        steps=["tier2_mine", "tier2_compress"],
        step_handlers=handlers,
    )
    assert executed == ["tier2_mine", "tier2_compress"]
    assert summary["steps_executed"] == ["tier2_mine", "tier2_compress"]
    written = json.loads((tmp_path / "wf_out" / "workflow_summary.json").read_text())
    assert set(written["steps"]) == {"tier2_mine", "tier2_compress"}
