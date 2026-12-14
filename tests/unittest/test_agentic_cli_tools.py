"""Host-defined CLI tools for the agentic explorer: parsing, argv safety, scrubbed env and source citations."""

import dataclasses
import json
import stat
import time
from types import SimpleNamespace

import pytest

from pr_agent.algo.agentic import explore as explore_module
from pr_agent.algo.agentic.cli_tools import (
    CliToolConfigError,
    load_cli_tool_specs,
    parse_cli_tool,
    resolve_binary,
)
from pr_agent.algo.agentic.notes import verify_citations
from pr_agent.algo.agentic.settings import load_settings
from pr_agent.algo.agentic.tools import ToolContext, ToolRegistry
from pr_agent.config_security import CLI_HOST_ONLY_KEYS_BY_SECTION, is_repo_host_only_key


def _script(directory, name, body):
    path = directory / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _call(name, **args):
    return {"function": {"name": name, "arguments": json.dumps(args)}}


JIRA = {"description": "Fetch an issue", "argv": ["fakejira", "view", "{key}"],
        "params": {"key": {"pattern": r"AIC-\d+"}}, "env": ["JIRA_TOKEN"], "env_static": {"JIRA_CFG": "/etc/x"}}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir, "fakejira", 'echo "args=$*"; echo "token=$JIRA_TOKEN cfg=$JIRA_CFG leak=$SECRET_OTHER pwd=$PWD"\n')
    monkeypatch.setenv("JIRA_TOKEN", "tok")
    monkeypatch.setenv("SECRET_OTHER", "nope")
    home = tmp_path / "home"
    home.mkdir()
    specs = load_cli_tool_specs({"jira_issue": JIRA}, "", {"code_search"})
    return ToolRegistry.build(ToolContext(str(tmp_path), str(home), 3000), (), cli_tools=specs,
                              extra_path=(str(bin_dir),))


@pytest.mark.parametrize("raw, message", [
    ({"argv": ["x"]}, "description"),
    ({"description": "d", "argv": ["x", "{a}"]}, "placeholders"),
    ({"description": "d", "argv": ["{a}"], "params": {"a": {}}}, "placeholder"),
    ({"description": "d", "argv": ["x"], "timeout_sec": 999}, "timeout_sec"),
    ({"description": "d", "argv": ["x"], "env": ["A=B"]}, "env"),
])
def test_parse_rejects_malformed_entries(raw, message):
    with pytest.raises(CliToolConfigError, match=message):
        parse_cli_tool("tool", raw)


def test_load_skips_bad_and_reserved_entries_and_reads_the_file(tmp_path):
    file = tmp_path / "tools.toml"
    file.write_text('[kb]\ndescription = "d"\nargv = ["kbcli", "--", "{q}"]\nparams = { q = {} }\n')
    specs = load_cli_tool_specs({"code_search": JIRA, "bad": {"argv": []}, "jira_issue": JIRA}, str(file),
                                {"code_search"})
    assert sorted(spec.name for spec in specs) == ["jira_issue", "kb"]


async def test_dispatch_runs_without_shell_with_scrubbed_env(registry, tmp_path):
    out = await registry.dispatch(_call("jira_issue", key="AIC-7"))
    assert "args=view AIC-7" in out
    assert "token=tok cfg=/etc/x leak= " in out
    assert f"pwd={tmp_path / 'home'}" in out
    assert registry.sources["jira_issue"] == [out]  # only the output is evidence, not the model's arguments


@pytest.mark.parametrize("key", ["AIC-1; rm -rf /", "XYZ-1", "-AIC-1", "AIC-1 AIC-2"])
async def test_dispatch_rejects_values_outside_the_pattern(registry, key):
    out = await registry.dispatch(_call("jira_issue", key=key))
    assert out.startswith("Error:") and "jira_issue" not in registry.sources


async def test_dash_values_never_become_flags(tmp_path):
    spec = parse_cli_tool("kb", {"description": "d", "argv": ["fakekb", "{q}"], "params": {"q": {}}})
    _script(tmp_path, "fakekb", "echo hi\n")
    registry = ToolRegistry.build(ToolContext(str(tmp_path), str(tmp_path), 3000), (), cli_tools=[spec],
                                  extra_path=(str(tmp_path),))
    assert "must not start with '-'" in await registry.dispatch(_call("kb", q="--help"))


async def test_failure_and_missing_binary(tmp_path):
    _script(tmp_path, "failing", "echo nope >&2; exit 3\n")
    specs = [parse_cli_tool("f", {"description": "d", "argv": ["failing"]}),
             parse_cli_tool("m", {"description": "d", "argv": ["no-such-binary-xyz"]})]
    registry = ToolRegistry.build(ToolContext(str(tmp_path), str(tmp_path), 3000), (), cli_tools=specs,
                                  extra_path=(str(tmp_path),))
    assert set(registry.tools) == {"f"}
    assert "status 3: nope" in await registry.dispatch(_call("f"))
    assert "f" not in registry.sources


def test_source_citations_must_match_what_a_tool_returned(tmp_path):
    notes = "\n".join([
        "## Requirements and domain context",
        "- Rejects negative amounts [source: jira_issue AIC-7]",
        "- Invented ticket [source: jira_issue AIC-99]",
        "- Wrong tool [source: kb_search AIC-7]",
        "- No citation at all",
    ])
    kept, dropped = verify_citations(notes, str(tmp_path), {"jira_issue": ["AIC-7: summary"]})
    assert "AIC-7]" in kept and "AIC-99" not in kept and "kb_search" not in kept and "No citation" not in kept
    assert dropped == 3


def test_cli_tool_keys_are_host_only():
    for key in ("cli_tools", "cli_tools_file", "extra_path"):
        assert is_repo_host_only_key("agentic_review", key)
        assert key in CLI_HOST_ONLY_KEYS_BY_SECTION["agentic_review"]


def test_source_ids_match_whole_tokens_only(tmp_path):
    notes = "- One [source: kb_search AIC-7]\n- Two [source: kb_search Foo v2]"
    kept, dropped = verify_citations(notes, str(tmp_path), {"kb_search": ["see AIC-70 and Foo v22"]})
    assert kept == "" and dropped == 2
    kept, dropped = verify_citations(notes, str(tmp_path), {"kb_search": ["see AIC-7 and (Foo v2)"]})
    assert dropped == 0


async def test_output_over_the_cap_is_returned_truncated_not_an_error(tmp_path):
    _script(tmp_path, "big", "yes AIC-7 | head -c 200000\n")
    spec = parse_cli_tool("big", {"description": "d", "argv": ["big"]})
    registry = ToolRegistry.build(ToolContext(str(tmp_path), str(tmp_path), 3000), (), cli_tools=[spec],
                                  extra_path=(str(tmp_path),))
    out = await registry.dispatch(_call("big"))
    assert out.startswith("AIC-7") and "exited with status" not in out
    assert registry.sources["big"] == [out]


@pytest.mark.parametrize("params", [{"key": "^AIC-\\d+$"}, {"key": 5}])
def test_a_param_that_is_not_a_table_rejects_the_tool(params):
    with pytest.raises(CliToolConfigError, match="must be a table"):
        parse_cli_tool("t", {"description": "d", "argv": ["x", "{key}"], "params": params})


def test_a_relative_command_path_is_rejected_but_a_bare_name_or_absolute_path_is_not():
    with pytest.raises(CliToolConfigError, match="absolute"):
        parse_cli_tool("t", {"description": "d", "argv": ["bin/jira"]})
    parse_cli_tool("t", {"description": "d", "argv": ["jira"]})
    parse_cli_tool("t", {"description": "d", "argv": ["/opt/x/jira"]})


async def test_cli_tools_alone_satisfy_the_no_tools_gate():
    provider = SimpleNamespace(supports_agentic_clone=lambda: True, get_agentic_author_trust=lambda: ("MEMBER", False))
    reviewer = SimpleNamespace(git_provider=provider, ai_handler=SimpleNamespace(supports_tools=lambda *_: True))
    bare = dataclasses.replace(load_settings(), tools_enabled=(), cli_tools=())
    assert await explore_module.gate_reason(reviewer, bare, "m") == "no_tools"
    spec = parse_cli_tool("t", {"description": "d", "argv": ["x"]})
    assert await explore_module.gate_reason(reviewer, dataclasses.replace(bare, cli_tools=(spec,)), "m") is None


def test_prompt_names_external_tools_and_the_requirements_section_only_when_offered():
    reviewer = SimpleNamespace(vars={"title": "T", "description": ""})
    files = [SimpleNamespace(filename="a.py", patch="+x", edit_type=None, num_plus_lines=1, num_minus_lines=0)]
    system, _ = explore_module.render_prompts(reviewer, files, load_settings(), external_tools=("jira_issue", "kb"))
    assert "(jira_issue, kb)" in system and "## Requirements and domain context" in system
    assert "[source: <tool> <id>]" in system
    system, _ = explore_module.render_prompts(reviewer, files, load_settings())
    assert "External context tools" not in system and "Requirements and domain context" not in system


async def test_a_backtracking_host_pattern_cannot_stall_the_event_loop(tmp_path):
    _script(tmp_path, "fakejira", "echo ok\n")
    spec = parse_cli_tool("t", {"description": "d", "argv": ["fakejira", "{key}"],
                                "params": {"key": {"pattern": r"(\w+-)+\d*$", "max_chars": 400}}})
    registry = ToolRegistry.build(ToolContext(str(tmp_path), str(tmp_path), 3000), (), cli_tools=[spec],
                                  extra_path=(str(tmp_path),))
    started = time.monotonic()
    out = await registry.dispatch(_call("t", key="a" * 300 + "!"))
    assert out.startswith("Error:") and "not an accepted value" in out
    assert time.monotonic() - started < 2
    assert (await registry.dispatch(_call("t", key="AIC-7"))).strip() == "ok"


def test_an_oversized_host_pattern_rejects_the_tool():
    with pytest.raises(CliToolConfigError, match="invalid pattern"):
        parse_cli_tool("t", {"description": "d", "argv": ["x", "{k}"], "params": {"k": {"pattern": "a" * 2000}}})


def test_an_empty_or_non_string_pattern_rejects_the_tool():
    for pattern in ("", 5):
        with pytest.raises(CliToolConfigError, match="non-empty string"):
            parse_cli_tool("t", {"description": "d", "argv": ["x", "{k}"], "params": {"k": {"pattern": pattern}}})


def test_a_directory_is_not_a_command(tmp_path):
    spec = parse_cli_tool("t", {"description": "d", "argv": [str(tmp_path)]})
    assert resolve_binary(spec, ()) is None


async def test_stderr_returned_to_the_model_has_the_tools_secrets_masked(tmp_path, monkeypatch):
    monkeypatch.setenv("JIRA_TOKEN", "s3cr3t-value")
    _script(tmp_path, "leaky", 'echo "GET https://u:$JIRA_TOKEN@jira/x 401" >&2; exit 1\n')
    spec = parse_cli_tool("leaky", {"description": "d", "argv": ["leaky"], "env": ["JIRA_TOKEN"]})
    registry = ToolRegistry.build(ToolContext(str(tmp_path), str(tmp_path), 3000), (), cli_tools=[spec],
                                  extra_path=(str(tmp_path),))
    out = await registry.dispatch(_call("leaky"))
    assert "401" in out and "s3cr3t-value" not in out and "***" in out


def test_one_citation_may_name_several_ids(tmp_path):
    notes = "- A [source: jira_issue AIC-1, AIC-2]\n- B [source: jira_issue AIC-1, AIC-9]"
    kept, dropped = verify_citations(notes, str(tmp_path), {"jira_issue": ["AIC-1 and AIC-2"]})
    assert kept == "- A [source: jira_issue AIC-1, AIC-2]" and dropped == 1


def test_a_cli_tools_file_entry_wins_over_an_inline_one_with_a_warning(tmp_path):
    file = tmp_path / "t.toml"
    file.write_text('[jira_issue]\ndescription = "from file"\nargv = ["fakejira"]\n')
    specs = load_cli_tool_specs({"jira_issue": JIRA}, str(file), set())
    assert [spec.description for spec in specs] == ["from file"]
