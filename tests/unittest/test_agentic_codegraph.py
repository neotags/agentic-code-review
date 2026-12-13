"""Codegraph in the agentic explorer: index build, tool argv and gating, the dependents seed, and the real binary."""

import os
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest

from pr_agent.algo.agentic import codegraph, tools
from pr_agent.algo.agentic import explore as explore_module
from pr_agent.algo.agentic.codegraph import IndexUnavailable, build_index, dependents_seed, remove_denied_files
from pr_agent.algo.agentic.sandbox import CommandFailed
from pr_agent.algo.agentic.settings import load_settings
from pr_agent.algo.agentic.tools import CODEGRAPH_TOOLS, ToolContext, ToolError, ToolRegistry
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import get_settings

HAS_CODEGRAPH = shutil.which("codegraph") is not None and shutil.which("git") is not None
needs_codegraph = pytest.mark.skipif(not HAS_CODEGRAPH, reason="codegraph is not installed")


@pytest.fixture
def ctx(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "core.py").write_text(
        "def parse_config(text):\n"
        "    return dict(line.split('=', 1) for line in text.splitlines() if '=' in line)\n"
        "\n\n"
        "class Loader:\n"
        "    def load(self, path):\n"
        "        with open(path) as f:\n"
        "            return parse_config(f.read())\n")
    (repo / "pkg" / "app.py").write_text(
        "from pkg.core import Loader, parse_config\n\n\ndef main():\n    return parse_config('a=1'), Loader()\n")
    (repo / ".env").write_text("TOKEN=secret\n")
    (repo / "keys").mkdir()
    (repo / "keys" / "deploy.pem").write_text("key\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    home = tmp_path / "home"
    home.mkdir()
    return ToolContext(str(repo), str(home), 3000)


def _files(*names, edit_type=EDIT_TYPE.MODIFIED):
    return [FilePatchInfo("", "", "@@", name, edit_type=edit_type) for name in names]


# --- tools: argv and gating --------------------------------------------------------------------

@pytest.fixture
def fake_codegraph(monkeypatch):
    calls = []

    async def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return 0, f"`{kwargs['cwd']}/pkg/app.py:5` calls it\n".encode()

    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/opt/agentic/bin/{name}")
    monkeypatch.setattr(tools, "run_command", fake_run)
    return calls


@pytest.mark.parametrize(("handler", "args", "expected"), [
    (tools.codegraph_explore, {"query": "parse_config Loader"},
     ["explore", "--path", ".", "--max-files", "4", "--", "parse_config Loader"]),
    (tools.codegraph_callers, {"symbol": "Loader.load", "file": "pkg/core.py"},
     ["callers", "--path", ".", "--file", "pkg/core.py", "--limit", "30", "--", "Loader.load"]),
    (tools.codegraph_impact, {"symbol": "parse_config"},
     ["impact", "--path", ".", "--depth", "2", "--", "parse_config"]),
])
async def test_codegraph_tools_put_model_text_after_double_dash(ctx, fake_codegraph, handler, args, expected):
    result = await handler(ctx, args)
    argv, kwargs = fake_codegraph[0]
    assert argv[0] == "/opt/agentic/bin/codegraph" and argv[1:] == expected
    assert kwargs["cwd"] == ctx.repo_dir and kwargs["env"]["HOME"] == ctx.home
    assert kwargs["env"]["CODEGRAPH_TELEMETRY"] == "0"
    assert result == "`pkg/app.py:5` calls it"  # the clone's absolute path is stripped


@pytest.mark.parametrize(("handler", "args"), [
    (tools.codegraph_explore, {"query": "--path=/etc"}),
    (tools.codegraph_explore, {"query": "a\nb"}),
    (tools.codegraph_explore, {"query": "x" * 400}),
    (tools.codegraph_explore, {}),
    (tools.codegraph_callers, {"symbol": "-x"}),
    (tools.codegraph_callers, {"symbol": "parse", "file": "--json"}),
    (tools.codegraph_impact, {"symbol": "  "}),
])
async def test_codegraph_tools_reject_bad_arguments(ctx, fake_codegraph, handler, args):
    with pytest.raises(ToolError):
        await handler(ctx, args)
    assert fake_codegraph == []


async def test_codegraph_tool_failure_is_a_tool_error(ctx, monkeypatch):
    async def failing(argv, **kwargs):
        return 1, b""

    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/codegraph")
    monkeypatch.setattr(tools, "run_command", failing)
    with pytest.raises(ToolError, match="codegraph callers failed"):
        await tools.codegraph_callers(ctx, {"symbol": "parse_config"})


def test_codegraph_tools_need_the_index_and_the_binary(ctx, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/usr/bin/{name}")
    enabled = ["read_file", *CODEGRAPH_TOOLS]
    assert set(ToolRegistry.build(ctx, enabled).tools) == {"read_file"}
    assert set(ToolRegistry.build(ctx, enabled, index_ready=True).tools) == set(enabled)
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    assert set(ToolRegistry.build(ctx, enabled, index_ready=True).tools) == {"read_file"}


# --- index build -------------------------------------------------------------------------------

def test_remove_denied_files_keeps_code_and_git(ctx):
    assert remove_denied_files(ctx.repo_dir) == 2
    repo = ctx.repo_dir
    assert not (os.path.exists(f"{repo}/.env") or os.path.exists(f"{repo}/keys/deploy.pem"))
    assert os.path.exists(f"{repo}/pkg/core.py") and os.path.isdir(f"{repo}/.git")


def _link_outside(ctx):
    """Commit-style symlinks under harmless names that point at host files outside the clone."""
    outside = os.path.join(os.path.dirname(ctx.repo_dir), "outside")
    os.makedirs(os.path.join(outside, "dir"))
    with open(os.path.join(outside, "secret.py"), "w") as f:
        f.write("def leaked_host_secret():\n    return 'TOKEN'\n")
    with open(os.path.join(outside, "dir", "inner.py"), "w") as f:
        f.write("def leaked_dir_secret():\n    return 2\n")
    os.symlink(os.path.join(outside, "secret.py"), os.path.join(ctx.repo_dir, "pkg", "notes.py"))
    os.symlink(os.path.join(outside, "dir"), os.path.join(ctx.repo_dir, "linkdir"))
    return outside


def test_remove_denied_files_unlinks_symlinks_without_touching_targets(ctx):
    outside = _link_outside(ctx)
    assert remove_denied_files(ctx.repo_dir) == 4
    assert not os.path.lexists(f"{ctx.repo_dir}/pkg/notes.py") and not os.path.lexists(f"{ctx.repo_dir}/linkdir")
    assert os.path.isfile(f"{outside}/secret.py") and os.path.isfile(f"{outside}/dir/inner.py")


async def test_build_index_reasons(ctx, monkeypatch):
    monkeypatch.setattr(codegraph.shutil, "which", lambda name: None)
    with pytest.raises(IndexUnavailable, match="missing_binary"):
        await build_index(ctx.repo_dir, ctx.home, 30, 100)
    monkeypatch.setattr(codegraph.shutil, "which", lambda name: "/usr/bin/codegraph")
    with pytest.raises(IndexUnavailable, match="no_time"):
        await build_index(ctx.repo_dir, ctx.home, 0.2, 100)
    with pytest.raises(IndexUnavailable, match="too_many_files"):
        await build_index(ctx.repo_dir, ctx.home, 30, 1)


async def test_build_index_timeout_and_failure(ctx, monkeypatch):
    seen = []

    async def fake_run(argv, **kwargs):
        if argv[0] == "git":
            return 0, b"a\x00b\x00"
        seen.append((argv, kwargs["timeout"]))
        raise CommandFailed("timed out")

    monkeypatch.setattr(codegraph.shutil, "which", lambda name: "/usr/bin/codegraph")
    monkeypatch.setattr(codegraph, "run_command", fake_run)
    with pytest.raises(IndexUnavailable, match="timeout"):
        await build_index(ctx.repo_dir, ctx.home, 7, 100)
    assert seen == [(["/usr/bin/codegraph", "init", "-y", "--local-only", "."], 7)]

    async def no_index(argv, **kwargs):
        return (0, b"a\x00") if argv[0] == "git" else (0, b"done")

    monkeypatch.setattr(codegraph, "run_command", no_index)
    with pytest.raises(IndexUnavailable, match="failed"):
        await build_index(ctx.repo_dir, ctx.home, 7, 100)


async def test_index_stage_is_fail_open(ctx, monkeypatch):
    """An unbuilt index only leaves the codegraph tools out; the stage records why."""
    async def unavailable(*args):
        raise IndexUnavailable("too_many_files")

    monkeypatch.setattr(explore_module, "build_index", unavailable)
    stats = {}
    assert not await explore_module._index(ctx, load_settings(), time.monotonic() + 100, stats)
    assert stats["index"] == "skipped:too_many_files"

    async def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(explore_module, "build_index", broken)
    assert not await explore_module._index(ctx, load_settings(), time.monotonic() + 100, stats)
    assert stats["index"] == "failed"


async def test_index_is_skipped_without_codegraph_tools_and_bounded_by_the_deadline(ctx, monkeypatch):
    seen = []

    async def record(repo_dir, home, timeout, max_files):
        seen.append(timeout)

    monkeypatch.setattr(explore_module, "build_index", record)
    monkeypatch.setitem(get_settings().agentic_review, "tools_enabled", ["read_file"])
    assert not await explore_module._index(ctx, load_settings(), time.monotonic() + 100, {})
    monkeypatch.setitem(get_settings().agentic_review, "tools_enabled", ["codegraph_explore"])
    monkeypatch.setitem(get_settings().agentic_review, "index_timeout_sec", 60)
    assert await explore_module._index(ctx, load_settings(), time.monotonic() + 40, {})
    assert len(seen) == 1 and 19 < seen[0] <= 20  # half of the time left, below index_timeout_sec


# --- seed --------------------------------------------------------------------------------------

async def test_seed_keeps_header_lines_and_skips_unsafe_paths(ctx, monkeypatch):
    seen = []
    headers = {
        "pkg/core.py": "**pkg/core.py** \u2014 3 symbols, used by 1 file: pkg/app.py\n\n**Symbols**\n- x",
        "pkg/app.py": "**pkg/app.py** \u2014 1 symbol, no other indexed file depends on it\n",
        "README.md": "No indexed file matches \"README.md\".",
    }

    async def fake_run(argv, **kwargs):
        seen.append(argv[-1])
        return 0, headers[argv[-1]].encode()

    monkeypatch.setattr(codegraph.shutil, "which", lambda name: "/usr/bin/codegraph")
    monkeypatch.setattr(codegraph, "run_command", fake_run)
    files = [*_files("pkg/core.py", "pkg/app.py", "README.md", ".env", "-x.py"),
             *_files("gone.py", edit_type=EDIT_TYPE.DELETED)]
    seed = await dependents_seed(ctx, files)
    assert seed.splitlines() == ["- pkg/core.py: 3 symbols, used by 1 file: pkg/app.py",
                                 "- pkg/app.py: 1 symbol, no other indexed file depends on it"]
    assert seen == ["pkg/core.py", "pkg/app.py", "README.md"]


# --- the real binary ---------------------------------------------------------------------------

@needs_codegraph
async def test_real_codegraph_index_tools_and_seed(ctx):
    await build_index(ctx.repo_dir, ctx.home, 60, 100)
    assert os.path.isdir(f"{ctx.repo_dir}/.codegraph")
    assert not os.path.exists(f"{ctx.repo_dir}/.env")  # never indexed
    explored = await tools.codegraph_explore(ctx, {"query": "parse_config"})
    assert "pkg/core.py" in explored and ctx.repo_dir not in explored
    callers = await tools.codegraph_callers(ctx, {"symbol": "parse_config"})
    assert "pkg/app.py:5" in callers and "pkg/core.py:8" in callers
    assert "pkg/app.py" in await tools.codegraph_impact(ctx, {"symbol": "parse_config"})
    seed = await dependents_seed(ctx, _files("pkg/core.py", "pkg/app.py"))
    assert seed.splitlines()[0].startswith("- pkg/core.py: ") and "pkg/app.py" in seed.splitlines()[0]
    # The index must not be visible to the other tools.
    assert ".codegraph" not in await tools.list_files(ctx, {"glob": "*"})
    with pytest.raises(ToolError):
        await tools.read_file(ctx, {"path": ".codegraph/codegraph.db"})


@needs_codegraph
async def test_real_codegraph_never_indexes_symlink_targets(ctx):
    """codegraph follows a symlinked file, so the links are removed before the index is built."""
    _link_outside(ctx)
    await build_index(ctx.repo_dir, ctx.home, 60, 100)
    for symbol in ("leaked_host_secret", "leaked_dir_secret"):
        assert "pkg/notes.py" not in await tools.codegraph_impact(ctx, {"symbol": symbol})
    assert "parse_config" in await tools.codegraph_explore(ctx, {"query": "parse_config"})


@needs_codegraph
async def test_real_codegraph_explore_end_to_end(ctx, monkeypatch):
    """The producer indexes, seeds the first message and offers the codegraph tools to the model."""
    from tests.unittest.test_agentic_explore import ScriptedHandler, _call, _turn

    section = get_settings().agentic_review
    monkeypatch.setitem(section, "tools_enabled", ["read_file", "codegraph_callers"])
    handler = ScriptedHandler([
        _turn(calls=[_call("codegraph_callers", {"symbol": "parse_config"})]),
        _turn(content="## Callers and dependents\n- main calls parse_config `pkg/app.py:5`"),
    ])
    reviewer = SimpleNamespace(git_provider=None, ai_handler=handler, vars={"title": "T", "description": ""},
                               _progress_response=None)
    run = SimpleNamespace(repo_dir=ctx.repo_dir, home=ctx.home)

    async def cloned(*args):
        return True

    run.ensure_clone = cloned
    stats = {}
    notes = await explore_module._explore(reviewer, run, _files("pkg/core.py"), load_settings(), "m",
                                          time.monotonic(), stats)
    assert stats["index"] == "ok" and "pkg/app.py:5" in notes
    assert stats["seed_files"] >= 1 and stats["seed_chars"] > 0
    first = handler.calls[0]
    assert {tool["function"]["name"] for tool in first["tools"]} == {"read_file", "codegraph_callers"}
    assert "Indexed files that depend on each changed file" in first["messages"][1]["content"]
    assert "codegraph_callers" in first["messages"][0]["content"]  # the system prompt's index hint
    assert "before any code_search" in first["messages"][0]["content"]
    assert "pkg/app.py:5" in handler.calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("offered, present, absent", [
    (("codegraph_explore",), ["codegraph_explore"], ["codegraph_callers", "codegraph_impact"]),
    (("codegraph_callers",), ["codegraph_callers"], ["codegraph_explore", "codegraph_impact", "or codegraph_impact"]),
    (("codegraph_impact",), ["codegraph_impact"], ["codegraph_callers", "codegraph_explore"]),
    (("codegraph_callers", "codegraph_impact"), ["codegraph_callers", "(or codegraph_impact"], ["codegraph_explore"]),
])
def test_prompt_names_only_registered_index_tools(offered, present, absent):
    reviewer = SimpleNamespace(vars={"title": "T", "description": ""})
    system, _ = explore_module.render_prompts(reviewer, _files("pkg/core.py"), load_settings(), codegraph=True,
                                              index_tools=offered)
    for name in present:
        assert name in system
    for name in absent:
        assert name not in system


def test_prompt_without_index_tools_has_no_codegraph_text():
    reviewer = SimpleNamespace(vars={"title": "T", "description": ""})
    system, _ = explore_module.render_prompts(reviewer, _files("pkg/core.py"), load_settings())
    assert "codegraph" not in system
