"""Phase 1 of the agentic review: gating, clone, tools, loop, notes and reviewer ownership of the clone."""

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pr_agent.algo.agentic import explore as explore_module
from pr_agent.algo.agentic import sandbox, tools
from pr_agent.algo.agentic.context import build_agent_context, clip_agent_context
from pr_agent.algo.agentic.loop import BUDGET_REACHED_MESSAGE, Budget, explore
from pr_agent.algo.agentic.notes import verify_citations
from pr_agent.algo.agentic.settings import EXPLORER_TOOLS, load_settings
from pr_agent.algo.agentic.tools import CODEGRAPH_TOOLS, ToolContext, ToolError, ToolRegistry, resolve_repo_path
from pr_agent.algo.agentic.workspace import AgenticRun, close_agentic_run, get_agentic_run
from pr_agent.algo.ai_handlers.tool_calling import ToolCompletion
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import get_settings
from pr_agent.config_security import CLI_HOST_ONLY_KEYS_BY_SECTION, is_repo_host_only_key
from pr_agent.git_providers.git_provider import GitProvider

HAS_RG = shutil.which("rg") is not None


# --- fixtures ----------------------------------------------------------------------------------

def _git(cwd, *args):
    env = {"PATH": os.environ["PATH"], "HOME": str(cwd), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def origin(tmp_path):
    """A local repository with main and a PR branch one commit ahead."""
    repo = tmp_path / "origin"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "lib.py").write_text("def parse(value):\n    return int(value)\n")
    (repo / "app.py").write_text("from lib import parse\n\nprint(parse('1'))\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "lib.py").write_text("def parse(value, base=10):\n    return int(value, base)\n")
    (repo / ".codegraph").mkdir()
    (repo / ".codegraph" / "db").write_text("planted")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "feature")
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    return SimpleNamespace(path=str(repo), sha=sha)


class LocalProvider(GitProvider):
    """A provider whose 'remote' is a local path; only the clone hooks are real."""

    def __init__(self, origin, ref="refs/heads/feature", sha=None):
        self.origin, self.ref, self.sha = origin, ref, origin.sha if sha is None else sha
        self.trust = ("MEMBER", False)

    def supports_agentic_clone(self):
        return True

    def _agentic_pr_head_ref(self):
        return self.ref

    def get_agentic_author_trust(self):
        return self.trust

    def get_pr_head_sha(self):
        return self.sha

    def get_pr_url(self):
        return "https://git.example/o/r/pull/1"

    def get_git_repo_url(self, url):
        return self.origin.path

    def _prepare_clone_url_with_token(self, url):
        return url

    def __getattr__(self, name):  # remaining abstract interface is unused here
        raise AttributeError(name)


# Only the clone hooks above are exercised; the rest of the abstract interface stays unimplemented.
LocalProvider.__abstractmethods__ = frozenset()


def _local_git_env(home):
    """The hardened env, except that the test 'remote' is a local path (protocol.file is blocked in production)."""
    env = sandbox.git_env(home)
    index = [k for k, v in env.items() if v == "protocol.file.allow"][0].removeprefix("GIT_CONFIG_KEY_")
    env[f"GIT_CONFIG_VALUE_{index}"] = "always"
    return env


# --- sandbox -----------------------------------------------------------------------------------

def test_child_env_drops_parent_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB__PRIVATE_KEY", "secret")
    monkeypatch.setenv("OPENAI__KEY", "secret")
    for env in (sandbox.child_env(str(tmp_path)), sandbox.git_env(str(tmp_path))):
        assert "secret" not in env.values()
        assert env["HOME"] == str(tmp_path)
    git = sandbox.git_env(str(tmp_path))
    assert git["GIT_CONFIG_NOSYSTEM"] == "1" and git["GIT_TERMINAL_PROMPT"] == "0"
    configured = {git[f"GIT_CONFIG_KEY_{i}"]: git[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(git["GIT_CONFIG_COUNT"]))}
    assert configured["protocol.file.allow"] == "never"
    assert configured["core.hooksPath"] == os.devnull


async def test_run_command_caps_output_and_times_out(tmp_path):
    code, out = await sandbox.run_command(["python3", "-c", "print('x' * 100000)"], cwd=str(tmp_path),
                                          env=sandbox.child_env(str(tmp_path)), timeout=10, max_bytes=1000)
    assert len(out) <= 1000
    with pytest.raises(sandbox.CommandFailed):
        await sandbox.run_command(["python3", "-c", "import time; time.sleep(5)"], cwd=str(tmp_path),
                                  env=sandbox.child_env(str(tmp_path)), timeout=0.5, max_bytes=1000)


async def test_run_command_timeout_kills_grandchildren(tmp_path):
    """codegraph's launcher hands off to node, which starts workers: a timeout must not leave them running."""
    pid_file = tmp_path / "grandchild.pid"
    script = ("import subprocess, sys, time\n"
              "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
              f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
              "time.sleep(30)\n")
    with pytest.raises(sandbox.CommandFailed):
        await sandbox.run_command(["python3", "-c", script], cwd=str(tmp_path), env=sandbox.child_env(str(tmp_path)),
                                  timeout=1.5, max_bytes=1000)
    grandchild = int(pid_file.read_text())
    for _ in range(50):
        if not _running(grandchild):
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("grandchild survived the timeout")


def _running(pid: int) -> bool:
    """Whether ``pid`` still runs. A killed orphan whose new parent does not reap it (pytest as PID 1 in a
    container) stays a zombie, which signal 0 still reaches, so a zombie counts as gone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True  # no /proc (macOS): signal 0 succeeding means it runs; launchd reaps orphans


# --- clone -------------------------------------------------------------------------------------

def test_clone_pr_head_fetches_sha_via_ref_fallback(origin, tmp_path):
    dest = str(tmp_path / "clone")
    assert LocalProvider(origin).clone_pr_head(dest, _local_git_env(str(tmp_path)), 30) == origin.sha
    assert "base=10" in (tmp_path / "clone" / "lib.py").read_text()
    assert _git(dest, "rev-parse", "HEAD") == origin.sha


def test_clone_pr_head_rejects_a_moved_ref(origin, tmp_path):
    provider = LocalProvider(origin, sha="0" * 40)
    with pytest.raises(RuntimeError):
        provider.clone_pr_head(str(tmp_path / "clone"), _local_git_env(str(tmp_path)), 30)


def test_clone_pr_head_requires_a_sha(origin, tmp_path):
    with pytest.raises(ValueError):
        LocalProvider(origin, sha="").clone_pr_head(str(tmp_path / "c"), _local_git_env(str(tmp_path)), 30)


def test_clone_pr_head_keeps_token_out_of_argv(origin, tmp_path, monkeypatch):
    provider = LocalProvider(origin)
    provider._prepare_clone_url_with_token = lambda url: "https://x-access-token:TOKEN123@github.com/o/r.git"
    seen = []

    def fake_run(argv, **kwargs):
        seen.append((argv, kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout=origin.sha.encode())

    monkeypatch.setattr(subprocess, "run", fake_run)
    provider.clone_pr_head(str(tmp_path / "c"), sandbox.git_env(str(tmp_path)), 30)
    assert all("TOKEN123" not in " ".join(argv) for argv, _ in seen)
    assert seen[0][0][-2] == "https://github.com/o/r.git"
    assert any("Authorization" in value for value in seen[0][1].values())


async def test_agentic_run_clones_once_removes_codegraph_and_cleans_up(origin, monkeypatch):
    monkeypatch.setattr("pr_agent.algo.agentic.workspace.git_env", _local_git_env)
    run = AgenticRun()
    provider = LocalProvider(origin)
    assert await run.ensure_clone(provider, 30, 50)
    repo_dir = run.repo_dir
    assert not os.path.exists(os.path.join(repo_dir, ".codegraph"))
    provider.sha = "f" * 40  # a second call must reuse the checkout instead of cloning again
    assert await run.ensure_clone(provider, 30, 50) and run.repo_dir == repo_dir
    await run.close()
    assert not os.path.exists(repo_dir)


def test_planted_codegraph_symlink_is_unlinked_not_followed(tmp_path):
    from pr_agent.algo.agentic.workspace import _remove_tree

    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("x")
    link = tmp_path / ".codegraph"
    os.symlink(target, link)
    _remove_tree(str(link))
    assert not os.path.lexists(link) and (target / "keep.txt").exists()
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    _remove_tree(str(real))
    _remove_tree(str(real))  # already gone
    assert not real.exists()


async def test_agentic_run_enforces_size_limit(origin, monkeypatch):
    monkeypatch.setattr("pr_agent.algo.agentic.workspace.git_env", _local_git_env)
    monkeypatch.setattr("pr_agent.algo.agentic.workspace._tree_size_bytes", lambda root, limit: limit + 1)
    run = AgenticRun()
    assert not await run.ensure_clone(LocalProvider(origin), 30, 1)
    assert run.clone_error and run.repo_dir is None
    await run.close()


# --- tools -------------------------------------------------------------------------------------

@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("\n".join(f"line {i}" for i in range(1, 501)) + "\n")
    (root / ".env").write_text("SECRET=1")
    (root / "server.pem").write_text("key")
    (tmp_path / "outside.txt").write_text("host file")
    os.symlink(tmp_path / "outside.txt", root / "link.txt")
    home = tmp_path / "home"
    home.mkdir()
    return ToolContext(str(root), str(home), 3000)


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "src/../../outside.txt", "link.txt", ".env",
                                  "server.pem", ".git/config", "", None, "a\x00b"])
def test_read_file_rejects_escapes_secrets_and_symlinks(repo, path):
    with pytest.raises(ToolError):
        resolve_repo_path(repo.repo_dir, path)


async def test_read_file_is_line_numbered_and_bounded(repo):
    text = await tools.read_file(repo, {"path": "./src/a.py", "start_line": 10, "end_line": 12})
    assert "10| line 10" in text and "12| line 12" in text and "13|" not in text
    long = await tools.read_file(repo, {"path": "src/a.py"})
    assert f"(lines 1-{tools.MAX_READ_LINES} of 500)" in long


@pytest.mark.parametrize("args", [
    {"pattern": ""}, {"pattern": "x" * 600}, {"pattern": "a\nb"}, {"pattern": "x", "globs": ["a"] * 20},
    {"pattern": "x", "globs": ["a\x00"]},
])
async def test_code_search_rejects_bad_arguments(repo, args, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    with pytest.raises(ToolError):
        await tools.code_search(repo, args)


async def test_code_search_argv_keeps_model_text_out_of_flag_positions(repo, monkeypatch):
    captured = {}

    async def fake_run(argv, **kwargs):
        captured["argv"], captured["env"] = argv, kwargs["env"]
        event = {"type": "match", "data": {"path": {"text": "./src/a.py"}, "line_number": 3,
                                           "lines": {"text": "line 3\n"}}}
        hidden = {"type": "match", "data": {"path": {"text": ".env"}, "line_number": 1, "lines": {"text": "S\n"}}}
        return 0, (json.dumps(event) + "\n" + json.dumps(hidden) + "\n").encode(), b""

    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(tools, "run_command_with_stderr", fake_run)
    result = await tools.code_search(repo, {"pattern": "--pre=/bin/sh", "globs": ["--pre=x"]})
    argv = captured["argv"]
    assert argv[argv.index("-e") + 1] == "--pre=/bin/sh"
    assert argv[len(argv) - 1 - argv[::-1].index("--glob") + 1] == "--pre=x"  # the model's glob, after ours
    assert "--no-config" in argv and argv[-2:] == ["--", "."]
    assert "--hidden" in argv and "--no-ignore" in argv
    assert {"!.git", "!.codegraph"} <= {argv[i + 1] for i, arg in enumerate(argv) if arg == "--glob"}
    assert result == "src/a.py:3: line 3"  # deny-listed hits are dropped
    assert captured["env"]["HOME"] == repo.home


@pytest.mark.skipif(not HAS_RG, reason="ripgrep is not installed")
async def test_code_search_runs_ripgrep(repo):
    assert "src/a.py:7: line 7" in await tools.code_search(repo, {"pattern": r"^line 7$"})


@pytest.mark.skipif(not HAS_RG, reason="ripgrep is not installed")
async def test_code_search_sees_hidden_and_ignored_files_but_not_secrets(repo):
    root = Path(repo.repo_dir)
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / ".github" / "workflows" / "ci.yml").write_text("run: deploy_marker\n")
    (root / "src" / "b.py").write_text("deploy_marker = 1\n")
    (root / ".gitignore").write_text("src/\n")  # PR-author controlled: must not hide tracked code
    (root / ".env").write_text("deploy_marker=SECRET\n")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("deploy_marker\n")
    found = await tools.code_search(repo, {"pattern": "deploy_marker"})
    assert ".github/workflows/ci.yml:1:" in found and "src/b.py:1:" in found
    assert "SECRET" not in found and ".git/" not in found


@pytest.mark.skipif(not HAS_RG, reason="ripgrep is not installed")
async def test_code_search_returns_the_regex_error_to_the_model(repo):
    with pytest.raises(ToolError) as excinfo:
        await tools.code_search(repo, {"pattern": "line (?=7)"})
    message = str(excinfo.value)
    assert "regex parse error" in message and "look-around" in message and "(?=7)" in message
    assert "PCRE2" not in message  # rg's hint names a flag the model cannot pass


@pytest.mark.skipif(not HAS_RG, reason="ripgrep is not installed")
@pytest.mark.parametrize(("args", "expected"), [
    ({"pattern": r"def foo\(\n"}, 'the literal "\\n" is not allowed in a regex'),
    ({"pattern": "x{99999999}"}, "compiled regex exceeds size limit"),
    ({"pattern": "line", "globs": ["src/["]}, "error parsing glob 'src/['"),
    ({"pattern": "(os error"}, "unclosed group"),  # the quoted pattern is not a file error
    ({"pattern": "(\rrg: ./x"}, "unclosed group"),  # rg breaks lines on \n only
])
async def test_code_search_returns_every_argument_rejection_to_the_model(repo, args, expected):
    with pytest.raises(ToolError) as excinfo:
        await tools.code_search(repo, args)
    message = str(excinfo.value)
    assert expected in message
    assert "Consider enabling" not in message and "--multiline" not in message


async def test_code_search_output_cap_kill_returns_matches_without_an_error_log(repo, monkeypatch):
    async def fake_run(argv, **kwargs):
        match = (_rg_match("./src/a.py", 3) + "\n").encode()
        return -9, match + b" " * (kwargs["max_bytes"] - len(match)), b""  # killed at the cap

    warnings = []
    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(tools, "run_command_with_stderr", fake_run)
    monkeypatch.setattr(tools, "get_logger", lambda: SimpleNamespace(warning=lambda *a, **k: warnings.append(a)))
    assert await tools.code_search(repo, {"pattern": "line"}) == "src/a.py:3: line 3"
    assert warnings == []


async def test_code_search_rg_killed_before_the_cap_is_an_error(repo, monkeypatch):
    async def fake_run(argv, **kwargs):
        return -9, (_rg_match("./src/a.py", 3) + "\n").encode(), b""  # far below the output cap

    warnings = []
    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(tools, "run_command_with_stderr", fake_run)
    monkeypatch.setattr(tools, "get_logger", lambda: SimpleNamespace(warning=lambda *a, **k: warnings.append(a)))
    assert await tools.code_search(repo, {"pattern": "line"}) == "src/a.py:3: line 3"
    assert len(warnings) == 1
    monkeypatch.setattr(tools, "run_command_with_stderr", lambda argv, **kwargs: _async((-9, b"", b"")))
    with pytest.raises(ToolError, match="^search failed$"):
        await tools.code_search(repo, {"pattern": "line"})


async def _async(value):
    return value


def _rg_match(path: str, number: int) -> str:
    return json.dumps({"type": "match", "data": {"path": {"text": path}, "line_number": number,
                                                 "lines": {"text": f"line {number}\n"}}})


async def test_code_search_keeps_matches_when_rg_also_reports_an_error(repo, monkeypatch):
    async def fake_run(argv, **kwargs):
        error = b"rg: ./src/locked.py: Permission denied (os error 13)\n"
        return 2, (_rg_match("./src/a.py", 3) + "\n").encode(), error

    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(tools, "run_command_with_stderr", fake_run)
    assert await tools.code_search(repo, {"pattern": "line"}) == "src/a.py:3: line 3"


async def test_code_search_fails_on_an_rg_error_without_matches(repo, monkeypatch):
    async def fake_run(argv, **kwargs):
        return 2, b"", b"rg: ./src: Permission denied (os error 13)\n"

    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(tools, "run_command_with_stderr", fake_run)
    with pytest.raises(ToolError, match="^search failed$"):
        await tools.code_search(repo, {"pattern": "line"})


async def test_code_search_long_path_file_error_is_not_an_argument_rejection(repo, monkeypatch):
    async def fake_run(argv, **kwargs):  # the 2 KB cap cuts off the '(os error 13)' suffix
        return 2, b"", f"rg: ./{'d/' * 1100}x.py: Permission denied (os error 13)\n".encode()[:2048]

    monkeypatch.setattr(tools.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(tools, "run_command_with_stderr", fake_run)
    with pytest.raises(ToolError, match="^search failed$"):
        await tools.code_search(repo, {"pattern": "line"})


async def test_run_command_with_stderr_caps_stderr_without_blocking(tmp_path):
    script = "import sys; sys.stderr.write('e' * 300000); sys.stderr.flush(); print('done')"
    code, out, err = await sandbox.run_command_with_stderr(
        ["python3", "-c", script], cwd=str(tmp_path), env=sandbox.child_env(str(tmp_path)), timeout=10,
        max_bytes=1000, stderr_max_bytes=100)
    assert (code, out.strip(), err) == (0, b"done", b"e" * 100)


async def test_registry_reports_unknown_tools_and_bad_json(repo):
    registry = ToolRegistry.build(repo, ["read_file"])
    assert "unknown or disabled" in await registry.dispatch({"function": {"name": "code_search", "arguments": "{}"}})
    assert "JSON object" in await registry.dispatch({"function": {"name": "read_file", "arguments": "[1]"}})
    assert "Error" in await registry.dispatch({"function": {"name": "read_file", "arguments": '{"path": ".env"}'}})
    assert [entry["tool"] for entry in registry.log] == ["code_search", "read_file", "read_file"]


def test_registry_skips_tools_whose_binary_is_missing(repo, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    assert set(ToolRegistry.build(repo, ["code_search", "read_file", "list_files"]).tools) == {"read_file"}


# --- loop --------------------------------------------------------------------------------------

class ScriptedHandler:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    async def chat_completion_with_tools(self, model, messages, tools, temperature=0.2):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.turns.pop(0)


def _call(name, args, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _turn(content=None, calls=None, tokens=10):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return ToolCompletion(message, "tool_calls" if calls else "stop", {"prompt_tokens": tokens, "completion_tokens": 1})


async def test_loop_runs_tools_then_returns_final_notes(repo):
    handler = ScriptedHandler([_turn(calls=[_call("read_file", {"path": "src/a.py", "end_line": 2})]),
                               _turn(content="## Callers and dependents\n- x `src/a.py:1`")])
    registry = ToolRegistry.build(repo, ["read_file"])
    result = await explore(handler, "m", "sys", "user", registry, Budget(5, 10_000, time.monotonic() + 60))
    assert result.notes.startswith("## Callers")
    tool_message = handler.calls[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "c1"
    assert "1| line 1" in tool_message["content"]
    assert result.tool_calls == {"read_file": 1}


async def test_loop_final_turn_merges_parallel_tool_results_into_one_user_message(repo):
    calls = [_call("read_file", {"path": "src/a.py"}, "c1"), _call("list_files", {}, "c2")]
    handler = ScriptedHandler([_turn(calls=calls), _turn(content="final notes")])
    registry = ToolRegistry.build(repo, ["read_file", "list_files"])
    await explore(handler, "m", "s", "u", registry, Budget(1, 10_000, time.monotonic() + 60), final_turn_reserve_sec=0)
    final = handler.calls[-1]["messages"]
    assert [m["role"] for m in final] == ["system", "user", "assistant", "user"]
    assert "Result of read_file:" in final[-1]["content"] and "Result of list_files:" in final[-1]["content"]
    assert final[-1]["content"].endswith(BUDGET_REACHED_MESSAGE)


@pytest.mark.parametrize(("max_iterations", "max_tokens", "tool_turns"), [
    (1, 10_000, 1),  # iteration budget: one tool turn, then the forced final answer
    (5, 15, 2),      # token budget: 11 then 22 tokens used
])
async def test_loop_exhaustion_forces_one_tool_less_final_call(repo, max_iterations, max_tokens, tool_turns):
    budget = Budget(max_iterations, max_tokens, time.monotonic() + 60)
    looping = [_turn(calls=[_call("read_file", {"path": "src/a.py"})], tokens=10) for _ in range(tool_turns)]
    handler = ScriptedHandler([*looping, _turn(content="final notes")])
    result = await explore(handler, "m", "s", "u", ToolRegistry.build(repo, ["read_file"]), budget,
                           final_turn_reserve_sec=0)
    assert result.notes == "final notes"
    final = handler.calls[-1]
    assert final["tools"] is None
    assert final["messages"][-1]["content"].endswith(BUDGET_REACHED_MESSAGE)
    # Without tools in the request, Bedrock (and litellm in front of it) rejects tool calls in the history, so the
    # final turn carries them as plain text.
    assert all(m["role"] != "tool" and "tool_calls" not in m for m in final["messages"])
    roles = [m["role"] for m in final["messages"]]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False)), roles  # Anthropic-family APIs alternate
    flattened = "\n".join(m["content"] or "" for m in final["messages"])
    assert 'read_file({"path": "src/a.py"})' in flattened and "1| line 1" in flattened


async def test_loop_without_time_for_a_tool_turn_makes_no_model_call(repo):
    """Less time left than the final-turn reserve: no tool can run, so there is nothing to write notes from."""
    handler = ScriptedHandler([])
    result = await explore(handler, "m", "s", "u", ToolRegistry.build(repo, ["read_file"]),
                           Budget(5, 10_000, time.monotonic() + 5), final_turn_reserve_sec=20)
    assert result.notes == "" and handler.calls == []


async def test_loop_drops_notes_written_without_any_tool_call(repo):
    handler = ScriptedHandler([_turn(content="- guessed from the diff `src/a.py:1`")])
    result = await explore(handler, "m", "s", "u", ToolRegistry.build(repo, ["read_file"]),
                           Budget(5, 10_000, time.monotonic() + 60))
    assert result.notes == "" and len(handler.calls) == 1


# --- notes -------------------------------------------------------------------------------------

def test_verify_citations_drops_lines_with_missing_locations(repo):
    notes = "\n".join([
        "## Callers and dependents",
        "- real caller `src/a.py:10`",
        "- range `src/a.py:10-20`",
        "- past the end `src/a.py:9999`",
        "- invented file `src/nope.py:3`",
        "- escapes `../outside.txt:1`",
    ])
    kept, dropped = verify_citations(notes, repo.repo_dir)
    assert kept.splitlines() == ["## Callers and dependents", "- real caller `src/a.py:10`",
                                 "- range `src/a.py:10-20`"]
    assert dropped == 3


def test_verify_citations_rejects_the_line_after_a_trailing_newline(repo):
    """src/a.py has 500 lines ending in a newline, so line 501 does not exist."""
    (Path(repo.repo_dir) / "src" / "open.py").write_text("one\ntwo")  # no final newline: 2 lines
    notes = "- last `src/a.py:500`\n- past `src/a.py:501`\n- open `src/open.py:2`\n- open past `src/open.py:3`"
    kept, dropped = verify_citations(notes, repo.repo_dir)
    assert kept.splitlines() == ["- last `src/a.py:500`", "- open `src/open.py:2`"]
    assert dropped == 2


def test_verify_citations_checks_extensionless_files_and_uncited_bullets(repo):
    (Path(repo.repo_dir) / "Makefile").write_text("all:\n\techo\n")
    notes = "\n".join([
        "## Tests",
        "Facts found in the build files:",
        "- target `Makefile:1`",
        "- invented target `Makefile:40`",
        "- invented script `scripts/run:3`",
        "- runs nightly at 10:30, no location",
        "* a fact with no location at all",
        "1. a numbered fact `src/a.py:2` at 10:30",
        "",
    ])
    kept, dropped = verify_citations(notes, repo.repo_dir)
    assert kept.splitlines() == ["## Tests", "Facts found in the build files:", "- target `Makefile:1`",
                                 "1. a numbered fact `src/a.py:2` at 10:30"]
    assert dropped == 4


def test_clip_keeps_explorer_notes_on_line_boundaries(monkeypatch):
    monkeypatch.setattr("pr_agent.algo.agentic.context.get_max_tokens", lambda model, **kw: 400)
    notes = explore_module.NOTES_HEADER + "\n\n" + "\n".join(f"- fact {i} `src/a.py:{i}`" for i in range(500))
    clipped = clip_agent_context(notes, "m")
    assert clipped.startswith(explore_module.NOTES_HEADER) and len(clipped) < len(notes)
    assert clipped.splitlines()[-2].startswith("- fact")


# --- gating and producer -----------------------------------------------------------------------

def _reviewer(provider, supports=True, handler=None):
    handler = handler or SimpleNamespace()
    handler.supports_tools = lambda model, mode: supports
    return SimpleNamespace(git_provider=provider, ai_handler=handler, vars={"title": "T", "description": "D"},
                           _progress_response=None)


@pytest.fixture
def explore_on(monkeypatch):
    section = get_settings().agentic_review
    monkeypatch.setitem(section, "enabled", True)
    monkeypatch.setitem(section, "producer", "explore")
    monkeypatch.setitem(section, "tools_enabled", ["read_file", "list_files"])
    monkeypatch.setattr("pr_agent.algo.agentic.workspace.git_env", _local_git_env)


@pytest.mark.parametrize(("trust", "supports", "allow_fork", "reason"), [
    (("MEMBER", False), True, False, None),
    (("MEMBER", False), False, False, "tool_calling"),
    (("NONE", False), True, False, "author"),
    ((None, False), True, False, "author"),
    (("MEMBER", True), True, False, "fork"),
    (("MEMBER", None), True, False, "fork"),
    (("MEMBER", True), True, True, None),
])
async def test_gate_reason(origin, explore_on, monkeypatch, trust, supports, allow_fork, reason):
    monkeypatch.setitem(get_settings().agentic_review, "allow_fork_prs", allow_fork)
    provider = LocalProvider(origin)
    provider.trust = trust
    assert await explore_module.gate_reason(_reviewer(provider, supports), load_settings(), "m") == reason


async def test_gate_rejects_providers_without_agentic_clone(origin, explore_on):
    provider = LocalProvider(origin)
    provider.supports_agentic_clone = lambda: False
    assert await explore_module.gate_reason(_reviewer(provider), load_settings(), "m") == "provider"


def _diff_files():
    return [FilePatchInfo("def parse(value):\n", "def parse(value, base=10):\n", "@@ -1 +1 @@\n-a\n+b", "lib.py",
                          edit_type=EDIT_TYPE.MODIFIED, num_plus_lines=1, num_minus_lines=1)]


async def test_explore_producer_end_to_end(origin, explore_on):
    handler = ScriptedHandler([
        _turn(calls=[_call("read_file", {"path": "app.py"})]),
        _turn(content="## Callers and dependents\n- app.py calls parse `app.py:3`\n- invented `app.py:99`"),
    ])
    reviewer = _reviewer(LocalProvider(origin), handler=handler)
    try:
        text = await build_agent_context(reviewer, _diff_files())
        assert text.startswith(explore_module.NOTES_HEADER)
        assert "app.py:3" in text and "app.py:99" not in text
        first_user = handler.calls[0]["messages"][1]["content"]
        assert "<<<PR_DIFF_" in first_user and "lib.py (modified, +1/-1)" in first_user
        # A second _run_review (per-commit mode, _review_as_one) reuses the notes without another model call.
        assert await build_agent_context(reviewer, _diff_files()) == text
        assert len(handler.calls) == 2
    finally:
        await close_agentic_run(reviewer)


async def test_gated_out_explore_falls_back_to_changed_files(origin, explore_on):
    provider = LocalProvider(origin)
    provider.trust = ("NONE", False)
    text = await build_agent_context(_reviewer(provider), _diff_files())
    assert text.startswith("Full content of changed files")


async def test_explore_failure_is_fail_open(origin, explore_on):
    class Broken:
        async def chat_completion_with_tools(self, *args, **kwargs):
            raise RuntimeError("model down")

    reviewer = _reviewer(LocalProvider(origin), handler=Broken())
    try:
        assert await build_agent_context(reviewer, _diff_files()) == ""
        assert get_agentic_run(reviewer).notes == ""  # not retried for later commits
    finally:
        await close_agentic_run(reviewer)


async def test_explore_deadline_returns_empty(origin, explore_on, monkeypatch):
    class Slow:
        async def chat_completion_with_tools(self, *args, **kwargs):
            await asyncio.sleep(10)

    monkeypatch.setitem(get_settings().agentic_review, "max_wall_clock_sec", 1)
    reviewer = _reviewer(LocalProvider(origin), handler=Slow())
    try:
        started = time.monotonic()
        assert await build_agent_context(reviewer, _diff_files()) == ""
        assert time.monotonic() - started < 5
    finally:
        await close_agentic_run(reviewer)


async def test_busy_semaphore_falls_back_to_changed_files(origin, explore_on, monkeypatch):
    monkeypatch.setattr(explore_module, "SEMAPHORE_WAIT_SEC", 0.05)
    semaphore = explore_module._semaphore(1)
    await semaphore.acquire()
    try:
        text = await build_agent_context(_reviewer(LocalProvider(origin)), _diff_files())
        assert text.startswith("Full content of changed files")
    finally:
        semaphore.release()


async def test_clone_cleanup_runs_off_the_event_loop(origin, monkeypatch):
    """Deleting a checkout of up to clone_max_size_mb must not block the webhook's event loop."""
    monkeypatch.setattr("pr_agent.algo.agentic.workspace.git_env", _local_git_env)
    run = AgenticRun()
    assert await run.ensure_clone(LocalProvider(origin), 30, 50)
    repo_dir = run.repo_dir
    offloaded = []
    real_to_thread = asyncio.to_thread

    async def to_thread(func, *args, **kwargs):
        offloaded.append(func.__name__)
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr("pr_agent.algo.agentic.workspace.asyncio.to_thread", to_thread)
    await run.close()
    assert offloaded == ["rmtree"] and not os.path.exists(repo_dir) and run.repo_dir is None
    await run.close()  # a second close is a no-op


async def test_reviewer_run_closes_the_clone(monkeypatch):
    from pr_agent.commands.pr_reviewer import PRReviewer

    reviewer = PRReviewer.__new__(PRReviewer)
    run = get_agentic_run(reviewer)
    closed = []

    async def close():
        closed.append(True)

    run.close = close

    async def boom():
        raise RuntimeError("review failed")

    reviewer._run_entry = boom
    with pytest.raises(RuntimeError):
        await reviewer.run()
    assert closed == [True] and reviewer._agentic_run is None


# --- settings and config security --------------------------------------------------------------

def test_repo_limits_are_clamped_to_host_caps(monkeypatch):
    section = get_settings().agentic_review
    monkeypatch.setitem(section, "max_iterations", 999)
    monkeypatch.setitem(section, "max_total_tokens", "5000")
    monkeypatch.setitem(section, "max_wall_clock_sec", "garbage")
    settings = load_settings()
    assert settings.max_iterations == 12
    assert settings.max_total_tokens == 5000
    assert settings.max_wall_clock_sec == 180


@pytest.mark.parametrize("value", [["code_search", "evil"], "read_file, codegraph_explore", '["read_file"]'])
def test_tools_enabled_parses_every_setting_shape(monkeypatch, value):
    monkeypatch.setitem(get_settings().agentic_review, "tools_enabled", value)
    assert set(load_settings().tools_enabled) <= set(EXPLORER_TOOLS)
    assert load_settings().tools_enabled


def test_default_tools_include_codegraph():
    assert set(CODEGRAPH_TOOLS) <= set(load_settings().tools_enabled)
    assert set(CODEGRAPH_TOOLS) == {"codegraph_explore", "codegraph_callers", "codegraph_impact"}


@pytest.mark.parametrize("key", ["model", "tool_calling", "tools_enabled", "allow_fork_prs", "max_iterations_cap",
                                 "allowed_author_associations", "clone_timeout_sec", "max_concurrent_runs",
                                 "index_timeout_sec", "index_max_files"])
def test_phase1_host_only_keys(key):
    assert is_repo_host_only_key("agentic_review", key)
    assert key in CLI_HOST_ONLY_KEYS_BY_SECTION["agentic_review"]


@pytest.mark.parametrize("key", ["max_iterations", "max_total_tokens", "max_wall_clock_sec"])
def test_repo_may_lower_limits_but_comments_may_not(key):
    assert not is_repo_host_only_key("agentic_review", key)
    assert key in CLI_HOST_ONLY_KEYS_BY_SECTION["agentic_review"]


# --- provider hooks ----------------------------------------------------------------------------

def _github(raw, head_repo, base_repo, pr_num=7):
    from pr_agent.git_providers.github_provider import GithubProvider

    provider = GithubProvider.__new__(GithubProvider)
    provider.pr_num = pr_num
    provider.pr = SimpleNamespace(_rawData=raw, head=SimpleNamespace(repo=head_repo),
                                  base=SimpleNamespace(repo=base_repo))
    return provider


@pytest.mark.parametrize(("head", "expected_fork"), [
    (SimpleNamespace(full_name="o/r"), False),
    (SimpleNamespace(full_name="someone/r"), True),
    (None, True),  # deleted head fork
])
def test_github_author_trust(head, expected_fork):
    provider = _github({"author_association": "MEMBER"}, head, SimpleNamespace(full_name="o/r"))
    assert provider.get_agentic_author_trust() == ("MEMBER", expected_fork)
    assert provider.supports_agentic_clone() is True
    assert provider._agentic_pr_head_ref() == "refs/pull/7/head"


@pytest.mark.parametrize(("level", "association"), [(50, "OWNER"), (40, "MEMBER"), (30, "MEMBER"),
                                                    (20, "CONTRIBUTOR"), (None, None)])
def test_gitlab_author_trust(level, association):
    from pr_agent.git_providers.gitlab_provider import GitLabProvider

    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = "g/p"
    provider.mr = SimpleNamespace(iid=3, source_project_id=1, target_project_id=1, author={"id": 9})
    member = SimpleNamespace(access_level=level)
    members = SimpleNamespace(get=lambda author_id: member)
    provider.gl = SimpleNamespace(projects=SimpleNamespace(get=lambda *a, **k: SimpleNamespace(members_all=members)))
    assert provider.get_agentic_author_trust() == (association, False)
    assert provider._agentic_pr_head_ref() == "refs/merge-requests/3/head"


def test_gitlab_non_member_is_none_association():
    from gitlab import GitlabGetError

    from pr_agent.git_providers.gitlab_provider import GitLabProvider

    def not_member(author_id):
        raise GitlabGetError("404", response_code=404)

    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = "g/p"
    provider.mr = SimpleNamespace(iid=3, source_project_id=2, target_project_id=1, author={"id": 9})
    members = SimpleNamespace(get=not_member)
    provider.gl = SimpleNamespace(projects=SimpleNamespace(get=lambda *a, **k: SimpleNamespace(members_all=members)))
    assert provider.get_agentic_author_trust() == ("NONE", True)
