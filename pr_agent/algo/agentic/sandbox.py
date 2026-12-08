"""Child-process environment and runner for the agentic explorer.

The pod environment holds the GitHub App key, webhook secret and model keys, so no child inherits it: every
subprocess gets a scrubbed environment built here, and is run without a shell, with a timeout and an output cap.
"""

import asyncio
import os
import signal

# Read by tools themselves; everything else in the parent environment is dropped.
_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "TZ")
_SSL_PASSTHROUGH = ("SSL_CERT_FILE", "GIT_SSL_CAINFO")


def child_env(home: str) -> dict:
    """Minimal environment for tool subprocesses (rg, git ls-files)."""
    env = {key: os.environ[key] for key in _PASSTHROUGH if key in os.environ}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.update({"HOME": home, "XDG_CONFIG_HOME": home, "CODEGRAPH_TELEMETRY": "0", "DO_NOT_TRACK": "1",
                "NO_COLOR": "1"})
    return env


def git_env(home: str) -> dict:
    """Hardened environment for git: no system/global config, no prompts, no hooks, no file:// transport, no LFS."""
    env = child_env(home)
    env.update({key: os.environ[key] for key in _SSL_PASSTHROUGH if key in os.environ})
    config = [
        ("protocol.file.allow", "never"),
        ("core.hooksPath", os.devnull),
        ("core.fsmonitor", "false"),
        ("submodule.recurse", "false"),
        ("credential.helper", ""),
    ]
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_COUNT": str(len(config)),
    })
    for index, (key, value) in enumerate(config):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    return env


class CommandFailed(Exception):
    pass


async def run_command(argv: list[str], *, cwd: str, env: dict, timeout: float, max_bytes: int) -> tuple[int, bytes]:
    """Run ``argv`` (no shell); return ``(returncode, stdout)`` with stdout cut at ``max_bytes``.

    The child leads its own process group, so a timeout also kills anything it started (codegraph's node workers).
    """
    returncode, output, _ = await run_command_with_stderr(argv, cwd=cwd, env=env, timeout=timeout,
                                                          max_bytes=max_bytes, stderr_max_bytes=0)
    return returncode, output


async def run_command_with_stderr(argv: list[str], *, cwd: str, env: dict, timeout: float, max_bytes: int,
                                  stderr_max_bytes: int) -> tuple[int, bytes, bytes]:
    """Like ``run_command``, and also return the first ``stderr_max_bytes`` of stderr (0 discards it)."""
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE if stderr_max_bytes else asyncio.subprocess.DEVNULL, start_new_session=True,
    )
    try:
        reads = [_read_capped(process, max_bytes)]
        if stderr_max_bytes:
            reads.append(_drain_capped(process.stderr, stderr_max_bytes))
        output, *errors = await asyncio.wait_for(asyncio.gather(*reads), timeout)
        returncode = await asyncio.wait_for(process.wait(), timeout)
        return returncode, output, errors[0] if errors else b""
    except TimeoutError as e:
        raise CommandFailed(f"{os.path.basename(argv[0])} timed out after {timeout:.0f}s") from e
    finally:
        _kill_group(process)
        if process.returncode is None:
            await process.wait()


async def _drain_capped(stream, max_bytes: int) -> bytes:
    """Read ``stream`` to EOF so the child never blocks on a full pipe; keep the first ``max_bytes``."""
    kept = bytearray()
    while chunk := await stream.read(65536):
        kept += chunk[:max_bytes - len(kept)]
    return bytes(kept)


def _kill_group(process) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # the group is already gone (or its leader was reaped and the id reused): nothing left to kill


async def _read_capped(process, max_bytes: int) -> bytes:
    chunks, size = [], 0
    while size < max_bytes:
        chunk = await process.stdout.read(min(65536, max_bytes - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    if size >= max_bytes and process.returncode is None:
        process.kill()
    return b"".join(chunks)
