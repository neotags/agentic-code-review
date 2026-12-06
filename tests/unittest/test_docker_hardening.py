"""Guard runtime identities, external image pins and the Docker build context.

These configuration checks do not replace container builds or startup smoke tests.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVICE_TARGETS = (
    "github_app", "bitbucket_app", "bitbucket_server_webhook", "github_polling",
    "gitlab_webhook", "azure_devops_webhook", "gitea_app", "mosaico_agent",
)


def _stage_users():
    users = {}
    stage = None
    for line in (ROOT / "docker/Dockerfile").read_text().splitlines():
        match = re.match(r"FROM (\S+) AS (\S+)", line, re.IGNORECASE)
        if match:
            parent, stage = match.groups()
            users[stage] = users.get(parent, "0")
        elif line.startswith("USER "):
            users[stage] = line.split()[1]
    return users


@pytest.mark.parametrize("target", SERVICE_TARGETS)
def test_service_targets_configure_non_root_identity(target):
    assert _stage_users()[target] == "10001:10001"


@pytest.mark.parametrize("target", ("github_action", "cli", "test"))
def test_runner_and_development_targets_configure_root(target):
    assert _stage_users()[target] in ("0", "root")


@pytest.mark.parametrize("filename", ("Dockerfile", "Dockerfile.lambda"))
def test_external_build_images_are_digest_pinned(filename):
    content = (ROOT / "docker" / filename).read_text()
    images = re.findall(r"^FROM (\S+)", content, re.MULTILINE)
    images += re.findall(r"^COPY --from=(\S+)", content, re.MULTILINE)
    external = [image for image in images if ":" in image or "/" in image]
    assert external
    assert all(re.fullmatch(r".+:[^@]+@sha256:[0-9a-f]{64}", image) for image in external)

@pytest.mark.parametrize("folder", ("settings", "settings_prod"))
def test_dockerignore_lists_both_supported_secret_files(folder):
    patterns = (ROOT / ".dockerignore").read_text().splitlines()
    assert f"pr_agent/{folder}/.secrets.toml" in patterns
    assert f"pr_agent/{folder}/.secrets_template.toml" not in patterns


def _stage(name):
    content = (ROOT / "docker/Dockerfile").read_text()
    match = re.search(rf"^FROM \S+ AS {name}\n(.*?)(?=^FROM |\Z)", content, re.MULTILINE | re.DOTALL)
    assert match, name
    return match.group(1)


def test_agentic_tools_are_version_and_checksum_pinned():
    """Release downloads for the agentic explorer are pinned and verified for every built architecture."""
    stage = _stage("agentic_tools")
    for tool in ("RIPGREP", "CODEGRAPH"):
        assert re.search(rf"^ARG {tool}_VERSION=\d+\.\d+\.\d+$", stage, re.MULTILINE)
        for arch in ("AMD64", "ARM64"):
            assert re.search(rf"^ARG {tool}_SHA256_{arch}=[0-9a-f]{{64}}$", stage, re.MULTILINE)
    downloads = re.findall(r"curl [^;]*-o (\S+)", stage)
    assert sorted(downloads) == ["/tmp/codegraph.tar.gz", "/tmp/rg.tar.gz"]
    for path in downloads:
        # The download command is immediately followed by a checksum check of the same file.
        check = r'[^;]*;[\s\\]*echo "\$\{\w+\}  ' + re.escape(path) + r'" \| sha256sum -c -;'
        assert re.search(re.escape(f"-o {path}") + check, stage), path
    assert "--proto '=https'" in stage and "exit 1" in stage


@pytest.mark.parametrize("target", ("github_app", "gitlab_webhook"))
def test_agentic_targets_get_tools_with_telemetry_off(target):
    content = (ROOT / "docker/Dockerfile").read_text()
    assert re.search(rf"^FROM service_agentic AS {target}$", content, re.MULTILINE)
    service = _stage("service_agentic")
    assert "COPY --from=agentic_tools /opt/agentic /opt/agentic" in service
    assert "/opt/agentic/bin:$PATH" in service and "CODEGRAPH_TELEMETRY=0" in service


@pytest.mark.parametrize("target", sorted(set(SERVICE_TARGETS) - {"github_app", "gitlab_webhook"}))
def test_other_service_images_do_not_carry_agentic_tools(target):
    """Only the GitHub and GitLab servers run the explorer, so only their images carry the tools."""
    assert re.search(rf"^FROM service AS {target}$", (ROOT / "docker/Dockerfile").read_text(), re.MULTILINE)
    assert "agentic" not in _stage(target)
