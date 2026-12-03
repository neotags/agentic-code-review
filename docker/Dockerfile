FROM python:3.14.10-slim@sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /uvx /bin/

# litellm fetches its model cost map over the network at import time, so a
# third-party change to that map can change runtime behavior with no image
# change and no version bump. Use the map bundled with the litellm pinned in
# uv.lock so every stage (test and runtime) behaves how it was built and tested
# rather than tracking today's remote data; new models then arrive with a
# deliberate litellm bump in the lockfile.
ENV LITELLM_LOCAL_MODEL_COST_MAP=True

RUN apt-get update && apt-get install --no-install-recommends -y git curl && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev --extra all
# Keep documentation changes from invalidating the dependency layer.
COPY docs docs
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH=/app

# Read-only code tools for the agentic review explorer (agentic_review.producer = "explore"):
# ripgrep backs code_search, codegraph backs the codegraph tools. Both are official release
# builds pinned by version and SHA-256 (from each release's published checksums) for the two
# architectures we build; the build fails on a checksum mismatch or an unsupported architecture.
# codegraph ships its own Node runtime and needs glibc >= 2.34, libstdc++ and libgcc_s, which
# the Debian base provides. Only the *_agentic targets below copy these in.
FROM base AS agentic_tools
ARG RIPGREP_VERSION=16.0.0
ARG RIPGREP_SHA256_AMD64=54268ab4643c00a290a29b0086066d64b3f56236dd805ec64629a86f9bd29fd0
ARG RIPGREP_SHA256_ARM64=374f1886be881e8e8683d7107278f7af1b6017fda75eb97de71f5783f42b0110
ARG CODEGRAPH_VERSION=1.6.7
ARG CODEGRAPH_SHA256_AMD64=55910bef8053997c5ffd0224e87d6543a498f0ad7ac320458fb33df662217a16
ARG CODEGRAPH_SHA256_ARM64=bc1628a1c1aed58db08976fcbf7f297c9a166b6a112c09ca08c588549c4e4dec
ENV CODEGRAPH_TELEMETRY=0 \
    DO_NOT_TRACK=1
RUN set -eu; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
      amd64) rg_arch=x86_64; cg_arch=x64; rg_sha="$RIPGREP_SHA256_AMD64"; cg_sha="$CODEGRAPH_SHA256_AMD64" ;; \
      arm64) rg_arch=aarch64; cg_arch=arm64; rg_sha="$RIPGREP_SHA256_ARM64"; cg_sha="$CODEGRAPH_SHA256_ARM64" ;; \
      *) echo "unsupported architecture for agentic tools: $arch" >&2; exit 1 ;; \
    esac; \
    rg_name="ripgrep-${RIPGREP_VERSION}-${rg_arch}-unknown-linux-musl"; \
    curl -fsSL --proto '=https' --tlsv1.2 -o /tmp/rg.tar.gz \
      "https://github.com/BurntSushi/ripgrep/releases/download/${RIPGREP_VERSION}/${rg_name}.tar.gz"; \
    echo "${rg_sha}  /tmp/rg.tar.gz" | sha256sum -c -; \
    curl -fsSL --proto '=https' --tlsv1.2 -o /tmp/codegraph.tar.gz \
      "https://github.com/colbymchenry/codegraph/releases/download/v${CODEGRAPH_VERSION}/codegraph-linux-${cg_arch}.tar.gz"; \
    echo "${cg_sha}  /tmp/codegraph.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/agentic/bin /opt/agentic/codegraph; \
    tar -xzf /tmp/rg.tar.gz -C /tmp; \
    install -m 0755 "/tmp/${rg_name}/rg" /opt/agentic/bin/rg; \
    tar -xzf /tmp/codegraph.tar.gz -C /opt/agentic/codegraph --strip-components=1 --no-same-owner; \
    ln -s ../codegraph/bin/codegraph /opt/agentic/bin/codegraph; \
    rm -rf /tmp/rg.tar.gz /tmp/codegraph.tar.gz "/tmp/${rg_name}"; \
    /opt/agentic/bin/rg --version; \
    /opt/agentic/bin/codegraph --version

# Use a dedicated identity for long-running services; preserve the runner, CLI
# and test mount/install contracts. Grant UID/GID 10001 read access to mounted
# secrets and write access to custom output, analytics and database paths.
FROM base AS service
RUN groupadd --gid 10001 pragent && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin pragent && \
    mkdir -p /app/pr-agent-outputs /app/lancedb && \
    chown pragent:pragent /app/pr-agent-outputs /app/lancedb
ENV HOME=/home/pragent
USER 10001:10001

# Service images with the agentic review tools on PATH. The tools are root-owned and read-only
# for the service user; exploration clones go to a temporary directory, so mount a size-limited
# emptyDir (or set TMPDIR) for them.
FROM service AS service_agentic
COPY --from=agentic_tools /opt/agentic /opt/agentic
ENV PATH="/opt/agentic/bin:$PATH" \
    CODEGRAPH_TELEMETRY=0 \
    DO_NOT_TRACK=1

FROM service AS github_app
COPY pr_agent pr_agent
CMD ["python", "-m", "gunicorn", "-k", "uvicorn_worker.UvicornWorker", "-c", "pr_agent/servers/gunicorn_config.py", "--forwarded-allow-ips", "*", "pr_agent.servers.github_app:app"]

FROM service_agentic AS github_app_agentic
COPY pr_agent pr_agent
CMD ["python", "-m", "gunicorn", "-k", "uvicorn_worker.UvicornWorker", "-c", "pr_agent/servers/gunicorn_config.py", "--forwarded-allow-ips", "*", "pr_agent.servers.github_app:app"]

FROM service AS bitbucket_app
COPY pr_agent pr_agent
CMD ["python", "pr_agent/servers/bitbucket_app.py"]

FROM service AS bitbucket_server_webhook
COPY pr_agent pr_agent
CMD ["python", "-m", "gunicorn", "-k", "uvicorn_worker.UvicornWorker", "-c", "pr_agent/servers/gunicorn_config.py", "--forwarded-allow-ips", "*", "pr_agent.servers.bitbucket_server_webhook:app"]

FROM service AS github_polling
COPY pr_agent pr_agent
CMD ["python", "pr_agent/servers/github_polling.py"]

FROM base AS github_action
COPY pr_agent pr_agent
COPY github_action/entrypoint.sh /
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]

FROM service AS gitlab_webhook
COPY pr_agent pr_agent
CMD ["python", "-m", "gunicorn", "-k", "uvicorn_worker.UvicornWorker", "-c", "pr_agent/servers/gunicorn_config.py", "--forwarded-allow-ips", "*", "pr_agent.servers.gitlab_webhook:app"]

FROM service_agentic AS gitlab_webhook_agentic
COPY pr_agent pr_agent
CMD ["python", "-m", "gunicorn", "-k", "uvicorn_worker.UvicornWorker", "-c", "pr_agent/servers/gunicorn_config.py", "--forwarded-allow-ips", "*", "pr_agent.servers.gitlab_webhook:app"]

FROM service AS azure_devops_webhook
COPY pr_agent pr_agent
CMD ["python", "pr_agent/servers/azuredevops_server_webhook.py"]

FROM service AS gitea_app
COPY pr_agent pr_agent
CMD ["python", "-m", "gunicorn", "-k", "uvicorn_worker.UvicornWorker", "-c", "pr_agent/servers/gunicorn_config.py","pr_agent.servers.gitea_app:app"]

FROM service AS mosaico_agent
COPY pr_agent pr_agent
EXPOSE 9000
CMD ["python", "pr_agent/mosaico/server.py"]


FROM base AS test
# The base stage pins LITELLM_LOCAL_MODEL_COST_MAP for every stage; kept here
# only as documentation that the unit suite keys off the bundled cost map.
RUN uv sync --frozen --no-install-project --extra all
COPY pr_agent pr_agent
COPY tests tests
# Config the unit suite asserts against, copied file by file so an unrelated
# workflow edit does not invalidate this layer.
COPY .github/workflows/publish.yml .github/workflows/publish.yml
COPY .github/workflows/build-and-test.yaml .github/workflows/build-and-test.yaml
COPY .github/workflows/pr-agent-review.yaml .github/workflows/pr-agent-review.yaml
COPY docker/Dockerfile docker/Dockerfile
COPY docker/Dockerfile.lambda docker/Dockerfile.lambda
COPY docker/mosaico docker/mosaico
# Loaded by its unit test.
COPY scripts/structural_reach_producer.py scripts/structural_reach_producer.py
# Read by the docs guards: the URL checker, the pages that link into the docs site,
# and the packaging inputs that must ship every /help page suffix. Kept last so a
# README edit only rebuilds these final layers.
COPY scripts/check_docs_urls.py scripts/check_docs_urls.py
COPY scripts/generate_config_reference.py scripts/generate_config_reference.py
COPY README.md CONTRIBUTING.md SECURITY.md .dockerignore ./
COPY MANIFEST.in setup.py ./

FROM base AS cli
COPY pr_agent pr_agent
RUN uv sync --frozen --no-dev --extra all && ln -s /app/.venv/bin/pr-agent /usr/local/bin/pr-agent
ENTRYPOINT ["python", "pr_agent/cli.py"]
