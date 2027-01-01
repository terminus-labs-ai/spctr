# spctr

A user-facing agent runtime: streaming interfaces, tool execution, sessions, and a memory store — running on [SR2](https://pypi.org/project/sr2/), the context runtime that owns what fills the LLM's window.

This repository is a [uv](https://github.com/astral-sh/uv) workspace holding both packages:

| Package | What it is | Docs |
|---|---|---|
| [`packages/spctr`](packages/spctr) | The runtime you run: CLI, interfaces, tool registry, session state | [README](packages/spctr/README.md) · [QUICKSTART](packages/spctr/QUICKSTART.md) |
| [`packages/sr2`](packages/sr2) | The engine underneath: context compilation, token budgets, compaction, the tool loop | [README](packages/sr2/README.md) |

## Install

Requires Python 3.12+.

Run the newest release:

```bash
uvx --refresh-package spctr --refresh-package sr2 --from spctr spctr --help
```

Or install it and update later with `uv tool upgrade spctr`:

```bash
uv tool install spctr
```

## Quick start (from source)

```bash
git clone https://github.com/terminus-labs-ai/spctr
cd spctr
uv sync
```

One clone gets both packages; the workspace resolves the path dependency automatically.

Configure — any OpenAI-compatible endpoint works (Ollama, LM Studio, vLLM), plus hosted providers through LiteLLM:

```bash
cp packages/spctr/config.example.yaml my-config.yaml
```

Edit `my-config.yaml` and set `models.default.model` and `models.default.base_url`.

Run:

```bash
uv run spctr my-config.yaml --interface repl
uv run spctr my-config.yaml "list files in /tmp"     # single-shot
```

For a shorter path with a local model, see [packages/spctr/QUICKSTART.md](packages/spctr/QUICKSTART.md).

## Interfaces

- `repl` (default) — interactive terminal session
- `single_shot` — one prompt in, one response out; pipe-friendly
- `tui` — full-screen streaming app with live tool-call display
- `discord` — persistent bot process with live config reload

## Tools

`terminal`, `file_read`, `file_write`, and `web_search` (SearXNG) are built in. Custom tools are Python classes registered via `class_path` in your config; MCP servers plug in through `agent.mcp_servers`. See [docs/CONFIG-REFERENCE.md](packages/spctr/docs/CONFIG-REFERENCE.md).

## Documentation

- [packages/spctr/README.md](packages/spctr/README.md) — usage, tools, architecture
- [packages/spctr/QUICKSTART.md](packages/spctr/QUICKSTART.md) — 5-minute setup with a local LLM
- [packages/spctr/docs/CONFIG-REFERENCE.md](packages/spctr/docs/CONFIG-REFERENCE.md) — every config field, including live reload
- [packages/spctr/docs/INTERFACE-DEV-GUIDE.md](packages/spctr/docs/INTERFACE-DEV-GUIDE.md) and [TOOL-DEV-GUIDE.md](packages/spctr/docs/TOOL-DEV-GUIDE.md) — extending the runtime
- [packages/sr2/README.md](packages/sr2/README.md) — how the context pipeline builds a turn

## Development

```bash
uv sync
uv run pytest        # all tests, both packages
uv run ruff check .  # lint
```

## License

Apache-2.0. See [packages/sr2/LICENSE](packages/sr2/LICENSE) and [packages/spctr/LICENSE](packages/spctr/LICENSE).
