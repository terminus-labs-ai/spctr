# SR2 spctr — Configuration Reference

Complete reference for all configuration fields, resolution order, and environment variables.

## File structure

A spctr config is a YAML file with three top-level sections:

```yaml
agent:      # spctr-owned concerns (tools, MCP, skills)
models:     # LLM endpoints
pipeline:   # SR2 pipeline (layers, budgets, resolvers)
```

Copy `config.example.yaml` as a starting point.

---

## Serve section (spctr-serve and the phone PWA)

`spctr-serve CONFIG.yaml` reads the top-level `serve:` block into
`ServeConfig`. The endpoint fields configure binding, bearer auth, session
naming and API error messages. The phone PWA is served unauthenticated at
`/app/`; every API request still requires its bearer token. PWA presentation
strings are available to the client at `/app/config.json`, which contains no
token or other credential. The HTML shell and install manifest are rendered
from the same configuration.

| Field | Default | Description |
|-------|---------|-------------|
| `token` | `""` | Static bearer token; `${VAR}` references resolve from the environment. Empty denies every API request. |
| `host`, `port` | `127.0.0.1`, `8080` | Interface and TCP port for `spctr-serve`. |
| `default_session_id` | `default` | Session used without `X-Session-Id`; also the PWA session-input placeholder and empty-session fallback. |
| `frame_prefix` | `openai` | Prefix for the SR2 frame id derived from a session key. |
| `model_name` | `spctr` | Response model value and the PWA's default outbound model. |
| `invalid_json_error` | `Request body is not valid JSON.` | 400 message for an unparseable request body. |
| `missing_messages_error` | `Request body must include a 'messages' array.` | 400 message when `messages` is absent. |
| `no_user_message_error` | `Request must include a non-empty user message.` | 400 message when no user message has text. |
| `unauthorized_error` | `Invalid or missing API key.` | 401 message for a missing or wrong bearer token. |
| `turn_error` | `The agent failed to complete this turn.` | 500 message without exception detail. |
| `turn_in_flight_error` | `A turn is already in flight on this session.` | 409 message for a single-flight violation. |
| `no_turn_in_flight_error` | `No turn in flight.` | 409 message for an interrupt with no active turn. |
| `pwa_title` | `spctr remote` | HTML document title. |
| `pwa_heading` | `spctr remote` | Shell header heading. |
| `pwa_settings_heading` | `Connection settings` | Settings-form heading. |
| `pwa_token_label` | `API token` | Token input label. |
| `pwa_token_placeholder` | `Bearer token` | Token input placeholder. |
| `pwa_session_label` | `Session key` | Session-key input label. |
| `pwa_save_label` | `Save & connect` | Settings save button. |
| `pwa_message_placeholder` | `Message` | Chat-input placeholder. |
| `pwa_send_label` | `Send` | Chat send button. |
| `pwa_interrupt_label` | `Stop` | Interrupt/stop button. |
| `pwa_status_offline` | `offline` | Initial connection status. |
| `pwa_status_settings_needed` | `settings needed` | Status when credentials are missing. |
| `pwa_status_connecting` | `connecting` | Status while attaching. |
| `pwa_status_auth_failed` | `auth failed` | Status when the stream cannot be authorized/opened. |
| `pwa_status_live` | `live` | Status while the attach stream is live. |
| `pwa_status_idle` | `idle` | Status after a turn ends. |
| `pwa_status_disconnected` | `disconnected` | Status after the stream closes or fails. |
| `pwa_prompt_settings` | `Enter your token and session key to connect.` | Initial settings prompt. |
| `pwa_error_token_required` | `A token is required.` | Settings validation error. |
| `pwa_error_turn_failed` | `turn failed` | Fallback when a stream error has no message. |
| `pwa_error_send_failed` | `Send failed ({status})` | Fallback send error; `{status}` is the HTTP status. |
| `pwa_error_send_network` | `Send failed: network error` | Send request network failure. |
| `pwa_error_interrupt_network` | `Interrupt failed: network error` | Interrupt request network failure. |
| `pwa_tool_start_format` | `→ {name}` | Tool-start line; `{name}` is replaced by the tool name. |
| `pwa_tool_result_format` | `← {name}: {summary}` | Tool-result line; `{name}` and `{summary}` are replaced. |
| `pwa_manifest_name` | `spctr remote` | Install manifest `name`. |
| `pwa_manifest_short_name` | `spctr` | Install manifest `short_name`. |
| `pwa_manifest_description` | `Watch and steer a spctr session from your phone.` | Install manifest `description`. |

See `config.example.yaml` for a complete commented `serve:` block. Defaults
preserve the original PWA text; changing a field changes the next served
shell, manifest or client render without a code change.

## Agent section

```yaml
agent:
  name: my-agent
  tools: []
  mcp_servers: []
  skills: []
  tool_result_max_bytes: 65536
```

### `agent.name` (str, default: `"spctr"`)

Human-readable name for the agent. Used in logs and session identifiers.

**Restart required to change.** Frame ids are derived from it, so changing it
under a running process would orphan every open conversation.

### `agent.resume`

SR2 restores the conversation for each session ID from the provenance store, including completed tool calls and results. It checks the archive head before each turn and reloads when another instance advances the conversation. Keep `provenance_store_path` on persistent storage for restarts. Setting it to `""` keeps history in memory for the lifetime of the Runtime. Configure restoration and turn markers under [`pipeline.history`](#pipelinehistory).

| Field | Default | Behavior |
|-------|---------|----------|
| `agent.resume.restore_failed_notice` | `Earlier context for this conversation could not be restored.` | Prefix of the first reply when the archive cannot be read or no provenance store is configured. Emitted once and excluded from history. |

Zulip restores each topic under the original per-agent ID. When that ID has no archive entries, it imports the platform backlog. The REPL and TUI `/load` commands import a transcript into a fresh conversation through `SR2.import_history`. REPL takeover switches to an existing session ID.

### `agent.image_read`

Workspace image reading for vision models (spctr-65). When `enabled` is true
and the active `ModelConfig.vision` is true, the Runtime registers `image_read`
and adds the `image_injection` transformer to the messages layer holding the
`session` resolver. Non-vision agents are not offered the tool schema. The tool
accepts `paths: list[str]`, enforces the workspace floor, and returns image
content as `image_url` parts in the next model request and later turns.

| Field | Default | Behavior |
|-------|---------|----------|
| `agent.image_read.enabled` | `true` | Master switch for the tool and transformer; also requires active-model vision |
| `agent.image_read.max_bytes` | `1000000` | Maximum bytes in one image; larger files produce a tool error naming the byte cap |
| `agent.image_read.max_count` | `4` | Maximum paths in one call; larger calls produce a tool error naming the count cap |
| `agent.image_read.tool_description` | `Bring workspace image files into this turn as image content.` | Advertised tool description |
| `agent.image_read.paths_description` | `Absolute or workspace-relative image paths.` | Advertised `paths` schema description |
| `agent.image_read.not_image_error` | `Not an image: {path}` | Tool error for non-image content |
| `agent.image_read.missing_error` | `No such image file: {path}` | Tool error for a missing file |
| `agent.image_read.paths_error` | `Image paths must be a list of strings.` | Tool error for malformed input |
| `agent.image_read.too_large_error` | `Image too large: {path} is {size} bytes (byte cap: {max_bytes})` | Tool error for an oversized file |
| `agent.image_read.too_many_error` | `Too many images: count cap is {max_count}` | Tool error for too many paths |

To use a different transformer subscription or execution limit, declare
`image_injection` explicitly under `pipeline.layers[].transformers`; its
`config` accepts `max_bytes`, `max_count`, `enabled`, and `workspace_root`.

### Resuming a Zulip topic from the REPL

A Zulip topic is archived under a session key of the form
`zulip:<agent_name>:<origin>#<channel_id>#<escaped_topic>`, where the topic is
URL-escaped. The REPL can take over such a topic and keep the conversation
alive from the terminal. This section documents operation only: no commands,
keys, or `/resume` behavior change.

**Two store-access routes, each named for what it costs.**

- *Recommended — zero host change:* run the REPL as the bot's Unix user on the
  bot's host, e.g. `sudo -u miranda spctr --agent miranda`. The default
  provenance store path is `~/.spctr/provenance.db`, resolved from the running
  user's home, and the agent config resolves to the bot's own
  `~/.sr2/agents/<name>.yaml`, so the bot's store and the bot's agent identity
  both come for free.
- *Alternative — point your own config's `provenance_store_path` at the bot's
  absolute DB path.* This needs cross-user read **and** write permission on the
  bot's file and directory: a host change (Always ask). The store path is
  config-resolved only — unlike `SPCTR_MEMORY_DSN`, there is no environment
  override for it — and `""` disables persistence entirely.

**Same-agent rule.** Zulip conversation keys embed the agent name, and SR2 tags
each new entry with `meta["author"] = <agent name>`. Run the REPL with the same
agent config as the bot so authorship stays consistent; route (a) gives this for
free.

**Sequential-use rule.** The shipped concurrency contract allows one active
writer per conversation (the sr2-owns-history spec's Concurrency NFR: routing
gives each conversation one active agent at a time). Simultaneous turns from
both sides would race on turn-sequence minting and are unsupported. The safe
pattern: take over in the REPL, talk, then hand back — the bot checks the
archive head before every turn and rebuilds when the head has moved, so the
REPL's turns appear in the bot's next reply (spec AC 3).

**Usage.** A bare `/resume` lists archived session keys — raw `zulip:` strings,
paged with `/resume more` / `/resume back`. `/resume <idx>` selects from the
latest listing; `/resume <exact-key>` works without any prior listing, since the
escape makes a key one space-free token. On takeover the line reports the key,
the restored message count and state, and the replay transcript renders.

The design lives in the sr2-owns-history spec
(`specs/sr2-owns-history.md`): AC 3 covers the bot's post-REPL rebuild, and the
Concurrency NFR covers the one-active-writer rule.

### `agent.tools` (list[ToolConfig])

Built-in tools to register. Each entry:

```yaml
  tools:
    - name: terminal
      class_path: spctr.tools.builtins.terminal.TerminalTool
      config:
        timeout: 30
```

- **`name`** (str, required): Tool identifier. The LLM sees this name when deciding which tool to call.
- **`class_path`** (str, required): Python import path to the tool class. Format: `module.submodule.ClassName`.
- **`config`** (dict, optional): Tool-specific configuration passed to the constructor as `**kwargs`.

#### Available built-in tools

| `name` | `class_path` | Config options |
|--------|-------------|----------------|
| `terminal` | `spctr.tools.builtins.terminal.TerminalTool` | `timeout` (int, default: 30) |
  Also offered under the alias `bash` (same description, arguments and
  callable) whenever `terminal` is configured — see FR 10 / sr2-215. A config
  that declares its own `bash` tool keeps that one instead of the alias.
| `file_read` | `spctr.tools.builtins.file_read.FileReadTool` | `max_bytes` (int, default: 1000000) |
| `file_write` | `spctr.tools.builtins.file_write.FileWriteTool` | none |
| `edit` | `spctr.tools.builtins.edit.EditTool` | none |
| `grep` | `spctr.tools.builtins.grep.GrepTool` | `max_line_length` (int, default: 500), `max_matches` (int, default: 100), `max_file_bytes` (int, default: 20000000; a larger file is skipped and named in the result), `max_seconds` (float, default: 120; a longer search stops with partial results and says so), `ignore_dirs` (set[str], optional, merged with built-in defaults) |
| `glob` | `spctr.tools.builtins.glob.GlobTool` | `max_results` (int, default: 1000) |
| `web_search` | `spctr.tools.builtins.web_search.WebSearchTool` | `base_url` (str, required — SearXNG URL), `max_results` (int, default: 5) |
| `code_exec` | `spctr.tools.builtins.code_exec.CodeExecTool` | `timeout` (int, default: 10) |
| `read_symbol` | `spctr.tools.builtins.read_symbol.ReadSymbolTool` | none |
| `complete_step` | `spctr.tools.builtins.complete_step.CompleteStepTool` | `plans_root` (str, default: `~/.sr2/plans`) |
| `handoff` | `spctr.tools.builtins.handoff.HandoffTool` | `agents_root` (absolute path, required), `default_timeout` (seconds, default: 5400), optional message/schema strings below |
| `load_skill` | `spctr.tools.builtins.load_skill.LoadSkillTool` | none |
| `test_guard` | `spctr.tools.builtins.test_guard.TestGuardTool` | none |

#### `handoff` configuration

`handoff` resolves `<agents_root>/agents/<agent>.yaml` as a standalone spctr configuration with `SR2_HOME` set to `agents_root`, then runs it in a fresh frame. Its constructor also accepts these YAML-backed strings: `description` (the tool description); `agent_description`, `prompt_description`, `timeout_description`, and `frame_id_description` (input schema descriptions); `nested_error`, `active_error`, and `unavailable_error` (refusal messages); and `config_error` and `run_error` (error templates). `config_error` may use `{path}` and `{error}`; `run_error` may use `{error}`. Defaults are shown in `config.example.yaml`.

#### REPL handoff messages

| Field | Default | Template values |
|---|---|---|
| `repl_handoff_start` | `→ {agent} took over · {frame_id}` | `{agent}`, `{frame_id}` |
| `repl_handoff_end` | `← {agent} · {status} · {duration}` | `{agent}`, upper-cased `{status}`, `{duration}` as minutes and seconds |
| `repl_handoff_stop` | `⏹ Stopping {agent}…` | `{agent}` |
| `repl_handoff_indicator` | `{agent} running · {frame_id} · {elapsed}` | `{agent}`, `{frame_id}`, `{elapsed}` as minutes and seconds since the handoff started. Shown persistently in the streaming frame while the handoff runs; cleared when the frame returns |

#### REPL waiting message indicator

| Field | Default | Template values |
|---|---|---|
| `repl_waiting_indicator` | `sent {time} · {agent} is working… {elapsed}` | `{time}` as machine-local `HH:MM` when the turn started; `{agent}` display name; `{elapsed}` as whole seconds since the turn started. Shown as one transient line in the REPL live area from submission until the agent's first output, then erased without entering scrollback. |

#### REPL message queue

| Field | Default | Template values |
|---|---|---|
| `repl_queue_enabled` | `true` | Master switch for the REPL message queue. When `false`, mid-turn submissions reproduce the pre-queue behaviour exactly: nothing is captured, nothing is printed, no queue UI appears. |
| `repl_queue_preview_len` | `60` | Maximum characters in each queue notice, status, and `/queue` list preview, including the trailing ellipsis. Newlines collapse to spaces before truncation. |
| `repl_queue_notice` | `queued ({count}) — {preview}` | `{count}`, `{preview}` (truncated to `repl_queue_preview_len` chars, newlines collapsed). Printed when a message is captured mid-turn. |
| `repl_queue_unavailable` | `busy — slash commands are unavailable until this turn ends` | No template values. Printed when a slash command is submitted mid-turn (FR6: commands are never queued). |
| `repl_queue_status` | `queued: {count} · next: {preview}` | `{count}`, `{preview}` (of the oldest queued message). Shown at the prompt when the queue is non-empty; an empty queue renders nothing. |
| `repl_queue_list_header` | `Queued messages ({count}):` | `{count}`. Header line of the `/queue` listing. |
| `repl_queue_list_item` | `  {index}. {preview}` | `{index}` (1-based, FIFO order), `{preview}`. One row per queued message in `/queue`. |
| `repl_queue_cleared` | `Queue cleared ({count} discarded).` | `{count}`. Confirmation printed by `/queue clear`. |
| `repl_queue_empty` | `Queue is empty.` | No template values. Printed by `/queue` when nothing is queued. |
| `repl_queue_disabled` | `Queue is disabled (repl_queue_enabled: false).` | No template values. Printed by `/queue` when the queue is switched off. |
| `repl_queue_help` | `list queued messages (typed while a turn is active)` | No template values. Description shown after `/queue` in `/help`. |
| `repl_queue_clear_help` | `discard all queued messages` | No template values. Description shown after `/queue clear` in `/help`. |

### `agent.permissions` (PermissionPolicy)

Allow/deny rules checked before every tool call, for every registered tool:
built-in, MCP, and those spctr adds itself (`load_skill`, `complete_step`,
`schedule`, interface file tools). Without this block every call runs.

```yaml
agent:
  permissions:
    default: deny
    allow:
      - tool: file_read
      - tool: terminal
        args: {command: "git status*"}
    deny:
      - tool: "*"
        args: {command: "*rm *"}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `default` | `allow` or `deny` | `allow` | What happens to a call no rule matches |
| `deny` | list of rules | `[]` | Refuse a matching call. Always wins over `allow` |
| `allow` | list of rules | `[]` | Exceptions to `default: deny`. An error with `default: allow`, where they would restrict nothing |
| `shell_args` | list[str] | `[command]` | Argument names holding shell commands; see below |
| `denied_message` | str | see `config.example.yaml` | Tool result the model gets for a denied call; `{tool}` is the called name |

A rule has `tool`, a glob over the tool name, and optionally `args`, a mapping
of argument name to glob. All listed arguments must match; unlisted ones are
not checked. Globs are case-sensitive and cover the whole value: `*`, `?` and
`[...]` are special, and `*` also matches `/` and line breaks. Numbers and
booleans are compared as JSON (`"true"`). In a list or mapping, one matching
item is enough to deny; every item must match to allow.

**Aliases.** A rule on `terminal` also covers `bash`, and the reverse. A
separately configured `bash` tool is a different tool and needs its own rule.

**Compound commands.** For arguments in `shell_args`, an `allow` glob does not
match a command containing `;`, `&`, `|`, `<`, `>`, a line break, a backtick or
`$(`, even inside quotes: `git status*` does not allow `git status; rm x`. To
allow one such command, write it verbatim; to allow all, omit `args`. A `deny`
glob is compared with the whole command and with each part between those
separators, so `rm *` also denies `git status; rm x`.

**Several config files.** Each file's block is a separate policy and a call has
to pass all of them. A more specific config (a higher tier, or the file that
declares `extends:`) can therefore restrict further, but cannot remove a deny,
turn `default: deny` back into `allow`, or add exceptions to it. Add those
exceptions in the file that sets `default: deny`. `spctr config show` prints
the collected policies as a list.

**Denied calls** do not run. The model receives `denied_message` as a tool
result with `is_error`, and the session log records it in `tool.complete`.
Denied tools are still offered to the model.

**Errors.** Unknown keys, keys left without a value and wrong types fail
validation: startup stops, and a live reload keeps the rules in force. A
misspelled `permissions` key itself is ignored, like any unknown `agent` key,
and an argument name the tool does not have never matches. Test your rules.

#### What permissions do not cover

This is a guard rail, not a sandbox. Rules compare text; they do not
understand what a command does. `/bin/rm`, `sudo rm`, `sh -c "rm x"`, or a
script the agent just wrote all avoid a `rm *` deny, and `git *` allows options
and aliases that run other programs. Prefer `default: deny` with narrow
exceptions, and use OS-level isolation where a call must be impossible. An
agent that can write its own config files can also change its rules.

These do not go through the check:

- `command` payloads of [schedules](#schedules-agentschedules) when they fire.
  Creating one is a `schedule` tool call with a `command` argument, so
  `tool: "*"` rules cover it and `tool: terminal` rules do not. Existing
  schedule files are not checked.
- `agent` payloads of schedules run in a new process, under the permissions of
  the target agent's own config.
- The `verify` command of a plan task, run by `complete_step`. Only the
  `complete_step` call itself is checked.
- [Hooks](#hooks), MCP server processes, chat slash commands, and what pipeline
  resolvers read (skills, memory, plan and Markdown files).

**Handoff.** The caller's rules apply to the `handoff` call (for example
`args: {agent: "reviewer"}`) and not to what the target does. The target loads
its own config with `SR2_HOME` set to `agents_root`, so it can hold permissions
the caller lacks. Deny `handoff`, or set permissions in the target's config.

### `agent.mcp_servers` (list[McpServerConfig])

External MCP (Model Context Protocol) servers to connect at startup. Tools from these servers are registered alongside built-in tools.

**Restart required to change.** Each server owns a connected transport, and a
`stdio` server owns a subprocess; neither can be re-seated by a config reload.

```yaml
  mcp_servers:
    - name: searxng
      type: http
      url: http://localhost:8080
    - name: glyph
      type: http
      url: http://localhost:8420/mcp
    - name: beads
      type: stdio
      command: ["beads-mcp"]
      args: ["serve"]
      tool_prefix: beads_
      include_tools: ["list", "show", "create*"]
      exclude_tools: ["*_batch"]
```

- **`name`** (str, required): Display name for this server.
- **`type`** (str, required): `"stdio"` (command-based) or `"http"` (SSE transport).
- **`command`** (list[str], optional): Command to run for stdio servers.
- **`args`** (list[str], optional): Additional arguments for the command.
- **`env`** (dict[str, str], optional): Environment variables for the subprocess.
- **`url`** (str, required for http): Server URL.
- **`include_tools`** (list[str], default: `[]`): Offer only the tools whose name matches one of these globs. Empty offers every tool. A pattern that matches no tool on the server logs a warning at startup.
- **`exclude_tools`** (list[str], default: `[]`): Drop the tools whose name matches one of these globs. Exclude wins over include.
- **`tool_prefix`** (str, default: `""`): Text prepended to each tool name the model sees, with no separator added. The server is still called with the original name. Use only characters your model provider accepts in tool names.

Both filters are case-sensitive and match the server's original tool names, never the prefixed ones.

When an MCP tool's final name is already registered, by a built-in tool or by an earlier server, the MCP tool replaces it and a warning is logged. Set `tool_prefix` to keep both.

### `agent.skills` (list[SkillConfig])

Loadable skill files — knowledge packages loaded at runtime.

```yaml
  skills:
    - name: my-skill
      path: /path/to/skill.md
      description: "A useful skill"
      version: "0.1.0"
      tags: ["engineering", "python"]
```

- **`name`** (str, required): Skill identifier.
- **`path`** (str, required): File path. Supports `~` and `${VAR}` expansion.
  Plain relative paths resolve from spctr's process working directory.
- **`description`** (str, optional): Override the auto-derived description.
- **`version`** (str, default: `"0.1.0"`): Skill version.
- **`tags`** (list[str], optional): Tags for skill filtering.

An unset variable in `agent.skills[].path` produces a warning that identifies
the skill and path. spctr skips only that skill; startup and live reload
continue with the remaining registry entries.

### `agent.tool_result_max_bytes` (int, default: `65536`)

Maximum size of a tool result before truncation. Results exceeding this limit are truncated to prevent context explosion.

### `agent.tool_limit_notice` (str, default: `"Tool iteration limit reached; stopping."`)

Text emitted when the tool loop reaches its iteration limit (`ToolLoopLimitError`). The notice is appended to the assistant response and saved in conversation history. [Live-reloadable](#live-reload): existing sessions use the updated text without a restart.

---

## Models section

```yaml
models:
  default:
    model: openai/qwen3:27b
    base_url: http://localhost:11434/v1
    params:
      temperature: 0.7
      top_p: 0.9
```

A dictionary mapping named endpoints to `ModelConfig`. The `"default"` key is required.

Every field here is [live-reloadable](#live-reload): correcting a model name or
a wrong `base_url` applies to the next message, including in conversations that
are already open. No restart needed.

### `model` (str, required)

Model identifier. Format: `{provider}/{model_name}` (e.g., `openai/gpt-4o`, `openai/qwen3:27b`). The provider prefix determines which LiteLLM provider is used.

### `base_url` (str, optional)

Base URL for the LLM endpoint. Omit for hosted APIs (OpenAI, Anthropic via LiteLLM) — they use their default endpoints.

Required for local servers (Ollama, LM Studio, vLLM).

### `params` (dict, optional)

Sampling parameters forwarded to the LLM provider. Common options:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `temperature` | float | provider default | Randomness (0.0–1.0) |
| `top_p` | float | provider default | Nucleus sampling threshold |
| `max_tokens` | int | `32768` | Max response tokens. Injected when neither `max_tokens` nor `max_completion_tokens` is set; an explicit value (including `null`) is forwarded unchanged |
| `stream` | bool | `true` | Enable streaming |

### `context_limit` (int or null, default: `null`)

Total token ceiling (input estimate plus requested output, in llm-relay's estimate units) the serving endpoint accepts. When set, the context guard drops the oldest turns before sending a request over the limit, and sheds and retries when the provider rejects a request as too long. A rejection with nothing left to shed, or after the retry bound, fails with `ContextWindowExhaustedError` carrying the estimate, the limit and the provider message. Must be positive; `null` disables the proactive check. Not forwarded to the provider.

### `context_safety_ratio` (float, default: `1.0`)

Fraction of `context_limit` the proactive guard sheds against: requests must fit `floor(context_limit * context_safety_ratio)`, leaving a margin for estimate error. Must satisfy `0 < ratio <= 1`. No effect without `context_limit`. Not forwarded to the provider.

### `call_timeout_seconds` (float or null, default: `900.0`)

Wall-clock cap on one model call, streamed or not. A call past it is aborted with
`ModelCallGuardError` (`kind: duration`), a WARNING is logged, and the session log
records `model.error`. Must be positive; `null` disables the guard.

### `stall_timeout_seconds` (float or null, default: `600.0`)

Maximum silence on a streamed call: no stream event for this long (measured from
call start for the first event, then from the previous event) aborts it with
`ModelCallGuardError` (`kind: stall`). Not applied to non-streamed calls. Must be
positive; `null` disables the guard. Neither field is forwarded to the provider.

### `stream_retries` (int, default: `2`)

How many times a streamed model call is retried when it dies on a transport error
(litellm `MidStreamFallbackError` or `APIConnectionError`), before or after the first
event. The retry re-sends the same request, so a relay can fail over to another node.
Events from a failed attempt are discarded and never reach the conversation. Guard aborts
(`ModelCallGuardError`), cancellation and all other errors are not retried. When every
attempt fails, the last error propagates and the turn fails. Must be `>= 0`; `0` disables
retry. Not forwarded to the provider. With session logging on, each attempt is its own
`model.start` / `model.error` or `model.end`.

### `stream_retry_backoff_seconds` (float, default: `2.0`)

Wait before retry *k* is `stream_retry_backoff_seconds * 2**(k-1)` seconds (2 s, 4 s with the
defaults). Must be `>= 0`; `0` retries without waiting. Not forwarded to the provider.

---

## Pipeline section

The pipeline section is SR2's native `PipelineConfig`. It defines context compilation layers, token budgets, and tool iteration limits.

```yaml
pipeline:
  token_budget: 200000
  max_tool_iterations: 40
  layers:
    - name: system
      target: system
      resolvers:
        - type: static
          config:
            text: |
              You are a helpful AI assistant.
    - name: tools
      target: tools
      resolvers: []
      tool_providers:
        - type: spctr_tools
    - name: conversation
      target: messages
      resolvers:
        - type: session
        - type: input
```

### `pipeline.token_budget` (int, default: `200000`)

Maximum total tokens across all compiled context layers.

### `pipeline.max_tool_iterations` (int, default: `40`)

Maximum number of LLM → tool → LLM cycles per turn. Prevents infinite tool-use loops.

### `pipeline.provenance_busy_timeout_ms` (int, default: `5000`)

SQLite `PRAGMA busy_timeout` for the persistent provenance store, in **milliseconds**. Must be nonnegative; negative values fail config validation. Several processes appending to one shared conversation DB wait up to this long for the write lock before erroring.

**Restart required to change.** The pragma is set when the store connects at startup; an already-connected Runtime store keeps its value until the process restarts. There is no reconnect or reconfigure API.

### `pipeline.history`

The session summarizer records a cumulative checkpoint. SR2 restores the protected opening prompt, the latest valid summary and the remaining messages without executing tools again.

| Field | Default | Description |
|-------|---------|-------------|
| `restore` | `true` | Load the conversation from the provenance store. With `false`, start empty and suppress restore notices. Archive writes and turn numbering continue. |
| `cancelled_marker` | `[This turn was cancelled before it finished.]` | Assistant text appended when a turn is cancelled mid-flight. |
| `interrupted_marker` | `[This turn was interrupted by a restart before it finished.]` | Assistant text closing a crashed turn found at rebuild (was `agent.resume.interrupted_marker`). |

### `pipeline.layers` (list[LayerConfig])

Ordered list of context compilation layers. Each layer:

| Field | Type | Description |
|-------|------|-------------|
| `name` | str | Layer identifier |
| `target` | str | Target: `"system"`, `"tools"`, or `"messages"` |
| `resolvers` | list | Resolver configs that produce content for this layer |
| `tool_providers` | list | Tool provider configs (for `target: "tools"` layers) |
| `token_budget` | int or null | Layer token budget; enables the layer's budget events. Default `null` (off) |
| `token_threshold_pct` | float or null | Emit `token_threshold` once content reaches `token_budget * token_threshold_pct` tokens. Default `null` (off) |
| `transformers` | list | Transformer configs that rewrite this layer's content when a subscribed event fires |

#### Session compaction

Off by default. To keep a long tool loop under the model's context limit, give the layer holding the `session` resolver a token budget, a threshold and a `summarize` transformer subscribed to `token_threshold`. Session content grows with every tool iteration; once it passes the threshold, the transformer replaces everything between the first user prompt and the kept window with one user message (`summary_header`, then the summary text), and the loop's next request is compiled from the shortened content.

A summariser subscribed to `token_threshold` or `overflow` compacts on every crossing: `max_executions` defaults to 1, which would stop the transformer after its first pass and leave the layer to grow back into the provider's limit, so an unset `max_executions` is treated as unbounded for those subscriptions (a WARNING names it at startup). Set `max_executions` explicitly to pin a cap; it counts summary calls in a turn, failed ones included, and not firings that had nothing to summarise or were waiting out `retry_growth_tokens`. Compaction is not the layer's only relief: over `token_budget` the layer force-truncates, and a messages-target layer drops whole tool pairs and never the run's prompt — a request whose prompt was truncated away carries no user-role message at all (tool results travel as `role="tool"`) and the provider rejects it with `400 'No user query found in messages'`.

```yaml
    - name: conversation
      target: messages
      token_budget: 190000
      token_threshold_pct: 0.6
      resolvers:
        - type: session
        - type: input
      transformers:
        - name: compact
          type: summarize
          subscriptions: [{event: token_threshold}]
          config:
            keep_strategy: keep_within_tokens
            keep_tokens: 50000
            retry_growth_tokens: 10000
            summarization_prompt: "..."
            summary_header: "[Summary of {count} earlier messages]"
```

| `config` key | Default | Description |
|--------------|---------|-------------|
| `keep_strategy` | `keep_last_n` | Use `keep_within_tokens` for session messages |
| `keep_tokens` | `0` | Newest messages kept verbatim, extended back so a tool call is never split from its results |
| `retry_growth_tokens` | `10000` | After a failed summary (call raised, empty text, or not smaller than the span) content is left unchanged, a WARNING is logged, and no new summary call is made until content grows by this many tokens |
| `summarization_prompt` | `"Summarize the following conversation turns concisely."` | System prompt of the summary call, repeated after the transcript through `request_template` |
| `request_template` | transcript in `<transcript>` tags, then "do not continue it", then the prompt | User message of the summary call; `{transcript}` and `{prompt}` are filled in. Keep the instruction after the transcript: a request that ends with the raw transcript makes the model write the conversation's next message instead of a summary |
| `summary_header` | `"[Summary of {count} earlier messages]"` | First line of the summary message; `{count}` is the number of messages replaced |
| `model` | `default` | Key under `models` for the summary call; it goes through that model's context guard |

The first user message with real text is never summarised. A previous summary falls inside the next span and is summarised again. Pair this with `models.default.context_safety_ratio` so the provider guard sheds before the endpoint rejects a request.

#### Reasoning retention

Off by default. On a long build the assistant's thinking blocks stay in every subsequent request (`replay_reasoning: true`, the default), which can be a large fraction of the context. A `reasoning_retention` transformer on the layer holding the `session` resolver rewrites prior turns' reasoning after each turn completes (`turn_end`, before the next request is compiled):

- `mode: strip` removes every thinking block from assistant messages; the assistant text and tool calls are unchanged.
- `mode: summarize` replaces each assistant message's thinking with one user message placed immediately after it — `summary_header`, then an LLM summary of the concatenated thinking, produced by the agent's default model (or the `model` key, which goes through that model's context guard).

Neither mode ever touches tool-call messages, tool results, assistant text or user content. A summary is computed once: the transformer recognises its own `summary_header` output and skips already-summarised messages, so a resumed session rebuilt from history is not re-summarised. On summary failure (call raised, empty text, or a summary not smaller than the thinking) the content is left unchanged and a WARNING names the cause; nothing is retried within the same turn. It composes with the `summarize` compaction transformer — the compactor never edits thinking blocks in place; a fired summary may read thinking text inside the span it compacts.

```yaml
      transformers:
        - name: reasoning_retention
          type: reasoning_retention
          subscriptions: [{event: turn_end}]
          config:
            mode: summarize
            summary_header: "[Reasoning summary]"
            summarization_prompt: "Summarise this reasoning concisely in one or two sentences."
```

| `config` key | Default | Description |
|--------------|---------|-------------|
| `mode` | `strip` | `strip` removes thinking blocks; `summarize` replaces them with a headed summary user message |
| `summary_header` | `"[Reasoning summary]"` | First line of the summary message; also how already-summarised messages are recognised |
| `summarization_prompt` | `"Summarise this reasoning concisely in one or two sentences."` | System prompt of the summary call (`mode: summarize` only) |
| `model` | `default` | Key under `models` for the summary call; it goes through that model's context guard |


#### Resolver types

| `type` | Description | Config keys |
|--------|-------------|-------------|
| `static` | Static text (system prompt) | `text` (str) |
| `markdown_file` | Markdown file(s) by path or glob; `{area}` placeholder allowed | `path` (str), `on_missing` (`skip`/`error`), `max_tokens` (int/null), `expand_imports` (bool, default false: a line that is only `@<path>` is replaced by that file, `~` and relative paths allowed, missing imports dropped), `import_max_depth` (int, default 5) |
| `session` | Session history from current turn | none |
| `input` | Current user message | none |
| `plan` | Plan file resolution | `plans_root` (str), `project` (str) |
| `topic_area` | Managed topic documents by area identity | `topics_root` (absolute str), `filename` (relative path, glob or directory allowed), `max_tokens` (optional int/null) |
| `skill_catalog` | Registered-skill catalog (pairs with `load_skill`) | `header` (str, default `""`: no header line), `entry_format` (str, default `"- {name}: {description}"`) |
| `memory` | Memory store lookup | `scope` (str), `limit` (int), `prefix` (str) |
| `knowledge` | Knowledge file resolution | `knowledge_root` (str) |

`project: __auto__` resolves per turn, highest priority first: the run
context's `area` (see [Area resolution](#area-resolution)), then
`SR2_PROJECT`, then the nearest `.git` walking up from `cwd`, then the `cwd`
basename. An explicitly empty area stops resolution there — no knowledge is
injected and no fallback runs. When `knowledge_root` is left implicit it
follows from the resolved name, `~/.sr2/knowledge/<project>/`.

The `project:` field keeps its name; it is the one point where an incoming
area is translated to this resolver's notion of a project.

#### Skill catalog

The `skill_catalog` resolver injects the catalog of registered skills — one
`entry_format` line per `(name, description)` pair, sorted by name — so the
agent knows what it can pull in with the `load_skill` tool. The entries come
from a live provider (`Runtime.skill_registry.catalog`), so a config reload
that refills the registry is reflected on the next turn. With an empty
`header` (the default) only the entry lines are emitted; when no provider is
wired or the catalog is empty, nothing is injected.

```yaml
- name: system
  target: system
  resolvers:
    - type: skill_catalog
      config:
        header: "## Available skills"
        entry_format: "- {name}: {description}"
```

#### Topic area documents

The `topic_area` resolver reads the current RunContext area on every turn and
selects one managed topic by identity, independent of directory names or depth.

```yaml
- name: area
  target: system
  degradation_category: plan_knowledge
  resolvers:
    - name: area-doc
      type: topic_area
      config:
        topics_root: /data/obsidian/topics
        filename: AGENTS.md
        max_tokens: 4000
    - name: area-now
      type: topic_area
      config:
        topics_root: /data/obsidian/topics
        filename: NOW.md
        max_tokens: 4000
```

`topics_root` must be an absolute directory path without glob syntax; it may
be absent when configured. `filename` is required and may be any nonempty
relative path inside the selected topic — no leading `/`, no empty, `.` or
`..` segments. It may name a file (`.md` or not, e.g. `ops/INDEX.md` or
`roster.yaml`), a directory (every file under it loads recursively), or a
directory plus glob pattern (e.g. `bullshit/files/*.md`; matches only files).
Multi-file loads are sorted deterministically, skip dotfiles, symlinks and
undecodable files, and prefix each file's content with a `### <relative path>`
header. A single-file load injects the file content verbatim. If the target
(file, directory or pattern) matches nothing, a warning is logged once at
session start and resolution returns empty until content appears; it never
raises. `max_tokens` is an optional positive integer (applied to the combined
text); omitting it or setting it to `null` disables the limit. Exceeding the
limit raises `MarkdownTokenBudgetError`.

An eligible topic has README.md YAML frontmatter `kind: topic` and
`id: topic:<area>`, plus sibling NOW.md frontmatter `kind: continuity`,
`for: topic:<area>` and `mode: source`. Frontmatter must be a mapping.
For example, area `henrique` can select `family/henrique (pai)` by its
`topic:henrique` identity. Family navigation views and same-named decoys are
ineligible. Hidden directories are excluded, and metadata and selected
documents must resolve inside `topics_root`.

Selection, metadata and content are reread on every turn. Duplicate
eligible identities, an absent `topics_root`, a selected document that
escapes `topics_root`, and an existing selected document that cannot be read
skip with a WARNING. An eligible topic with no selected document (a plain
README/NOW topic with no AGENTS.md) and an area that matches no eligible
topic skip at DEBUG.
No provider or no nonempty area skips at DEBUG. There is no basename/path/glob
fallback, and no `path` or `on_missing` setting.

---

## Config Resolution (tiered merge)

spctr merges up to five configuration tiers. Later tiers override earlier ones:

| Tier | File | Scope |
|------|------|-------|
| 1 | `$SR2_HOME/config.yaml` | User global defaults |
| 2 | `$SR2_HOME/spctr.yaml` | spctr-specific defaults |
| 3 | `<cwd>/.spctr.yaml` | Project overrides |
| 4 | Positional file (`spctr my-config.yaml`, or `--agent <name>` → `$SR2_HOME/agents/<name>.yaml`) | Active run config |
| 5 | `$SR2_HOME/agents/<name>.local.yaml` | Host-local overrides for one agent |

`agent.permissions` is the exception: the blocks of all tiers apply together, so a later tier can only add restrictions. See [`agent.permissions`](#agentpermissions-permissionpolicy).

Missing tier files are silently skipped. The positional file (tier 4) must exist.

Tier 5 applies only when the positional file is directly under `$SR2_HOME/agents/`; a config anywhere else never picks up a sibling `*.local.yaml`. sr2-home gitignores `*.local.yaml`, so each host keeps its own values (for example a different model `base_url`, or `agent.reminders.enabled: false`) while the tracked agent file stays shared. Tier 5 merges with the same rules as every other tier and is reread wherever the agent config is reloaded. `spctr config show` labels its keys `(host-local)`.

### `extends:` key

Any config file can use `extends:` to inherit from another file. The extended file is resolved relative to the declaring file's directory. Supports `${VAR}` interpolation.

```yaml
extends: ../agents/base.yaml

agent:
  name: override-agent
```

Circular `extends:` chains raise `CircularExtendsError`.

### Path resolution

Paths in config files support:
- `~` expansion (e.g., `~/.sr2/plans`)
- `${VAR}` environment variable interpolation (e.g., `${SR2_HOME}/config.yaml`)
- Relative paths resolved against the declaring file's directory

`agent.skills[].path` is the exception to the last rule: it preserves its
longstanding process-CWD-relative behavior while supporting the same `~` and
`${VAR}` expansion. An unresolved variable warns and skips only that skill.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SR2_HOME` | `~/.sr2` | Base directory for SR2/spctr configs and data |
| `SR2_SESSION_LOG_DIR` | `$SR2_HOME/logs/sessions` | Session log directory; `off` disables session logs |

---

## Discord Interface

The Discord interface has its own top-level config section, `discord`:

```yaml
discord:
  token: "your-bot-token"
  channels: []
  guilds: []
  users: []
  mention_only: false
  max_message_length: 2000
  edit_stream_interval: 1.0
  tool_embed_enabled: true
  tool_line_max_chars: 80
  tool_start_line: "▶ `{name}` - `{input}`"
  tool_result_ok_line: "✓ `{name}` - `{content}`"
  tool_result_error_line: "✖ `{name}` - `{content}`"
  paragraph_separator: "\n\n"
  thinking_message: "⏳ Thinking..."
  auto_thread: false
  channel_areas: {}
  inbox_dir: ""
  max_attachment_mb: 25
  attachments_header: "Attachments:"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `token` | str | `""` | Discord bot token (**restart required** — the gateway session is already open with it) |
| `channels` | list[int] | `[]` | Channel IDs to monitor (empty = all); a listed parent admits its threads |
| `guilds` | list[int] | `[]` | Guild IDs to monitor (empty = all; direct messages are exempt) |
| `users` | list[int] | `[]` | User IDs to monitor (empty = all) |
| `mention_only` | bool | `false` | Only respond when mentioned |
| `max_message_length` | int | `2000` | Max chars per message (Discord limit) |
| `edit_stream_interval` | float | `1.0` | Seconds between stream edits (0 = disabled) |
| `tool_embed_enabled` | bool | `true` | Show tool execution as embeds |
| `tool_line_max_chars` | int | `80` | `{input}` and `{content}` in a tool line are cut to this many characters plus `...` |
| `tool_start_line` | str | ``"▶ `{name}` - `{input}`"`` | The line a tool start appends to the in-progress message; `{name}` is the tool name and `{input}` its input |
| `tool_result_ok_line` | str | ``"✓ `{name}` - `{content}`"`` | The line a successful tool result appends; `{content}` is the result with newlines shown as `\|` |
| `tool_result_error_line` | str | ``"✖ `{name}` - `{content}`"`` | The line a failed tool result appends; same placeholders as `tool_result_ok_line` |
| `paragraph_separator` | str | `"\n\n"` | The text inserted between the pieces an agent wrote around a tool call (spctr-150), so the answer and the in-progress message read as paragraphs instead of one glued run. Existing line breaks at the join are folded into it, so the pieces never carry more than one empty line. |
| `thinking_message` | str | `"⏳ Thinking..."` | The placeholder sent to the channel when a turn starts, before the model call; the answer replaces it by edit, and the in-progress message shows it until streamed text arrives |
| `auto_thread` | bool | `false` | Start a thread for each new conversation |
| `channel_areas` | dict[str, str] | `{}` | Channel ID (as a **string**) to area name. Overrides the name derived from the channel. `""` means "this channel has no area". Keyed on the **parent** channel for threads |
| `inbox_dir` | str | `""` | Directory where inbound message attachments are saved before the agent's turn runs. `""` means the default `<workspace_root>/inbox/discord/`, created on demand |
| `max_attachment_mb` | int | `25` | Size cap for a single inbound attachment, in MiB; larger attachments are skipped and named in the prompt block. **Declared-only:** cap enforcement lands with the hardening slice (spc-1144) |
| `attachments_header` | str | `"Attachments:"` | The first line of the attachments block appended to the agent's prompt when a message carried attachments; one line per saved, skipped or failed file follows it |

`users`, `guilds`, and `channels` are conjunctive access filters for both
inbound messages and native slash commands. An empty filter is unrestricted.
When channel filtering is enabled, either a channel's own ID or its parent
channel ID must be listed. A configured guild filter does not block direct
messages, but configured user and channel filters still apply there.

### Area resolution

On every inbound message the interface derives an **area** from the message's
channel and stamps it on the agent's `RunContext`. Resolution runs per
message, so a `channel_areas` edit applies to the next message with no
restart.

Order, highest priority first:

1. `channel_areas[str(channel_id)]` when the ID is present in the map — an
   empty-string value means "this channel has no area".
2. Otherwise the channel name, lowercased, with leading and trailing
   non-alphanumeric characters stripped. No other transformation.

For a Thread, the **parent** channel supplies both the ID and the name, so a
follow-up inside an auto-created thread resolves to the same area as the
message that opened it. A DM, an orphaned thread, an unreadable channel name,
or a name with nothing alphanumeric in it (`---`, a bare emoji) all yield no
area.

Discord always stamps *something*: "no area" reaches `RunContext` as `""`,
never `None`. That distinction is load-bearing — see the [interface
development guide](INTERFACE-DEV-GUIDE.md#runcontextarea-three-states).

The interface does not check whether the derived area exists anywhere;
existence is each consumer's concern. The `plan` and `topic_area`
resolvers consume it (see [Resolver types](#resolver-types)). A channel with no area
injects no project knowledge rather than falling back to whatever `cwd`
happens to be.

### REPL area resolution

The REPL has no channel, so it stamps `area` once in `start()` from the
**basename of the exact directory the process starts in** (cwd-basename
semantics). Filesystem markers and repository roots do not affect it: there
is no `CLAUDE.md` lookup, no `.git` walk, and no ancestor discovery.

- `/data/obsidian/topics/harbinger` → `harbinger` (even though
  `/data/obsidian` contains `CLAUDE.md` and a git root)
- `~/git/spctr/src` → `src`
- a directory with no markers at all → its own basename, no fallback warning

A non-empty `SR2_AREA` environment variable is the only override; an empty
or whitespace-only value falls back to the basename.

Each message logs one INFO line naming the area and how it was derived:

```
area=fractured-roots (derived from channel name, channel=123456789)
area=fractured-roots (channel_areas override, channel=123456789)
area=none (channel_areas override, channel=123456789)
area=none (channel=123456789)
```

Renaming a Discord channel silently changes the area it resolves to. That is
an accepted trade for not hand-maintaining a map of numeric IDs; this log line
and the `channel_areas` override are the mitigations.

### Config reload

The Discord bot re-reads the **whole** config on every inbound message or
native slash interaction — not just this section. `token` is the only field
here that needs a restart. See
[Live reload](#live-reload) for what applies immediately and what does not.

---

## Zulip Interface

The Zulip interface has its own top-level config section, `zulip`. The
bot's key lives only in the zuliprc file pointed at by `zuliprc` — never
inline in this config, and never echoed into an error or log line:

```yaml
zulip:
  zuliprc: ~/.sr2/secrets/zulip/miranda.zuliprc
  api_url: null
  mode: stream
  peer_id: null            # required integer user ID when mode is direct
  users: []               # empty = any human
  mention_only: false     # stream mode only
  topic_owner_routing: false  # stream mode only: one owner bot per topic
  owner_window: 50        # stream mode only: newest messages read to seed that owner
  channels: []            # empty = every channel the queue delivers
  channel_areas:
    "2": ""
  history_restore_limit: 100  # stream mode only: newest messages restored into a cold topic
  # reply state (stream mode, spctr-86): a placeholder reads working, ended or died — never stale
  working_footer: ""         # stream mode only: appended to every progress render; {time} = turn start; "" disables
  ended_message: "✓ turn ended {time} — reply below"  # written when the answer goes out as new messages
  died_message: "⚠ turn died around {time} (process exited mid-reply)"  # startup reconciliation
  crash_state_path: null     # stream mode only: in-flight turn record; null disables crash marking
  idle_ttl: 0                # stream mode only: exit 0 after this many idle seconds (0 = never)
  wake_anchor: null          # stream mode only: startup catch-up message id or schedule-<stamp>
  wake_catch_up_limit: 50    # stream mode only: newer messages fetched per channel at wake
  # working indicator (stream mode)
  max_message_length: 10000
  thinking_message: "⏳ Thinking..."
  empty_response_message: "(No response generated)"
  error_message: "Error: {error}"
  edit_stream_interval: 1.0
  tool_embed_enabled: true
  tool_line_max_chars: 80
  tool_start_line: "▶ `{name}` - `{input}`"
  tool_result_ok_line: "✓ `{name}` - `{content}`"
  tool_result_error_line: "✖ `{name}` - `{content}`"
  paragraph_separator: "\n\n"
  handoff_start_message: "→ {agent} took over ({frame_id})"
  handoff_end_message: "← {agent}: {status} in {duration}"
  handoff_indicator_message: "⚙ {agent} running · {tool_count} · {elapsed}"
  stop_handoff_message: "⏹ stopped {agent}"
  stop_turn_message: "⏹ stopped"
  stop_idle_message: "nothing running"
  model_none_message: "No models are configured."
  model_list_message: "Available models: {names} (active: {active})"
  model_unknown_message: "Unknown model '{name}'. Available: {names}"
  model_switched_message: "Switched to model '{name}'."
  model_temporary_message: "SR2_ACTIVE_MODEL_FILE is unset. Restarting will undo this switch."
  model_save_failed_message: "Could not save the model selection. Model unchanged."
  model_active_marker: " ← active"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `zuliprc` | str | required | Path to the bot zuliprc (`[api]`: `email`, `key`, `site` — the standard format Zulip downloads; the historical `[zulip]` section is also accepted, with `[api]` preferred when both are present) |
| `api_url` | str or null | `null` | Optional API origin override (loopback/testing); the zuliprc `site` stays canonical |
| `mode` | str | `"stream"` | Selects the variant used by `--interface zulip`: `stream` for stream/topic chats and area routing, or `direct` for private messages with one peer and no topics or area routing. Other values fail config validation |
| `peer_id` | int or null | `null` | Direct mode: the human user ID used for inbound admission and outbound DMs. Required at direct-mode startup; missing or `null` raises `ValueError` before connecting. Must be an unquoted integer: strings, booleans and floats fail config validation. Stream mode ignores it |
| `users` | list[int] | `[]` | Both modes: user IDs that may trigger a turn. Empty admits any human; nonempty admits only the listed **integer** IDs. A bot (marked `is_bot` in the registration's `realm_users`) or the bot's own account never triggers, whatever this list holds. Replaces `allowed_user_ids`: a config that still carries `allowed_user_ids` fails startup with an error naming `users`. Direct mode's `peer_id` restriction still applies |
| `mention_only` | bool | `false` | Stream mode: when `true`, a message in a topic with no active Session in this process triggers only if it mentions the bot — `@**<full name>**`, `@**<full name>\|<user id>**` or the silent `@_**…**` form of either. Wildcard mentions (`@**all**`, `@**everyone**`, `@**channel**`, `@**topic**`) do not count. A topic that already has an active Session needs no mention. Direct mode ignores it |
| `topic_owner_routing` | bool | `false` | Stream mode: when `true`, one owner bot answers per topic. On the first event for an unrecorded topic, the topic's newest `owner_window` messages (default 50) are read once in a bounded window fetch and the owner is seeded: a bot mention in the triggering message decides first, otherwise the most recent bot mention among the window decides — `self` for this bot, `other` for another registered bot (by name or `\|id`). Bot-authored messages in the window name no owner (loop guard), a human mention or wildcard never decides, and no bot mention anywhere records `unowned`. After the seed only bot mentions move the owner — a mention of this bot claims the topic, a mention of another registered bot hands it over, and a mention of a human never does. A message in a topic recorded `other` is dropped silently before the `!stop` check, the Session probe and the indicator; a topic recorded `self` satisfies `mention_only` like an active Session. A failed window fetch records nothing — not even a claim from the trigger's own mentions — and evaluation proceeds unchanged, with the next event retrying. The map is in-process and cleared on restart. Direct mode ignores it |
| `owner_window` | int | `50` | Stream mode: under `topic_owner_routing`, how many of an unrecorded topic's newest messages that one bounded seed fetch reads — the most recent bot mention among them names the owner, otherwise the topic records `unowned`. Read from the config in force at each unrecorded topic's first event; a topic already recorded keeps its owner. Strict positive integer: a string, float, boolean, `0` or negative fails config validation. Direct mode ignores it |
| `idle_ttl` | float | `0` | Stream mode (spc-1136, FR 35): seconds of idle after which the interface stops the process with exit 0 — no admitted inbound message, no turn running and no schedule run in flight the whole time. The clock restarts on every admitted message, at the end of every turn and at the start and end of every schedule run. `0` (the default) never exits on idle; the poll loop runs until stopped. Read from the startup-pinned block (the idle timer is armed at start, before any config reload) — a restart is required to change it. The CLI flag `--idle-ttl` sets the same field for that run only. Direct mode ignores it |
| `wake_anchor` | str or null | `null` | Stream mode (spc-1136, FR 36): the wake anchor, a message ID or `schedule-<stamp>`. After the queue is registered at startup, a numeric anchor makes the interface fetch that message and the newer messages of the configured channels (every channel when none is configured), bounded by `wake_catch_up_limit` per channel, and feed them in id order through the same admission path the poller uses — a live queue copy of a message id this process already handled is dropped. `schedule-<stamp>` fetches nothing (the schedule engine's own start catch-up runs); a failed fetch logs one error and the process continues on its live queue. `null` (the default) fetches nothing. Read from the startup-pinned block (the wake fetch runs at startup, before any config reload) — a restart is required to change it. The CLI flag `--wake-anchor` sets the same field for that run only. Direct mode ignores it |
| `wake_catch_up_limit` | int | `50` | Stream mode (spc-1136, FR 36): how many messages newer than the `wake_anchor` the one bounded startup catch-up fetch takes per channel (the `num_after` of that fetch). Read from the startup-pinned block (the wake fetch runs at startup, before any config reload) — a restart is required to change it. Direct mode ignores it |
| `working_footer` | str | `""` | Stream mode (spctr-86): appended to every progress render of the placeholder so a reply in flight visibly reads working; `{time}` is the turn's local start time. The tail leaves room for the footer so the state line is never cut off. Empty (the default) appends nothing; the final answer never carries the footer. Direct mode ignores it |
| `ended_message` | str | `"✓ turn ended {time} — reply below"` | Stream mode (spctr-86): written over the placeholder when the turn ended but the answer went out as new messages (the chunked-fallback path), so the placeholder reads ended instead of looking alive; `{time}` is the local time of the write. Unused when the answer replaces the placeholder by edit. Direct mode ignores it |
| `died_message` | str | `"⚠ turn died around {time} (process exited mid-reply)"` | Stream mode (spctr-86): written over a placeholder left in flight by a process that exited mid-turn (crash reconciliation at startup); `{time}` is the recorded turn start. Only consulted when `crash_state_path` is set. Direct mode ignores it |
| `crash_state_path` | str or null | `null` | Stream mode (spctr-86): file recording the placeholder ids of turns currently in flight, so the next startup can mark the ones a dead process left behind (entries whose recording pid is still alive are left untouched). `null` — the default — disables crash marking entirely. Read from the startup-pinned block (reconciliation runs at startup) — a restart is required to change it. Direct mode ignores it |
| `channels` | list[int] | `[]` | Stream mode: channel IDs that may trigger a turn. Empty admits every channel the event queue delivers (every public channel, plus private channels the bot is subscribed to); nonempty admits only the listed IDs. Entries are **integer** IDs — a quoted `"42"` is rejected, and the old ID→area mapping form fails validation |
| `channel_areas` | dict[str, str] | `{}` | Stream mode: channel ID **written as a string** (`"42"`) to area identity; `""` means explicitly no area. An integer key is rejected. A channel with no key takes its area from its name, as Discord does |
| `history_restore_limit` | int | `100` | Stream mode (spc-1137, FR 37): how many of a topic's newest messages build a no-archive Session's history when a cold topic is admitted. This account's own messages become assistant turns; every other sender's become user turns prefixed with the sender's name, oldest first. The trigger and any message this process already admitted are excluded by ID. The same bound caps the probe fetch, so a message older than the window is never read, and a fetch that fails to arrive blocks the turn with an explicit reply. Strict positive integer: a string, float, boolean, `0` or negative fails config validation. Direct mode ignores it |
| `max_message_length` | int | `10000` | Stream mode: the longest single message the bot sends (Zulip's limit). A longer answer is split with the same chunking Discord uses: the first chunk replaces the placeholder and the rest follow as new messages in order. Direct mode ignores it |
| `thinking_message` | str | `"⏳ Thinking..."` | Stream mode: the placeholder posted in the triggering topic as soon as a turn is admitted, before the model call; the answer replaces it by edit. Direct mode ignores it |
| `empty_response_message` | str | `"(No response generated)"` | Stream mode: what the placeholder shows when the model answers with no text. Direct mode ignores it |
| `error_message` | str | `"Error: {error}"` | Stream mode: what the placeholder shows when the model turn fails; `{error}` is replaced by the error text. Nothing else is sent for that turn. Direct mode ignores it |
| `edit_stream_interval` | float | `1.0` | Stream mode: while a turn runs, text deltas re-render the placeholder as the tool lines, a blank line, then the text so far plus `...`, at most once per this many seconds. `0` disables text-progress edits (tool-line edits still happen). Progress keeps its tail within `max_message_length`, and a pending progress edit is cancelled before the answer lands. Direct mode ignores it |
| `tool_embed_enabled` | bool | `true` | Stream mode: when `true`, each tool start and result appends its templated line to the placeholder; when `false`, no tool lines are shown. Direct mode ignores it |
| `tool_line_max_chars` | int | `80` | Stream mode: `{input}` and `{content}` in a tool line are cut to this many characters plus `...`. Direct mode ignores it |
| `tool_start_line` | str | ``"▶ `{name}` - `{input}`"`` | Stream mode: the line a tool start appends; `{name}` is the tool name and `{input}` its input. Direct mode ignores it |
| `tool_result_ok_line` | str | ``"✓ `{name}` - `{content}`"`` | Stream mode: the line a successful tool result appends; `{content}` is the result with newlines shown as `\|`. Direct mode ignores it |
| `tool_result_error_line` | str | ``"✖ `{name}` - `{content}`"`` | Stream mode: the line a failed tool result appends; same placeholders as `tool_result_ok_line`. Direct mode ignores it |
| `paragraph_separator` | str | `"\n\n"` | Stream mode (spctr-150): the text inserted between the pieces an agent wrote around a tool call, so the answer and the live progress render read as paragraphs instead of one glued run. Existing line breaks at the join are folded into it, so the pieces never carry more than one empty line. `"\n\n"` — the default — is a blank line. Direct mode ignores it |
| `handoff_start_message` | str | `"→ {agent} took over ({frame_id})"` | Stream mode: posted in the topic when a handoff takes over; `{agent}` and `{frame_id}` are filled from the handoff event. Direct mode ignores it |
| `handoff_end_message` | str | `"← {agent}: {status} in {duration}"` | Stream mode: posted in the topic when a handoff returns; `{agent}`, `{status}` and the rounded `{duration}` in minutes and seconds are filled from the handoff event. Direct mode ignores it |
| `handoff_indicator_message` | str | `"⚙ {agent} running · {tool_count} · {elapsed}"` | Stream mode: while a handoff runs, the topic's progress placeholder shows this instead of the caller's own progress; `{agent}` is the running role, `{tool_count}` the forwarded foreign tool events so far, `{elapsed}` the rounded time since the handoff started in minutes and seconds. Reverts to the normal progress render when the handoff returns. Direct mode ignores it |
| `stop_handoff_message` | str | `"⏹ stopped {agent}"` | Stream mode: reply to `!stop` after cancelling this topic's active handoff. Direct mode ignores it |
| `stop_turn_message` | str | `"⏹ stopped"` | Stream mode: reply to `!stop` after cancelling this topic's running turn and queued turns. Direct mode ignores it |
| `stop_idle_message` | str | `"nothing running"` | Stream mode: reply to `!stop` when this topic has no running turn. Direct mode ignores it |
| `model_none_message` | str | `"No models are configured."` | Reply to `!model` when the agent config declares no model profiles |
| `model_list_message` | str | `"Available models: {names} (active: {active})"` | Reply to a bare `!model`; `{names}` is the comma-separated profile names in declaration order with the active one carrying `model_active_marker`, and `{active}` is the profile in force (after an in-process `!model` switch). A template that omits `{active}` still renders |
| `model_unknown_message` | str | `"Unknown model '{name}'. Available: {names}"` | Reply to `!model <name>` when no profile has that name; `{name}` is the requested name and `{names}` the profile list |
| `model_switched_message` | str | `"Switched to model '{name}'."` | Reply after `!model <name>` switches the active profile; `{name}` is the new profile |
| `model_temporary_message` | str | `"SR2_ACTIVE_MODEL_FILE is unset. Restarting will undo this switch."` | Appended when no pointer path is configured. The switch applies across topics until restart. |
| `model_save_failed_message` | str | `"Could not save the model selection. Model unchanged."` | A configured pointer could not be replaced. Use a writable directory for the agent's `SR2_ACTIVE_MODEL_FILE`. On startup the CLI reads the saved profile. |
| `model_active_marker` | str | `" ← active"` | Text appended to the active profile's name in a bare `!model` listing. The switch, unknown and none replies never carry it |

For direct mode, replace the Zulip block with a minimal configuration like this example, substituting the intended human's user ID for `8`:

```yaml
zulip:
  zuliprc: ~/.sr2/secrets/zulip/miranda.zuliprc
  mode: direct
  peer_id: 8
  users: [8]
```

Launch with `--interface zulip`; `mode` selects the variant. Direct mode admits private messages only from `peer_id`, subject to the shared human/bot and `users` rules. If `users` is nonempty, it must include the peer to admit their messages; an empty list still admits only the configured peer. Direct mode ignores `mention_only`, `topic_owner_routing`, `channels`, `channel_areas` and the stream working-indicator fields.

A missing, unreadable, malformed or incomplete zuliprc fails startup with `ZulipCredentialError` naming the path and the reason, never the file's contents. Stream-mode routing validation checks the shape of `channels` and `channel_areas`; a named area that does not exist in the vault yet is valid and is resolved when a message routes to it.

### Transport

`ZulipClient(credentials=..., config=..., request_timeout=...)` (from
`spctr.interfaces.zulip`) is the public HTTP transport: `register()`
(subscribes to `message` events and fetches `realm_user` state; in stream
mode it also sets `all_public_streams`, so public channels deliver
messages without a bot subscription),
`get_events(queue_id, last_event_id)`, `get_topic_messages(channel_id,
topic)`, `get_topic_window(channel_id, topic, num_before=N)` (the newest
`N` messages; the `topic_owner_routing` seed's bounded read),
`send_message(type=, to=, topic=,
content=)` (returns the new
message ID) and `update_message(message_id, content)` (edits one message
with `PATCH /api/v1/messages/{id}`). Requests go only
to `api_url` when set, otherwise the zuliprc `site` — with HTTP Basic,
redirects never followed, and queue IDs treated as opaque strings. A
401/403 or protocol-level error raises `ZulipAuthError`; timeout,
unreachable-server or malformed-response failures raise
`ZulipTransportError`. Neither message ever contains the API key or a
server response body. Call `aclose()` to release the connection pool.

### Chat interface

Selecting `--interface zulip` runs `ZulipInterface` with the validated
`zulip` block (a missing block fails startup explicitly). Startup loads the
zuliprc, validates the routing mapping's shape, and registers the event
queue — it fetches no history and makes no model request.

- Only human users the `users` list admits (empty = any human) in
  admitted channels trigger turns; bots (identified by the registration
  realm metadata, since message events carry no bot flag), the bot's own
  account (the registration `user_id`) and channels outside a nonempty
  `channels` list are ignored without model work. With `mention_only`, a
  topic with no active Session starts only on a mention of the bot's
  registration `full_name`. With `topic_owner_routing`, one owner bot
  answers per topic: an unrecorded topic seeds its owner from the most
  recent bot mention among the topic's newest `owner_window` messages,
  and a later mention of another bot hands the topic over, so two bots
  sharing a channel never both answer in one topic. A `channels`,
  `users`, `mention_only` or `topic_owner_routing` edit
  on disk applies to the next event batch without a restart.
- A turn's area is `channel_areas["<channel id>"]` when that key exists
  (`""` stays the explicit no-area); otherwise it is the channel name
  derived exactly as Discord derives it — lowercased, leading and trailing
  non-alphanumerics stripped (`Fractured-Roots!` → `fractured-roots`). A
  name with nothing alphanumeric gives no area. No area is always `""`;
  routing never consults the working directory, so a message can never
  accidentally inherit the service's area.
- Each (channel, exact topic) owns one Session; the frame identity carries
  the agent, the resolved server origin, the channel ID and the escaped
  topic. Every turn runs under the channel's current area from the
  config read that trigger arrived on — a routing edit applies to every
  topic in that channel on its next message, including topics whose
  Session already exists — and never falls back to the working directory.
- Working indicator: an admitted turn posts `thinking_message` in its
  topic before the model call and runs through `Session.stream_message`;
  the answer (or `empty_response_message` for an empty answer) then
  replaces the placeholder by edit, chunked past `max_message_length`. If
  the placeholder post fails, the turn still runs and the answer is sent
  as new messages; if the final edit fails (for example the realm's edit
  time limit expired on a long turn), the answer is sent as new messages.
  A model error edits the placeholder to `error_message`. No send or edit
  failure stops the event loop. The probe-failure reply and reminder
  deliveries stay plain messages with no placeholder.
- Model turns are serialized globally; concurrent messages in the same
  topic share one Session and keep ordered history, and distinct topics
  stay isolated.
- History restoration (spc-1137, FR 37): a cold topic — no archive to
  restore, no active Session in this process — is restored from Zulip
  history, never refused. One bounded fetch reads the topic's newest
  `history_restore_limit` messages (the same bound caps the probe) and
  rebuilds the new Session's history oldest first: this account's own
  messages as assistant turns — context, never commands — and every other
  sender's, another bot's included, as user turns prefixed with the
  sender's name. The trigger and messages this process already admitted
  are excluded by ID, so they never masquerade as prior content. Only a
  failed fetch still blocks: one explicit reply, no model or tool work.
- `stop()` closes all interface-owned Sessions and the transport.

### Ephemeral chat instance flags (spc-1136)

Two CLI flags, for a chat instance Harbinger starts on demand. Both are `zulip` block fields — settable in YAML (`idle_ttl`, `wake_anchor`) — and each flag sets the field of the same name for that run only, overriding the YAML value. Absent, the interface behaves as before. These fields are read once from the startup-pinned block (the idle timer and the wake fetch are armed before any config reload), so changing them needs a restart — see [What needs a restart](#what-needs-a-restart).

| Flag | Field | Effect |
|---|---|---|
| `--idle-ttl SECONDS` | `idle_ttl` (float, default `0`) | Exit 0 after `SECONDS` with no admitted inbound message, no running turn and no schedule run in flight. The clock restarts on every admitted message, at the end of every turn and at the start and end of every schedule run. `0` never exits on idle. |
| `--wake-anchor ID` | `wake_anchor` (str or null, default `null`) | After registering the queue, fetch message `ID` and up to `wake_catch_up_limit` (int, default `50`) newer messages per configured channel, and pass them through normal admission in id order. A later live copy of a message id this process already handled is dropped. A failed fetch logs one error and the process continues on its live queue. |
| `--wake-anchor schedule-<stamp>` | `wake_anchor` | Fetch nothing; the schedule engine's start-up catch-up runs as usual. |

### Config reload (Zulip)

The Zulip interface re-reads the **whole** resolved config on every inbound
event batch — not just this section — so `channels`, `channel_areas`,
`users`, `mention_only`, `topic_owner_routing`, the working-indicator fields and everything outside `zulip` apply to the next message, with the same
last-good guarantees as the [Live reload](#live-reload) section below: a
malformed or mid-save file keeps the last known-good config in force and
never takes the process down. `zuliprc`, `api_url`, `idle_ttl`,
`wake_anchor` and `wake_catch_up_limit` are the interface's own pinned
fields — the transport, the registered event queue and the Session
identities were built from the first two, and the idle timer and the wake
fetch were armed from the last three at start, before any reload — so
edits to any of them need a restart.

---

## Reminders (agent.reminders)

```yaml
agent:
  reminders:
    enabled: true
    timezone: America/Phoenix
    poll_seconds: 30.0
    zulip_topic: reminders
    # store_path: ~/.sr2/reminders/{agent}   # default (directory)
```

One switch enables BOTH the `reminder` tool and the delivery loop; disabled
(the default) registers neither. `timezone` is required (nonempty) when
enabled and renders all reminder times. `store_path` supports `~` and
`${VAR}`; `{agent}` is substituted with the agent name at wiring time.

The store is a DIRECTORY holding one `<id>.md` file per reminder (spc-1138,
harbinger FR 39): YAML frontmatter between `---` fences carries the schedule
store's shape (`next_run_at`, `status`, `channel`, `topic`, plus the
delivery details) and the body is the reminder text. An existing sqlite
store at the old default (`state/{agent}/reminders.sqlite`) migrates once
on first start — its rows become files and the sqlite file is renamed
`reminders.sqlite.migrated-<stamp>` in place, never deleted.

An explicit `store_path` ending in `.sqlite` or `.db` is the one exception:
the wiring serves it with the legacy sqlite implementation, selected at
construction (spc-1154) — the file store itself has no sqlite code path. A
legacy sqlite file named this way keeps its semantics for its whole life;
it never migrates to files.

### Delivery is per platform (spc-176)

An agent's reminders live in ONE store shared by every interface of that
agent. Each interface (Discord, Zulip) runs its own delivery loop, and each
loop serves **exactly one platform**: due selection, claim, and the startup
recovery of interrupted `sending` rows only ever touch rows created on that
platform. Running Miranda on Discord and Zulip at once is safe — a Discord
loop can never claim, send, or reset a Zulip-origin reminder, or the reverse.

**Two processes of the SAME platform for one agent remain unsupported.** They
share one store and one platform scope, so they can still claim and deliver
each other's rows for that platform (at best a race for the claim, at worst a
double delivery when one process's startup recovery resets the other's
mid-send row). Run one process per platform per agent.

---

## Schedules (agent.schedules)

```yaml
agent:
  schedules:
    enabled: true
    timezone: America/Phoenix
    poll_seconds: 30.0
    command_timeout_seconds: 600.0
    agent_timeout_seconds: 600.0
    zulip_topic: schedules       # default
    # invalid_notice_channel_id: ""   # fallback channel for invalid-file notices (empty: log only)
    # on_failure: notify               # default failure policy: notify|silent
    # failure_notice_cooldown_seconds: 3600.0  # per-schedule cooldown (0 = off)
    # store_path: ~/.sr2/state/{agent}/schedules/   # default (directory)
```

One switch enables BOTH the `schedule` tool and the schedule engine; disabled
(the default) registers neither. `timezone` is required (nonempty) when
enabled and is the zone cron expressions are interpreted in. `store_path`
supports `~` and `${VAR}`; `{agent}` is substituted with the agent name at
wiring time. Resolved against `SR2_HOME` (the spc-160 lesson); the default
is the directory `$SR2_HOME/state/{agent}/schedules/`, one `<id>.md` file per
schedule. `zulip_topic` is the post topic a schedule created from Zulip records
when the request names none, and the topic a Zulip schedule file without a
`topic` key posts to (FR47). `invalid_notice_channel_id` is the fallback
channel a schedule-invalid notice posts to when the file's own
frontmatter has no usable destination; empty (the default) means the
engine logs the invalid file at ERROR without posting. `on_failure` is
the default failure-notice policy for schedules whose file carries no
`on_failure` key: `notify` (the default) posts a failure notice,
`silent` records the failure and logs a WARNING but posts nothing. An
explicit file-level `on_failure: notify` posts even when the engine-level
policy is `silent`; an explicit `on_failure: silent` always suppresses.
`failure_notice_cooldown_seconds` is the per-schedule cooldown for the
failure notice: a repeated failure carrying the same one-line error
inside the cooldown is suppressed; 0 disables the cooldown. The
cooldown ledger lives in engine memory only, never in the schedule
file.

### Tool texts (`agent.schedules.texts`)

Every string the `schedule` tool shows a user or sends a model is a YAML
parameter (spc-1097, YAML-parameter mandate): the tool description, the
input-schema descriptions, the result formats and the error texts. The
defaults are the strings pinned by the agent-reminders spec verbatim;
structure is not text — the `action`/`type` enums, required fields and
cron rendering stay fixed. Defaults for every field are shown in
`config.example.yaml` and in `ScheduleTextsConfig` in `src/spctr/config.py`.

Schema-description fields (no placeholders): `tool_description`,
`cron_description`, `agent_description`, `channel_description`,
`topic_description`, `label_description`. Plain result/error strings (no
placeholders): `empty_list_message`, `never_run_label`,
`need_interface_error` (FR34; keeps its increment-2 wording per FR47),
`cross_platform_error`, `resolver_unusable_error`, `no_resolver_error`,
`cron_required_error`, `type_required_error`, `command_required_error`,
`instruction_required_error`, `id_required_cancel_error`,
`id_required_run_now_error`, `engine_unavailable_error`.

Template fields and their placeholders:

| Field | Template values |
|---|---|
| `created_format` | `{id}`, `{next}` (local weekday/time/zone), `{destination}`, `{payload_type}`, `{summary}` (first 40 characters) |
| `list_row_format` | `{id}`, `{next}` (local date/time/zone), `{cron}`, `{destination}`, `{payload_type}`, `{summary}`, `{last_status}` (falls back to `never_run_label`) |
| `destination_format` | `{channel}` |
| `destination_topic_format` | `{channel}`, `{topic}` (Zulip rows with a topic) |
| `cancelled_message`, `executed_message` | `{id}` |
| `invalid_file_notice` | `{filename}`, `{reason}` |
| `failure_notice_format` | `{id}`, `{label}` (` (label)` when set, else empty), `{error}` (one-line, capped at 200), `{store}` (resolved store directory) |
| `unknown_action_error` | `{action}` |
| `invalid_cron_error` | `{reason}` (parser message) |
| `unknown_payload_type_error` | `{type}` |
| `channel_not_found_error`, `channel_ambiguous_error` | `{channel}` |
| `schedule_not_found_error`, `already_cancelled_error`, `cancel_failed_error`, `cancelled_schedule_error` | `{id}` |

### Tool actions

| Action | Description |
|--------|-------------|
| `create` | Create a schedule with a 5-field cron, a payload (`command` or `agent`), optional `label` and `channel`. |
| `cancel` | Remove a schedule by `id`; it never fires again. |
| `run_now` | Execute a schedule's payload immediately through the normal path; the next cron occurrence is unchanged. |
| `list` | List this agent's active schedules sorted by next run: ID, local next run (weekday, date, time, zone), cron, destination, payload summary (first 40 characters) and last status. |

The tool schema includes all actions and fields from the start; `list`,
`channel`, and the `agent` payload type (with `instruction`/`agent` fields)
are all functional.

### Named-channel destination (FR9–FR11)

`create` with `channel` resolves the name to one text channel of the
**origin's own platform** (Discord: exact, case-insensitive, inside the
origin guild; threads never match). The destination is the resolved
channel; omitting `channel` targets the channel the request came from.
Zero matches, multiple matches, or a name prefixed with the other
platform (`zulip#general` from Discord) return a tool error and store
nothing — cross-platform schedules are refused outright, as with reminders.

### Missed runs at startup (FR30)

Schedules do not fire while the process is down. On start, a schedule
whose `next_run_at` is in the past runs once for the most recent missed
occurrence — marked late in the log — and then advances to the next cron
occurrence after now; never more than one catch-up run per schedule per
start. A schedule created with `on_miss: skip` (a store-level setting;
rows default to `run_late`) advances past now without firing.

### Command payload

Runs a shell command with captured stdout/stderr to a log file under
`~/.sr2/logs/schedules/<agent>/<YYYY-MM-DD>/`. Exit 0 posts nothing.
Non-zero exit or timeout posts one `⚠️` line to the destination channel
with the first stderr line (capped at 200 characters) or the timeout
note, formatted via `texts.failure_notice_format`. The schedule stays
active. A schedule file with `on_failure: silent` records the failure
and logs a WARNING but posts nothing; the engine-level `on_failure`
default applies when the file has no key. Repeated failures with the
same error line within `failure_notice_cooldown_seconds` are
suppressed (a changed reason posts immediately).

### Agent payload

Runs a headless dispatch turn via `spctr dispatch --agent <name>
--prompt-file <tmp> --timeout <agent_timeout_seconds> --out <tmp>` with
the stored instruction. The engine reads the JSON envelope and posts the
result to the destination channel.

- **Status `done`:** posts the envelope's `message` field verbatim, split
  into chunks of at most 2000 characters (breaking at the last newline at
  or before the limit). An empty message posts nothing. The optional
  `post_from: "<text>"` frontmatter key instead posts from the first line
  that starts with `<text>`; the cut happens before the 2000-character
  split. If no line starts with it, the whole message is posted and one
  warning names the schedule. An absent or empty `post_from` leaves the
  message unchanged. The value must be a string.
- **Any other status** (`failed`, `needs-input`, `escalation`, `timeout`,
  `error`): posts one `⚠️` line naming the status, formatted via
  `texts.failure_notice_format`. The schedule stays active. The
  `on_failure` policy and cooldown apply as for command payloads.

The `agent` field defaults to the creating agent. The `instruction` field is required. Prompt and envelope are logged under `~/.sr2/logs/schedules/<agent>/<YYYY-MM-DD>/`.

### Platform scoping

Same pattern as reminders (spc-176): each interface runs its own engine,
and each engine's due selection, claim, and recovery only touch rows
created on its platform.

---

## Hooks

Top-level `hooks` maps a lifecycle event name to an ordered list of hook
entries (spc-1180, spec `autohooks`). Each entry runs a shell command when
the event fires; the chain for one event runs sequentially in config order.
Default is empty: with no hooks configured no subprocess is spawned anywhere.

```yaml
hooks:
  SessionStart:
    - command: gmap hook SessionStart
  UserPromptSubmit:
    - command: gmap hook UserPromptSubmit
  Stop:
    - command: gmap hook Stop
      interfaces: [zulip]   # optional: run only on these interfaces
  BrokenToolCall:
    - command: gmap hook BrokenToolCall
```

### Event keys

Only the five names in `hooks.EVENTS` are accepted as mapping keys; any
other key fails config load with an error naming the offending key.

| Event | Emitted | Fires when |
|---|---|---|
| `SessionStart` | yes | A session is created (`Runtime.new_session`) |
| `UserPromptSubmit` | yes | At the top of `Session.stream_message`, before the turn runs |
| `Stop` | yes | At the `turn.complete` point of a turn |
| `BrokenToolCall` | yes | Once at the end of a turn with a broken call or stray tag; recovered is false when the turn raised `BrokenToolCallError` |
| `AskUserQuestion` | no — reserved | Never emitted in this increment; accepted as a key only |

### Hook entry fields

| Field | Type | Default | Behavior |
|---|---|---|---|
| `command` | `str` | required | Shell command run for the event. It receives the event payload as JSON on stdin. |
| `interfaces` | `list[str]` | `null` | Interface-name filter. When set, the entry runs only for sessions whose interface is in the list; when omitted/null, it runs on every interface. |

The payload is Claude-compatible:
`{"session_id": "<frame_id>", "hook_event_name": "<Event>", "interface": "<interface name or null>"}`.
`UserPromptSubmit` additionally carries `"input": <the turn's input text>`.
`Stop` additionally carries `"background_tasks": []` (shape-only until real
background tasks exist) and `"last_assistant_message": <final assistant text
or null>`.

`BrokenToolCall` carries `session_id`, `hook_event_name`, `interface`,
`agent`, `model`, `group`, `tool_name`, `recovered`, and `observed` (a
one-line sentence built from those fields). It never contains text from the
broken reply or stray tag. Without a configured command, spctr writes only
the observation log line.

### Fire-and-forget semantics

Hooks are fire-and-forget: the turn never waits for the chain, never blocks,
and is never affected by it. A hook that exits non-zero, times out or cannot
be spawned is logged (logger `spctr.hooks`) and neither the turn, the
session, nor later entries in the chain are affected — hook failures never
raise. Each entry has a fixed 10 s timeout (`HOOK_TIMEOUT_S`), not
configurable in increment 1. Hook output is never fed back into the
conversation: a hook cannot block, rewrite or inject anything. For
`BrokenToolCall` only, `Runtime.aclose` waits for pending chains before the
process exits, bounded by the same 10 s per-entry timeout.

---

## Live reload

A long-running interface re-reads the **whole resolved config on every inbound
message or native slash interaction**, so most edits apply to the next event
with no process restart.
This is on for the Discord and Zulip interfaces (Zulip re-reads once per
inbound event batch; see
[Config reload (Zulip)](#config-reload-zulip)).
Short-lived interfaces (`single_shot`,
`tui`) resolve their config once at startup and never reload.

The re-read runs the full 4-tier merge, so an edit to *any* tier is picked up —
not just the agent file.

### What applies immediately

| Config | Effect on the next message |
|--------|----------------------------|
| `models.default.model` | Subsequent calls use the new model |
| `models.default.base_url` | Subsequent calls hit the new endpoint |
| `models.default.api_key` | Subsequent calls use the new key |
| `models.default.params` | New sampling params take effect |
| `models.default.call_timeout_seconds`, `models.default.stall_timeout_seconds` | New guard limits apply to the next call; a call in flight keeps its own |
| `models.default.context_limit`, `models.default.context_safety_ratio` | The rebuilt callable guards the next call with the new limit |
| `models.default.stream_retries`, `models.default.stream_retry_backoff_seconds` | New retry settings apply to the next streamed call |
| `pipeline.*` | Each conversation rebuilds its SR2 on its next turn |
| `agent.tools` | Tools added, removed, or reconfigured |
| `agent.permissions` | New rules for every open session. A reply in progress uses them from its next tool call |
| `agent.skills`, `agent.skills_dirs` | Skill registry rebuilt. Also rebuilt when the skill *files* inside `agent.skills_dirs` change on disk — adding, editing, or removing a skill needs no config edit at all; it is picked up on the next message (spc-110). |
| `agent.tool_result_max_bytes` | New truncation limit |
| `agent.tool_limit_notice` | New notice text when the tool loop reaches its iteration limit |
| `agent.image_read` | Image tool registration and transformer limits; a vision-model switch also rebuilds sessions on their next turn |
| `discord.*` except `token` | Channel filters, threading, streaming, embeds |
| `zulip.channels`, `zulip.users`, `zulip.mention_only`, `zulip.topic_owner_routing`, `zulip.channel_areas` | Which channels and users are admitted, whether a new topic needs a mention, whether one owner bot answers per topic, and the area each channel routes to, from the next message |

The `skills_dirs` file watch is best effort: if a configured directory or skill
file cannot be read during a rescan (mid-edit save, permissions), the previous
skill registry stays in force, at most one warning is logged per distinct
failure, and the next successful scan rebuilds and logs recovery. A failed
signature seed at startup logs its warning as plain text (`signature seeding
failed at startup`) rather than the `Type: message` form used for mid-run
rescan failures; either way the effect is the same — the first message that
rebuilds re-seeds it.

### What needs a restart

These are wired into a live connection, subprocess or identity at startup, and
a reload has no way to rebuild them. The file value is **ignored** and the
value the process started with stays in force.

| Config | Why |
|--------|-----|
| `agent.name` | Frame ids derive from it; changing it orphans open conversations |
| `agent.mcp_servers` | Each server owns a connected transport; `stdio` owns a subprocess |
| `memory_store_dsn` | Backs a connection opened once at startup |
| `provenance_store_path` | Backs a connection opened once at startup |
| `pipeline.provenance_busy_timeout_ms` | The pragma is set on the store's connection at startup; no reconnect API exists |
| `discord.token` | The gateway session was opened with it |
| `zulip.zuliprc`, `zulip.api_url` | The transport, registered event queue and Session identities were built from them |
| `zulip.idle_ttl`, `zulip.wake_anchor`, `zulip.wake_catch_up_limit` | The idle timer and the wake fetch are armed from the startup-pinned block before any config reload |

A change to one of these logs a warning **once** — not per message — then keeps
the startup value:

```
spctr config: 'agent.mcp_servers' changed on disk but cannot be applied
without a restart — keeping the value the process started with.
```

If an edit seems to be ignored and you see no warning repeating in the log,
check for that single line: it is the tell that you edited a pinned field.
Restart the process to apply it:

```bash
systemctl --user restart sr2-discord@<agent>
```

### Guarantees

- **A bad config cannot take the process down.** A file that is missing,
  malformed, fails validation, or is caught mid-save leaves the last known-good
  config in force. The error is logged once (repeats suppressed, so a broken
  file does not flood the log with a line per message). Fix the file and the
  next message picks it up, logging `reload recovered`.
- **No message is handled against a half-applied edit.** A reload swaps in a
  whole new config object rather than mutating fields.
- **Reads are not frozen for the duration of a reply.** If a second message
  lands while a reply is still streaming, its reload is visible to the reply in
  progress from that point on.
- **An endpoint fix reaches conversations that are already open.** Sessions
  hold a stable LLM handle whose target is swapped underneath them, so you do
  not have to start a new conversation for a corrected `base_url` to take
  effect.
- **Pipeline changes apply on the next turn.** With restoration enabled, the rebuilt SR2 loads the conversation from the Runtime’s provenance store. An answer already streaming can finish uninterrupted.
- **A tool that fails to construct costs you that tool, not the bot.** On
  reload the failure is logged and the previous registration (if any) stays.
  At *startup* the same failure is fatal — a config that cannot build should
  not come up pretending it works.

### Cost

Steady state is one config re-read plus an equality check, synchronously on the
interface's event loop, once per message. Measured at **~6 ms/message** against
a real agent file with an `extends:` chain (`~/.sr2/agents/miranda.yaml`,
2 MCP servers, 8 tools). Since spc-110 each message additionally stats every
skill file in every configured `agent.skills_dirs` entry (one stat per flat
`<dir>/<name>.md` and per bundled `<dir>/<name>/SKILL.md`) to watch for on-disk
skill edits; the measured figure predates that rescan, whose cost scales with
the number of skill files and is small next to the config read.

Rebuild work — tools, skills, the LLM handle, SR2 instances — is gated on an
observed change (config or, for skills, the `skills_dirs` file signature), so a
reload that finds nothing new costs the re-read, the skill-file stats, and the
compares, nothing more. That cost is paid per inbound message, so it scales with
traffic, not with config size.

### Implementation

| Piece | Where |
|-------|-------|
| Reload machinery, pinned fields | `spctr/config_source.py` |
| Swappable LLM handle | `spctr/live_llm.py` |
| Applying a reload to a live process | `Runtime.apply_config` |
| Per-conversation adoption, SR2 rebuild | `Session.apply_config` |
| Discord wiring (one read serves both halves) | `interfaces/discord/config_source.py` |

---

## CLI flags

| Flag | Description |
|------|-------------|
| `<config>` | Positional: path to config file (tier 4) |
| `--interface <name>` | Interface to use: `tui`, `single_shot`, `discord` |
| `--plugin <name>` | Deprecated alias for `--interface` |
| `--prompt <text>` | Prompt text for single-shot mode |
| `--trace` | Print compiled context to stderr before LLM call |
| `--agent <name>` | Resolve agent config by name |
| `--dry-run` | Show merged config without running |
| `--show-provenance` | Show config source for each key (with `--dry-run`) |
