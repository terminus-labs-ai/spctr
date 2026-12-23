"""CLI entry point for spctr.

Usage:
    spctr config.yaml "What is the weather?" --interface single_shot
    spctr config.yaml --interface tui
    spctr config show [--no-provenance] [--sr2-home PATH]

Note: positional arguments (config, prompt) must appear contiguously before
options.  The prompt positional is consumed only by single_shot mode.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import logging
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOG", "ERROR")

from sr2.pipeline.tracing import CollectingTracer, render_compiled_request, render_trace
from spctr.agent import Agent
from spctr.config import SpctrConfig
from spctr.config import load_resolved_config as _resolve_merged_config
from spctr.config import resolve_sr2_home
from spctr.config_source import SpctrConfigSource
from spctr.interfaces.discord.config import DiscordConfig
from spctr.interfaces.discord.config_source import (
    DiscordConfigSource,
    DiscordConfigView,
)

logger = logging.getLogger(__name__)

_DEFAULT_LOG_FILE = Path.home() / ".spctr" / "spctr.log"


def _parse_config_show_args(argv: list[str]) -> argparse.Namespace:
    """Parse arguments for 'spctr config show' subcommand."""
    parser = argparse.ArgumentParser(
        prog="spctr config show",
        description="Show the resolved configuration with provenance annotations.",
        add_help=True,
    )
    parser.add_argument(
        "--no-provenance",
        action="store_true",
        default=False,
        help="Output plain YAML without source annotations",
    )
    parser.add_argument(
        "--sr2-home",
        type=str,
        default=None,
        help="Override SR2_HOME directory",
    )
    parser.add_argument(
        "config_file",
        nargs="?",
        default=None,
        help="Optional positional config file (merged at tier 4, highest priority)",
    )
    return parser.parse_args(argv)


def _run_config_show(argv: list[str]) -> int:
    """Execute the 'config show' dry-run command. Returns exit code (0 or 1).

    Uses SpctrConfig (pydantic) as the single validation source of truth,
    matching the real startup path in resolve_config().
    """
    from spctr.config import (
        format_dry_run,
        load_config_with_provenance,
        load_resolved_config_with_provenance,
    )
    from pydantic import ValidationError

    args = _parse_config_show_args(argv)

    env = dict(os.environ)
    if args.sr2_home:
        env["SR2_HOME"] = args.sr2_home

    try:
        if args.config_file:
            config, provenance = load_resolved_config_with_provenance(
                args.config_file, cwd=Path.cwd(), env=env
            )
        else:
            config, provenance = load_config_with_provenance(cwd=Path.cwd(), env=env)
    except Exception as exc:
        print(f"# Error loading config: {exc}", file=sys.stdout)
        return 1

    # Validate through the same path as real startup: build SpctrConfig.
    # This ensures dry-run and startup agree on validity.
    errors: list[str] = []
    try:
        SpctrConfig(**config)
    except ValidationError as exc:
        errors = [f"{err['loc'][0] if err['loc'] else '?'}: {err['msg']}" for err in exc.errors()]

    output = format_dry_run(
        config=config,
        provenance=provenance,
        errors=errors,
        show_provenance=not args.no_provenance,
    )
    print(output, end="")

    return 1 if errors else 0


def resolve_agent_config_path(
    agent_name: str,
    agents_dir: Path | None = None,
) -> Path:
    """Resolve an agent name to its config YAML path.

    ``--agent edi`` → ``<agents_dir>/edi.yaml``

    Args:
        agent_name: Short agent name (e.g. "edi", "liara").
        agents_dir: Directory containing agent YAML files. Defaults to
            ``$SR2_HOME/agents/`` (``~/.sr2/agents/`` when SR2_HOME is unset).

    Returns:
        Absolute resolved Path to the agent's YAML config file.

    Raises:
        FileNotFoundError: If the resolved YAML file does not exist.
    """
    if agents_dir is None:
        agents_dir = resolve_sr2_home() / "agents"
    else:
        agents_dir = Path(agents_dir).expanduser().resolve()

    config_path = agents_dir / f"{agent_name}.yaml"
    return config_path.resolve()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="spctr",
        description="SR2 spctr — full agent runtime powered by SR2",
        epilog=(
            "Examples:\n"
            "  spctr config.yaml 'What is the weather?' --interface single_shot\n"
            "  spctr config.yaml --interface tui\n"
            "  spctr config.yaml 'Hello' --trace\n"
            "\n"
            "Note: positional arguments (config, prompt) must appear before\n"
            "options.  The prompt positional is consumed only by single_shot mode.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Path to YAML config file (optional when --agent is set)",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default=None,
        help="Agent name shorthand — resolves to <agents_dir>/<name>.yaml. "
             "Agents dir defaults to ~/.sr2/agents/ (override with --agents-dir).",
    )
    parser.add_argument(
        "--agents-dir",
        type=str,
        default=None,
        help="Directory containing agent YAML files "
             "(default: $SR2_HOME/agents/, or ~/.sr2/agents/)",
    )
    parser.add_argument(
        "--interface",
        type=str,
        default="repl",
        help="Interface to run: repl, single_shot, tui (default: repl)",
    )

    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Override session ID",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--log-file",
        default=str(_DEFAULT_LOG_FILE),
        help=f"Log file path (default: {_DEFAULT_LOG_FILE})",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Prompt text (for single_shot mode)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        default=False,
        help="Print pipeline firing timeline after reply",
    )
    parser.add_argument(
        "--idle-ttl",
        type=float,
        default=None,
        help="Zulip interface only: exit 0 after this many seconds with no "
             "admitted inbound message and no running turn (a due schedule "
             "counts as activity). Absent or 0 keeps today's behaviour "
             "(poll until stopped).",
    )
    parser.add_argument(
        "--wake-anchor",
        type=str,
        default=None,
        help="Zulip interface only: after registering the queue, fetch this "
             "message id and every newer message in the admitted streams and "
             "run them through admission in id order (dropping live "
             "duplicates of processed ids). 'schedule-<stamp>' fetches "
             "nothing; the schedule engine's own catch-up runs as today.",
    )
    args = parser.parse_args(argv)
    _reject_interleaved_positionals(parser, argv)
    return args


def _reject_interleaved_positionals(
    parser: argparse.ArgumentParser, argv: list[str] | None
) -> None:
    """Reject an option that split the config/prompt positional block.

    Docs contract: positional arguments (config, prompt) must appear before
    options.  Since Python 3.12.5 argparse's greedy ``nargs="*"`` prompt
    accepts the broken ``config --opt value prompt`` form that older
    argparse rejected, so after ``parse_args`` succeeds the guard re-scans
    argv.  An option token that consumed a value is a split only when
    positionals exist on *both* sides of it: trailing option blocks after
    ``config prompt`` (and the positional-less ``--agent edi --interface
    discord`` service form) stay valid, while a positional reached past an
    option-with-value (or after a bare flag that itself sat between
    positionals) is the broken form, reported through ``parser.error`` so
    the exit code stays argparse's own 2.
    """
    tokens = list(argv) if argv is not None else sys.argv[1:]
    split = (
        "positional arguments (config, prompt) must appear before options "
        "and contiguously at the front of the command line"
    )

    def is_option(token: str) -> bool:
        return len(token) > 1 and token.startswith("-")

    # Leading positional block: the contiguous positionals before the first
    # option (possibly empty — the --agent service form has none).
    front_end = 0
    while front_end < len(tokens) and not is_option(tokens[front_end]):
        front_end += 1
    # Walk the option section.  A token is a *positional* when it does not
    # start with "-" and was not consumed as an option value.
    saw_value_option = False
    positionals_after_options: list[int] = []
    i = front_end
    while i < len(tokens):
        token = tokens[i]
        if is_option(token):
            if token == "--":
                # Everything after "--" is positional.
                positionals_after_options.extend(range(i + 1, len(tokens)))
                break
            if "=" not in token and _option_takes_value(parser, token):
                saw_value_option = True
                i += 2
                continue
            # A bare flag splits the positionals when positionals sit on
            # both sides of it (config --flag prompt); it never retroactively
            # splits a positional block that ended before the options began.
            saw_value_option = saw_value_option or (
                front_end > 0
                and i + 1 < len(tokens)
                and not is_option(tokens[i + 1])
            )
            i += 1
            continue
        positionals_after_options.append(i)
        i += 1
    if saw_value_option and front_end > 0 and positionals_after_options:
        parser.error(split)


def _option_takes_value(
    parser: argparse.ArgumentParser, token: str
) -> bool:
    """Whether this option token consumes the next argv token as its value.

    Flags (``nargs == 0``, e.g. ``--trace``) consume nothing; ``--opt=value``
    carries its value in the same token.  Abbreviations are resolved against
    the parser's option strings so a prefixed long option (``--sess`` for
    ``--session-id``) is classified by the option it abbreviates; an unknown
    token is assumed to take a value (argparse rejects it either way).
    """
    action = parser._option_string_actions.get(token)
    if action is None:
        matches = [
            option
            for option in parser._option_string_actions
            if option.startswith(token)
        ]
        return len(matches) != 1 or parser._option_string_actions[matches[0]].nargs != 0
    return action.nargs != 0


def _load_interface(interface_name: str, **kwargs: Any) -> Any:
    """Load an interface class by name.

    ``zulip`` is config-selectable (spc-992): with ``mode: direct`` in the
    zulip block the front door resolves to the DM-only variant. Callers
    that build the interface config themselves (tests, embedders) pass it
    through ``kwargs["config"]``; the run path resolves it below from the
    loaded config instead.
    """
    known_interfaces = {
        "single_shot": "spctr.interfaces.single_shot.SingleShotInterface",
        "repl": "spctr.interfaces.repl.REPLInterface",
        "tui": "spctr.interfaces.tui.TUIInterface",
        "discord": "spctr.interfaces.discord.interface.DiscordInterface",
        "zulip": "spctr.interfaces.zulip.interface.ZulipInterface",
    }
    if interface_name == "zulip":
        config = kwargs.get("config")
        if config is not None and getattr(config, "mode", None) == "direct":
            known_interfaces = {
                **known_interfaces,
                "zulip": "spctr.interfaces.zulip.direct.ZulipDMInterface",
            }

    class_path = known_interfaces.get(interface_name, interface_name)
    module_path, class_name = class_path.rsplit(".", 1)
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    # Return the CLASS (not an instance): instantiation happens in run_async()
    # after agent initialization.  Callers that historically relied on getting
    # an instance back should instantiate explicitly.
    return cls



def _configure_logging(level: str, log_file: str) -> None:
    os.environ.setdefault("LITELLM_LOG", "WARNING")

    import litellm
    litellm.suppress_debug_info = True
    # LiteLLM drops cached clients after an hour without closing them; on the
    # aiohttp transport each one logs "Unclosed client session" at GC.
    litellm.disable_aiohttp_transport = True

    numeric = getattr(logging, level)
    file_path = Path(log_file)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(file_path)
    file_handler.setLevel(numeric)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    logging.basicConfig(level=numeric, handlers=[file_handler, console_handler], force=True)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)


def resolve_config(
    positional_path: str | Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> SpctrConfig:
    """Resolve the unified 4-tier config and build a SpctrConfig.

    Thin typed wrapper over ``config.load_resolved_config`` (which owns the
    merge logic and is exercised by the resolution test suite): merges
    $SR2_HOME/config.yaml, $SR2_HOME/spctr.yaml, <cwd>/.spctr.yaml, then
    the extends-resolved positional file (tier 4, highest priority), and
    validates the result into a SpctrConfig.
    """
    merged = _resolve_merged_config(positional_path, cwd=cwd, env=env)
    config = SpctrConfig(**merged)
    return _apply_active_model_pointer(config, env)


_ACTIVE_MODEL_ENV = "SR2_ACTIVE_MODEL_FILE"


def _apply_active_model_pointer(
    config: SpctrConfig, env: dict[str, str] | None
) -> SpctrConfig:
    """Overlay ``active_model`` from the writable pointer file, if configured.

    The pointer file (path in ``$SR2_ACTIVE_MODEL_FILE``) holds a single
    model name. It is the one writable surface ``/model`` touches, kept
    separate from the read-only ``config.yaml`` so a Discord user running
    ``code_exec`` cannot rewrite tool ``class_path`` entries (that mount is
    ``:ro`` on purpose). An absent file, empty file, or unknown model name
    leaves the config's own ``active_model`` untouched.
    """
    source = env if env is not None else dict(os.environ)
    pointer_path = source.get(_ACTIVE_MODEL_ENV)
    if not pointer_path:
        return config
    try:
        name = Path(pointer_path).read_text().strip()
    except OSError:
        return config
    if not name:
        return config
    if name not in config.models:
        logger.warning(
            "active_model pointer names %r, not in models %s — ignoring, "
            "keeping active_model=%r.",
            name, sorted(config.models), config.active_model,
        )
        return config
    return config.model_copy(update={"active_model": name})


def build_spctr_config_source(
    config_path: str | Path,
    cwd: Path,
    initial: SpctrConfig,
) -> SpctrConfigSource:
    """Build the live whole-config source for a long-running interface.

    The loader re-runs the same 4-tier resolution as startup, so an edit to
    any tier — not only the agent file — is picked up on the next message.
    ``cwd`` is captured once so the project tier stays the one the process
    started in.

    The whole SpctrConfig is kept, not just the interface's slice of it: the
    resolution already builds it, and models, endpoints, pipeline and tools are
    exactly the fields an operator most needs to fix without a restart.
    """
    def _load() -> SpctrConfig:
        return resolve_config(config_path, cwd=cwd, env=dict(os.environ))

    return SpctrConfigSource(loader=_load, initial=initial)


def build_discord_config_source(
    config_path: str | Path,
    cwd: Path,
    initial: DiscordConfig | None = None,
) -> DiscordConfigSource:
    """Build a live source for the Discord slice of the config alone.

    Kept for callers that only drive the bot's own settings. The running bot
    uses ``build_spctr_config_source`` instead, so one reload per message
    serves both the interface and the agent.
    """
    def _load() -> DiscordConfig:
        resolved = resolve_config(config_path, cwd=cwd, env=dict(os.environ))
        return resolved.discord or DiscordConfig()

    return DiscordConfigSource(loader=_load, initial=initial)


async def run_async(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _configure_logging(args.log_level, args.log_file)

    # Resolve the effective config path: --agent shorthand overrides positional arg.
    if args.agent:
        config_path = resolve_agent_config_path(
            args.agent, agents_dir=Path(args.agents_dir) if args.agents_dir else None
        )
    elif args.config:
        config_path = args.config
    else:
        print("Error: either --agent or a positional config path is required.", file=sys.stderr)
        sys.exit(2)

    logger.info("SR2 spctr starting")

    config = resolve_config(
        config_path, cwd=Path.cwd(), env=dict(os.environ)
    )
    logger.info(
        "Agent: %s | model: %s",
        config.agent.name,
        config.active_model_config.model,
    )

    tracer = CollectingTracer() if args.trace else None

    if tracer is not None:
        agent = Agent(
            config=config,
            session_id=args.session_id,
            tracer=tracer,
        )
    else:
        agent = Agent(
            config=config,
            session_id=args.session_id,
        )

    interface_name = args.interface

    interface_kwargs: dict[str, Any] = {}
    if interface_name == "single_shot" and args.prompt:
        interface_kwargs["prompt"] = " ".join(args.prompt)
    if interface_name == "discord":
        # Config source, not a config object: the Discord bot re-reads the
        # whole config on every message so edits — including the model and its
        # endpoint — do not need a restart.
        interface_kwargs["config_source"] = DiscordConfigView(
            build_spctr_config_source(config_path, Path.cwd(), config)
        )
    if interface_name == "zulip":
        # A missing block fails startup explicitly rather than starting a bot
        # with no routing at all. The pinned block keeps the transport, the
        # registered queue and the Session identities frozen, while the raw
        # whole-config source below lets the adapter re-read routing and
        # allowlist edits — and the agent's own models/endpoints — on every
        # inbound message (ZulipInterface wraps it in a ZulipConfigView
        # itself).
        if config.zulip is None:
            raise ValueError(
                "Zulip interface selected but no `zulip` config block is "
                "present."
            )
        interface_kwargs["config"] = config.zulip
        # spc-1136 (FR35/FR36): the ephemeral chat instance's two flags
        # ride the startup block — Harbinger renders them on the unit's
        # Exec line, no YAML key is required (and a YAML value is never
        # silently overridden: an unset flag leaves the block untouched).
        if args.idle_ttl is not None or args.wake_anchor is not None:
            overrides: dict[str, Any] = {}
            if args.idle_ttl is not None:
                overrides["idle_ttl"] = args.idle_ttl
            if args.wake_anchor is not None:
                overrides["wake_anchor"] = args.wake_anchor
            interface_kwargs["config"] = config.zulip.model_copy(
                update=overrides
            )
        interface_kwargs["config_source"] = build_spctr_config_source(
            config_path, Path.cwd(), config
        )

    await agent.initialize()

    try:
        # _load_interface resolves the class; the per-interface kwargs built
        # above (discord's config_source, single_shot's prompt) MUST be passed
        # to the constructor here. Instantiating argless silently drops them —
        # for discord that means an empty-token config and a hard startup crash
        # (regression from f49b853, which split resolve/instantiate but left
        # this call argless).
        interface_cls = _load_interface(
            interface_name,
            # spc-992: the zulip front door is config-selectable, and the
            # block it selects on is the one built into interface_kwargs
            # above — passed here so resolution and instantiation read the
            # same object.
            **interface_kwargs,
        )
        interface = interface_cls(**interface_kwargs)

        await interface.start(agent)
        await interface.run(agent)
        await interface.stop()
    finally:
        await agent.aclose()

    if tracer is not None:
        print(render_trace(tracer.get_trace()))
        if tracer.compiled_request is not None:
            print(render_compiled_request(tracer.compiled_request))

    logger.info("SR2 spctr shutdown")


def _parse_migrate_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="spctr migrate-conversations",
        description=(
            "spctr-47 (FR 19): copy each per-agent Zulip archive session to "
            "the shared agent-agnostic frame id so existing topics keep "
            "their history. Refuses topics held by more than one agent "
            "(spctr-51). Detection always runs before any copy."
        ),
    )
    parser.add_argument(
        "config",
        nargs="?",
        help="Agent/tier-4 config file used to resolve the provenance DB path",
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default=None,
        help="Provenance SQLite path (overrides config resolution)",
    )
    parser.add_argument(
        "--agent",
        dest="agents",
        action="append",
        default=[],
        help="Agent name whose legacy ids are remapped (repeatable); "
        "$SR2_HOME/agents/*.yaml stems are always included",
    )
    return parser.parse_args(argv)


def _known_agent_names(explicit: list[str]) -> set[str]:
    """Known agent names: --agent flags plus $SR2_HOME/agents/*.yaml stems."""
    names = set(explicit)
    agents_dir = Path(os.environ.get("SR2_HOME", "~/.sr2")).expanduser() / "agents"
    if agents_dir.is_dir():
        names.update(path.stem for path in agents_dir.glob("*.yaml"))
    return names


def _run_migrate_conversations(argv: list[str]) -> int:
    args = _parse_migrate_args(argv)
    db_path = args.db_path
    busy_timeout_ms = 5000
    if db_path is None:
        try:
            config = resolve_config(args.config or "")
        except Exception as exc:
            print(f"migrate-conversations: cannot resolve config: {exc}", file=sys.stderr)
            return 2
        from spctr.runtime import Runtime

        db_path = Runtime._resolve_provenance_path(config)
        # sr2-198: config-resolved migrations use the configured busy
        # timeout; an explicit --db invocation keeps the 5000 ms default.
        busy_timeout_ms = config.pipeline.provenance_busy_timeout_ms
        if db_path is None:
            print(
                "migrate-conversations: in-memory store (provenance_store_path: \"\") "
                "— nothing persisted to migrate.",
                file=sys.stderr,
            )
            return 2
    agent_names = _known_agent_names(args.agents)
    return asyncio.run(
        _migrate_conversations(db_path, agent_names, busy_timeout_ms)
    )


async def _migrate_conversations(
    db_path: str, agent_names: set[str], busy_timeout_ms: int = 5000
) -> int:
    from sr2.pipeline.provenance import TURN_ARCHIVE_LAYER
    from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore
    from spctr.interfaces.zulip.interface import agent_agnostic_frame_id

    store = SQLiteProvenanceStore(
        db_path=db_path, busy_timeout_ms=busy_timeout_ms
    )
    await store.connect()
    try:
        sessions = await store.list_sessions(TURN_ARCHIVE_LAYER, limit=1_000_000)
        # Detection pass BEFORE any copy (spctr-51): group the legacy
        # sources per migration target so several agents' archives for one
        # topic are named instead of silently dropping all but the first.
        sources_by_target: dict[str, set[str]] = {}
        for summary in sessions:
            target = agent_agnostic_frame_id(summary.session_id, agent_names)
            if target is None:
                continue
            sources_by_target.setdefault(target, set()).add(summary.session_id)
        conflicted = {
            target: sources
            for target, sources in sources_by_target.items()
            if len(sources) >= 2
        }
        if conflicted:
            # Refuse the whole run: one named warning per conflicted
            # target, sorted for byte-identical output across runs,
            # nothing copied, originals untouched.
            for target in sorted(conflicted):
                sources = ",".join(sorted(conflicted[target]))
                print(
                    "migrate-conversations: WARNING multiple_legacy_sources "
                    f"target={target} sources={sources}"
                )
            return 1
        migrated = 0
        for summary in sessions:
            target = agent_agnostic_frame_id(summary.session_id, agent_names)
            if target is None:
                continue
            copied = await store.copy_session(summary.session_id, target)
            print(f"{summary.session_id} -> {target}: {copied} entries copied")
            migrated += 1
        print(f"migrate-conversations: {migrated} session(s) migrated")
        return 0
    finally:
        await store.close()


def main(argv: list[str] | None = None) -> None:
    """Entry point. Dispatches 'config show' and 'dispatch' before agent startup."""
    args = argv if argv is not None else sys.argv[1:]

    # Dispatch 'config show' subcommand before agent startup
    if len(args) >= 2 and args[0] == "config" and args[1] == "show":
        exit_code = _run_config_show(args[2:])
        sys.exit(exit_code)

    # spctr-47: one-shot store migration for shared-conversation frame ids.
    if len(args) >= 1 and args[0] == "migrate-conversations":
        sys.exit(_run_migrate_conversations(args[1:]))

    # Self-scoping: re-exec under a memory-capped systemd scope when not
    # already inside one. Skips for services, gmap/workflow wrappers, and
    # when systemd-run is unavailable.
    from spctr.scoping import maybe_enter_scope
    maybe_enter_scope(args)

    # Dispatch the headless 'dispatch' subcommand (own argv surface; the
    # lazy import avoids a cli <-> dispatch import cycle).
    if len(args) >= 1 and args[0] == "dispatch":
        from spctr.dispatch import run_dispatch
        code = run_dispatch(args[1:])
        # run_dispatch has written and closed the envelope by the time it
        # returns — the caller's contract is satisfied. A leftover non-daemon
        # thread (e.g. from a timed-out tool call or half-closed MCP transport)
        # must not block interpreter shutdown afterwards: sys.exit() would join
        # it and hang the process forever with a valid envelope already on disk
        # (spc-1112). Same pattern as the fatal-error path below: flush the
        # streams, flush logging, exit without the thread joins.
        sys.stdout.flush()
        sys.stderr.flush()
        logging.shutdown()
        os._exit(code)

    try:
        asyncio.run(run_async(argv))
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 — fatal startup failure (obsidian-c573)
        # A fatal error escaping the async run must terminate with a nonzero
        # status even if a leftover non-daemon thread (e.g. a half-opened MCP
        # transport) would block interpreter shutdown — that hang kept the
        # unit "active" for 8h while systemd Restart=always never fired.
        # os._exit skips the thread joins; flush logging first so the failure
        # record reaches the log file/stderr.
        logger.exception("Fatal error: %s", exc)
        logging.shutdown()
        os._exit(1)


if __name__ == "__main__":
    main()
