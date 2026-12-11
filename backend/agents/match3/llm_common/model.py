"""Version-neutral CLI model adapter for tool-assisted LLM strategy agents.

Runs the authenticated Claude CLI non-interactively (``claude -p --output-format
json``) or the Codex CLI to obtain one decision. Read-only by construction:

  * the subprocess runs in an isolated temporary working directory, so it has no
    CLAUDE.md context and cannot touch this repository;
  * MCP is disabled (``--strict-mcp-config`` with no config);
  * the ENTIRE built-in tool surface is disabled with an empty allowlist
    (``--tools ''``) rather than a mere denylist, so no file/shell/web/agent
    tool can run even if new tools are added to the CLI. The runtime player can
    only return text, never touch the filesystem or use tools outside an agent's
    approved Python tool API.

The model only returns text. Defaults target fast evaluation (Haiku) and LOW
reasoning effort, selected through the CLI's own ``--effort low`` flag rather
than only asking for it in the prompt. Opus / higher effort are selectable for
development but callers should not launch expensive game batches with them
silently. Timings are recorded. Failures raise ``ModelError`` with a clear,
recoverable message instead of advancing the game.
"""
import json
import subprocess
import tempfile
import time

DEFAULT_MODEL = 'claude-haiku-4-5-20251001'
DEFAULT_EFFORT = 'low'
EFFORT_LEVELS = ('low', 'medium', 'high', 'xhigh', 'max')


class ModelError(RuntimeError):
    """Recoverable model/transport failure. The game is never advanced on this."""


class ClaudeModel:
    def __init__(self, model=DEFAULT_MODEL, timeout=60, runner=None, effort=DEFAULT_EFFORT):
        if not isinstance(model, str) or not model:
            raise ValueError('Model name must be a non-empty string.')
        if not isinstance(timeout, int) or timeout < 1:
            raise ValueError('Timeout must be a positive integer (seconds).')
        if effort not in EFFORT_LEVELS:
            raise ValueError(f'Effort must be one of {EFFORT_LEVELS}.')
        self.model = model
        self.timeout = timeout
        self.effort = effort
        # Injectable for tests; defaults to the real subprocess runner.
        self._runner = runner or self._run_cli

    def config(self):
        return {'adapter': 'claude-cli', 'model': self.model, 'timeoutSeconds': self.timeout,
                'effort': self.effort}

    def _build_command(self):
        """The exact CLI invocation. Empty tool allowlist + no MCP = text only.

        Reasoning effort is set with the CLI's ``--effort`` flag so evaluation
        actually runs at low effort, not merely at the prompt's request.
        """
        return ['claude', '-p', '--output-format', 'json', '--model', self.model,
                '--effort', self.effort, '--strict-mcp-config', '--tools', '']

    def _run_cli(self, prompt):
        with tempfile.TemporaryDirectory(prefix='match3-llm-') as directory:
            return subprocess.run(self._build_command(), input=prompt, text=True, cwd=directory,
                                  capture_output=True, timeout=self.timeout)

    def decide(self, prompt):
        """Return {'text','model','durationMs','costUsd','raw'} or raise ModelError."""
        started = time.monotonic()
        try:
            result = self._runner(prompt)
        except subprocess.TimeoutExpired:
            raise ModelError(f'Claude CLI timed out after {self.timeout}s.')
        except FileNotFoundError:
            raise ModelError('Claude CLI not found on PATH. Install/authenticate the `claude` CLI.')
        duration = round((time.monotonic() - started) * 1000)
        if result.returncode != 0:
            raise ModelError(f'Claude CLI exited {result.returncode}: {(result.stderr or "").strip()[:400]}')
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise ModelError('Claude CLI returned non-JSON output: ' + (result.stdout or '')[:400])
        if payload.get('is_error') or payload.get('subtype') != 'success':
            raise ModelError('Claude CLI reported an error result: ' + json.dumps(payload.get('result'))[:400])
        if payload.get('permission_denials'):
            raise ModelError('Claude CLI blocked a tool call; the player must stay read-only.')
        text = payload.get('result')
        if not isinstance(text, str) or not text.strip():
            raise ModelError('Claude CLI returned an empty result.')
        # Report the configured model's usage, not whatever ancillary model (e.g.
        # a small summariser the CLI may invoke) happens to be first in modelUsage.
        usage = payload.get('modelUsage', {})
        model_used = self.model if self.model in usage else next(
            (name for name in usage if self.model in name or name in self.model), self.model)
        return {'text': text, 'model': model_used, 'durationMs': duration,
                'cliDurationMs': payload.get('duration_ms'),
                'costUsd': payload.get('total_cost_usd'), 'raw': payload}


DEFAULT_CODEX_MODEL = 'gpt-6.1-sol'


class CodexModel(ClaudeModel):
    """Isolated Codex CLI adapter with shell tools disabled and fresh sessions."""

    def __init__(self, model=DEFAULT_CODEX_MODEL, timeout=60, runner=None, effort=DEFAULT_EFFORT):
        super().__init__(model=model, timeout=timeout, runner=runner, effort=effort)

    def config(self):
        return dict(adapter='codex-cli', model=self.model,
                    timeoutSeconds=self.timeout, effort=self.effort)

    def _build_command(self):
        return ['codex', 'exec', '--ignore-user-config', '--ephemeral',
                '--skip-git-repo-check', '--sandbox', 'read-only',
                '--disable', 'shell_tool', '--disable', 'unified_exec',
                '-c', 'web_search="disabled"',
                '--model', self.model, '-c',
                'model_reasoning_effort='+json.dumps(self.effort),
                '--json', '-']

    def decide(self, prompt):
        started = time.monotonic()
        try:
            result = self._runner(prompt)
        except subprocess.TimeoutExpired:
            raise ModelError(f'Codex CLI timed out after {self.timeout}s.')
        except FileNotFoundError:
            raise ModelError('Codex CLI not found. Install and authenticate codex.')
        duration = round((time.monotonic()-started)*1000)
        if result.returncode:
            raise ModelError('Codex CLI failed: '+(result.stderr or '')[-400:])
        events = []
        try:
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        except json.JSONDecodeError:
            raise ModelError('Codex CLI returned invalid JSONL.')
        messages = []
        for event in events:
            item = event.get('item', {})
            if event.get('type') == 'item.completed':
                if item.get('type') not in ('agent_message','reasoning'):
                    raise ModelError('Codex attempted a tool call; no move was applied.')
                if item.get('type') == 'agent_message':
                    messages.append(item.get('text',''))
            if event.get('type') in ('turn.failed','error'):
                raise ModelError('Codex decision failed: '+str(event)[:400])
        if not messages or not messages[-1].strip():
            raise ModelError('Codex returned no decision.')
        return dict(text=messages[-1], model=self.model, durationMs=duration,
                    cliDurationMs=None, costUsd=None, raw=events)
