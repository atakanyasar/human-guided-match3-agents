#!/usr/bin/env python3
"""Replay ONE saved episode Tool Author run with the current prompt, contexts and gate.

  python3 scripts/llm_v2_author_replay.py --record output/.../tool-authoring/episode-<id>/record.json

The saved steps, hints and existing tools are reused. Every context is computed again on its
restored board, so it also has ``postFall``, and the prompt gets the current engine excerpts and
rules. The result goes to a NEW directory below ``output/llm-v2-training/author-replays/``; the
historical run is only read.

  (default)       offline: the saved reply is parsed and gated again, no model call
  --reply FILE    offline: parse and gate this reply text instead
  --prompt-only   only write prompt.txt and contexts.json
  --call          ONE paid Tool Author call

Nothing is imported, executed, staged or promoted. An ``authored`` result has the usual handoff
command in its record.json.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.helpers import Match3Features  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel  # noqa: E402
from agents.match3.llm_v2 import plugins  # noqa: E402
import llm_v2_explore as explore  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_tool_author as tool_author  # noqa: E402

OUTPUT = ROOT / 'output' / 'llm-v2-training' / 'author-replays'


class SavedReply:
    """Offline author: answers with a given text and calls no model."""

    def __init__(self, text):
        self.text = text

    def config(self):
        return {'adapter': 'saved-reply', 'model': 'saved-reply', 'timeoutSeconds': 0, 'effort': None}

    def decide(self, prompt_text):
        return {'text': self.text, 'model': 'saved-reply', 'durationMs': 0, 'cliDurationMs': None, 'costUsd': None,
                'raw': {}}


def _shown(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if ROOT in path.parents else str(path)


def load(record_path):
    """``(record, packet)`` of a saved episode author run that has its prompt."""
    record_path = Path(record_path)
    if record_path.name != 'record.json' or not record_path.is_file():
        raise SystemExit(f'No Tool Author record at {record_path}.')
    record = json.loads(record_path.read_text(encoding='utf8'))
    prompt = record_path.with_name('prompt.txt')
    if record.get('kind') != tool_author.EPISODE_KIND or not prompt.is_file():
        raise SystemExit('Only an episode-level Tool Author run with a saved prompt.txt can be replayed.')
    return record, tool_author.read_packet(prompt.read_text(encoding='utf8'))


def rebuild_contexts(record, packet):
    """``(contexts, changed)``: each saved context on its restored board; ``changed`` lists ids whose old fields differ."""
    steps = {tool_author._identity(s): s for s in packet['EPISODE_EVIDENCE']}
    sensors, contexts, changed = {}, [], []
    for saved in packet['CONTEXTS']:
        identity = tool_author._identity(saved)
        if identity not in sensors:
            step = steps[identity]
            target = (states.from_episode(step['episode'], step['step']) if step.get('ref')
                      else states.from_game_log(ROOT / record['episode']['gameLog'], step['step']))
            sensors[identity] = Match3Features(target.env)
        context = tool_author._context(sensors[identity], saved['action'])
        old = {k: v for k, v in saved['context'].items() if k != plugins.POST_FALL}
        if {k: v for k, v in context.items() if k != plugins.POST_FALL} != old:
            changed.append(saved['id'])
        contexts.append({**saved, 'context': context})
    return contexts, changed


def replay(record_path, author, *, output=None, prompt_only=False):
    """Run the replay; returns ``(directory, new record or None)``."""
    record_path = Path(record_path)
    record, packet = load(record_path)
    contexts, changed = rebuild_contexts(record, packet)
    steps, hints = packet['EPISODE_EVIDENCE'], packet['REVIEWER_HINTS']
    existing, episode = packet['EXISTING_TOOLS'], packet['REQUEST']['episode']
    catalog = explore.tool_catalog()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = Path(output or OUTPUT) / f'{stamp}-{record_path.parent.name}'
    directory.mkdir(parents=True)
    supported = sum(1 for c in contexts if (c['context'].get(plugins.POST_FALL) or {}).get('supported'))
    print(f'{len(contexts)} contexts rebuilt, {supported} with supported postFall facts.')
    if changed:
        print(f'WARNING: the setup fields differ from the saved run in {changed}.')
    if prompt_only:
        prompt = tool_author.build_episode_prompt(episode=episode, steps=steps, contexts=contexts, catalog=catalog,
                                                  existing_tools=existing, reviewer_hints=hints)
        (directory / 'prompt.txt').write_text(prompt, encoding='utf8')
        paired.write_json(directory / 'contexts.json', contexts)
        print(f'Wrote {directory / "prompt.txt"} ({len(prompt)} chars). No model was called.')
        return directory, None
    fresh = {'schemaVersion': tool_author.RECORD_SCHEMA, 'kind': tool_author.EPISODE_KIND,
             'run': f'author-replay:{directory.name}', 'candidate': None, 'step': None, 'name': 'episode',
             'createdUtc': paired.utc(), 'episodeFingerprint': record['episodeFingerprint'], 'specFingerprint': None,
             'episode': record['episode'], 'modelCalled': False, 'executed': False, 'promoted': False,
             'missingInputs': [], 'replayOf': _shown(record_path), 'changedContexts': changed}
    result = tool_author.run_episode_author(
        directory, fresh, record_path=_shown(directory / 'record.json'), author=author, steps=steps,
        contexts=contexts, episode=episode, catalog=catalog, existing_tools=existing,
        existing_names={t['name'].split(':', 1)[-1] for t in existing}, hints=hints,
        event=lambda kind, message: print(f'[{kind}] {message}'))
    if isinstance(author, SavedReply):
        result['modelCalled'] = False  # the shared function counts every author as a call
        paired.write_json(directory / 'record.json', result)
    print(f'Outcome: {result["outcome"]}. {result["reason"]}\nSaved: {directory}')
    if result.get('handoff'):
        print('After review: ' + result['handoff']['command'])
    return directory, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--record', required=True, help='record.json of a saved episode Tool Author run.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--reply', metavar='FILE', help='Offline: use this reply text instead of the saved one.')
    mode.add_argument('--prompt-only', action='store_true', help='Only write the new prompt and contexts.')
    mode.add_argument('--call', action='store_true', help='Make ONE paid Tool Author call.')
    parser.add_argument('--model', default=tool_author.AUTHOR_MODEL)
    parser.add_argument('--effort', default=tool_author.AUTHOR_EFFORT,
                        choices=('low', 'medium', 'high', 'xhigh', 'max'))
    parser.add_argument('--timeout', type=int, default=tool_author.AUTHOR_TIMEOUT, help='CLI timeout (seconds).')
    args = parser.parse_args(argv)
    author = None
    if args.call:
        author = ClaudeModel(model=args.model, effort=args.effort, timeout=args.timeout)
    elif not args.prompt_only:
        reply = Path(args.reply) if args.reply else Path(args.record).with_name('raw-response.txt')
        if not reply.is_file():
            raise SystemExit(f'No reply text at {reply}; use --reply, --prompt-only or --call.')
        author = SavedReply(reply.read_text(encoding='utf8'))
    return replay(args.record, author, prompt_only=args.prompt_only)


if __name__ == '__main__':
    main()
