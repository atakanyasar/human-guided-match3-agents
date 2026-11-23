"""Read-only access to local evaluation artifacts."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'output/evaluations'


def runs():
    result = []
    if not RESULTS.exists():return result
    for directory in sorted(RESULTS.iterdir(), reverse=True):
        if not directory.is_dir() or directory.is_symlink():continue
        try:
            manifest = json.loads((directory/'manifest.json').read_text())
        except (OSError, ValueError):continue
        result.append({'id':directory.name, 'startedAt':manifest.get('startedAt'),
                       'title':manifest.get('title'),'split':manifest.get('split'), 'complete':(directory/'summary.json').is_file()})
    return result


def read_run(run_id):
    if not isinstance(run_id,str) or not run_id or Path(run_id).name != run_id or run_id in ('.','..'):
        raise ValueError('Invalid run ID.')
    directory = RESULTS / run_id
    if directory.resolve().parent != RESULTS.resolve() or directory.is_symlink():
        raise ValueError('Invalid run path.')
    manifest = json.loads((directory/'manifest.json').read_text())
    episodes = []
    path = directory/'episodes.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            try:episodes.append(json.loads(line))
            except ValueError:continue  # May be a partial line from a live worker.
    summary = directory/'summary.json'
    return {'id':run_id,'manifest':manifest,'episodes':episodes,
            'summary':json.loads(summary.read_text()) if summary.exists() else [],
            'complete':summary.exists()}
