"""Read-only decision explorer for completed episodes of the active weight search."""
import json
from pathlib import Path
import evaluation_replay

SEARCH = Path(__file__).resolve().parents[1]/'output/weight-tuning/v3-all-weights/search.json'


def read():
    # Resolve the active run from the live status file within the fixed artifact root.
    status_path=Path(__file__).resolve().parents[1]/'match3/tuning-status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    name=status.get('searchDirectory')
    path=SEARCH
    if name:
        if not isinstance(name,str) or Path(name).name!=name or name in ('.','..'):
            raise ValueError('Invalid search directory.')
        path=SEARCH.parent.parent/name/'search.json'
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError('Invalid search path.')
    return json.loads(path.read_text())


def entries(state):
    # Older searches used a parameter-hash cache; current searches use stage records.
    return state.get('evaluations',state.get('cache',{}))


def episodes():
    state=read()
    result=[]
    for identity,trial in entries(state).items():
        for index,row in enumerate(trial['rows']):
            if row['status'] not in ('won','lost'):
                continue
            result.append(dict(trial=identity,episode=index,level=row['level'],seed=row['seed'],
                               moves=row['movesUsed'],status=row['status']))
    return result


def inspect(body):
    state=read()
    trial=entries(state).get(body.get('trial'))
    index=body.get('episode')
    if trial is None or type(index) is not int or not 0<=index<len(trial['rows']):
        raise ValueError('Invalid tuning episode.')
    # Rows are sorted when a candidate finishes. Select by stable level/seed identity
    # to keep a live selection valid while parallel episodes complete.
    row=next((r for r in trial['rows'] if r['level']==body.get('level') and r['seed']==body.get('seed')),None)
    if row is None:
        raise ValueError('Tuning episode is unavailable.')
    return evaluation_replay.inspect_episode(row,body)
