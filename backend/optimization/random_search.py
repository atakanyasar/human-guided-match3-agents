"""Proposal and per-level acceptance rules for paired fresh-seed experiments."""
from copy import deepcopy
import random


def summarize_levels(rows, levels, move_limit=100):
    result={}
    for level in levels:
        selected=[r for r in rows if r['level']==level]
        if not selected:
            continue
        wins=[r for r in selected if r['status']=='won']
        result[level]=dict(episodes=len(selected),failures=len(selected)-len(wins),
                           meanMoves=sum(r['movesUsed'] if r['status']=='won' else move_limit
                                         for r in selected)/len(selected),
                           meanMovesToWin=sum(r['movesUsed'] for r in wins)/len(wins) if wins else None)
    return result


def dominates(candidate, incumbent, levels):
    """Require percentage gains at least three times percentage losses."""
    if any(candidate[level]['failures'] > incumbent[level]['failures'] for level in levels):
        return False
    if any(candidate[level]['failures'] < incumbent[level]['failures'] for level in levels):
        return True
    gains = [(incumbent[level]['meanMoves'] - candidate[level]['meanMoves'])
             / max(incumbent[level]['meanMoves'], 1) for level in levels]
    improvement = sum(max(0, gain) for gain in gains)
    regression = sum(max(0, -gain) for gain in gains)
    return improvement > 1e-12 and improvement + 1e-12 >= 3 * regression


def propose(parameters, defaults, strategies, trial, run_seed, momentum=None):
    rng=random.Random(str(run_seed)+':'+str(trial))
    if momentum:
        name=momentum['weight']
        direction=momentum['direction']
        step=momentum['step']
    else:
        name=rng.choice(strategies)
        direction=rng.choice((-1,1))
        step=max(abs(parameters['weights'][name]),abs(defaults['weights'][name]),1)*0.2
    before=parameters['weights'][name]
    if before==0 and direction<0:
        direction=1
    after=max(0,before+direction*step)
    candidate=deepcopy(parameters)
    candidate['weights'][name]=after
    return candidate,dict(weight=name,direction=direction,step=step,before=before,after=after)
