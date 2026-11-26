"""Schema-v2 disk records; runtime/browser snapshots retain their existing API."""
from copy import deepcopy

COLORS = ('coral', 'gold', 'mint', 'purple', 'blue')
LAYERS = {'board', 'specials', 'obstacles', 'obstacleTypes', 'grass', 'chains', 'covered', 'turtles'}


def compact_observation(observation):
    s = observation
    grid = []
    for r, row in enumerate(s['board']):
        cells = []
        for c, color in enumerate(row):
            if s['covered'][r][c]:
                cells.append({'covered': True})
                continue
            cell = {}
            if s['obstacles'][r][c]:
                cell.update(obstacle=s['obstacleTypes'][r][c] or 'crate', layers=s['obstacles'][r][c])
            elif s.get('turtles') and s['turtles'][r][c]:
                cell['item']='turtle'
            elif s['specials'][r][c]:
                cell['special'] = s['specials'][r][c]
            elif color is not None:
                cell['tile'] = COLORS[color]
            if s['grass'][r][c]:cell['grass'] = s['grass'][r][c]
            if s['chains'][r][c]:cell['chain'] = s['chains'][r][c]
            cells.append(cell)
        grid.append(cells)
    # Legacy counters duplicate goals or do not represent win objectives.
    skip = LAYERS | {'width', 'height', 'targets', 'cratesCleared', 'crateTarget'}
    result = {k:deepcopy(v) for k,v in s.items() if k not in skip}
    result['grid'] = grid
    if result.get('curtain') is None:result.pop('curtain', None)
    return result


def agent_config(agent):
    return {k:deepcopy(v) for k,v in agent.items()
            if k not in ('ranking', 'preferredAction', 'simulationCalls')} if agent else None


def compact_state(snapshot):
    agent = snapshot['agent']
    state = {'id': 's'+str(snapshot['step']), 'observation': compact_observation(snapshot['observation']),
             'status': snapshot['outcome']['status'], 'legalActions':deepcopy(snapshot['legalActions'])}
    if agent:
        state['agent'] = {'ranking':[{k:deepcopy(v) for k,v in item.items()
                                    if k in ('action','score','contributions')}
                                   for item in agent['ranking']]}
        if 'simulationCalls' in agent:state['agent']['simulationCalls']=agent['simulationCalls']
    return state
