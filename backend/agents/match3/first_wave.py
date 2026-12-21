"""Visible first-wave geometry. Stop before cascades and mark refills unknown."""
from copy import deepcopy
from mechanics.columns import group_at
from .local_setup import disco_gap


class _Settled(Exception):
    pass


class _Tracked(str):
    """Keep the original coordinate as the engine moves an existing special."""


def _positions(env):
    return {(r,c): kind for r,row in enumerate(env.specials) for c,kind in enumerate(row)
            if kind and not env.locked(r,c)}


def _distance(items):
    return min((abs(r-y)+abs(c-x) for (r,c),kind in items.items() if kind=='color'
                for (y,x),other in items.items() if other!='color'), default=None)


def _reach(env, kind, point):
    hits=set()
    for i in env.effect(kind, point[0]*env.size+point[1]):
        r,c=divmod(i,env.size)
        if env.covered(r,c):
            continue
        if env.obstacle_types[r][c]=='column':
            hits.add(('column',group_at(env,r,c)))
        elif env.obstacle_types[r][c]=='cabinet':
            from mechanics.cabinets import group_at as cabinet_at
            hits.add(('cabinet',cabinet_at(env,r,c)))
        elif env.obstacles[r][c] or env.chains[r][c] or env.grass[r][c]:
            hits.add((r,c))
    return len(hits)


def _gaps(env):
    gaps=set()
    for dr,dc in ((0,1),(1,0)):
        for r in range(env.height-4*dr):
            for c in range(env.size-4*dc):
                cells=[(r+i*dr,c+i*dc) for i in range(5)]
                if any(env.locked(y,x) or env.turtles[y][x] or env.specials[y][x] for y,x in cells):
                    continue
                colors=[env.match_color(y,x) for y,x in cells]
                if disco_gap(colors):
                    gaps.add((r,c,dr,dc,colors[0],cells[2]))
    return gaps


def _donors(env, gap):
    _, _, dr, dc, color, (r, c) = gap
    return {(y, x) for sign in (-1, 1)
            for y, x in [(r + sign * dc, c + sign * dr)]
            if env.valid([y, x]) and env.match_color(y, x) == color
            and not env.turtles[y][x]}


def geometry(environment, action, features, *, decision_details=False):
    if environment.curtain and not environment.curtain['open']:
        return {}
    if features['colorCombo'] or features['ordinaryCombo']:
        return {}  # The immediate combination already has its own score.
    env=deepcopy(environment)
    before=_positions(env)
    old_gaps=_gaps(env)
    for point,kind in before.items():
        tracked=_Tracked(kind)
        tracked.origin=point
        env.specials[point[0]][point[1]]=tracked
    # Only the propeller's local blast is predictable.
    env.target=lambda *args: None
    cleared_neighbors = set()
    def first_fall():
        if decision_details:
            for (r, c), kind in before.items():
                if kind != 'color':
                    continue
                for y, x in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                    if env.valid([y,x]) and environment.board[y][x] is not None and env.board[y][x] is None:
                        cleared_neighbors.add((y,x))
        env.rng.randrange=lambda *args: -1
        env.__class__.gravity(env)
        raise _Settled
    env.gravity=first_fall
    try:
        env.step(action)
    except _Settled:
        pass
    after=_positions(env)
    gains=[]
    for point,kind in after.items():
        origin=getattr(kind,'origin',None)
        if origin and point[0]>origin[0] and kind in ('rocket-h','rocket-v','bomb'):
            gains.append(_reach(env,kind,point)-_reach(environment,kind,origin))
    remaining=_gaps(env)
    details = {}
    if decision_details:
        created = {point: kind for point, kind in after.items() if not hasattr(kind, 'origin')}
        old_ready = {gap for gap in old_gaps if _donors(environment, gap)}
        ready = {gap for gap in remaining if _donors(env, gap)}
        details = dict(
            newDiscoSwap=bool(ready - old_ready),
            lostDiscoCandidates=len(old_gaps - remaining),
            discoNeighborsCleared=len(cleared_neighbors) if 'color' in after.values() else 0,
            createdReach=max((_reach(env, kind, point) for point, kind in created.items()
                              if kind in ('rocket-h','rocket-v','bomb')), default=0),
            createdAdjacent=any(abs(r-y)+abs(c-x)==1 for r,c in created for y,x in after),
        )
    return dict(**details, beforeDistance=_distance(before),afterDistance=_distance(after),
                reachGain=max([0]+gains),lostWindow=bool(old_gaps and not remaining),
                refillWindow=any(env.board[y][x]==-1 for *_,(y,x) in remaining))
