"""Visible first-wave geometry. Stop before cascades and mark refills unknown."""
from copy import deepcopy
from mechanics.columns import group_at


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
                for color in set(colors)-{None,-1}:
                    if colors.count(color)==4:
                        gap=next(p for p,v in zip(cells,colors) if v!=color)
                        gaps.add((r,c,dr,dc,color,gap))
    return gaps


def geometry(environment, action, features):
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
    def first_fall():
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
    return dict(beforeDistance=_distance(before),afterDistance=_distance(after),
                reachGain=max([0]+gains),lostWindow=bool(old_gaps and not remaining),
                refillWindow=any(env.board[y][x]==-1 for *_,(y,x) in remaining))
