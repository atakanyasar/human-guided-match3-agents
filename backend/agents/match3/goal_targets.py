"""Identity-based counting for grouped obstacles, preserving footprint coordinates."""
from mechanics.columns import group_at


def obstacle_identity(environment, r, c):
    """Stable string identity of the obstacle at a cell: one ID per grouped column.

    Additive helper: lets two routes (an immediate rocket and a prepared one)
    compare the SAME distinct-obstacle identities instead of raw cell counts.
    """
    group=group_at(environment,r,c) if environment.obstacle_kind(r,c)=='column' else None
    return f'column:{group}' if group is not None else f'cell:{r},{c}'


def distinct_targets(environment, positions):
    """Return one representative hit cell per obstacle; columns share a group ID."""
    seen=set()
    result=[]
    for r,c in positions:
        group=group_at(environment,r,c) if environment.obstacle_kind(r,c)=='column' else None
        identity=('column',group) if group is not None else ('cell',r,c)
        if identity in seen:
            continue
        seen.add(identity)
        result.append([r,c])
    return result
