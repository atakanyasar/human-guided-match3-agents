"""Identity-based counting for grouped obstacles, preserving footprint coordinates."""
from mechanics.columns import group_at


def obstacle_identity(environment, r, c):
    """Stable string identity of the obstacle at a cell: one ID per grouped column.

    Additive helper: lets two routes (an immediate rocket and a prepared one)
    compare the SAME distinct-obstacle identities instead of raw cell counts.
    """
    kind,group=_group(environment,r,c)
    return f'{kind}:{group}' if group is not None else f'cell:{r},{c}'


def _group(environment, r, c):
    """``(kind, group)`` of a grouped column or cabinet at a cell, else ``(None, None)``."""
    kind=environment.obstacle_kind(r,c) if environment.obstacles[r][c] else None
    if kind=='column':return kind,group_at(environment,r,c)
    if kind=='cabinet':
        from mechanics.cabinets import group_at as cabinet_at
        return kind,cabinet_at(environment,r,c)
    return None,None


def distinct_targets(environment, positions):
    """Return one representative hit cell per obstacle; columns and cabinets share a group ID."""
    seen=set()
    result=[]
    for r,c in positions:
        kind,group=_group(environment,r,c)
        identity=(kind,group) if group is not None else ('cell',r,c)
        if identity in seen:
            continue
        seen.add(identity)
        result.append([r,c])
    return result
