"""Identity-based counting for grouped obstacles, preserving footprint coordinates."""
from mechanics.columns import group_at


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
