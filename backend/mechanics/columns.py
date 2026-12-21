"""Grouped shrinking-column mechanics for any board layout."""

def group_at(env,r,c):
    return next((key for key,cells in env.columns.items() if [r,c] in cells),None)


def shrink(env,r,c):
    key=group_at(env,r,c)
    if key is None:raise ValueError('No column at this cell.')
    cells=env.columns[key];y,x=min(cells);cells.remove([y,x])
    env.obstacles[y][x]=env.obstacle_types[y][x]=None
    if not cells:env.goal_cleared['column']+=1


def damage_wave(env,positions):
    seen=set();count=0
    orb_curtains={tuple(map(tuple, group)) for group in getattr(env,'orb_groups',{}).values()
                  if any(env.obstacles[r][c]==2 for r,c in group)}
    for i in sorted(positions):
        r,c=divmod(i,env.size)
        if not env.obstacles[r][c]:continue
        key=('column',group_at(env,r,c)) if env.obstacle_kind(r,c)=='column' else ('cell',i)
        if env.obstacle_kind(r,c)=='cabinet':
            from mechanics.cabinets import wave_key
            key=wave_key(env,r,c,i)  # one hit per distinct cell (historical 0.15.0: per group)
        if env.obstacle_kind(r,c)=='magic-orb':
            group=next((g for g in orb_curtains if (r,c) in g),None)
            if group is not None:key=('orb-curtain',group)
        if key in seen:continue
        seen.add(key);env.damage_obstacle(r,c);count+=1
    return count
