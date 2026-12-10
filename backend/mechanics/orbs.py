"""Curtained 2x2 orb cases; each cell holds one colored orb."""
def color(r, c, palette=tuple(range(5))):
    return palette[(r + c) % len(palette)]


def cells(env, r, c):
    return next(group for group in env.orb_groups.values() if [r,c] in group)


def hit(env, r, c):
    if env.obstacles[r][c] == 2:
        for y, x in cells(env, r, c):
            if env.obstacle_types[y][x] == 'magic-orb':
                env.obstacles[y][x] = 1
        return
    env.obstacle_types[r][c] = 'magic-orb-empty'
    env.goal_cleared['magic-orb'] += 1
    group = cells(env, r, c)
    if all(env.obstacle_types[y][x] == 'magic-orb-empty' for y,x in group):
        for y,x in group:
            env.obstacles[y][x] = env.obstacle_types[y][x] = None


def accepts(env, r, c, matched, blasted):
    if env.grass[r][c]:
        return False
    return (r * env.size + c in blasted or env.obstacles[r][c] == 2
            or any(i in matched and env.board[i // env.size][i % env.size] == color(r,c,env.tile_colors)
                   for i in env.neighbors(r * env.size + c)))
