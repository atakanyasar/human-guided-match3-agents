"""Load board data and historical metadata; contains no item behavior."""
import json
from pathlib import Path

REFERENCE=Path(__file__).resolve().parents[1]/'levels/reference'
COLORS={'red':0,'yellow':1,'green':2,'purple':3,'blue':4}
# Levels the engine builds itself; every other playable level is a reference file with a "runtime" section.
BUILTIN_LEVELS=('pilot','curtain-garden','candy-46-royal')


def playable_levels():
    """Every level id Match3 accepts. A new reference level appears here without another edit."""
    return BUILTIN_LEVELS+tuple(p.stem for p in sorted(REFERENCE.glob('*.json')) if read_reference(p.stem) is not None)


def read_reference(level_id):
    if not isinstance(level_id,str) or Path(level_id).name!=level_id:return None
    path=REFERENCE/(level_id+'.json')
    if not path.is_file():return None
    definition=json.loads(path.read_text())
    return definition if 'runtime' in definition else None


def configure(env,definition):
    env.metadata['tileColors']=list(env.tile_colors)
    env.moves=definition['runtime'].get('legacyMoves',definition['moves']) if env.stationary_lanterns else definition['moves']
    env.goal_targets={('crate' if k=='box' else k):v for k,v in definition['goals'].items()}
    env.goal_cleared={k:0 for k in env.goal_targets}
    env.crate_target=env.goal_targets.get('crate',0)
    env.columns={};env.fixed_tiles={};env.orb_groups={}
    for name in ('obstacles','obstacle_types','grass','chains','turtles'):
        setattr(env,name,[[None]*env.size for _ in range(env.height)])
    for cell in definition['cells']:
        r,c=cell['position']
        if cell.get('playable') is False:env.absent.add((r,c))
        elif cell.get('item')=='turtle':env.turtles[r][c]=True
        elif cell.get('item'):
            kind={'box':'crate'}.get(cell['item'],cell['item'])
            env.obstacle_types[r][c]=kind
            env.obstacles[r][c]=cell.get('layers',2 if kind=='lantern' else 1)
            if kind=='magic-orb':env.orb_groups.setdefault(cell['group'],[]).append([r,c])
            if kind=='column':env.columns.setdefault(cell['group'],[]).append([r,c])
        elif cell.get('overlay')=='ivy':env.grass[r][c]=1
        elif cell.get('tile'):env.fixed_tiles[r,c]=COLORS[cell['tile']]
        if cell.get('overlay')=='ivy':env.grass[r][c]=1
    runtime=definition['runtime']
    mode='directional' if env.directional_swaps else 'stationary' if env.stationary_lanterns else 'current'
    env.metadata.update(levelName=runtime['name'],version=runtime['versions'][mode],
                        rules=runtime['rules'][mode],adaptation=runtime.get('adaptation',False),moveLimit=env.moves)
