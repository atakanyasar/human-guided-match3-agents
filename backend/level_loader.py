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
    env.columns={};env.fixed_tiles={};env.orb_groups={};env.cabinets={}
    runtime=definition['runtime']
    # A named floor overlay (for example "ice") lies beneath items; see mechanics/floors.py.
    env.floor_goal=runtime.get('floor')
    if env.floor_goal is not None and (env.uses_ivy or env.floor_goal in ('ivy','grass')):
        raise ValueError('A floor overlay needs its own name and cannot share a board with ivy.')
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
            if kind=='cabinet':env.cabinets.setdefault(cell['group'],[]).append([r,c])
        elif cell.get('overlay')=='ivy':env.grass[r][c]=1
        elif cell.get('tile'):env.fixed_tiles[r,c]=COLORS[cell['tile']]
        if cell.get('overlay')=='ivy':env.grass[r][c]=1
        elif cell.get('overlay') is not None:
            if cell['overlay']!=env.floor_goal:raise ValueError('Overlay is not the level floor.')
            env.grass[r][c]=cell.get('overlayLayers',1)
    for key,cells in env.cabinets.items():
        rows,cols={r for r,_ in cells},{c for _,c in cells}
        if (len(cells)!=4 or len(rows)!=2 or len(cols)!=2 or max(rows)-min(rows)!=1 or max(cols)-min(cols)!=1
                or len({env.obstacles[r][c] for r,c in cells})!=1):
            raise ValueError(f'Cabinet {key} must be a 2x2 group with one item count.')
        cells.sort()
    mode='directional' if env.directional_swaps else 'stationary' if env.stationary_lanterns else 'current'
    env.metadata.update(levelName=runtime['name'],version=runtime['versions'][mode],
                        rules=runtime['rules'][mode],adaptation=runtime.get('adaptation',False),moveLimit=env.moves)
    requested=getattr(env,'rules_version',None)
    if requested is not None and requested!=env.metadata['version']:
        historical=runtime.get('historicalVersions',{}).get(requested)
        if historical is None:raise ValueError(f'Level {env.level_id} has no historical rule set {requested}.')
        env.metadata.update(version=requested,rules=historical['rules'])
    apply_rules(env,env.metadata['version'],runtime)


def historical_version(level_id,version):
    """``version`` when it names a historical rule set of a reference level, else None (current rules)."""
    definition=read_reference(level_id) if isinstance(level_id,str) else None
    if definition is None:return None
    return version if version in definition['runtime'].get('historicalVersions',{}) else None


def apply_rules(env,version,runtime=None):
    """Set the version-dependent mechanics flags of a reference level (no other state changes).

    Used by ``configure`` and when a restored board continues under another version's rules.
    """
    if runtime is None:
        definition=read_reference(env.level_id)
        runtime=definition['runtime'] if definition else {}
    historical=runtime.get('historicalVersions',{}).get(version,{})
    env.cabinet_hits=historical.get('cabinetHits','cell')
