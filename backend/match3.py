"""Headless Match-3 environment. No web or storage dependencies."""
from copy import deepcopy
import random
import json
from pathlib import Path

N = 8
RULES = ('Royal Match-inspired research rules v0.5.0: 8x8, 5 colors, 32 moves; '
         'Obstacle-only goals: 4 two-layer crates, 2 three-hit stones, 12 two-layer grass cells and 4 chains. No color collection goals. Stones need direct power-up hits; chains lock tiles until a direct power-up hit releases them; grass loses a layer from a match or direct blast on its cell. '
         '4-line creates a perpendicular rocket (horizontal match -> vertical rocket; vertical match -> horizontal rocket), 2x2 square propeller, T/L creates TNT, '
         '5+-line light ball. Specials are colorless and excluded from normal matches. '
         'Tap (activate action) or swap specials. TNT radius 2, TNT+TNT radius 4 '
         '(square/Chebyshev areas). Rocket+rocket clears cross; rocket+TNT clears '
         '3 rows and 3 columns. Propeller clears orthogonal neighbors then a seeded '
         'random target (obstacle if available); propeller+propeller flies to 3 targets; '
         'propeller+rocket/TNT carries that effect to its target. Light ball+normal '
         'clears that color; tap or chain activation chooses most common normal color '
         '(lowest color index breaks ties); light ball+special transforms most common '
         'normal color to that special and activates all; rocket orientations seeded. '
         'Double light ball clears all tiles and one layer of all obstacles. '
         'Obstacle layers take at most one hit per resolution wave; adjacency damage comes '
         'from matches, blast damage only from directly covered cells. Gravity refills '
         'segments separated by solid obstacles and chains. Dead boards regenerate tiles, keeping obstacle progress. '
         'Creation priority: light ball > TNT > rocket > propeller; anchor at swapped '
         'destination when possible, otherwise sorted middle cell. These tie-breaking, '
         'targeting, geometry and damage-timing details are explicit prototype conventions.')


def canonical_action(action):
    """Stable unordered swap representation; leave malformed input for validation."""
    if isinstance(action,dict) and action.get('type')=='swap':
        a,b=action.get('from'),action.get('to')
        if all(isinstance(p,list) and len(p)==2 and all(type(v) is int for v in p) for p in (a,b)):
            a,b=sorted((a,b))
            return dict(action,**{'from':list(a),'to':list(b)})
    return deepcopy(action)


def grid(size=N):
    return [[None for _ in range(size)] for _ in range(size)]


class Match3:
    metadata = {'id': 'match3', 'version': '0.5.0', 'rules': RULES,
                'actionSchema': {'swap': {'type':'swap','from':'[row,column]','to':'[row,column]'},
                                 'activate': {'type':'activate','at':'[row,column]'},
                                 'coordinates':'zero-based'}}

    def __init__(self, level_id='pilot', *, directional_swaps=False, stationary_lanterns=False, tile_colors=None, special_swap_matches=True,
                 rules_version=None):
        # ``rules_version`` selects a historical rule set a reference level lists in
        # ``runtime.historicalVersions`` (replays of records made under it); None = current rules.
        self.rules_version=rules_version
        self.cabinet_hits='cell'
        self.special_swap_matches=special_swap_matches
        self.directional_swaps=directional_swaps
        self.stationary_lanterns=stationary_lanterns or directional_swaps
        from level_loader import read_reference
        definition=read_reference(level_id)
        self.level_source=level_id if definition is not None else None
        if definition is None and level_id not in ('pilot','curtain-garden','candy-46-royal'):
            raise ValueError('Unknown level.')
        self.tile_colors=tuple(tile_colors if tile_colors is not None else definition.get('tileColors',range(5)) if definition else range(5))
        self.size=definition['width'] if definition else 9 if level_id=='candy-46-royal' else 8
        self.height=definition['height'] if definition else self.size
        self.uses_ivy=bool(definition and definition['runtime'].get('overlay')=='ivy')
        self.absent=set()
        self.cabinets={};self.floor_goal=None
        self.level_id=level_id
        self.metadata=deepcopy(type(self).metadata)
        self.metadata['version']='0.8.0'
        if not directional_swaps:self.metadata['version']='0.10.0'
        self.metadata['actionSchema']['swapSemantics']='directional legacy' if directional_swaps else 'unordered endpoints, lexicographic canonical order'
        self.metadata['specialSwapMatches']=special_swap_matches
        self.metadata['levelId']=level_id
        self.metadata['rules']=self.metadata['rules'].replace('v0.5.0','v0.8.0')
        self.metadata['rules']+=' Curtain levels: covered cells are inaccessible and immune to effects; collect the displayed color quota to reveal them. The same move may continue cascading after reveal. Hidden contents are excluded from observations. Layout is an original adaptation, not official Level 181.'

    def covered(self,r,c):
        return (r,c) in self.absent or bool(self.curtain and not self.curtain['open'] and r in self.curtain['rows'])

    def configure_curtain_level(self):
        path=Path(__file__).resolve().parents[1]/'levels'/'curtain-garden.json'
        level=json.loads(path.read_text(encoding='utf8'))
        if level['id']!=self.level_id or type(level['moves']) is not int or level['moves']<=0:
            raise ValueError('Invalid level configuration.')
        curtain=level['curtain']
        if (not isinstance(curtain['rows'],list) or not curtain['rows'] or
                any(type(r) is not int or not 0<=r<self.size for r in curtain['rows']) or
                type(curtain['color']) is not int or not 0<=curtain['color']<5 or
                type(curtain['required']) is not int or curtain['required']<=0):
            raise ValueError('Invalid curtain configuration.')
        self.moves=level['moves']
        self.obstacles,self.obstacle_types,self.grass,self.chains=[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)]
        self.curtain=dict(curtain,open=False)
        occupied=set()
        for key,kind,layers in [('crates','crate',2),('stones','stone',3),('grass','grass',2),('chains','chain',1)]:
            self.goal_targets[kind]=len(level[key])
            for position in level[key]:
                if not self.valid(position) or tuple(position) in occupied:
                    raise ValueError('Invalid or overlapping obstacle placement.')
                occupied.add(tuple(position));r,c=position
                if kind in ('crate','stone'):
                    self.obstacles[r][c]=layers;self.obstacle_types[r][c]=kind
                elif kind=='grass':self.grass[r][c]=layers
                else:self.chains[r][c]=layers
        self.crate_target=self.goal_targets['crate']
        self.metadata['levelName']=level['name']
        self.metadata['provenance']=level['provenance']
        self.metadata['rules']+=' This level uses '+str(self.moves)+' moves and obstacle targets '+str(self.goal_targets)+'; these replace the pilot counts above.'

    def configure_candy_level(self):
        root=Path(__file__).resolve().parents[1]/'levels'
        level=json.loads((root/'candy-46-royal.json').read_text(encoding='utf8'))
        reference_path=(root/level['reference']).resolve()
        if root.resolve() not in reference_path.parents:
            raise ValueError('Invalid reference path.')
        reference=json.loads(reference_path.read_text(encoding='utf8'))
        if reference['width']!=reference['height'] or reference['width']!=self.size:
            raise ValueError('Expected the verified 9x9 reference.')
        self.moves=reference['moves']
        self.obstacles,self.obstacle_types,self.grass,self.chains=[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)]
        self.goal_targets={'crate':0,'stone':0,'grass':0,'chain':0}
        self.crate_target=0
        seen=set()
        for cell in reference['cells']:
            position=cell['position']
            if not self.valid(position) or tuple(position) in seen:
                raise ValueError('Invalid reference cell.')
            seen.add(tuple(position));r,c=position
            for element in cell['elements']:
                mapped=level['mapping'].get(element)
                if not mapped:
                    if element not in ('randomCandy','candyCannon','blockerMarker'):
                        raise ValueError('Unsupported reference element: '+element)
                    continue
                if mapped['type']=='ignored':continue
                kind,layers=mapped['type'],mapped['layers']
                if type(layers) is not int or layers<=0:raise ValueError('Invalid layer count.')
                if kind=='crate':
                    self.obstacles[r][c]=layers;self.obstacle_types[r][c]=kind
                    self.crate_target+=1
                elif kind=='grass':
                    self.grass[r][c]=layers
                elif kind=='chain':self.chains[r][c]=layers
                else:raise ValueError('Unsupported Royal mapping.')
                if kind==level['goal']:self.goal_targets[kind]+=1
        if len(seen)!=self.size*self.size:raise ValueError('Incomplete reference board.')
        self.metadata['levelName']=level['name']
        self.metadata['provenance']=level['provenance']
        self.metadata['source']=reference['provenance']
        self.metadata['rules']='Historical Level 46 Royal adaptation: 9x9, five colors, 15 moves. Break all nine chains in the central 3x3 with power-ups. Sixteen single-layer crates form the surrounding diamond and are intermediate blockers. Source double jelly is omitted; this level contains no grass. '+RULES[RULES.index('4-line'):]+ ' No curtain. Source score targets, RNG and cannon behavior are not reproduced; all column segments refill using the existing Royal prototype rules.'

    def reset(self, seed):
        self.curtain=None
        self.absent=set();self.columns={};self.fixed_tiles={}
        self.cabinets={};self.floor_goal=None
        self.turtles=[[None]*self.size for _ in range(self.height)]
        self.seed = str(seed)
        self.rng = random.Random(self.seed)
        self.board, self.specials, self.obstacles = [[None for _ in range(self.size)] for _ in range(self.height)], [[None for _ in range(self.size)] for _ in range(self.height)], [[None for _ in range(self.size)] for _ in range(self.height)]
        self.moves, self.collected, self.targets = 32, [0]*5, [0]*5
        self.obstacle_types, self.grass, self.chains = [[None for _ in range(self.size)] for _ in range(self.height)], [[None for _ in range(self.size)] for _ in range(self.height)], [[None for _ in range(self.size)] for _ in range(self.height)]
        self.goal_targets={'crate':4,'stone':2,'grass':12,'chain':4}
        self.goal_cleared={kind:0 for kind in self.goal_targets}
        self.crates_cleared, self.crate_target, self.status = 0, 4, 'playing'
        for r,c in [(2,2),(2,5),(5,2),(5,5)]:
            self.obstacles[r][c]=2
            self.obstacle_types[r][c]='crate'
        for r,c in [(3,3),(4,4)]:
            self.obstacles[r][c]=3
            self.obstacle_types[r][c]='stone'
        for r,c in [(0,2),(0,3),(0,4),(0,5),(3,0),(3,1),(4,6),(4,7),(7,2),(7,3),(7,4),(7,5)]:
            self.grass[r][c]=2
        for r,c in [(1,3),(1,4),(6,3),(6,4)]:
            self.chains[r][c]=1
        if self.level_id=='curtain-garden':self.configure_curtain_level()
        elif self.level_id=='candy-46-royal':self.configure_candy_level()
        elif self.level_source is not None:
            from level_loader import configure, read_reference
            configure(self,read_reference(self.level_source))
        self.fresh()
        for (r,c),v in self.fixed_tiles.items():self.board[r][c]=v
        if self.fixed_tiles and self.runs():raise ValueError('Reference contains an initial match.')

    @property
    def has_collection_items(self):
        return 'turtle' in self.goal_targets or any(any(row) for row in self.turtles)

    @property
    def has_grouped_columns(self):
        return bool(self.columns)

    @property
    def overlay_goal(self):
        """Goal type of the per-cell overlay layer (stored in ``grass``)."""
        return 'ivy' if self.uses_ivy else self.floor_goal or 'grass'

    @staticmethod
    def item_goal(kind):
        """Goal type credited by hits on an item kind (a birdhouse scores owls, a cabinet chalices)."""
        return {'birdhouse':'owl','cabinet':'chalice'}.get(kind,kind)

    def match_damageable(self,r,c):
        return self.obstacle_kind(r,c) in ('crate','lantern','birdhouse','column','vase','magic-orb','cabinet')

    def damage_obstacle(self,r,c):
        kind=self.obstacle_kind(r,c)
        if kind=='magic-orb-empty':return
        if kind=='magic-orb':
            from mechanics.orbs import hit
            hit(self,r,c)
            return
        if kind=='column':
            from mechanics.columns import shrink
            shrink(self,r,c)
            return
        if kind=='birdhouse':
            self.goal_cleared['owl']=min(self.goal_targets['owl'],self.goal_cleared['owl']+1)
            return
        if kind=='cabinet':
            from mechanics.cabinets import hit
            hit(self,r,c)
            return
        self.obstacles[r][c]-=1
        if not self.obstacles[r][c]:
            self.obstacles[r][c]=self.obstacle_types[r][c]=None
            self.goal_cleared[kind]+=1
            if kind=='crate':self.crates_cleared+=1

    def damage_wave(self, positions):
        """Apply one hit per solid item/group in a resolution wave."""
        from mechanics.columns import damage_wave
        return damage_wave(self,positions)

    def observe(self):
        visible=lambda layer:[[None if self.covered(r,c) else layer[r][c] for c in range(self.size)] for r in range(self.height)]
        curtain=deepcopy(self.curtain)
        if curtain:curtain['collected']=min(self.collected[curtain['color']],curtain['required'])
        return deepcopy({'width':self.size,'height':self.height,'board':visible(self.board), 'specials':visible(self.specials),
                         'obstacles':visible(self.obstacles), 'obstacleTypes':visible(self.obstacle_types),
                         'absent':[[ (r,c) in self.absent for c in range(self.size)] for r in range(self.height)],'grass':visible(self.grass),'chains':visible(self.chains),'curtain':curtain,
                         'covered':[[self.covered(r,c) for c in range(self.size)] for r in range(self.height)],'goals':self.goals(), 'moves':self.moves,
                         'collected':self.collected, 'targets':self.targets,
                         'cratesCleared':self.crates_cleared, 'crateTarget':self.crate_target,
                         **({'turtles':self.turtles,'columns':self.columns} if self.has_collection_items or self.has_grouped_columns else {}),
                         **({'cabinets':self.cabinets} if self.cabinets else {}),
                         **({'overlayType':self.floor_goal} if self.floor_goal else {})})

    def outcome(self):
        return {'terminated':self.status != 'playing',
                'success':None if self.status == 'playing' else self.status == 'won',
                'status':self.status, 'metrics':{k:v for k,v in self.observe().items()
                                               if k not in ('board','specials','obstacles','obstacleTypes','grass','chains','covered')}}

    def goals(self):
        return [{'type':kind,'target':target,'cleared':self.goal_cleared[kind]}
                for kind,target in self.goal_targets.items() if target>0]

    def obstacle_kind(self,r,c):
        return self.obstacle_types[r][c] or 'crate'

    def locked(self,r,c):
        return bool(self.covered(r,c) or self.obstacles[r][c] or self.chains[r][c] or (self.uses_ivy and self.grass[r][c]))

    def valid(self,p):
        return isinstance(p,list) and len(p)==2 and type(p[0]) is int and type(p[1]) is int and 0<=p[0]<self.height and 0<=p[1]<self.size and tuple(p) not in self.absent

    def runs(self):
        out=[]
        for axis in range(2):
            for line in range(self.size if axis else self.height):
                length=self.height if axis else self.size
                start=0
                while start<length:
                    r,c=(start,line) if axis else (line,start)
                    v=self.match_color(r,c)
                    end=start+1
                    while v is not None and end<length and self.match_color(end if axis else line,line if axis else end)==v:
                        end+=1
                    if v is not None and end-start>=3:
                        out.append((axis,[(x*self.size+line if axis else line*self.size+x) for x in range(start,end)]))
                    start=end
        for r in range(self.height-1):
            for c in range(self.size-1):
                cells=[r*self.size+c,r*self.size+c+1,(r+1)*self.size+c,(r+1)*self.size+c+1]
                color=self.match_color(r,c)
                if color is not None and all(self.match_color(*divmod(i,self.size))==color for i in cells):
                    out.append((2,cells))
        return out

    def match_color(self,r,c):
        return None if self.covered(r,c) or self.obstacles[r][c] or (self.uses_ivy and self.grass[r][c]) or self.specials[r][c] or self.chains[r][c] else self.board[r][c]

    def swap(self,a,b):
        for layer in ((self.board,self.specials,self.turtles) if self.has_collection_items else (self.board,self.specials)):
            layer[a[0]][a[1]],layer[b[0]][b[1]]=layer[b[0]][b[1]],layer[a[0]][a[1]]

    def legal_actions(self):
        if self.status!='playing':
            return []
        out=[{'type':'activate','at':[r,c]} for r in range(self.height) for c in range(self.size) if self.specials[r][c] and not self.locked(r,c)]
        for r in range(self.height):
            for c in range(self.size):
                for dr,dc in ((0,1),(1,0)):
                    a,b=[r,c],[r+dr,c+dc]
                    if not self.valid(b) or self.locked(r,c) or self.locked(b[0],b[1]):
                        continue
                    special=self.specials[r][c] or self.specials[b[0]][b[1]]
                    self.swap(a,b)
                    if special or self.runs():
                        out.append({'type':'swap','from':a,'to':b})
                        if self.directional_swaps:out.append({'type':'swap','from':b,'to':a})
                    self.swap(a,b)
        return out

    def random_color(self):
        index=self.rng.randrange(len(self.tile_colors))
        if index is None:return None
        return self.tile_colors[index] if index>=0 else -1

    def fresh(self):
        while True:
            self.board,self.specials=[[None for _ in range(self.size)] for _ in range(self.height)],[[None for _ in range(self.size)] for _ in range(self.height)]
            for r in range(self.height):
                for c in range(self.size):
                    if self.obstacles[r][c] or self.covered(r,c) or self.turtles[r][c]:
                        continue
                    while True:
                        v=self.random_color()
                        if not ((c>1 and self.board[r][c-1]==v==self.board[r][c-2]) or
                                (r>1 and self.board[r-1][c]==v==self.board[r-2][c])):
                            break
                    self.board[r][c]=v
            if not self.runs() and self.legal_actions():
                break

    def gravity_blocked(self,r,c):
        """Gravity barriers differ from items that cannot be swapped manually."""
        if self.obstacle_types[r][c]=='vase' or (not self.stationary_lanterns and self.obstacle_types[r][c]=='lantern'):
            return bool(self.covered(r,c) or self.chains[r][c] or
                        self.uses_ivy and self.grass[r][c])
        return self.locked(r,c)

    def gravity(self):
        from mechanics.gravity import settle
        return settle(self)

    @staticmethod
    def creations(groups,preferred):
        remaining=list(groups)
        out={}
        while remaining:
            group=remaining.pop(0)
            component=[group]
            cells=set(group[1])
            while True:
                joined=[g for g in remaining if cells.intersection(g[1])]
                if not joined:
                    break
                for g in joined:
                    remaining.remove(g)
                    component.append(g)
                    cells.update(g[1])
            lines=[g for g in component if g[0]!=2]
            longest=max(lines,key=lambda g:len(g[1]),default=(2,[]))
            kind=('color' if len(longest[1])>=5 else
                  'bomb' if len({g[0] for g in lines})>1 else
                  ('rocket-h' if longest[0] else 'rocket-v') if len(longest[1])==4 else
                  'propeller' if any(g[0]==2 for g in component) else None)
            if kind:
                ordered=sorted(cells)
                at=next((i for i in preferred if i in cells),ordered[len(ordered)//2])
                out[at]=kind
        return out

    def area(self,i,radius):
        r,c=divmod(i,self.size)
        return {y*self.size+x for y in range(max(0,r-radius),min(self.height,r+radius+1))
                for x in range(max(0,c-radius),min(self.size,c+radius+1))}

    def neighbors(self,i):
        r,c=divmod(i,self.size)
        return {y*self.size+x for y,x in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)) if 0<=y<self.height and 0<=x<self.size}

    def common_color(self):
        counts=[sum(self.match_color(r,c)==v for r in range(self.height) for c in range(self.size)) for v in range(5)]
        return max(range(5),key=lambda v:counts[v])

    def target(self,excluded):
        crates=[r*self.size+c for r in range(self.height) for c in range(self.size) if not self.covered(r,c) and (self.obstacles[r][c] or self.grass[r][c] or self.chains[r][c]) and r*self.size+c not in excluded]
        tiles=[r*self.size+c for r in range(self.height) for c in range(self.size) if self.board[r][c] is not None and r*self.size+c not in excluded]
        options=crates or tiles
        return self.rng.choice(options) if options else None

    def effect(self,kind,i,color=None):
        r,c=divmod(i,self.size)
        if kind=='rocket-h': return {r*self.size+x for x in range(self.size)}
        if kind=='rocket-v': return {y*self.size+c for y in range(self.height)}
        if kind=='bomb': return self.area(i,2)
        if kind=='color':
            color=self.common_color() if color is None else color
            return {y*self.size+x for y in range(self.height) for x in range(self.size) if self.match_color(y,x)==color}|{i}
        if kind=='propeller':
            blast=self.neighbors(i)|{i}
            target=self.target(blast)
            if target is not None: blast.add(target)
            return blast
        return {i}

    def combination(self,ka,kb,ai,bi):
        kinds=[ka,kb]
        blast={ai,bi}
        if kinds.count('color')==2:
            return set(range(self.height*self.size))
        if 'color' in kinds:
            other=kb if ka=='color' else ka
            color=self.common_color()
            for r in range(self.height):
                for c in range(self.size):
                    if self.match_color(r,c)==color:
                        self.specials[r][c]=self.rng.choice(['rocket-h','rocket-v']) if other.startswith('rocket') else other
                        blast.add(r*self.size+c)
            return blast
        rockets=sum(k.startswith('rocket') for k in kinds)
        if rockets==2:
            return blast|self.effect('rocket-h',bi)|self.effect('rocket-v',bi)
        if rockets and 'bomb' in kinds:
            r,c=divmod(bi,self.size)
            return blast|{y*self.size+x for y in range(self.height) for x in range(self.size) if abs(y-r)<=1 or abs(x-c)<=1}
        if kinds.count('bomb')==2:
            return blast|self.area(bi,4)
        if 'propeller' in kinds:
            blast|=self.neighbors(bi)
            count=3 if kinds.count('propeller')==2 else 1
            other=kb if ka=='propeller' else ka
            for _ in range(count):
                target=self.target(blast)
                if target is not None:
                    blast.add(target)
                    if other!='propeller': blast|=self.effect(other,target)
            return blast
        return blast

    def normalize_action(self,action):
        return deepcopy(action) if self.directional_swaps else canonical_action(action)

    def step(self,action):
        action=self.normalize_action(action)
        if self.status!='playing':
            return {'ok':False,'message':'This level has ended.'}
        if not isinstance(action,dict) or action.get('type') not in ('swap','activate'):
            return {'ok':False,'message':'Invalid action type.'}
        color_targets={}
        consumed=set()
        combo=False
        if action['type']=='activate':
            at=action.get('at')
            if not self.valid(at) or self.locked(at[0],at[1]) or not self.specials[at[0]][at[1]]:
                return {'ok':False,'message':'Select a power-up to activate.'}
            ai=bi=at[0]*self.size+at[1]
            groups=[]
            forced={ai}
        else:
            a,b=action.get('from'),action.get('to')
            if (not self.valid(a) or not self.valid(b) or abs(a[0]-b[0])+abs(a[1]-b[1])!=1 or
                    self.locked(a[0],a[1]) or self.locked(b[0],b[1])):
                return {'ok':False,'message':'Select two adjacent unlocked tiles.'}
            ka,kb=self.specials[a[0]][a[1]],self.specials[b[0]][b[1]]
            self.swap(a,b)
            ai,bi=a[0]*self.size+a[1],b[0]*self.size+b[1]
            groups=self.runs() if self.special_swap_matches or not (ka or kb) else []
            if not (ka or kb or groups):
                self.swap(a,b)
                return {'ok':False,'message':'This swap does not create a match. No move was spent.'}
            forced=set()
            if ka and kb:
                combo=True
                consumed={ai,bi}
                # Consume the pair before color transformations inspect normal colors.
                self.board[a[0]][a[1]]=self.board[b[0]][b[1]]=None
                self.specials[a[0]][a[1]]=self.specials[b[0]][b[1]]=None
                forced=self.combination(ka,kb,ai,bi)
            elif ka or kb:
                special_at=bi if ka else ai
                forced={special_at}
                color_targets[special_at]=self.board[a[0]][a[1]] if ka else self.board[b[0]][b[1]]
        initial_blast=set(forced)
        stats=dict(cleared=0,cascades=0,activated=2 if combo else 0,created=0,damaged=0,combined=combo,curtainOpened=False)
        while groups or forced:
            stats['cascades']+=1
            made=self.creations(groups,[bi,ai] if stats['cascades']==1 else [])
            affected=set(forced)
            for _,cells in groups:
                affected.update(cells)
            blast_events=[set(initial_blast)] if initial_blast else []
            blasted=set(initial_blast)
            initial_blast=set()
            queue=sorted(affected)
            triggered=set(consumed)
            consumed=set()
            for i in queue:
                r,c=divmod(i,self.size)
                if self.covered(r,c):continue
                kind=self.specials[r][c]
                if not kind or i in triggered:
                    continue
                triggered.add(i)
                stats['activated']+=1
                made.pop(i,None)
                blast=self.effect(kind,i,color_targets.get(i))
                blast_events.append(set(blast))
                blasted.update(blast)
                for j in blast:
                    if j not in affected:
                        affected.add(j)
                        queue.append(j)
            from mechanics.orbs import accepts
            orb_allowed={i for i in range(self.height*self.size)
                         if self.obstacle_kind(*divmod(i,self.size))=='magic-orb'
                         and accepts(self,*divmod(i,self.size),{j for _,cs in groups for j in cs},blasted)}
            # A floor overlay lies beneath items, so it never shields them.
            protected={(r,c) for r in range(self.height) for c in range(self.size) if self.grass[r][c] and not self.floor_goal}
            hit=set()
            ivy_hit=set()
            matched={i for _,cells in groups for i in cells}
            for i in sorted(affected):
                r,c=divmod(i,self.size)
                if self.covered(r,c):continue
                if self.uses_ivy:
                    if self.grass[r][c] and i in blasted:ivy_hit.add((r,c))
                    if i in matched:
                        for j in self.neighbors(i):
                            y,x=divmod(j,self.size)
                            if self.grass[y][x]:ivy_hit.add((y,x))
                if self.obstacles[r][c]:
                    if self.match_damageable(r,c) or i in blasted:
                        hit.add(i)
                    continue
                for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    y,x=r+dr,c+dc
                    if i in matched and 0<=y<self.height and 0<=x<self.size and not self.covered(y,x) and self.obstacles[y][x] and self.match_damageable(y,x):
                        hit.add(y*self.size+x)
                if self.chains[r][c]:
                    if i in blasted:
                        self.chains[r][c]=None
                        self.goal_cleared['chain']+=1
                        stats['damaged']+=1
                    # The hit releases the item; it is not consumed in this wave.
                    continue
                if not self.uses_ivy and not self.floor_goal and self.grass[r][c] and (i in matched or i in blasted):
                    self.grass[r][c]-=1
                    stats['damaged']+=1
                    if not self.grass[r][c]:
                        self.grass[r][c]=None
                        self.goal_cleared['grass']+=1
                if i in made or self.turtles[r][c]:
                    continue
                if self.board[r][c] is not None:
                    self.collected[self.board[r][c]]+=1
                    stats['cleared']+=1
                self.board[r][c]=self.specials[r][c]=None
            for r,c in ivy_hit:
                self.grass[r][c]=None
                self.goal_cleared['ivy']+=1
                stats['damaged']+=1
            hit={i for i in hit if (i//self.size,i%self.size) not in protected
                 and (self.obstacle_kind(i//self.size,i%self.size)!='magic-orb' or i in orb_allowed)}
            # Adjacency is one event; every triggered power-up is another.
            if self.floor_goal:
                from mechanics.floors import resolve_events
                stats['damaged']+=resolve_events(self,matched,hit-blasted,blast_events)
            else:
                stats['damaged']+=self.damage_wave(hit-blasted)
                shielded=set(protected)
                for event in blast_events:
                    targets={i for i in event if not self.covered(*divmod(i,self.size))
                             and divmod(i,self.size) not in shielded}
                    stats['damaged']+=self.damage_wave(targets)
                    shielded.difference_update(divmod(i,self.size) for i in event)
            for i,kind in made.items():
                r,c=divmod(i,self.size)
                self.specials[r][c]=kind
                stats['created']+=1
            if self.curtain and not self.curtain['open'] and self.collected[self.curtain['color']]>=self.curtain['required']:
                self.curtain['open']=True
                for r in self.curtain['rows']:
                    for c in range(self.size):
                        if self.chains[r][c] and self.board[r][c] is None:
                            self.board[r][c]=self.random_color()
                stats['curtainOpened']=True
            self.gravity()
            groups,forced=self.runs(),[]
        self.moves-=1
        if (not self.curtain or self.curtain['open']) and all(self.goal_cleared[kind]>=target for kind,target in self.goal_targets.items()):
            self.status='won'
        elif not self.moves:
            self.status='lost'
        reshuffled=False
        if self.status=='playing' and not self.legal_actions():
            self.fresh()
            reshuffled=True
        return dict(ok=True,reshuffled=reshuffled,**stats)
