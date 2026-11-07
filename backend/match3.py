"""Headless Match-3 environment. No web or storage dependencies."""
from copy import deepcopy
import random

N = 8
RULES = ('Royal Match-inspired research rules v0.5.0: 8x8, 5 colors, 32 moves; '
         'Obstacle-only goals: 4 two-layer crates, 2 three-hit stones, 12 two-layer grass cells and 4 chains. No color collection goals. Stones need direct power-up hits; chains lock tiles until a direct power-up hit releases them; grass loses a layer from a match or direct blast on its cell. '
         '4-line creates directional rocket, 2x2 square propeller, T/L creates TNT, '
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


def grid():
    return [[None for _ in range(N)] for _ in range(N)]


class Match3:
    metadata = {'id': 'match3', 'version': '0.5.0', 'rules': RULES,
                'actionSchema': {'swap': {'type':'swap','from':'[row,column]','to':'[row,column]'},
                                 'activate': {'type':'activate','at':'[row,column]'},
                                 'coordinates':'zero-based'}}

    def reset(self, seed):
        self.seed = str(seed)
        self.rng = random.Random(self.seed)
        self.board, self.specials, self.obstacles = grid(), grid(), grid()
        self.moves, self.collected, self.targets = 32, [0]*5, [0]*5
        self.obstacle_types, self.grass, self.chains = grid(), grid(), grid()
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
        self.fresh()

    def observe(self):
        return deepcopy({'board':self.board, 'specials':self.specials,
                         'obstacles':self.obstacles, 'obstacleTypes':self.obstacle_types,
                         'grass':self.grass,'chains':self.chains,'goals':self.goals(), 'moves':self.moves,
                         'collected':self.collected, 'targets':self.targets,
                         'cratesCleared':self.crates_cleared, 'crateTarget':self.crate_target})

    def outcome(self):
        return {'terminated':self.status != 'playing',
                'success':None if self.status == 'playing' else self.status == 'won',
                'status':self.status, 'metrics':{k:v for k,v in self.observe().items()
                                               if k not in ('board','specials','obstacles','obstacleTypes','grass','chains')}}

    def goals(self):
        return [{'type':kind,'target':target,'cleared':self.goal_cleared[kind]}
                for kind,target in self.goal_targets.items()]

    def obstacle_kind(self,r,c):
        return self.obstacle_types[r][c] or 'crate'

    def locked(self,r,c):
        return bool(self.obstacles[r][c] or self.chains[r][c])

    @staticmethod
    def valid(p):
        return isinstance(p,list) and len(p)==2 and all(type(v) is int and 0<=v<N for v in p)

    def runs(self):
        out=[]
        for axis in range(2):
            for line in range(N):
                start=0
                while start<N:
                    r,c=(start,line) if axis else (line,start)
                    v=self.match_color(r,c)
                    end=start+1
                    while v is not None and end<N and self.match_color(end if axis else line,line if axis else end)==v:
                        end+=1
                    if v is not None and end-start>=3:
                        out.append((axis,[(x*N+line if axis else line*N+x) for x in range(start,end)]))
                    start=end
        for r in range(N-1):
            for c in range(N-1):
                cells=[r*N+c,r*N+c+1,(r+1)*N+c,(r+1)*N+c+1]
                color=self.match_color(r,c)
                if color is not None and all(self.match_color(*divmod(i,N))==color for i in cells):
                    out.append((2,cells))
        return out

    def match_color(self,r,c):
        return None if self.specials[r][c] or self.chains[r][c] else self.board[r][c]

    def swap(self,a,b):
        for layer in (self.board,self.specials):
            layer[a[0]][a[1]],layer[b[0]][b[1]]=layer[b[0]][b[1]],layer[a[0]][a[1]]

    def legal_actions(self):
        if self.status!='playing':
            return []
        out=[{'type':'activate','at':[r,c]} for r in range(N) for c in range(N) if self.specials[r][c] and not self.chains[r][c]]
        for r in range(N):
            for c in range(N):
                for dr,dc in ((0,1),(1,0)):
                    a,b=[r,c],[r+dr,c+dc]
                    if not self.valid(b) or self.locked(r,c) or self.locked(b[0],b[1]):
                        continue
                    special=self.specials[r][c] or self.specials[b[0]][b[1]]
                    self.swap(a,b)
                    if special or self.runs():
                        out.append({'type':'swap','from':a,'to':b})
                        out.append({'type':'swap','from':b,'to':a})
                    self.swap(a,b)
        return out

    def fresh(self):
        while True:
            self.board,self.specials=grid(),grid()
            for r in range(N):
                for c in range(N):
                    if self.obstacles[r][c]:
                        continue
                    while True:
                        v=self.rng.randrange(5)
                        if not ((c>1 and self.board[r][c-1]==v==self.board[r][c-2]) or
                                (r>1 and self.board[r-1][c]==v==self.board[r-2][c])):
                            break
                    self.board[r][c]=v
            if not self.runs() and self.legal_actions():
                break

    def gravity(self):
        for c in range(N):
            bottom=N-1
            while bottom>=0:
                if self.locked(bottom,c):
                    bottom-=1
                    continue
                top=bottom
                while top>=0 and not self.locked(top,c):
                    top-=1
                vals=[(self.board[r][c],self.specials[r][c]) for r in range(top+1,bottom+1)
                      if self.board[r][c] is not None]
                while len(vals)<bottom-top:
                    vals.insert(0,(self.rng.randrange(5),None))
                for r,v in zip(range(top+1,bottom+1),vals):
                    self.board[r][c],self.specials[r][c]=v
                bottom=top-1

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
                  ('rocket-v' if longest[0] else 'rocket-h') if len(longest[1])==4 else
                  'propeller' if any(g[0]==2 for g in component) else None)
            if kind:
                ordered=sorted(cells)
                at=next((i for i in preferred if i in cells),ordered[len(ordered)//2])
                out[at]=kind
        return out

    def area(self,i,radius):
        r,c=divmod(i,N)
        return {y*N+x for y in range(max(0,r-radius),min(N,r+radius+1))
                for x in range(max(0,c-radius),min(N,c+radius+1))}

    def neighbors(self,i):
        r,c=divmod(i,N)
        return {y*N+x for y,x in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)) if 0<=y<N and 0<=x<N}

    def common_color(self):
        counts=[sum(self.match_color(r,c)==v for r in range(N) for c in range(N)) for v in range(5)]
        return max(range(5),key=lambda v:counts[v])

    def target(self,excluded):
        crates=[r*N+c for r in range(N) for c in range(N) if (self.obstacles[r][c] or self.grass[r][c] or self.chains[r][c]) and r*N+c not in excluded]
        tiles=[r*N+c for r in range(N) for c in range(N) if self.board[r][c] is not None and r*N+c not in excluded]
        options=crates or tiles
        return self.rng.choice(options) if options else None

    def effect(self,kind,i,color=None):
        r,c=divmod(i,N)
        if kind=='rocket-h': return {r*N+x for x in range(N)}
        if kind=='rocket-v': return {y*N+c for y in range(N)}
        if kind=='bomb': return self.area(i,2)
        if kind=='color':
            color=self.common_color() if color is None else color
            return {y*N+x for y in range(N) for x in range(N) if self.match_color(y,x)==color}|{i}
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
            return set(range(N*N))
        if 'color' in kinds:
            other=kb if ka=='color' else ka
            color=self.common_color()
            for r in range(N):
                for c in range(N):
                    if self.match_color(r,c)==color:
                        self.specials[r][c]=self.rng.choice(['rocket-h','rocket-v']) if other.startswith('rocket') else other
                        blast.add(r*N+c)
            return blast
        rockets=sum(k.startswith('rocket') for k in kinds)
        if rockets==2:
            return blast|self.effect('rocket-h',bi)|self.effect('rocket-v',bi)
        if rockets and 'bomb' in kinds:
            r,c=divmod(bi,N)
            return blast|{y*N+x for y in range(N) for x in range(N) if abs(y-r)<=1 or abs(x-c)<=1}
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

    def step(self,action):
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
            ai=bi=at[0]*N+at[1]
            groups=[]
            forced={ai}
        else:
            a,b=action.get('from'),action.get('to')
            if (not self.valid(a) or not self.valid(b) or abs(a[0]-b[0])+abs(a[1]-b[1])!=1 or
                    self.locked(a[0],a[1]) or self.locked(b[0],b[1])):
                return {'ok':False,'message':'Select two adjacent unlocked tiles.'}
            ka,kb=self.specials[a[0]][a[1]],self.specials[b[0]][b[1]]
            self.swap(a,b)
            ai,bi=a[0]*N+a[1],b[0]*N+b[1]
            groups=[] if ka or kb else self.runs()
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
        stats=dict(cleared=0,cascades=0,activated=2 if combo else 0,created=0,damaged=0,combined=combo)
        while groups or forced:
            stats['cascades']+=1
            made=self.creations(groups,[bi,ai] if stats['cascades']==1 else [])
            affected=set(forced)
            for _,cells in groups:
                affected.update(cells)
            blasted=set(initial_blast)
            initial_blast=set()
            queue=sorted(affected)
            triggered=set(consumed)
            consumed=set()
            for i in queue:
                r,c=divmod(i,N)
                kind=self.specials[r][c]
                if not kind or i in triggered:
                    continue
                triggered.add(i)
                stats['activated']+=1
                made.pop(i,None)
                blast=self.effect(kind,i,color_targets.get(i))
                blasted.update(blast)
                for j in blast:
                    if j not in affected:
                        affected.add(j)
                        queue.append(j)
            hit=set()
            matched={i for _,cells in groups for i in cells}
            for i in sorted(affected):
                r,c=divmod(i,N)
                if self.obstacles[r][c]:
                    if self.obstacle_kind(r,c)=='crate' or i in blasted:
                        hit.add(i)
                    continue
                for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    y,x=r+dr,c+dc
                    if i in matched and 0<=y<N and 0<=x<N and self.obstacles[y][x] and self.obstacle_kind(y,x)=='crate':
                        hit.add(y*N+x)
                if self.chains[r][c]:
                    if i in blasted:
                        self.chains[r][c]=None
                        self.goal_cleared['chain']+=1
                        stats['damaged']+=1
                    # The hit releases the item; it is not consumed in this wave.
                    continue
                if self.grass[r][c] and (i in matched or i in blasted):
                    self.grass[r][c]-=1
                    stats['damaged']+=1
                    if not self.grass[r][c]:
                        self.grass[r][c]=None
                        self.goal_cleared['grass']+=1
                if i in made:
                    continue
                if self.board[r][c] is not None:
                    self.collected[self.board[r][c]]+=1
                    stats['cleared']+=1
                self.board[r][c]=self.specials[r][c]=None
            for i in sorted(hit):
                r,c=divmod(i,N)
                self.obstacles[r][c]-=1
                stats['damaged']+=1
                if not self.obstacles[r][c]:
                    kind=self.obstacle_kind(r,c)
                    self.obstacles[r][c]=None
                    self.obstacle_types[r][c]=None
                    self.goal_cleared[kind]+=1
                    if kind=='crate':self.crates_cleared+=1
            for i,kind in made.items():
                r,c=divmod(i,N)
                self.specials[r][c]=kind
                stats['created']+=1
            self.gravity()
            groups,forced=self.runs(),[]
        self.moves-=1
        if all(self.goal_cleared[kind]>=target for kind,target in self.goal_targets.items()):
            self.status='won'
        elif not self.moves:
            self.status='lost'
        reshuffled=False
        if self.status=='playing' and not self.legal_actions():
            self.fresh()
            reshuffled=True
        return dict(ok=True,reshuffled=reshuffled,**stats)
