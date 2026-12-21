"""Engine-facing structural sensors. No policy weights or sampled refill colors."""
from copy import deepcopy


class UnknownRefill:
    def randrange(self,*args):return None


def rocket_activation_options(env,kind,position,*,grouped_targets=False):
    """Tap or one legal ordinary-tile swap, then fire; no multi-move relocation.

    Hypothetical creation anchors are pre-gravity. Unknown refill colors can be
    ordinary swap partners; locked cells and other specials are excluded.
    Combination effects require a separate sensor, never a plain-rocket estimate.
    """
    if kind not in ('rocket-h','rocket-v'):return []
    at=list(position)
    if not env.valid(at) or env.locked(*at):return []
    active={g['type'] for g in env.goals() if g['cleared']<g['target']}
    destinations=[at]+[list(divmod(i,env.size)) for i in sorted(env.neighbors(at[0]*env.size+at[1]))]
    out=[]
    for destination in destinations:
        r,c=destination
        if not env.valid(destination) or env.locked(r,c):continue
        if destination!=at and env.specials[r][c]:continue
        obstacles=[];goals=[]
        for i in sorted(env.effect(kind,r*env.size+c)):
            y,x=divmod(i,env.size)
            if env.covered(y,x):continue
            obstacle=env.obstacle_kind(y,x)
            if env.obstacles[y][x] or env.chains[y][x] or env.grass[y][x]:obstacles.append([y,x])
            if ((env.obstacles[y][x] and (obstacle in active or obstacle=='birdhouse' and 'owl' in active
                                          or env.item_goal(obstacle) in active))
                    or env.chains[y][x] and 'chain' in active
                    or env.grass[y][x] and ('grass' in active or 'ivy' in active or env.overlay_goal in active)):goals.append([y,x])
        from .goal_targets import distinct_targets, obstacle_identity
        # Additive: distinct obstacle identities (a grouped column counts once),
        # reported in both modes so routes compare the same unit.
        identities=sorted({obstacle_identity(env,y,x) for y,x in obstacles})
        if grouped_targets:
            obstacles=distinct_targets(env,obstacles)
            goals=distinct_targets(env,goals)
        action={'type':'activate','at':at} if destination==at else env.normalize_action({'type':'swap','from':at,'to':destination})
        out.append({'action':action,'activationPosition':destination,'obstacleTargets':obstacles,
                    'obstacleReach':len(obstacles),'goalTargets':goals,'goalReach':len(goals),
                    'obstacleIdentities':identities})
    return out


def creation_opportunities(env):
    """One visible swap to a special; unknown cells cannot supply colors."""
    out=[]
    for action in env.legal_actions():
        if action['type']!='swap':continue
        a,b=action['from'],action['to']
        if any(env.board[r][c] is None or env.specials[r][c] for r,c in (a,b)):continue
        env.swap(a,b)
        groups=env.runs();made=env.creations(groups,[b[0]*env.size+b[1],a[0]*env.size+a[1]])
        for i,kind in made.items():
            footprint=env.effect(kind,i) if kind in ('rocket-h','rocket-v','bomb') else set()
            active={g['type'] for g in env.goals() if g['cleared']<g['target']}
            targets=[]
            for j in sorted(footprint):
                r,c=divmod(j,env.size)
                if env.covered(r,c):continue
                obstacle=env.obstacle_kind(r,c)
                if ((env.obstacles[r][c] and (obstacle in active or obstacle=='birdhouse' and 'owl' in active
                                              or env.item_goal(obstacle) in active))
                        or env.chains[r][c] and 'chain' in active
                        or env.grass[r][c] and ('ivy' in active or 'grass' in active or env.overlay_goal in active)):targets.append([r,c])
            component={i}
            while True:
                expanded=component | {j for _,cells in groups if component.intersection(cells) for j in cells}
                if expanded==component:break
                component=expanded
            virtual=deepcopy(env) if kind in ('rocket-h','rocket-v') else None
            if virtual is not None:
                for anchor,value in made.items():
                    y,x=divmod(anchor,env.size);virtual.specials[y][x]=value
            options=rocket_activation_options(virtual,kind,list(divmod(i,env.size))) if virtual is not None else []
            best=max(options,key=lambda x:(x['obstacleReach'],x['goalReach']),default=None)
            out.append({'activationOptions':options,'bestActivation':best,
                        'bestObstacleReach':best['obstacleReach'] if best else len(targets),
                        'followupAction':deepcopy(action),'type':kind,'position':list(divmod(i,env.size)),
                        'goalTargets':targets,'goalReach':len(targets),
                        'matchCells':[list(divmod(j,env.size)) for j in sorted(component)]})
        env.swap(a,b)
    return out


def context(environment,action):
    """Known-tile match/blast resolution with symbolic unknown refill slots.

    No engine step or sampled future colors. Rocket/TNT activations, swaps and
    their deterministic chains/combos share the same removal/gravity projection.
    Random/color-dependent effects and hidden curtains are explicitly unsupported.
    """
    env=deepcopy(environment);action=env.normalize_action(action)
    if action not in env.legal_actions():raise ValueError('Expected a legal action.')
    def unsupported(reason):return {'supported':False,'reason':reason,'opportunities':[]}
    if env.curtain and not env.curtain['open']:return unsupported('Hidden curtain cells.')
    if env.has_collection_items or env.has_grouped_columns:return unsupported('Turtle/grouped-column projection requires a dedicated sensor.')
    deterministic={'rocket-h','rocket-v','bomb'}
    before=creation_opportunities(env)
    origins=[[[r,c] if env.board[r][c] is not None or env.obstacle_types[r][c]=='lantern' else None for c in range(env.size)] for r in range(env.height)]
    forced=set();initial_blast=set();consumed=set();preferred=[]
    if action['type']=='activate':
        at=action['at'];forced={at[0]*env.size+at[1]}
        groups=[]
    else:
        a,b=action['from'],action['to'];ka,kb=env.specials[a[0]][a[1]],env.specials[b[0]][b[1]]
        env.swap(a,b);origins[a[0]][a[1]],origins[b[0]][b[1]]=origins[b[0]][b[1]],origins[a[0]][a[1]]
        ai,bi=a[0]*env.size+a[1],b[0]*env.size+b[1];preferred=[bi,ai]
        if ka and kb:
            if ka not in deterministic or kb not in deterministic:return unsupported('Combo uses a random or color-dependent effect.')
            consumed={ai,bi}
            for i in consumed:
                r,c=divmod(i,env.size);env.board[r][c]=env.specials[r][c]=origins[r][c]=None
            forced=env.combination(ka,kb,ai,bi);initial_blast=set(forced);groups=[]
        elif ka or kb:
            forced={bi if ka else ai};groups=[]
        else:groups=env.runs()
    removed=set();waves=0
    env.rng=UnknownRefill()
    while groups or forced:
        waves+=1
        made=env.creations(groups,preferred if waves==1 else [])
        matched={i for _,cells in groups for i in cells}
        affected=matched|set(forced);blasted=set(initial_blast)
        events=[set(initial_blast)] if initial_blast else [];initial_blast=set()
        queue=sorted(affected);triggered=set(consumed);consumed=set()
        for i in queue:
            r,c=divmod(i,env.size)
            if env.covered(r,c):continue
            kind=env.specials[r][c]
            if not kind or i in triggered:continue
            if kind not in deterministic:return unsupported('Chained activation uses a random or color-dependent effect.')
            triggered.add(i);made.pop(i,None)
            blast=env.effect(kind,i);blasted.update(blast);events.append(set(blast))
            for j in sorted(blast):
                if j not in affected:affected.add(j);queue.append(j)
        hits=set();ivy=set()
        for i in sorted(affected):
            r,c=divmod(i,env.size)
            if env.covered(r,c):continue
            if env.uses_ivy:
                if env.grass[r][c] and i in blasted:ivy.add((r,c))
                if i in matched:
                    for j in env.neighbors(i):
                        y,x=divmod(j,env.size)
                        if env.grass[y][x]:ivy.add((y,x))
            if env.obstacles[r][c]:
                if env.match_damageable(r,c) or i in blasted:hits.add(i)
                continue
            if i in matched:
                for j in env.neighbors(i):
                    y,x=divmod(j,env.size)
                    if env.obstacles[y][x] and env.match_damageable(y,x) and not env.covered(y,x):hits.add(j)
            if env.chains[r][c]:
                if i in blasted:env.chains[r][c]=None;env.goal_cleared['chain']+=1
                continue
            if not env.uses_ivy and not env.floor_goal and env.grass[r][c] and (i in matched or i in blasted):
                env.grass[r][c]=max(0,env.grass[r][c]-1) or None
                if not env.grass[r][c]:env.goal_cleared['grass']+=1
            if i not in made:
                removed.add(i);env.board[r][c]=env.specials[r][c]=origins[r][c]=None
        if env.floor_goal or env.cabinets:
            # Floors and cabinets count discrete events: follow the engine's event order.
            from mechanics.floors import resolve_events
            resolve_events(env,matched,hits-blasted,events)
        else:env.damage_wave(hits)
        for r,c in sorted(ivy):env.grass[r][c]=None;env.goal_cleared['ivy']+=1
        for i,kind in made.items():
            r,c=divmod(i,env.size);env.specials[r][c]=kind
        fallen=[[None]*env.size for _ in range(env.height)]
        for c in range(env.size):
            bottom=env.height-1
            while bottom>=0:
                if env.gravity_blocked(bottom,c):fallen[bottom][c]=origins[bottom][c];bottom-=1;continue
                top=bottom
                while top>=0 and not env.gravity_blocked(top,c):top-=1
                values=[origins[r][c] for r in range(top+1,bottom+1) if env.board[r][c] is not None or env.obstacle_types[r][c]=='lantern']
                for r,source in zip(range(bottom-len(values)+1,bottom+1),values):fallen[r][c]=source
                bottom=top-1
        env.gravity();origins=fallen
        groups=env.runs();forced=set()
    after=creation_opportunities(env)
    moves=[{'from':source,'to':[r,c]} for r,row in enumerate(fallen) for c,source in enumerate(row) if source is not None and source!=[r,c]]
    for item in after:
        a,b=item['followupAction']['from'],item['followupAction']['to']
        item['tileSources']=[]
        for p in item['matchCells']:
            source_at=b if p==a else a if p==b else p
            item['tileSources'].append({'at':p,'source':fallen[source_at[0]][source_at[1]]})
    return {'supported':True,'beforeOpportunities':before,'opportunities':after,
            'removedCells':[list(divmod(i,env.size)) for i in sorted(removed)],
            'tileMovements':moves,'knownBoard':deepcopy(env.board),'specials':deepcopy(env.specials),'knownCascadeWaves':waves,
            'uncertainty':'Structural plan only; unknown refill matches or cascades may disrupt it.'}
