"""Target-first, color-focused setup selection. No future-action tree search."""
from copy import deepcopy


def disco_gap(colors):
    """A stable five-cell disco preparation has the form a a x a a."""
    return (len(colors)==5 and colors[0] not in (None,-1)
            and colors[0]==colors[1]==colors[3]==colors[4]
            and colors[2]!=colors[0])


def targets(env, *, centered_disco=False):
    """One missing normal-color cell in a line, square, or connected T/L/cross."""
    shapes=[]
    for n,kind in ((4,'rocket-v'),(5,'color')):
        shapes.append((kind,tuple((0,c) for c in range(n))))
        shapes.append(('rocket-h' if n==4 else kind,tuple((r,0) for r in range(n))))
    shapes.append(('propeller',((0,0),(0,1),(1,0),(1,1))))
    for horizontal in (-2,-1,0):
        for vertical in (-2,-1,0):
            cells={(0,c) for c in range(horizontal,horizontal+3)}|{(r,0) for r in range(vertical,vertical+3)}
            shapes.append(('bomb',tuple(sorted(cells))))
    result=[];seen=set()
    for r in range(env.height):
        for c in range(env.size):
            for kind,shape in shapes:
                cells=tuple(sorted((r+y,c+x) for y,x in shape))
                if (kind,cells) in seen:continue
                seen.add((kind,cells))
                if any(not env.valid([y,x]) or env.locked(y,x) for y,x in cells):continue
                colors=[env.match_color(y,x) for y,x in cells]
                if centered_disco and kind=='color' and not disco_gap(colors):continue
                for color in set(colors)-{None}:
                    if colors.count(color)!=len(cells)-1:continue
                    gap=cells[next(i for i,v in enumerate(colors) if v!=color)]
                    # A special/unknown gap is not an ordinary replacement target.
                    if env.match_color(*gap) is None:continue
                    direct=[]
                    for i in sorted(env.neighbors(gap[0]*env.size+gap[1])):
                        y,x=divmod(i,env.size)
                        if env.match_color(y,x)!=color:continue
                        # Swapping a support tile merely moves the gap elsewhere.
                        if (y,x) not in cells:direct.append([y,x])
                    result.append({'type':kind,'cells':[list(p) for p in cells],
                                   'gap':list(gap),'color':color,'directSources':direct})
    return result


def affected_cells(environment,action):
    """Current deterministic clearance footprint; no gravity/cascade lookahead."""
    env=deepcopy(environment);deterministic={'rocket-h','rocket-v','bomb'}
    consumed=set()
    if action['type']=='activate':
        r,c=action['at'];kind=env.specials[r][c]
        if kind not in deterministic:return set()
        affected={r*env.size+c}
    else:
        a,b=action['from'],action['to'];ka,kb=env.specials[a[0]][a[1]],env.specials[b[0]][b[1]]
        env.swap(a,b);ai,bi=a[0]*env.size+a[1],b[0]*env.size+b[1]
        if ka and kb:
            if ka not in deterministic or kb not in deterministic:return set()
            consumed={ai,bi}
            for i in consumed:
                y,x=divmod(i,env.size);env.board[y][x]=env.specials[y][x]=None
            affected=env.combination(ka,kb,ai,bi)|consumed
        elif ka or kb:
            if (ka or kb) not in deterministic:return set()
            affected={bi if ka else ai}
        else:
            groups=env.runs();made=env.creations(groups,[bi,ai])
            affected={i for _,cells in groups for i in cells}-set(made)
    queue=sorted(affected);triggered=set(consumed)
    for i in queue:
        y,x=divmod(i,env.size);kind=env.specials[y][x]
        if not kind or i in triggered:continue
        if kind not in deterministic:return set()
        triggered.add(i)
        for j in sorted(env.effect(kind,i)):
            if j not in affected:affected.add(j);queue.append(j)
    return {divmod(i,env.size) for i in affected if not env.covered(*divmod(i,env.size))}


def build(environment,actions,validate,*,centered_disco=False):
    """Find existing clearers for local focused-color routes, then validate only those.

    Routes use one existing swap (optionally moving a donor to the next column)
    and downward gravity, then at most one final swap. No new cleaner/swap is
    searched for on future boards. Unknown refill colors never supply a donor.
    """
    env=environment;focus=targets(env,centered_disco=centered_disco);indexed={};routes={}
    footprints=[]
    # With no incomplete formation there is no setup to validate.
    if any(not t['directSources'] for t in focus):
        footprints=[(a,affected_cells(env,a)) for a in actions]
    for target in focus:
        if target['directSources']:continue # Immediate creations are scored separately.
        gap=target['gap'];support={tuple(p) for p in target['cells']}-{tuple(gap)}
        for i in sorted(env.neighbors(gap[0]*env.size+gap[1])):
            landing=list(divmod(i,env.size))
            if tuple(landing) in support or not env.valid(landing) or env.locked(*landing):continue
            for row in range(landing[0]+1):
                entry=[row,landing[1]]
                path=[(y,landing[1]) for y in range(row,landing[0]+1)]
                if any(env.locked(y,x) for y,x in path):continue
                sources=[entry]+[[row,landing[1]+dc] for dc in (-1,1)]
                for source in sources:
                    if not env.valid(source) or env.match_color(*source)!=target['color']:continue
                    if tuple(source) in support:continue
                    transfer=source!=entry
                    required={tuple(p) for p in path[1:]}
                    if not required and not transfer:continue
                    for action,clears in footprints:
                        if transfer:
                            if action['type']!='swap' or {tuple(action['from']),tuple(action['to'])}!={tuple(source),tuple(entry)}:continue
                        if not required.issubset(clears):continue
                        # A known donor must survive the initial removal, at its
                        # post-swap cell if this action transfers it sideways.
                        donor_at=entry if transfer else source
                        if tuple(donor_at) in clears:continue
                        if support.intersection(clears):continue
                        key=repr(action);indexed[key]=action
                        routes.setdefault(key,[]).append(dict(target=target,source=source,entry=entry,landing=landing,
                                                            requiredCells=[list(p) for p in sorted(required)]))
    contexts={};validated=0
    for key,action in indexed.items():
        context=validate(action);validated+=1
        if not context['supported']:contexts[key]=context;continue
        accepted=[];seen=set()
        for item in context['opportunities']:
            for route in routes[key]:
                target=route['target']
                if item['type']!=target['type'] or not {tuple(p) for p in target['cells']}.issubset(map(tuple,item['matchCells'])):continue
                if not any(t['at']==target['gap'] and t['source']==route['source'] for t in item['tileSources']):continue
                identity=(repr(item['followupAction']),item['type'],tuple(item['position']))
                if identity in seen:continue
                seen.add(identity);accepted.append(dict(item,focus=deepcopy(route)))
        contexts[key]=dict(context,opportunities=accepted)
    return {'targets':focus,'contexts':contexts,'statistics':{'targets':len(focus),'legalActions':len(actions),
            'candidateActions':len(indexed),'validatedActions':validated}}
