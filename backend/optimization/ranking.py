"""Dependency-free, deterministic nonnegative pairwise ranking optimization."""
import math


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def constraints(decisions):
    rows=[]
    for d in decisions:
        human=d['candidates'][d['humanIndex']]['values']
        alternatives=[c for i,c in enumerate(d['candidates']) if i!=d['humanIndex']]
        for c in alternatives:
            rows.append(([x-y for x,y in zip(human,c['values'])],1/len(decisions)/len(alternatives)))
    return rows


def metrics(decisions,weights,margin=1):
    details=[]
    for d in decisions:
        candidates=d['candidates'];scores=[dot(c['values'],weights) for c in candidates]
        ordered=sorted(range(len(candidates)),key=lambda i:(scores[i],candidates[i]['randomScore']),reverse=True)
        h=d['humanIndex'];other=max((v for i,v in enumerate(scores) if i!=h),default=scores[h])
        ties=[i for i,c in enumerate(candidates) if i!=h and c['values']==candidates[h]['values']]
        details.append({'episode':d['episode'],'step':d['step'],'rank':ordered.index(h)+1,
                        'match':ordered[0]==h,'gap':other-scores[h],
                        'marginSatisfied':scores[h]-other>=margin-1e-8,
                        'identicalFeatureAlternatives':ties,
                        'unavoidableTieLoss':any(candidates[i]['randomScore']>candidates[h]['randomScore'] for i in ties),
                        'humanAction':candidates[h]['action'],
                        'preferredAction':candidates[ordered[0]]['action'],'reason':d['reason']})
    n=len(details)
    return {'matches':sum(d['match'] for d in details),'count':n,
            'agreement':sum(d['match'] for d in details)/n,
            'exactMatchUpperBound':n-sum(d['unavoidableTieLoss'] for d in details),
            'meanRank':sum(d['rank'] for d in details)/n,
            'meanPositiveGap':sum(max(0,d['gap']) for d in details)/n,
            'strictMarginDecisions':sum(d['marginSatisfied'] for d in details),'decisions':details}


def fit(decisions,initial,*,regularization=0.001,margin=1,max_sweeps=1000,tolerance=1e-9):
    """Cyclic coordinate descent; exact 1-D minimization by derivative bisection.

    Objective: mean_per_decision(mean_alternative(max(0,m-delta*w)^2))
               + regularization * ||w-initial||^2 / number_of_weights.
    Weights remain nonnegative. Values and candidate shortlist stay fixed.
    """
    if not decisions or not initial or any(not math.isfinite(w) or w<0 for w in initial):
        raise ValueError('Nonempty decisions and finite nonnegative initial weights required.')
    if regularization<0 or margin<=0 or max_sweeps<1:raise ValueError('Invalid optimization settings.')
    rows=constraints(decisions);weights=list(initial);scores=[dot(d,weights) for d,_ in rows]
    penalty=regularization/len(weights)
    history=[];best=None
    for sweep in range(max_sweeps+1):
        loss=sum(q*max(0,margin-s)**2 for (_,q),s in zip(rows,scores))
        objective=loss+penalty*sum((w-w0)**2 for w,w0 in zip(weights,initial))
        m=metrics(decisions,weights,margin)
        entry={'sweep':sweep,'objective':objective,'rankingLoss':loss,'matches':m['matches'],
               'meanRank':m['meanRank'],'meanPositiveGap':m['meanPositiveGap'],'weights':list(weights)}
        history.append(entry)
        # Objective is the optimizer's target. Checkpoint selection explicitly
        # prioritizes exact imitation, then rank, score deficit, then objective.
        key=(-m['matches'],m['meanRank'],m['meanPositiveGap'],objective)
        if best is None or key<best[0]:best=(key,entry)
        if sweep==max_sweeps:break
        change=0
        for k in range(len(weights)):
            old=weights[k]
            def derivative(x):
                return -2*sum(q*d[k]*max(0,margin-s-d[k]*(x-old))
                              for (d,q),s in zip(rows,scores))+2*penalty*(x-initial[k])
            if abs(derivative(old))<1e-12:new=old
            elif derivative(0)>=0:new=0.0
            else:
                hi=max(1,old)
                while derivative(hi)<-1e-12 and hi<1e12:hi*=2
                lo=0.0
                for _ in range(55):
                    mid=(lo+hi)/2
                    if derivative(mid)<0:lo=mid
                    else:hi=mid
                new=(lo+hi)/2
            weights[k]=new
            for i,(d,_) in enumerate(rows):scores[i]+=d[k]*(new-old)
            change=max(change,abs(new-old))
        if change<tolerance:break
    return {'selected':best[1],'last':history[-1],'history':history,
            'regularization':regularization,'margin':margin,
            'convergence':'coordinate-change tolerance' if change<tolerance else 'sweep budget'}
