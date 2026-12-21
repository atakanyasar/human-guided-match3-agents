"""Verified reconstruction of saved trajectories and linked continuations."""
from copy import deepcopy
from match3 import Match3
from recording import compact_observation
from level_loader import apply_rules, historical_version


def check_observation(env,saved):
    current=compact_observation(env.observe())
    if 'absent' not in saved and not any(any(row) for row in current.get('absent',[])):current.pop('absent',None)
    if current!=saved:raise ValueError('Reconstructed state differs from saved observation.')


def restore(episode,step,load,seen=None):
    if episode.get('schemaVersion')!=2:raise ValueError('Only schema-v2 episodes can be resumed.')
    decisions=episode['decisions']
    if type(step) is not int or not 0<=step<=len(decisions):raise ValueError('Invalid saved step.')
    seen=set() if seen is None else set(seen)
    identity=episode.get('episodeId')
    if identity in seen or len(seen)>=32:raise ValueError('Invalid continuation chain.')
    seen.add(identity)
    metadata=episode['environment'];version=metadata['version']
    continuation=episode.get('continuation')
    if continuation:
        parent=load(continuation['sourceEpisode'])
        env=restore(parent,continuation['sourceStep'],load,seen)
        if env.level_id!=metadata['levelId'] or env.seed!=str(episode['seed']):raise ValueError('Continuation source differs.')
        env.directional_swaps=version in ('0.8.0','0.9.0')
        env.stationary_lanterns=version in ('0.8.0','0.9.0','0.10.0','0.11.0')
        if continuation.get('moveBudgetDelta'):
            env.moves+=continuation['moveBudgetDelta']
            if env.status=='lost' and env.moves>0:env.status='playing'
        env.special_swap_matches=metadata.get('specialSwapMatches',False)
        env.rules_version=historical_version(metadata['levelId'],version)
        if env.level_source is not None:apply_rules(env,version)  # this record's mechanics from its first move
        env.metadata=deepcopy(metadata)
    else:
        env=Match3(metadata['levelId'],directional_swaps=version in ('0.8.0','0.9.0'),
                   stationary_lanterns=version in ('0.8.0','0.9.0','0.10.0','0.11.0'),
                   tile_colors=metadata.get('tileColors',list(range(5))),
                   special_swap_matches=metadata.get('specialSwapMatches',False),
                   rules_version=historical_version(metadata['levelId'],version))
        env.reset(episode['seed'])
        if env.metadata['version']!=version and not (metadata['levelId']=='royal-kingdom-48' and version=='0.13.2'):raise ValueError('Unsupported saved environment version.')
        from level_loader import read_reference
        definition=read_reference(metadata['levelId'])
        historical=definition['runtime'].get('historicalMoveLimits',{}) if definition else {}
        env.moves=metadata.get('moveLimit',historical.get(version,env.moves))
        env.special_swap_matches=metadata.get('specialSwapMatches',False)
        env.metadata=deepcopy(metadata)
    states={s['id']:s for s in episode['states']}
    check_observation(env,states[episode.get('initialStateId','s0')]['observation'])
    for decision in decisions[:step]:
        check_observation(env,states[decision['beforeStateId']]['observation'])
        if not env.step(decision['action'])['ok']:raise ValueError('Saved action cannot be replayed.')
        after=states.get(decision.get('afterStateId'))
        if after:check_observation(env,after['observation'])
    return env
