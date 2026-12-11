"""Human-readable labels for score contributions, never human annotations.

This module explains existing scores; it does not select actions or change them.
New strategies should add their reason mapping here alongside the policy change.
"""

REASONS={
    'disco_swap_setup':('disco-swap','Leave a known tile ready to swap into a five-tile line.'),
    'disco_neighbor_clear':('disco-space','Clear space beside a surviving disco ball.'),
    'landed_reach_gain':('landed-reach','Create a power-up with better obstacle reach after gravity.'),
    'created_combo':('new-combo','Create a power-up that lands beside another power-up.'),
    'combo_setup':('combo-setup','Bring a power-up next to the disco ball after the fall.'),
    'combo_approach':('approach','Reduce the distance to a disco combo after the fall.'),
    'powerup_drop':('drop','Drop a power-up where it can hit more obstacles.'),
    'color_refill':('refill','Open a refill at the missing color of a five-tile line.'),
    'objective_progress':('goals','Advance the remaining level goals.'),
    'open_board':('open','Clear blockers to open the board.'),
    'build_special':('create','Create a useful power-up.'),
    'efficient_clear':('clear','Clear more tiles.'),
    'conserve_special':('conserve','Preserve an unproductive power-up.'),
    'human_aimed_special':('aimed','Create a power-up that can hit many obstacles.'),
    'human_color_ball':('color','Create a disco ball.'),
    'human_defer_special':('conserve','Preserve a power-up for a better opportunity.'),
    'v2_color_combo':('color-combo','Combine a disco ball with another power-up.'),
    'v2_combo':('combo','Combine power-ups.'),
    'v2_color_create':('color','Create a disco ball.'),
    'v2_aimed_create':('aimed','Create a power-up that can hit many obstacles.'),
    'v2_special_create':('create','Create a useful power-up.'),
    'v2_finish':('finish','Finish obstacles instead of only damaging them.'),
    'v2_special_hits':('special-hit','Activate a power-up to hit obstacles.'),
    'v2_owl':('owl','Release owls.'),
    'v2_near_create':('near-combo','Create a power-up near another one for a combo.'),
    'v2_approach_color':('approach','Bring a power-up closer to the disco ball.'),
    'v2_setup':('setup','Prepare a useful power-up next turn (estimated).'),
    'v2_defer_color':('conserve-color','Keep the disco ball for a better combo.'),
    'v2_clear_opportunity':('clear-opportunity','Clear tiles to open a better opportunity.'),
    'v2_fallback_hits':('fallback','Hit obstacles when no better opportunity is detected.'),
    'rocket_preparation':('rocket-setup','Prepare a rocket that can hit many obstacles.'),
    'bomb_preparation':('bomb-setup','Prepare a TNT that can hit obstacles.'),
    'propeller_preparation':('propeller-setup','Prepare to create a propeller.'),
    'color_preparation':('color-setup','Prepare to create a disco ball.'),
    'plan_goal':('goals','Advance the remaining level goals.'),
    'plan_damage':('damage','Remove more obstacle layers.'),
    'plan_access':('open','Clear blockers to open the board.'),
    'plan_inventory':('inventory','Keep useful power-ups for later moves.'),
    'plan_mobility':('mobility','Leave more legal moves available.'),
    'plan_terminal':('win','Complete the level.'),
    'goal_contact':('goals','Contact and damage goal obstacles in the first wave.'),
    'obstacle_finish':('finish','Remove the last obstacle layer (and release owls).'),
    'created_reach':('aimed','Create a power-up that reaches many goals or obstacles.'),
    'color_ball':('color','Create a disco ball.'),
    'combine_specials':('combo','Combine two power-ups.'),
    'preparation':('setup','Prepare a power-up that becomes creatable next turn.'),
    'fall_rocket':('fall-rocket','Clear a path so a tile falls and a rocket becomes creatable next turn.'),
}


def leading_reasons(item,agent_id,limit=3):
    """Rank mapped reasons by positive weighted contribution, not raw weight.

    Repeated reason IDs combine their contributions. Zero/negative terms never
    become positive rationales. Tie randomness is not disguised as a strategy.
    """
    groups={}
    for term in item.get('contributions',[]):
        if term['score']<=0:continue
        reason_id,text=REASONS.get(term['id'],('unmapped','Reason label unavailable.'))
        if reason_id not in groups:
            groups[reason_id]={'id':reason_id,'text':text,'score':0,'strategyIds':[], 'source':'agent-strategy'}
        groups[reason_id]['score']+=term['score'];groups[reason_id]['strategyIds'].append(term['id'])
    if groups:return sorted(groups.values(),key=lambda r:r['score'],reverse=True)[:limit]
    text=('Random baseline; no strategy reasons.' if agent_id=='random' else
          'Greedy baseline: rank by the configured immediate-effect score.' if agent_id=='greedy' else
          'No positive strategy contribution; penalties and seeded tie-breaking determine the ranking.')
    return [{'id':'baseline','text':text,'score':None,'strategyIds':[],'source':'agent-strategy'}]


def annotate(recommendation,agent_id):
    for item in recommendation['ranking']:item['agentReasons']=leading_reasons(item,agent_id)
    return recommendation
