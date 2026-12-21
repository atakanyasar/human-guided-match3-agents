"""Stable, Match-3-specific feature API (v1).

LLM EDIT CONTRACT: existing functions and field meanings are stable. Add new
helpers/fields when needed; do not change existing ones to tune a policy.
Scoring belongs in each agent version’s policy.py. Engine rule changes may require a versioned update.
All analysis uses private copies: never advances the real board or its RNG.
"""
from copy import deepcopy

HELPER_API_VERSION = 1


class Match3Features:
    """Read-only view of ONE decision state. Construct again after each move.

    Coordinates: [row, column], zero-based. Neighbor means orthogonal only.
    Action dictionaries use the engine's swap / activate schema.
    """

    def __init__(self, environment):
        self._environment = deepcopy(environment)
        self._observation = environment.observe()
        self._actions = environment.legal_actions()
        self._cache = {}

    def observation(self):
        """JSON-compatible visible state; returned objects can be edited safely."""
        return deepcopy(self._observation)

    def legal_actions(self):
        return deepcopy(self._actions)

    def tie_break_seed(self):
        """Stable identity for policy RNG; does not expose the engine RNG state."""
        return 'baseline-v1:' + self._environment.seed + ':' + str(self._observation['moves'])

    def neighbors(self, position):
        """Orthogonal, in-bounds cells; no diagonals."""
        if not self._environment.valid(position):
            raise ValueError('Expected an in-bounds [row, column].')
        r, c = position
        rows, cols = len(self._observation['board']), len(self._observation['board'][0])
        return [[y, x] for y, x in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
                if 0 <= y < rows and 0 <= x < cols]

    def _empty_layer(self):
        return [[None for _ in row] for row in self._observation['board']]

    def adjacent_obstacles(self, position):
        """Distinct neighboring crates, with remaining layer counts."""
        return [{'position': p, 'layers': self._observation['obstacles'][p[0]][p[1]]}
                for p in self.neighbors(position) if self._observation['obstacles'][p[0]][p[1]]
                and ((self._observation['obstacleTypes'] if 'obstacleTypes' in self._observation else self._empty_layer())[p[0]][p[1]] or 'crate')=='crate']

    def count_adjacent_obstacles(self, position):
        """Count crates, not their layers."""
        return len(self.adjacent_obstacles(position))

    def adjacent_game_elements(self, position):
        """All neighboring obstacle layers, including overlays (v0.5+).

        Existing crate-only helpers keep their original contract.
        """
        found=[]
        for p in self.neighbors(position):
            r,c=p
            layers=self._observation['obstacles'][r][c]
            if layers:
                found.append({'position':p,'type':self._observation['obstacleTypes'][r][c] or 'crate','layers':layers})
            # A named floor overlay (v0.15+, e.g. 'ice') reports its own type; legacy levels keep 'grass'.
            for key,kind in [('grass',self._observation.get('overlayType') or 'grass'),('chains','chain')]:
                layers=self._observation[key][r][c]
                if layers:found.append({'position':p,'type':kind,'layers':layers})
        return found

    def analyze_action(self, action):
        """Immediate effects BEFORE gravity/refill; not a full rollout.

        Returns immediateClearCount, affectedCells, createdSpecials,
        combinesSpecials, adjacentObstacleCount. Stochastic special targeting
        follows a private clone of the current engine RNG (single realization,
        not an expectation). Cascades and chained specials are not expanded.
        Preserves baseline-v1 counting, including consumed combo pair tiles.
        """
        action=self._environment.normalize_action(action)
        if action not in self._actions:
            raise ValueError('Expected a legal action for this decision state.')
        key = repr(action)
        if key in self._cache:
            return deepcopy(self._cache[key])
        env = deepcopy(self._environment)
        width = len(self._observation['board'][0])
        created = {}
        combined = False
        if action['type'] == 'activate':
            at = action['at']
            affected = env.effect(env.specials[at[0]][at[1]], at[0]*width+at[1])
            positions = [at]
        else:
            a, b = action['from'], action['to']
            positions = [a, b]
            ka, kb = env.specials[a[0]][a[1]], env.specials[b[0]][b[1]]
            env.swap(a, b)
            ai, bi = a[0]*width+a[1], b[0]*width+b[1]
            if ka and kb:
                combined = True
                env.board[a[0]][a[1]] = env.board[b[0]][b[1]] = None
                env.specials[a[0]][a[1]] = env.specials[b[0]][b[1]] = None
                affected = env.combination(ka, kb, ai, bi) | {ai, bi}
            elif ka or kb:
                at = bi if ka else ai
                color = env.board[a[0]][a[1]] if ka else env.board[b[0]][b[1]]
                affected = env.effect(ka or kb, at, color)
            else:
                groups = env.runs()
                created = env.creations(groups, [bi, ai])
                affected = {i for _, cells in groups for i in cells} - set(created)
        obstacle_positions = {tuple(o['position']) for p in positions for o in self.adjacent_obstacles(p)}
        result = {
            'immediateClearCount': sum(self._observation['board'][r][c] is not None
                                       for r,c in (divmod(i,width) for i in affected)),
            'affectedCells': [list(divmod(i,width)) for i in sorted(affected)],
            'createdSpecials': [{'position': list(divmod(i,width)), 'type': kind}
                                for i,kind in sorted(created.items())],
            'combinesSpecials': combined,
            'adjacentObstacleCount': len(obstacle_positions),
        }
        self._cache[key] = result
        return deepcopy(result)

    def created_specials(self, action):
        """Specials created by the immediate match; excludes refill cascades."""
        return self.analyze_action(action)['createdSpecials']

    def will_create_special(self, action, kind=None):
        """True if immediate match creates any special (or the requested type)."""
        return any(kind is None or item['type'] == kind for item in self.created_specials(action))

    def strategic_features(self, action):
        """Visible first-effect estimates with independent policy randomness.

        No refill, cascades or hidden RNG access. Footprint overlap is a proxy,
        not exact damage; chained special effects are excluded.
        """
        action=self._environment.normalize_action(action)
        # The observation and legal action set are unchanged by reseeding a private
        # RNG. Avoid recomputing legal_actions (a full board scan per swap).
        sensor = object.__new__(Match3Features)
        sensor._environment = deepcopy(self._environment)
        sensor._observation = self._observation
        sensor._actions = self._actions
        sensor._cache = {}
        sensor._environment.rng.seed('feature-estimate:' + repr(action) + repr(self._observation))
        features = sensor.analyze_action(action)
        state = self.observation()
        cells = {tuple(p) for p in features['affectedCells']}
        active = {g['type'] for g in state['goals'] if g['cleared'] < g['target']}
        positions = [action['at']] if action['type']=='activate' else [action['from'], action['to']]
        blast = any(state['specials'][r][c] for r,c in positions)
        hits = set()
        for r,c in cells:
            if (state['covered'] if 'covered' in state else self._empty_layer())[r][c]:continue
            if blast:
                if state['chains'][r][c]:hits.add(('chain',r,c));continue
                kind=state['obstacleTypes'][r][c]
                if state['obstacles'][r][c]:hits.add((kind,r,c))
            if state['grass'][r][c]:hits.add(('grass',r,c))
            if not blast:
                for item in self.adjacent_obstacles([r,c]):
                    y,x=item['position'];hits.add(('crate',y,x))
        if self._environment.uses_ivy:
            for r,c in cells:
                if blast:
                    if state['grass'][r][c]:hits.add(('ivy',r,c))
                    kind=state['obstacleTypes'][r][c]
                    if kind=='birdhouse':hits.add(('owl',r,c))
                else:
                    for y,x in self.neighbors([r,c]):
                        kind=state['obstacleTypes'][y][x]
                        if kind=='lantern':hits.add(('lantern',y,x))
                        if kind=='birdhouse':hits.add(('owl',y,x))
                        if state['grass'][y][x]:hits.add(('ivy',y,x))
            hits={h for h in hits if h[0] not in ('grass','birdhouse')}
        if not self._environment.uses_ivy and any(k in self._environment.goal_targets for k in ('column','lantern','turtle')):
            for r,c in cells:
                points=[[r,c]] if blast else [[r,c]]+self.neighbors([r,c])
                for y,x in points:
                    kind=state['obstacleTypes'][y][x]
                    if not state['obstacles'][y][x] or kind not in ('column','lantern'):continue
                    if kind=='column':
                        from mechanics.columns import group_at as column_group
                        hits.add(('column',column_group(self._environment,y,x),0))
                    else:hits.add(('lantern',y,x))
        env=self._environment
        if env.floor_goal:
            # A floor beneath an item is not reached until the item is gone (v0.15+).
            hits={h for h in hits if h[0]!='grass'}
            for r,c in cells:
                if not state['covered'][r][c] and state['grass'][r][c] and not state['obstacles'][r][c] and not state['chains'][r][c]:
                    hits.add((env.floor_goal,r,c))
        if env.cabinets:
            # One hit per DISTINCT contacted cabinet cell per event, capped at the items left
            # (v0.16+; historical 0.15.0 boards: one per group), credited to the cabinet's goal.
            from mechanics.cabinets import group_at as cabinet_at, hits_for
            hits={h for h in hits if h[0]!='cabinet'}
            touched={}
            for r,c in cells:
                for y,x in ([[r,c]] if blast else [[r,c]]+self.neighbors([r,c])):
                    if state['obstacleTypes'][y][x]=='cabinet' and state['obstacles'][y][x] and not state['covered'][y][x]:
                        touched.setdefault(cabinet_at(env,y,x),set()).add((y,x))
            for key,contacted in touched.items():
                hits.update((env.item_goal('cabinet'),key,k) for k in range(hits_for(env,contacted)))
        features.update(goalHitEstimate=sum(k in active for k,r,c in hits),
                        blockerHitEstimate=len(hits), movesLeft=state['moves'],
                        usesSpecial=bool(blast))
        return features

    def sample_transition(self, action, sample_id=0):
        """Independent full transition. Returns a new sensor, never the live game.

        Covered layouts are deliberately unsupported: cloning them would expose
        hidden contents. Callers must fall back to visible-state scoring there.
        """
        if any(any(row) for row in self._observation['covered']):
            raise ValueError('Cannot simulate hidden cells.')
        action=self._environment.normalize_action(action)
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected legal action.')
        env=deepcopy(self._environment)
        env.rng.seed('planning:' + str(sample_id) + repr(self._observation))
        env.step(action)
        return Match3Features(env)

    def planning_state(self):
        """Visible progress, remaining layers, mobility and special inventory."""
        s=self.observation()
        active={g['type'] for g in s['goals'] if g['cleared']<g['target']}
        layers=0
        for r,row in enumerate(s['board']):
            for c,_ in enumerate(row):
                if s['obstacleTypes'][r][c] in active:layers+=s['obstacles'][r][c] or 0
                if 'chain' in active:layers+=s['chains'][r][c] or 0
                if 'grass' in active:layers+=s['grass'][r][c] or 0
                if s.get('overlayType') in active:layers+=s['grass'][r][c] or 0
        if self._environment.item_goal('cabinet') in active:
            layers+=sum(s['obstacles'][cells[0][0]][cells[0][1]] for cells in (s.get('cabinets') or {}).values())
        return dict(cleared=sum(g['cleared'] for g in s['goals']), remainingLayers=layers,
                    blockers=sum(v or 0 for row in s['obstacles'] for v in row),
                    specials=sum(bool(v) for row in s['specials'] for v in row),
                    moves=s['moves'], mobility=len(self._actions),
                    won=not active, lost=not self._actions and bool(active))

    def human_strategy_features(self, action, *, grouped_targets=False):
        """Current-board reach of newly created specials; no gravity prediction.

        Uses the engine footprint API on a private independent-RNG copy. Counts
        visible goal-layer positions, not expected clears or guaranteed future hits.
        """
        f=self.strategic_features(action)
        env=deepcopy(self._environment) if f['createdSpecials'] else None
        if env is not None:env.rng.seed('human-footprint:'+repr(self._observation))
        active={g['type'] for g in self._observation['goals'] if g['cleared']<g['target']}
        reach=set()
        for special in f['createdSpecials']:
            r,c=special['position']
            for i in env.effect(special['type'],r*env.size+c):
                y,x=divmod(i,env.size)
                if self._observation['covered'][y][x]:continue
                if ('chain' in active and self._observation['chains'][y][x] or
                    ('grass' in active or 'ivy' in active) and self._observation['grass'][y][x] or
                    (self._observation['obstacleTypes'][y][x] in active or self._observation['obstacleTypes'][y][x]=='birdhouse' and 'owl' in active) and self._observation['obstacles'][y][x] or
                    self._observation.get('overlayType') in active and self._observation['grass'][y][x] or
                    self._environment.item_goal(self._observation['obstacleTypes'][y][x]) in active and self._observation['obstacles'][y][x]):
                    reach.add((y,x))
        if grouped_targets:
            from .goal_targets import distinct_targets
            reach=distinct_targets(self._environment,sorted(reach))
        f['createdGoalReach']=len(reach)
        f['createsColorBall']=any(x['type']=='color' for x in f['createdSpecials'])
        return f

    def rationale_features(self, action, *, grouped_targets=False):
        """Additive v2 sensors: first-wave obstacle contacts and special geometry.

        No policy weights. Existing contracts are unchanged. Reach is pre-gravity;
        adjacency potential is geometric, not a proven future combo.
        """
        action=self._environment.normalize_action(action)
        f=self.human_strategy_features(action,grouped_targets=grouped_targets)
        s=self._observation
        active={g['type'] for g in s['goals'] if g['cleared']<g['target']}
        kingdom=self._environment.uses_ivy
        contacts={}
        cabinet_cells={}  # group -> distinct contacted cells (a cabinet is still ONE contact)
        for r,c in f['affectedCells']:
            if s['covered'][r][c]:continue
            points=[[r,c]]
            if not f['usesSpecial']:points+=self.neighbors([r,c])
            for y,x in points:
                direct=(y,x)==(r,c)
                kind=s['obstacleTypes'][y][x]
                layers=s['obstacles'][y][x] or 0
                if layers and (f['usesSpecial'] and direct or not f['usesSpecial'] and kind in ('crate','lantern','birdhouse','column','cabinet')):
                    if kind=='column':
                        from mechanics.columns import group_at as column_group
                        group=column_group(self._environment,y,x)
                        contacts[(kind,group,0)]=len(self._environment.columns[group])
                    elif kind=='cabinet':
                        from mechanics.cabinets import group_at as cabinet_at
                        key=cabinet_at(self._environment,y,x)
                        contacts[(kind,key,0)]=layers  # remaining items; adjusted below for multi-cell hits
                        cabinet_cells.setdefault(key,set()).add((y,x))
                    elif kind!='birdhouse' or 'owl' in active:contacts[(kind,y,x)]=layers
                floor=s.get('overlayType')
                if floor and s['grass'][y][x] and direct and not layers and not s['chains'][y][x]:
                    contacts[(floor,y,x)]=s['grass'][y][x]  # a floor is reached only once the item above is gone
                elif not floor and s['grass'][y][x] and (kingdom or direct):contacts[('ivy' if kingdom else 'grass',y,x)]=s['grass'][y][x]
                if direct and f['usesSpecial'] and s['chains'][y][x]:contacts[('chain',y,x)]=1
        if cabinet_cells:
            # Several contacted cells hit a cabinet several times in this event (v0.16+): store the
            # layers left before its LAST hit, so a cabinet these hits empty counts as a finish.
            from mechanics.cabinets import hits_for
            for key,cells in cabinet_cells.items():
                left=contacts[('cabinet',key,0)]
                contacts[('cabinet',key,0)]=max(1,left-hits_for(self._environment,cells)+1)
        f['obstacleContacts']=len(contacts)
        f['obstacleFinishes']=sum(layers==1 and kind!='birdhouse' for (kind,_,_),layers in contacts.items())
        f['owlReleases']=sum(kind=='birdhouse' for kind,_,_ in contacts)
        specials=[{'position':[r,c],'type':v} for r,row in enumerate(s['specials']) for c,v in enumerate(row) if v and not s['covered'][r][c]]
        f['hasColorBall']=any(x['type']=='color' for x in specials)
        f['colorCombo']=False
        f['ordinaryCombo']=False
        if action['type']=='swap':
            a,b=action['from'],action['to']
            ka,kb=s['specials'][a[0]][a[1]],s['specials'][b[0]][b[1]]
            f['colorCombo']=bool(ka and kb and 'color' in (ka,kb))
            f['ordinaryCombo']=bool(ka and kb and not f['colorCombo'])
        # After swapping and inserting created specials, but before clearing/falling.
        preview=deepcopy(s['specials'])
        if action['type']=='swap':
            a,b=action['from'],action['to'];preview[a[0]][a[1]],preview[b[0]][b[1]]=preview[b[0]][b[1]],preview[a[0]][a[1]]
        for item in f['createdSpecials']:
            r,c=item['position'];preview[r][c]=item['type']
        def distance(layer):
            colors=[(r,c) for r,row in enumerate(layer) for c,v in enumerate(row) if v=='color']
            others=[(r,c) for r,row in enumerate(layer) for c,v in enumerate(row) if v and v!='color']
            return min((abs(r-y)+abs(c-x) for r,c in colors for y,x in others),default=None)
        f['colorDistanceBefore']=distance(s['specials'])
        f['colorDistancePreview']=distance(preview)
        f['createsNearSpecial']=any(any(abs(item['position'][0]-old['position'][0])+abs(item['position'][1]-old['position'][1])==1 for old in specials) for item in f['createdSpecials'])
        return f

    def rationale_transition(self, action, sample_id=0):
        """Independent sampled transition; holes allowed, curtain contents forbidden.

        Generated fills are hypothetical samples. Does not inspect future live RNG.
        """
        if self._observation.get('curtain') and not self._observation['curtain']['open']:
            raise ValueError('Cannot sample a closed curtain.')
        action=self._environment.normalize_action(action)
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected a legal action.')
        env=deepcopy(self._environment)
        env.rng.seed('rationale-v2:'+str(sample_id)+repr(self._observation))
        env.step(action)
        return Match3Features(env)

    def structural_setup_context(self, action):
        """Known-tile removal/gravity evidence for extensible setup detectors.

        No sampled fills or rollouts. Unsupported effects/cascades are explicit,
        never interpreted as evidence of absence. See pattern_sensors.py.
        """
        from .pattern_sensors import context
        action=self._environment.normalize_action(action)
        key=('structural-setup',repr(action))
        if key not in self._cache:self._cache[key]=context(self._environment,action)
        return deepcopy(self._cache[key])

    def known_gravity_context(self, action):
        """Additive sensor: the setup context, extended to turtle/grouped-column boards.

        Same keys as ``structural_setup_context`` plus ``projection`` when the
        engine replay was used. Random effects stay explicitly unsupported with a
        ``missingInput``. Existing policies do not call it. See known_gravity.py.
        """
        from .known_gravity import context
        action=self._environment.normalize_action(action)
        key=('known-gravity',repr(action))
        if key not in self._cache:self._cache[key]=context(self._environment,action)
        return deepcopy(self._cache[key])

    def color_ball_setup(self, action):
        """Additive sensor: does this legal action set up next turn's disco-ball swap by visible gravity?

        Returns ``supported`` / ``contradicted`` / ``conditional`` (one listed refill) /
        ``unknown`` for the trigger and the effect separately, with coordinates and the
        follow-up swap. No sampled refills; works on every board. See color_setup.py.
        """
        from .color_setup import check, five_line_swaps
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected a legal action.')
        if 'five-line-now' not in self._cache:self._cache['five-line-now']=five_line_swaps(self._environment)
        key=('color-ball-setup',repr(action))
        if key not in self._cache:self._cache[key]=check(self._environment,action,self._cache['five-line-now'])
        return deepcopy(self._cache[key])

    def goal_effect(self, action):
        """Additive sensor: exact engine goal credit of one legal action, with its certainty.

        ``firstWave`` (exact / at-least / unknown), ``knownCascade`` (a guaranteed
        minimum) and ``furtherProjection`` (uncertain) stay separate. Costs one
        engine step on a private copy; no sampled refills. See goal_effects.py.
        """
        from .goal_effects import measure
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected a legal action.')
        key=('goal-effect',repr(action))
        if key not in self._cache:self._cache[key]=measure(self._environment,action)
        return deepcopy(self._cache[key])

    def tactical_evidence(self, action, *, full=True):
        """Additive sensor: what one legal action opens, keeps, breaks and uses.

        Specials and XX.XX light-ball shapes before/after the settled known fall, the
        complete credit distribution over ONE random propeller target, and the visible
        means left for goals that only blasts damage. One engine step per possible
        target on private copies; no sampled refills, no follow-up turns.
        ``full=False`` costs one step and leaves the last two out. See tactical.py.
        A supported result also has ``moveUse`` (``special_use``: combination / activation /
        none, by the engine's swap rule) and ``chained``: the ``uses`` the move did not set
        off itself, each fired alone by a blast of the move, never combined.
        """
        from .tactical import measure
        from .special_use import chained, direct, visible_specials
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected a legal action.')
        key=('tactical',bool(full),repr(action))
        if key not in self._cache:
            found=measure(self._environment,action,full=full)
            if found['supported']:
                found['moveUse']=direct(visible_specials(self._environment),action)
                found['chained']=chained(found['moveUse'],found['specials']['uses'])
            self._cache[key]=found
        return deepcopy(self._cache[key])

    def special_use(self, action):
        """Additive sensor: whether a legal action combines two specials, fires one alone or none.

        By the engine's own swap rule: only a swap of two specials is a combination; a tap or
        a swap with a tile fires that one special where it lands. No engine step. Which other
        specials its blast chains is in ``tactical_evidence``. See special_use.py.
        """
        from .special_use import direct, visible_specials
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected a legal action.')
        return direct(visible_specials(self._environment),action)

    def post_fall_facts(self, action):
        """Additive sensor: goals, obstacles and specials after one legal action's known fall.

        For each rocket/TNT the action made, also the engine-measured result of firing it
        next turn by a tap or one legal swap. One engine step, plus one per way to fire;
        no sampled refills. Used by detectors that read ``postFall``. See post_fall.py.
        """
        from .post_fall import measure
        action=self._environment.normalize_action(action)
        if action not in self._actions:raise ValueError('Expected a legal action.')
        key=('post-fall',repr(action))
        if key not in self._cache:self._cache[key]=measure(self._environment,action)
        return deepcopy(self._cache[key])

    def created_rocket_activation_options(self, action, *, grouped_targets=False):
        """Additive sensor: tap/one-swap footprints of newly created rockets.

        Existing createdGoalReach keeps its original anchor-only semantics.
        Returned footprints are before gravity, not guaranteed future positions.
        """
        from .pattern_sensors import rocket_activation_options
        action=self._environment.normalize_action(action)
        creations=self.analyze_action(action)['createdSpecials']
        env=deepcopy(self._environment)
        if action['type']=='swap':env.swap(action['from'],action['to'])
        for item in creations:
            r,c=item['position'];env.specials[r][c]=item['type']
        result=[]
        for item in creations:
            if item['type'] not in ('rocket-h','rocket-v'):continue
            options=rocket_activation_options(env,item['type'],item['position'],grouped_targets=grouped_targets)
            best=max(options,key=lambda x:(x['obstacleReach'],x['goalReach']),default=None)
            result.append(dict(item,activationOptions=options,bestActivation=best,
                               bestObstacleReach=best['obstacleReach'] if best else 0))
        return result

    def focused_setup_contexts(self, *, centered_disco=False):
        """Target/color-first selection; project only existing relevant clearers.

        Returns target evidence, per-candidate contexts and pruning counters.
        Does not alter the structural_setup_context contract or older policies.
        """
        from .local_setup import build
        key=('focused-setups',centered_disco)
        if key not in self._cache:
            self._cache[key]=build(self._environment,self._actions,self.structural_setup_context,centered_disco=centered_disco)
        return deepcopy(self._cache[key])

    def first_wave_geometry(self, action, features, *, decision_details=False):
        """Measure known first-fall geometry with unknown refills and local propeller hits."""
        from .first_wave import geometry
        return geometry(self._environment, action, features, decision_details=decision_details)
