"""PROPOSED detector: fall_enabled_rocket (reviewed source of record for v2).

Detects when a legal clearing move opens a path for a VISIBLE tile fall that in
turn makes a rocket creatable next turn. Pure function of the structural setup
``context`` only (no imports, no engine/filesystem access, no dunder tricks — the
AST gate rejects them). Generalises across colours and positions.

It reports only NEW rocket opportunities (absent before the move) whose enabling
match includes at least one tile that fell into place via this clear's visible
gravity, and exposes the creation coordinates, the clearing move's follow-up
action, the reachable target coverage and any legal one-swap repositioning, with
an explicit refill uncertainty.

Reach is counted in DISTINCT obstacle identities (``obstacleIdentities`` from the
activation sensor; a grouped multi-cell obstacle counts once), the same unit the
immediate route uses, so prepared and immediate rockets are compared fairly. The
raw cell count is kept separately as ``obstacleCellReach``.

Lifecycle (the training script reads and AST-gates this whole file BEFORE it is
imported): ``--validate fall_enabled_rocket`` writes a validation record pinned
to the source fingerprint; ``--promote fall_enabled_rocket --weight-key
fall_rocket --yes`` requires that record. ``GENERATED_SOURCE`` is the exact text
frozen on promotion and must equal the ``detect`` defined below.
"""

NAME = "fall_enabled_rocket"
DESCRIPTION = ("A clearing move whose visible gravity drops a tile into place so a "
               "rocket becomes creatable next turn.")
APPLICABILITY = ("An active obstacle goal plus a known colour run one tile short of a "
                 "four-line, where the clearing move's visible gravity completes the run.")
PROVENANCE = {"author": "reviewed hand-written proposal", "revision": 2,
              "change": "count prepared reach in distinct obstacle identities"}

# Semantic fixtures run by --validate (data only). Each is a context plus the
# number of opportunities the detector must report.
_SUPPORT = {"supported": True, "beforeOpportunities": []}
FIXTURES = [
    {"name": "positive: fallen tile completes a vertical four-line",
     "expectCount": 1, "expectDistinctReach": 2,
     "context": dict(_SUPPORT, tileMovements=[{"from": [0, 3], "to": [3, 3]}], opportunities=[{
         "type": "rocket-v", "position": [3, 3],
         "tileSources": [{"at": [3, 3], "source": [0, 3]}, {"at": [4, 3], "source": [4, 3]}],
         "followupAction": {"type": "swap", "from": [3, 2], "to": [3, 3]},
         "activationOptions": [
             {"action": {"type": "activate", "at": [3, 3]}, "obstacleReach": 3,
              "obstacleIdentities": ["column:0"]},
             {"action": {"type": "swap", "from": [3, 3], "to": [3, 4]}, "obstacleReach": 3,
              "obstacleIdentities": ["cell:5,4", "column:1"]}],
         "bestObstacleReach": 3, "goalReach": 2, "goalTargets": [[5, 4], [6, 4]]}])},
    {"name": "near-negative: new rocket but no tile fell",
     "expectCount": 0,
     "context": dict(_SUPPORT, tileMovements=[], opportunities=[{
         "type": "rocket-h", "position": [2, 2],
         "tileSources": [{"at": [2, 2], "source": [2, 2]}],
         "followupAction": {"type": "swap", "from": [2, 1], "to": [2, 2]},
         "activationOptions": [], "bestObstacleReach": 4, "goalReach": 1}])},
    {"name": "pre-existing rocket opportunity is not new",
     "expectCount": 0,
     "context": {"supported": True, "beforeOpportunities": [{"type": "rocket-v", "position": [3, 3]}],
                 "tileMovements": [{"from": [0, 3], "to": [3, 3]}], "opportunities": [{
                     "type": "rocket-v", "position": [3, 3],
                     "tileSources": [{"at": [3, 3], "source": [0, 3]}],
                     "followupAction": {"type": "swap", "from": [3, 2], "to": [3, 3]},
                     "activationOptions": [], "bestObstacleReach": 2}]}},
    {"name": "non-rocket creation ignored", "expectCount": 0,
     "context": dict(_SUPPORT, tileMovements=[{"from": [0, 1], "to": [2, 1]}], opportunities=[{
         "type": "bomb", "position": [2, 1], "tileSources": [{"at": [2, 1], "source": [0, 1]}],
         "followupAction": {"type": "swap", "from": [2, 0], "to": [2, 1]}}])},
    {"name": "unsupported context", "expectCount": 0, "context": {"supported": False}},
]

GENERATED_SOURCE = '''def detect(context):
    if not context.get("supported"):
        return []
    before = set()
    for item in context.get("beforeOpportunities", []):
        pos = item.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) == 2:
            before.add((item.get("type"), pos[0], pos[1]))
    fell_into = set()
    for move in context.get("tileMovements", []):
        to = move.get("to")
        if isinstance(to, (list, tuple)) and len(to) == 2:
            fell_into.add((to[0], to[1]))
    found = []
    for item in context.get("opportunities", []):
        kind = item.get("type")
        if kind not in ("rocket-h", "rocket-v"):
            continue
        pos = item.get("position")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            continue
        if (kind, pos[0], pos[1]) in before:
            continue
        enabling = []
        for entry in item.get("tileSources", []):
            at = entry.get("at")
            source = entry.get("source")
            if not (isinstance(at, (list, tuple)) and len(at) == 2):
                continue
            moved = source is not None and list(source) != list(at)
            landed = (at[0], at[1]) in fell_into
            if moved or landed:
                enabling.append([at[0], at[1]])
        if not enabling:
            continue
        repositions = []
        best_ids = []
        for option in item.get("activationOptions", []):
            action = option.get("action")
            if isinstance(action, dict) and action.get("type") == "swap":
                repositions.append(action)
            ids = sorted(set(str(x) for x in option.get("obstacleIdentities", [])))
            if len(ids) > len(best_ids):
                best_ids = ids
        cells = item.get("bestObstacleReach", 0)
        found.append({
            "type": kind,
            "position": [pos[0], pos[1]],
            "clearingEnablesFall": True,
            "fallenInto": enabling[:6],
            "followupAction": item.get("followupAction"),
            "repositionable": bool(repositions),
            "repositionOptions": repositions[:4],
            "obstacleReach": len(best_ids),
            "obstacleIdentities": best_ids[:12],
            "obstacleCellReach": cells,
            "goalReach": item.get("goalReach", 0),
            "targetUnit": "distinct-obstacle",
            "refillDependent": True,
        })
    return found
'''

# --- detect(context); identical to GENERATED_SOURCE (checked by --validate) ---
def detect(context):
    if not context.get("supported"):
        return []
    before = set()
    for item in context.get("beforeOpportunities", []):
        pos = item.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) == 2:
            before.add((item.get("type"), pos[0], pos[1]))
    fell_into = set()
    for move in context.get("tileMovements", []):
        to = move.get("to")
        if isinstance(to, (list, tuple)) and len(to) == 2:
            fell_into.add((to[0], to[1]))
    found = []
    for item in context.get("opportunities", []):
        kind = item.get("type")
        if kind not in ("rocket-h", "rocket-v"):
            continue
        pos = item.get("position")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            continue
        if (kind, pos[0], pos[1]) in before:
            continue
        enabling = []
        for entry in item.get("tileSources", []):
            at = entry.get("at")
            source = entry.get("source")
            if not (isinstance(at, (list, tuple)) and len(at) == 2):
                continue
            moved = source is not None and list(source) != list(at)
            landed = (at[0], at[1]) in fell_into
            if moved or landed:
                enabling.append([at[0], at[1]])
        if not enabling:
            continue
        repositions = []
        best_ids = []
        for option in item.get("activationOptions", []):
            action = option.get("action")
            if isinstance(action, dict) and action.get("type") == "swap":
                repositions.append(action)
            ids = sorted(set(str(x) for x in option.get("obstacleIdentities", [])))
            if len(ids) > len(best_ids):
                best_ids = ids
        cells = item.get("bestObstacleReach", 0)
        found.append({
            "type": kind,
            "position": [pos[0], pos[1]],
            "clearingEnablesFall": True,
            "fallenInto": enabling[:6],
            "followupAction": item.get("followupAction"),
            "repositionable": bool(repositions),
            "repositionOptions": repositions[:4],
            "obstacleReach": len(best_ids),
            "obstacleIdentities": best_ids[:12],
            "obstacleCellReach": cells,
            "goalReach": item.get("goalReach", 0),
            "targetUnit": "distinct-obstacle",
            "refillDependent": True,
        })
    return found
