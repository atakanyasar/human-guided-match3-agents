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
