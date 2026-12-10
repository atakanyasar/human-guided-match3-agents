"""Gravity for movable lanterns and optional falling collection items."""

def settle(env):
    carry_turtles=env.has_collection_items
    while True:
        for c in range(env.size):
            bottom=env.height-1
            while bottom>=0:
                if env.gravity_blocked(bottom,c):bottom-=1;continue
                top=bottom
                while top>=0 and not env.gravity_blocked(top,c):top-=1
                values=[]
                for r in range(top+1,bottom+1):
                    movable=env.obstacle_types[r][c] in ('lantern','vase') and bool(env.obstacles[r][c])
                    turtle=env.turtles[r][c] if carry_turtles else None
                    if env.board[r][c] is not None or movable or turtle:
                        values.append((env.board[r][c],env.specials[r][c],turtle,
                                       env.obstacles[r][c] if movable else None,env.obstacle_types[r][c] if movable else None))
                while len(values)<bottom-top:values.insert(0,(env.random_color(),None,None,None,None))
                for r,v in zip(range(top+1,bottom+1),values):
                    env.board[r][c],env.specials[r][c],turtle,env.obstacles[r][c],env.obstacle_types[r][c]=v
                    if carry_turtles:env.turtles[r][c]=turtle
                bottom=top-1
        collected=False
        if carry_turtles:
            for c in range(env.size):
                bottom=max((r for r in range(env.height) if (r,c) not in env.absent),default=-1)
                if bottom>=0 and env.turtles[bottom][c]:
                    env.turtles[bottom][c]=None;env.board[bottom][c]=env.specials[bottom][c]=None
                    env.goal_cleared['turtle']+=1;collected=True
        if not collected:return
