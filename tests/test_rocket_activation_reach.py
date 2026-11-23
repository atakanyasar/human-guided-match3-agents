import unittest
from test_royal_rules import board
from agents.match3.pattern_sensors import rocket_activation_options
from agents.match3.helpers import Match3Features
from agents.match3.human_v2_2.policy import rationale_v2_contributions,load_parameters


class RocketActivationReachTests(unittest.TestCase):
    def layout(self):
        e=board();e.goal_targets={'crate':6};e.goal_cleared={'crate':0}
        for r in range(6):
            e.obstacles[r][1]=2;e.obstacle_types[r][1]='crate';e.board[r][1]=None
        return e

    def test_vertical_rocket_can_shift_to_six_targets_without_mutation(self):
        e=self.layout();before=e.observe();rng=e.rng.getstate()
        options=rocket_activation_options(e,'rocket-v',[7,2])
        tap=next(x for x in options if x['action']['type']=='activate')
        best=max(options,key=lambda x:x['obstacleReach'])
        self.assertEqual(tap['obstacleReach'],0)
        self.assertEqual(best['activationPosition'],[7,1])
        self.assertEqual(best['obstacleReach'],6)
        self.assertEqual(e.observe(),before);self.assertEqual(e.rng.getstate(),rng)
        e.chains[7][1]=1
        self.assertEqual(max(x['obstacleReach'] for x in rocket_activation_options(e,'rocket-v',[7,2])),0)
        e.chains[7][1]=None;e.specials[7][1]='bomb'
        self.assertEqual(max(x['obstacleReach'] for x in rocket_activation_options(e,'rocket-v',[7,2])),0)

    def test_horizontal_rocket_can_shift_to_neighboring_row(self):
        e=self.layout()
        for name in ('board','obstacles','obstacle_types','specials','chains','grass'):
            setattr(e,name,[list(row) for row in zip(*getattr(e,name))])
        best=max(rocket_activation_options(e,'rocket-h',[2,7]),key=lambda x:x['obstacleReach'])
        self.assertEqual(best['activationPosition'],[1,7]);self.assertEqual(best['obstacleReach'],6)

    def test_direct_creation_uses_same_activation_sensor(self):
        e=self.layout()
        for c,v in enumerate((2,2,0,2)):e.board[7][c]=v
        e.board[6][2]=2
        action={'type':'swap','from':[6,2],'to':[7,2]}
        before=e.observe()
        values=Match3Features(e).created_rocket_activation_options(action)
        rocket=next(x for x in values if x['position']==[7,2])
        self.assertEqual(rocket['bestObstacleReach'],6)
        self.assertEqual(rocket['bestActivation']['activationPosition'],[7,1])
        self.assertEqual(e.observe(),before)

    def test_aimed_creation_distinguishes_six_from_three_hits(self):
        p=load_parameters()
        f=dict(movesLeft=10,createdGoalReach=3,createdSpecials=[{'type':'rocket-v'}],createsColorBall=False,
               colorDistanceBefore=None,colorDistancePreview=None,colorCombo=False,ordinaryCombo=False,
               obstacleFinishes=0,obstacleContacts=0,usesSpecial=False,owlReleases=0,createsNearSpecial=False,
               hasColorBall=False,immediateClearCount=4,createdRocketReach=3)
        def aimed():return next(x['score'] for x in rationale_v2_contributions(f,p,True) if x['id']=='v2_aimed_create')
        three=aimed();f['createdRocketReach']=6
        self.assertAlmostEqual(aimed(),2*three)
