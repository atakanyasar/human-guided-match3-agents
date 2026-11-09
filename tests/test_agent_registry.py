import unittest
from agents.match3.registry import create_agent, agent_options
from match3 import Match3


class RegistryTests(unittest.TestCase):
    def test_agents_are_distinct_reproducible_and_read_only(self):
        env=Match3();env.reset('registry')
        before,rng=env.observe(),env.rng.getstate()
        ids=set()
        for option in agent_options():
            agent=create_agent(option['id']);result=agent(env)
            self.assertEqual(result,agent(env))
            self.assertEqual(result['selectionId'],option['id'])
            self.assertIn(result['preferredAction'],env.legal_actions())
            ids.add(result['id'])
        self.assertEqual(len(ids),3)
        self.assertEqual(before,env.observe());self.assertEqual(rng,env.rng.getstate())
        for invalid in ('missing',None,[]):
            with self.assertRaises(ValueError):create_agent(invalid)
