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
        self.assertEqual(len(ids),len(agent_options()))
        self.assertEqual(before,env.observe());self.assertEqual(rng,env.rng.getstate())
        for invalid in ('missing',None,[]):
            with self.assertRaises(ValueError):create_agent(invalid)

    def test_default_and_latest_alias_resolve_to_latest_version(self):
        from agents.match3.registry import LATEST_AGENT
        e=Match3();e.reset('latest-agent')
        default=create_agent()(e);latest=create_agent('latest')(e)
        self.assertEqual(default,latest)
        self.assertEqual(default['selectionId'],LATEST_AGENT)
        self.assertEqual([x['id'] for x in agent_options() if x['latest']],[LATEST_AGENT])
        self.assertEqual(create_agent('prior')(e)['selectionId'],'prior')
