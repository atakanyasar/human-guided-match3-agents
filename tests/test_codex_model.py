import json
from types import SimpleNamespace
import unittest
from agents.match3.llm_v1.model import CodexModel, ModelError


class CodexModelTests(unittest.TestCase):
    def test_text_decision_and_disabled_shell(self):
        events=[{'type':'item.completed','item':{'type':'agent_message','text':'{"actionIndex":0}'}}]
        model=CodexModel(runner=lambda prompt:SimpleNamespace(
            returncode=0,stdout='\n'.join(map(json.dumps,events)),stderr=''))
        self.assertEqual(model.decide('choose')['text'],'{"actionIndex":0}')
        self.assertIn('shell_tool',model._build_command())
        self.assertEqual(model.config()['adapter'],'codex-cli')

    def test_tool_use_and_failed_turn_rejected(self):
        for event in [{'type':'item.completed','item':{'type':'command_execution'}},
                      {'type':'turn.failed','error':{'message':'failed'}}]:
            model=CodexModel(runner=lambda prompt:SimpleNamespace(
                returncode=0,stdout=json.dumps(event),stderr=''))
            with self.assertRaises(ModelError):model.decide('choose')
