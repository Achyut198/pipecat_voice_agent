import json
import asyncio
import unittest
from pathlib import Path

from src.agent import make_voice_user_params
from src.flow_config import FlowConfigError, GraphFlow, client_id_for


REFERENCE_FLOW = Path("configs/dental_support_graph.json")


def small_graph():
    return {
        "identity": {"assistantName": "Test Desk"},
        "system_prompt": "Be concise.",
        "nodes": [
            {"id": "start", "type": "start", "greeting": "Welcome."},
            {
                "id": "intent",
                "type": "prompt",
                "prompt": "How can I help?",
                "rules": "Route urgent or normal.",
                "outcomes": [{"name": "Urgent"}, {"name": "Normal"}],
            },
            {
                "id": "silent",
                "type": "prompt",
                "prompt": "",
                "rules": "Choose Continue.",
                "outcomes": [{"name": "Continue"}],
                "skipUserInput": True,
            },
            {
                "id": "details",
                "type": "prompt",
                "prompt": "What happened?",
                "rules": "Capture the answer.",
                "outcomes": [{"name": "Captured"}],
            },
            {
                "id": "end",
                "type": "tool",
                "ToolName": "EndCall",
                "say": "Goodbye.",
                "endType": "end_call",
            },
        ],
        "edges": [
            {"id": "e0", "source": "start", "target": "intent", "sourceHandle": "default_out"},
            {"id": "e1", "source": "intent", "target": "silent", "sourceHandle": "outcome-0-blue"},
            {"id": "e2", "source": "intent", "target": "details", "sourceHandle": "outcome-1-green"},
            {"id": "e3", "source": "silent", "target": "end", "sourceHandle": "outcome-0-blue"},
            {"id": "e4", "source": "details", "target": "end", "sourceHandle": "outcome-0-blue"},
        ],
    }


class FakeFlowManager:
    def __init__(self):
        self.state = {}
        self.nodes_map = {}
        self.selected_node = None
        self.current_node = None

    async def set_node_from_config(self, node):
        self.selected_node = node
        self.current_node = node["name"]


class GraphFlowTests(unittest.IsolatedAsyncioTestCase):
    def test_validates_and_resolves_edges_case_insensitively(self):
        graph = GraphFlow.from_config(small_graph())
        self.assertEqual(graph.initial_node, "intent")
        self.assertEqual(graph.next_node("intent", "urgent"), "silent")
        self.assertEqual(graph.next_node("intent", "NORMAL"), "details")
        self.assertEqual(client_id_for(graph.config), "test_desk")

    def test_rejects_missing_outcome_edge(self):
        config = small_graph()
        config["edges"] = [edge for edge in config["edges"] if edge["id"] != "e2"]
        with self.assertRaisesRegex(FlowConfigError, "has no edge"):
            GraphFlow.from_config(config)

    def test_compiles_speech_silent_and_end_nodes(self):
        graph = GraphFlow.from_config(small_graph())
        nodes = graph.compile()
        self.assertEqual(nodes["intent"]["pre_actions"][0]["text"], "Welcome.")
        self.assertTrue(nodes["intent"]["respond_immediately"])
        self.assertTrue(nodes["silent"]["respond_immediately"])
        self.assertEqual(nodes["silent"]["task_messages"][0]["role"], "developer")
        self.assertFalse(nodes["end"]["respond_immediately"])
        self.assertEqual(
            [action["type"] for action in nodes["end"]["pre_actions"]],
            ["tts_say", "end_conversation"],
        )

    async def test_route_handler_captures_value_and_returns_target(self):
        nodes = GraphFlow.from_config(small_graph()).compile()
        function = nodes["intent"]["functions"][0]
        manager = FakeFlowManager()
        result, target = await function.handler(
            {"outcome": "Normal", "captured_value": "I need a cleaning"}, manager
        )
        self.assertEqual(result["status"], "routed")
        self.assertEqual(target["name"], "details")
        self.assertEqual(manager.state["captured"]["intent"], "I need a cleaning")
        self.assertEqual(manager.state["outcomes"]["intent"], "Normal")

    async def test_graph_tool_uses_captured_arguments_and_result_edge(self):
        config = json.loads(Path("configs/acme_corp_graph.json").read_text())
        nodes = GraphFlow.from_config(config).compile()
        manager = FakeFlowManager()
        manager.state["captured"] = {"order-id": "12345"}
        manager.current_node = "check-order"
        action = nodes["check-order"]["pre_actions"][0]
        await action["handler"](action, manager)
        await asyncio.sleep(0.05)
        self.assertEqual(manager.state["action_results"]["check-order"]["status"], "success")
        self.assertEqual(manager.selected_node["name"], "resolution")
        self.assertIn("Order 12345", manager.selected_node["task_messages"][0]["content"])

    def test_reference_dental_flow_multiple_paths(self):
        graph = GraphFlow.from_config(json.loads(REFERENCE_FLOW.read_text()))
        self.assertEqual(len(graph.nodes), 50)
        self.assertEqual(graph.initial_node, "prompt-lang")

        emergency = [
            ("prompt-lang", "English"),
            ("check-hours-en", "after office hours"),
            ("greeting-closed-en", "Continue"),
            ("emergency-en", "Yes"),
        ]
        node = graph.initial_node
        for expected, outcome in emergency:
            self.assertEqual(node, expected)
            node = graph.next_node(node, outcome)
        self.assertEqual(node, "emergency-end-en")

        appointment = [
            ("prompt-lang", "English"),
            ("check-hours-en", "in office hours"),
            ("greeting-open-en", "Continue"),
            ("emergency-en", "No"),
            ("location-en", "Hazlet"),
            ("intent-en", "Appointment"),
            ("patient-type-en", "New"),
            ("insurance-en", "Yes"),
            ("insurance-details-en", "Provided"),
            ("collect-name-en", "Captured"),
            ("collect-phone-en", "Captured"),
            ("confirm-phone-en", "Wrong"),
            ("retry-phone-en", "Captured"),
            ("collect-callback-time-en", "Captured"),
            ("validate-callback-time-en", "Valid"),
            ("summary-en", "Confirmed"),
            ("final-en", "Continue"),
        ]
        node = graph.initial_node
        for expected, outcome in appointment:
            self.assertEqual(node, expected)
            node = graph.next_node(node, outcome)
        self.assertEqual(node, "end-call-en")

        spanish_question = [
            ("prompt-lang", "Spanish"),
            ("check-hours-es", "fuera del horario"),
            ("greeting-closed-es", "Continuar"),
            ("emergency-es", "No"),
            ("location-es", "Carteret"),
            ("intent-es", "Pregunta"),
            ("general-es", "Respondida"),
            ("pre-info-es", "Declinó"),
            ("final-es", "Continuar"),
        ]
        node = graph.initial_node
        for expected, outcome in spanish_question:
            self.assertEqual(node, expected)
            node = graph.next_node(node, outcome)
        self.assertEqual(node, "end-call-es")


class VoiceTurnTakingTests(unittest.TestCase):
    def test_feedback_safe_by_default_and_barge_in_opt_in(self):
        safe = make_voice_user_params(False)
        barge_in = make_voice_user_params(True)
        self.assertEqual(len(safe.user_mute_strategies), 1)
        self.assertEqual(safe.user_mute_strategies[0].__class__.__name__, "AlwaysUserMuteStrategy")
        self.assertEqual(barge_in.user_mute_strategies, [])


if __name__ == "__main__":
    unittest.main()
