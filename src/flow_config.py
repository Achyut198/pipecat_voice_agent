"""Load, validate, and compile client conversation flow configurations."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

class FlowConfigError(ValueError):
    """Raised when a client flow cannot be executed safely."""


def is_graph_config(config: dict[str, Any]) -> bool:
    return isinstance(config.get("nodes"), list) and isinstance(config.get("edges"), list)


def client_id_for(config: dict[str, Any]) -> str:
    if config.get("client_id"):
        return str(config["client_id"])
    identity = config.get("identity", {})
    name = identity.get("assistantName", "client")
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return slug or "client"


def client_name_for(config: dict[str, Any]) -> str:
    if config.get("client_name"):
        return str(config["client_name"])
    return str(config.get("identity", {}).get("assistantName", client_id_for(config)))


def _outcome_index(source_handle: str) -> int | None:
    match = re.match(r"outcome-(\d+)(?:-|$)", source_handle or "")
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class GraphFlow:
    config: dict[str, Any]
    nodes: dict[str, dict[str, Any]]
    transitions: dict[tuple[str, str], str]
    default_transitions: dict[str, str]
    initial_node: str
    initial_greeting: str

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GraphFlow":
        if not is_graph_config(config):
            raise FlowConfigError("Graph flow must contain 'nodes' and 'edges' arrays")

        raw_nodes = config["nodes"]
        ids = [node.get("id") for node in raw_nodes]
        if any(not node_id or not isinstance(node_id, str) for node_id in ids):
            raise FlowConfigError("Every graph node must have a non-empty string 'id'")
        if len(ids) != len(set(ids)):
            raise FlowConfigError("Graph node IDs must be unique")

        nodes = {node["id"]: node for node in raw_nodes}
        start_nodes = [node for node in raw_nodes if node.get("type") == "start"]
        if len(start_nodes) != 1:
            raise FlowConfigError("Graph flow must contain exactly one start node")

        transitions: dict[tuple[str, str], str] = {}
        defaults: dict[str, str] = {}
        for edge in config["edges"]:
            source = edge.get("source")
            target = edge.get("target")
            if source not in nodes or target not in nodes:
                raise FlowConfigError(
                    f"Edge '{edge.get('id', '<unknown>')}' references an unknown node"
                )
            handle = str(edge.get("sourceHandle", "default_out"))
            if handle == "default_out":
                if source in defaults:
                    raise FlowConfigError(f"Node '{source}' has multiple default edges")
                defaults[source] = target
                continue

            index = _outcome_index(handle)
            outcomes = nodes[source].get("outcomes", [])
            if index is None or index >= len(outcomes):
                raise FlowConfigError(
                    f"Edge '{edge.get('id', '<unknown>')}' has invalid outcome handle '{handle}'"
                )
            outcome = str(outcomes[index].get("name", "")).strip()
            if not outcome:
                raise FlowConfigError(f"Node '{source}' has an unnamed outcome")
            key = (source, outcome.casefold())
            if key in transitions:
                raise FlowConfigError(f"Node '{source}' outcome '{outcome}' has multiple edges")
            transitions[key] = target

        start = start_nodes[0]
        start_id = start["id"]
        if start_id not in defaults:
            raise FlowConfigError("Start node must have one default outgoing edge")

        for node in raw_nodes:
            if node.get("type") in {"prompt", "tool"}:
                for outcome in node.get("outcomes", []):
                    key = (node["id"], str(outcome.get("name", "")).casefold())
                    if key not in transitions:
                        raise FlowConfigError(
                            f"Node '{node['id']}' outcome '{outcome.get('name')}' has no edge"
                        )

        return cls(
            config=config,
            nodes=nodes,
            transitions=transitions,
            default_transitions=defaults,
            initial_node=defaults[start_id],
            initial_greeting=str(start.get("greeting", "")).strip(),
        )

    def searchable_nodes(self) -> list[tuple[str, str]]:
        """Return human-intent nodes suitable for semantic context switching."""
        result = []
        for node_id, node in self.nodes.items():
            if node.get("type") != "prompt" or node.get("skipUserInput"):
                continue
            outcomes = node.get("outcomes", [])
            rag_description = str(node.get("ragDescription", "")).strip()
            if len(outcomes) < 2 and not rag_description:
                continue
            text = " ".join(
                part
                for part in (
                    rag_description,
                    str(node.get("prompt", "")).strip(),
                    str(node.get("rules", "")).strip(),
                    " ".join(str(item.get("name", "")) for item in outcomes),
                )
                if part
            )
            if text:
                result.append((node_id, text))
        return result

    def next_node(self, node_id: str, outcome: str) -> str:
        """Resolve one configured outcome, useful for validation and simulations."""
        target = self.transitions.get((node_id, outcome.casefold()))
        if target is None:
            raise FlowConfigError(f"No edge for node '{node_id}' outcome '{outcome}'")
        return target

    def compile(self) -> dict[str, Any]:
        """Compile graph nodes into Pipecat Flows node configurations."""
        from pipecat_flows import (
            ContextStrategy,
            ContextStrategyConfig,
            FlowsFunctionSchema,
            NodeConfig,
        )

        compiled: dict[str, Any] = {}
        system_prompt = str(self.config.get("system_prompt", "")).strip()

        def target_for(node_id: str, outcome: str):
            target_id = self.next_node(node_id, outcome)
            return compiled.get(target_id) if target_id else None

        def target_with_state(target, flow_manager):
            routed = NodeConfig(target)
            captured = flow_manager.state.get("captured", {})
            if captured:
                routed["task_messages"] = [
                    {
                        "role": "developer",
                        "content": "Captured flow data: " + json.dumps(captured, ensure_ascii=False),
                    },
                    *target.get("task_messages", []),
                ]
            return routed

        for node_id, node in self.nodes.items():
            node_type = node.get("type")
            if node_type == "start":
                continue

            if node_type == "tool":
                say = str(node.get("say", "")).strip()
                actions = []
                is_end = node.get("endType") == "end_call" or node.get("ToolName") == "EndCall"
                if is_end:
                    if say:
                        actions.append({"type": "tts_say", "text": say})
                    actions.append({"type": "end_conversation"})
                else:
                    from src.actions import get_action_handler

                    action_name = str(node.get("ToolName", "")).strip()
                    if not action_name:
                        raise FlowConfigError(f"Tool node '{node_id}' requires ToolName")
                    outcomes = [str(item["name"]) for item in node.get("outcomes", [])]
                    if not outcomes:
                        raise FlowConfigError(
                            f"Action tool node '{node_id}' requires result outcomes and edges"
                        )
                    arguments = node.get("arguments", {})

                    async def execute_tool(action, flow_manager, *, _node_id=node_id,
                                           _action_name=action_name, _arguments=arguments,
                                           _outcomes=outcomes):
                        async def run_after_node_commit():
                            # Returning from this pre-action lets FlowManager commit
                            # the tool node. The scheduled task then performs the
                            # side effect and its result transition in order.
                            for _ in range(100):
                                if flow_manager.current_node == _node_id:
                                    break
                                await asyncio.sleep(0.01)
                            if flow_manager.current_node != _node_id:
                                raise RuntimeError(f"Action node '{_node_id}' did not become active")

                            resolved = {}
                            for key, value in _arguments.items():
                                if isinstance(value, str) and value.startswith("$captured."):
                                    resolved[key] = flow_manager.state.get("captured", {}).get(
                                        value.removeprefix("$captured.")
                                    )
                                elif isinstance(value, str) and value.startswith("$state."):
                                    resolved[key] = flow_manager.state.get(
                                        value.removeprefix("$state.")
                                    )
                                else:
                                    resolved[key] = value
                            result, _ = await get_action_handler(_action_name)(resolved, flow_manager)
                            flow_manager.state.setdefault("action_results", {})[_node_id] = result
                            status = str(result.get("status", "")).casefold()
                            selected = next(
                                (item for item in _outcomes if item.casefold() == status),
                                _outcomes[-1],
                            )
                            target = target_for(_node_id, selected)
                            if target:
                                routed_target = target_with_state(target, flow_manager)
                                message = str(result.get("message", "")).strip()
                                if message:
                                    routed_target["task_messages"] = [
                                        {
                                            "role": "developer",
                                            "content": (
                                                f"First tell the caller this action result clearly: {message} "
                                                "Then follow the current node instruction."
                                            ),
                                        },
                                        *routed_target.get("task_messages", []),
                                    ]
                                await flow_manager.set_node_from_config(routed_target)

                        asyncio.create_task(
                            run_after_node_commit(), name=f"flow-action-{_node_id}"
                        )

                    actions.append({"type": "function", "handler": execute_tool})
                compiled[node_id] = NodeConfig(
                    name=node_id,
                    role_message=system_prompt or "You are a customer support voice agent.",
                    task_messages=[],
                    functions=[],
                    pre_actions=actions,
                    respond_immediately=False,
                    context_strategy=ContextStrategyConfig(strategy=ContextStrategy.RESET),
                )
                continue

            if node_type != "prompt":
                raise FlowConfigError(f"Unsupported node type '{node_type}' in '{node_id}'")

            outcomes = [str(item["name"]) for item in node.get("outcomes", [])]
            if not outcomes:
                raise FlowConfigError(f"Prompt node '{node_id}' requires at least one outcome")

            async def route_handler(
                args: dict[str, Any], flow_manager, *, _node_id=node_id
            ):
                outcome = str(args.get("outcome", "")).strip()
                captured = str(args.get("captured_value", "")).strip()
                flow_manager.state.setdefault("captured", {})[_node_id] = captured
                flow_manager.state.setdefault("outcomes", {})[_node_id] = outcome
                flow_manager.state.setdefault("history", []).append(
                    {"node": _node_id, "outcome": outcome, "captured_value": captured}
                )
                try:
                    target = target_for(_node_id, outcome)
                except FlowConfigError:
                    return {
                        "status": "invalid_outcome",
                        "message": f"No transition exists for outcome {outcome}",
                    }, None
                return {
                    "status": "routed",
                    "outcome": outcome,
                }, target_with_state(target, flow_manager)

            function_name = "route_" + re.sub(r"[^a-zA-Z0-9_]", "_", node_id)
            route_function = FlowsFunctionSchema(
                name=function_name,
                description=f"Select the outcome for flow node {node_id} and continue to its edge.",
                properties={
                    "outcome": {
                        "type": "string",
                        "enum": outcomes,
                        "description": "The single best matching configured outcome.",
                    },
                    "captured_value": {
                        "type": "string",
                        "description": "The caller's useful answer, preserved as spoken.",
                    },
                },
                required=["outcome", "captured_value"],
                handler=route_handler,
            )

            prompt = str(node.get("prompt", "")).strip()
            rules = str(node.get("rules", "")).strip()
            skip_input = bool(node.get("skipUserInput"))
            if skip_input:
                instruction = (
                    "This is an automatic routing node. Do not speak. Apply the rules now, "
                    f"then call {function_name}. Rules: {rules}"
                )
                pre_actions = [{"type": "tts_say", "text": prompt}] if prompt else []
            else:
                instruction = (
                    f"Current flow node: {node_id}. If no caller reply follows this instruction yet, "
                    f"ask exactly this question and nothing else: {prompt!r}. Then wait. When a caller "
                    f"reply follows, do not answer in text. Apply these rules: {rules}. You MUST call "
                    f"{function_name} exactly once to continue. Never bypass the routing tool."
                )
                if not prompt:
                    instruction = (
                        f"Current flow node: {node_id}. Stay silent and wait for the caller's next "
                        f"utterance. Apply these rules: {rules}. Then call {function_name} exactly once."
                    )
                pre_actions = []

            compiled[node_id] = NodeConfig(
                name=node_id,
                role_message=system_prompt or "You are a customer support voice agent.",
                task_messages=[{"role": "developer", "content": instruction}],
                functions=[route_function],
                pre_actions=pre_actions,
                respond_immediately=skip_input or bool(prompt),
                _graph_outcomes=outcomes,
                context_strategy=ContextStrategyConfig(strategy=ContextStrategy.RESET),
            )

        if self.initial_node not in compiled:
            raise FlowConfigError(f"Initial target '{self.initial_node}' cannot be compiled")
        if self.initial_greeting:
            initial = compiled[self.initial_node]
            initial.setdefault("pre_actions", []).insert(
                0, {"type": "tts_say", "text": self.initial_greeting}
            )
        return compiled


def validate_client_config(config: dict[str, Any]) -> None:
    if is_graph_config(config):
        GraphFlow.from_config(config)
        return
    if not config.get("client_id") or not isinstance(config.get("nodes"), dict):
        raise FlowConfigError(
            "Legacy flow requires 'client_id' and a node object, or use graph nodes/edges arrays"
        )
    initial = config.get("initial_node")
    if initial not in config["nodes"]:
        raise FlowConfigError(f"Initial node '{initial}' does not exist")
