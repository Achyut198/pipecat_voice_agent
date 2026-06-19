# Multi-client customer-support voice agent

Local terminal voice agent built with UV, Pipecat Flows, OpenAI, asyncio, and
Qdrant. Each client can use either the original node-object format or a visual
graph JSON containing `start`, `prompt`, and `tool` nodes plus labeled edges.

## Setup

```bash
uv sync
docker compose up -d qdrant
```

Keep `OPENAI_API_KEY` in the ignored `.env` file.

## Validate and run a flow

```bash
uv run python main.py --client configs/dental_support_graph.json \
  --mode voice --vector-store qdrant --reindex
  
# Validate without calling OpenAI
uv run python main.py --client configs/acme_corp_graph.json --validate-only

# Text test with local vectors
uv run python main.py --client configs/acme_corp_graph.json --mode text --reindex

# Voice with Qdrant
uv run python main.py --client configs/acme_corp_graph.json \
  --mode voice --vector-store qdrant --reindex
```

The supplied dental graph is included in the app:

```bash
uv run python main.py \
  --client configs/dental_support_graph.json \
  --mode voice --vector-store qdrant --reindex
```

Laptop-speaker voice mode is half-duplex by default so the microphone does not
transcribe the agent's own voice. With headphones, add `--barge-in` to allow
interruptions. Use `--list-devices`, `--input-device N`, and `--output-device N`
to select audio hardware.

## Graph behavior

- `start.greeting` is spoken once before the first target node.
- A prompt asks its configured text, classifies the caller into one outcome,
  captures the answer by node ID, and follows the matching edge.
- `skipUserInput` nodes route silently without waiting for the caller.
- `ragDescription` makes a node available for semantic mid-flow switching.
- `tool` nodes call registered Python actions. Their `arguments` may reference
  values such as `$captured.order-id`; result statuses select outgoing edges.
- `EndCall` tool nodes speak their configured goodbye and close the pipeline.
- Context resets at each graph node while structured captured values are carried
  forward, preventing stale node instructions from fighting current routing.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

The suite checks invalid graphs, captured state, action result routing, feedback
protection, and English/Spanish/emergency paths through the 50-node dental flow.
