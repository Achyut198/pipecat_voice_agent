import os
import sys
import json
import argparse
import asyncio
from dotenv import load_dotenv

# Load env variables from .env if present
load_dotenv()

async def index_client_flow(client_config: dict, openai_api_key: str, vector_store):
    from src.flow_config import GraphFlow, client_id_for, is_graph_config
    from src.vector_store import get_embeddings

    client_id = client_id_for(client_config)
    nodes_collection = f"{client_id}_nodes"
    faq_collection = f"{client_id}_faq"
    
    print(f"\n[Indexer] Indexing client '{client_id}' flow and FAQs...")
    
    # 1. Recreate collections
    await vector_store.create_collection(nodes_collection, vector_size=1536)
    await vector_store.create_collection(faq_collection, vector_size=1536)
    
    # 2. Index node descriptions
    node_ids = []
    node_texts = []
    node_payloads = []
    if is_graph_config(client_config):
        node_items = GraphFlow.from_config(client_config).searchable_nodes()
    else:
        node_items = [
            (node_id, node_data.get("description", ""))
            for node_id, node_data in client_config["nodes"].items()
        ]
    for node_id, description in node_items:
        if not description:
            continue
        print(f"  - Node '{node_id}': queued for embedding")
        node_ids.append(node_id)
        node_texts.append(description)
        node_payloads.append({"node_name": node_id, "description": description})
        
    # 3. Index FAQs
    faq_ids = []
    faq_questions = []
    faq_payloads = []
    for idx, faq_item in enumerate(client_config.get("faq", [])):
        q = faq_item["question"]
        a = faq_item["answer"]
        faq_id = f"faq_{idx}"
        print(f"  - FAQ '{q}': queued for embedding")
        faq_ids.append(faq_id)
        faq_questions.append(q)
        faq_payloads.append({"question": q, "answer": a})

    node_embeddings, faq_embeddings = await asyncio.gather(
        get_embeddings(node_texts, openai_api_key),
        get_embeddings(faq_questions, openai_api_key),
    )
    if node_ids:
        await vector_store.add_embeddings(nodes_collection, node_ids, node_embeddings, node_payloads)
        print(f"  - Node index: Saved {len(node_ids)} nodes to collection '{nodes_collection}'.")
    if faq_ids:
        await vector_store.add_embeddings(faq_collection, faq_ids, faq_embeddings, faq_payloads)
        print(f"  - FAQ index: Saved {len(faq_ids)} questions to collection '{faq_collection}'.")
        
    print("[Indexer] Indexing completed successfully!")


async def main_async():
    parser = argparse.ArgumentParser(description="Multi-Client Customer Support Voice Agent with Pipecat & RAG")
    parser.add_argument(
        "--client",
        type=str,
        required=True,
        help="Path to the client JSON configuration file (e.g. configs/acme_corp.json)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["text", "voice"],
        default="text",
        help="Run in interactive 'text' simulation mode or real-time 'voice' mode (default: text)"
    )
    parser.add_argument(
        "--vector-store",
        type=str,
        choices=["local", "qdrant"],
        default="local",
        help="Vector store provider: 'local' (JSON file) or 'qdrant' (Docker database, default: local)"
    )
    parser.add_argument(
        "--qdrant-host",
        type=str,
        default="localhost",
        help="Host for Qdrant client (default: localhost)"
    )
    parser.add_argument(
        "--qdrant-port",
        type=int,
        default=6333,
        help="Port for Qdrant client (default: 6333)"
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-indexing of conversation nodes and FAQ questions"
    )
    parser.add_argument("--validate-only", action="store_true", help="Validate the flow and exit")
    parser.add_argument("--list-devices", action="store_true", help="List local audio devices and exit")
    parser.add_argument("--input-device", type=int, help="PyAudio input device index")
    parser.add_argument("--output-device", type=int, help="PyAudio output device index")
    parser.add_argument(
        "--barge-in",
        action="store_true",
        help="Allow interruption while the agent speaks (use headphones to prevent feedback)",
    )
    
    args = parser.parse_args()

    from src.flow_config import (
        FlowConfigError,
        client_id_for,
        client_name_for,
        validate_client_config,
    )

    # 1. Load and validate client configuration (does not require API access).
    if not os.path.exists(args.client):
        print(f"\n[Error] Client configuration file not found: {args.client}")
        sys.exit(1)
        
    try:
        with open(args.client, "r") as f:
            client_config = json.load(f)
    except Exception as e:
        print(f"\n[Error] Failed to parse JSON configuration file: {e}")
        sys.exit(1)

    try:
        validate_client_config(client_config)
    except FlowConfigError as exc:
        print(f"\n[Error] Invalid client flow: {exc}")
        sys.exit(1)
    client_id = client_id_for(client_config)

    if args.validate_only:
        print(f"[Flow] Valid configuration for '{client_name_for(client_config)}' ({client_id})")
        return

    if args.list_devices:
        import pyaudio

        audio = pyaudio.PyAudio()
        try:
            for index in range(audio.get_device_count()):
                device = audio.get_device_info_by_index(index)
                print(
                    f"{index}: {device['name']} "
                    f"(input={int(device['maxInputChannels'])}, output={int(device['maxOutputChannels'])})"
                )
        finally:
            audio.terminate()
        return

    # 2. Validate OpenAI API key before indexing or running a session.
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key or "your_openai_api_key" in openai_api_key:
        print("\n[Error] OPENAI_API_KEY environment variable is not set!")
        print("Please create a '.env' file in the root directory and add your key.")
        sys.exit(1)

    print("[Startup] Loading Pipecat and AI services...")
    from src.agent import run_agent
    from src.vector_store import LocalVectorStore, QdrantVectorStore

    # 3. Setup Vector Store
    if args.vector_store == "local":
        vector_store = LocalVectorStore(cache_file=f"data/{client_id}_vectors.json")
    else:
        try:
            vector_store = QdrantVectorStore(host=args.qdrant_host, port=args.qdrant_port)
            # Verify connectivity (runs a quick exists check)
            await vector_store.collection_exists("test")
        except Exception as e:
            print(f"\n[Error] Failed to connect to Qdrant at {args.qdrant_host}:{args.qdrant_port}. "
                  f"Is your Qdrant container running? (Run: docker-compose up -d)")
            print(f"Details: {e}")
            sys.exit(1)

    # 4. Check Indexing
    nodes_collection = f"{client_id}_nodes"
    faq_collection = f"{client_id}_faq"
    
    nodes_exist = await vector_store.collection_exists(nodes_collection)
    faq_exist = await vector_store.collection_exists(faq_collection)
    
    # Auto-index if force flag is set, or if collections don't exist
    if args.reindex or not nodes_exist or not faq_exist:
        await index_client_flow(client_config, openai_api_key, vector_store)

    # 5. Run the Agent Session
    print(f"\n[Agent] Starting session for '{client_name_for(client_config)}' ({client_id})")
    print(f"[Agent] Mode: {args.mode.upper()} | Vector Store: {args.vector_store.upper()}")
    
    await run_agent(
        client_config=client_config,
        mode=args.mode,
        openai_api_key=openai_api_key,
        vector_store=vector_store,
        input_device=args.input_device,
        output_device=args.output_device,
        barge_in=args.barge_in,
    )


def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nExiting session...")
        sys.exit(0)


if __name__ == "__main__":
    main()
