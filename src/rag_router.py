import asyncio
from pipecat_flows import NodeConfig
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.aggregators.llm_context import LLMContext
from src.vector_store import VectorStore, get_embedding

class RAGRouterProcessor(FrameProcessor):
    def __init__(
        self,
        *,
        vector_store: VectorStore,
        client_id: str,
        openai_api_key: str,
        flow_manager,  # Will be set/assigned
        llm_context: LLMContext,
        nodes_map: dict,  # Maps node_name -> NodeConfig
        node_threshold: float = 0.78,
        faq_threshold: float = 0.82,
        node_margin: float = 0.06,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vector_store = vector_store
        self.client_id = client_id
        self.openai_api_key = openai_api_key
        self.flow_manager = flow_manager
        self.llm_context = llm_context
        self.nodes_map = nodes_map
        self.node_threshold = node_threshold
        self.faq_threshold = faq_threshold
        self.node_margin = node_margin
        self.nodes_collection = f"{client_id}_nodes"
        self.faq_collection = f"{client_id}_faq"

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # We only intercept finalized Speech-To-Text TranscriptionFrames
        if isinstance(frame, TranscriptionFrame):
            text = frame.text.strip() if frame.text else ""
            if text:
                print(f"\n[RAG Router] User said: \"{text}\"")
                try:
                    # 1. Generate query embedding
                    query_vector = await get_embedding(text, self.openai_api_key)
                    
                    # 2. Query collections concurrently
                    node_search_task = self.vector_store.search(
                        collection_name=self.nodes_collection,
                        query_embedding=query_vector,
                        limit=1
                    )
                    faq_search_task = self.vector_store.search(
                        collection_name=self.faq_collection,
                        query_embedding=query_vector,
                        limit=1
                    )
                    
                    node_results, faq_results = await asyncio.gather(node_search_task, faq_search_task)
                    
                    node_match = node_results[0] if node_results else None
                    faq_match = faq_results[0] if faq_results else None
                    
                    node_score = node_match["score"] if node_match else 0.0
                    faq_score = faq_match["score"] if faq_match else 0.0
                    current_node = self.flow_manager.current_node
                    current_config = self.nodes_map.get(current_node, {})
                    # Multi-outcome graph nodes already classify the caller with
                    # their explicit routing tool. RAG interrupts are for detours
                    # while collecting a value, not a second competing router.
                    explicit_router_active = len(current_config.get("_graph_outcomes", [])) > 1
                    
                    print(f"[RAG Router] Matching Node Score: {node_score:.4f} | Matching FAQ Score: {faq_score:.4f}")
                    
                    # 3. Route decision
                    # Priority 1: Switch Node (if similarity is above threshold and higher than FAQ score)
                    if (
                        node_match
                        and not explicit_router_active
                        and node_score > self.node_threshold
                        and node_score >= faq_score + self.node_margin
                    ):
                        matched_node_name = node_match["payload"]["node_name"]
                        # Only transition if it's a different node
                        if matched_node_name != current_node:
                            print(f"[RAG Router] >>> CONTEXT SWITCH: Jump to node '{matched_node_name}' (score: {node_score:.4f})")
                            
                            # Retrieve the NodeConfig object
                            target_node_config = self.nodes_map.get(matched_node_name)
                            if target_node_config:
                                # Transition FlowManager
                                # The same transcription continues downstream and triggers the LLM.
                                # Suppress the transition's extra immediate run to avoid two replies.
                                routed_config = NodeConfig(target_node_config)
                                routed_config["respond_immediately"] = False
                                await self.flow_manager.set_node_from_config(routed_config)
                                
                                # Inject message to let LLM know it switched
                                self.llm_context.add_message({
                                    "role": "system",
                                    "content": f"[SYSTEM] The caller changed topic. Continue from flow node '{matched_node_name}' and use their latest utterance as the answer or request that caused the switch."
                                })
                            else:
                                print(f"[RAG Router] Error: NodeConfig for '{matched_node_name}' not found in map.")
                                
                    # Priority 2: FAQ Info Injection (if similarity is above threshold)
                    elif faq_match and faq_score > self.faq_threshold:
                        faq_q = faq_match["payload"]["question"]
                        faq_a = faq_match["payload"]["answer"]
                        print(f"[RAG Router] >>> FAQ HIT: Injecting context for query (score: {faq_score:.4f})")
                        
                        # Inject FAQ Context
                        self.llm_context.add_message({
                            "role": "system",
                            "content": f"[FAQ Context] Question: {faq_q} | Answer: {faq_a}. Answer briefly, then resume the current flow by repeating its pending question."
                        })
                        
                except Exception as e:
                    print(f"[RAG Router] Error matching text: {e}")
                    
        # Always call super().process_frame to maintain pipeline lifecycle and push downstream
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
