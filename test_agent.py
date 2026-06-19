import os
import json
import asyncio
from dotenv import load_dotenv

load_dotenv()

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.pipeline.runner import PipelineRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMAssistantAggregator, LLMContextAggregatorPair
from pipecat.frames.frames import Frame, StartFrame, TranscriptionFrame, TextFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat_flows import FlowManager

from src.vector_store import LocalVectorStore, get_embedding
from src.agent import build_nodes_map
from src.rag_router import RAGRouterProcessor
from main import index_client_flow

class MockInputProcessor(FrameProcessor):
    """Feeds pre-programmed user inputs into the pipeline."""
    def __init__(self, inputs, done_event, **kwargs):
        super().__init__(**kwargs)
        self.inputs = inputs
        self.done_event = done_event
        self.running = True
        self.started = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        print(f"[Test Input] Received frame: {frame.__class__.__name__}", flush=True)
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.started.set()

    async def run_loop(self):
        # Wait for the pipeline to start and send its StartFrame
        print("[Test] MockInputProcessor waiting for StartFrame...", flush=True)
        await self.started.wait()
        print("[Test] StartFrame received! Beginning automated input sequence...", flush=True)
        
        await asyncio.sleep(2.0)  # Wait for greeting to print
        for user_text in self.inputs:
            if not self.running:
                break
            print(f"\n\n[Test User]: \"{user_text}\"", flush=True)
            await self.push_frame(UserStartedSpeakingFrame())
            await self.push_frame(TranscriptionFrame(text=user_text, user_id="user", timestamp=""))
            await self.push_frame(UserStoppedSpeakingFrame())
            # Wait for LLM to generate response
            await asyncio.sleep(5.0)
            
        print("\n\n[Test] All inputs sent. Finishing task...", flush=True)
        self.done_event.set()


class MockOutputProcessor(FrameProcessor):
    """Intercepts and prints LLM output tokens."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.first_token = True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        print(f"[Test Output] Received frame: {frame.__class__.__name__}", flush=True)
        if isinstance(frame, TextFrame):
            if self.first_token:
                print("[Test Agent]: ", end="", flush=True)
                self.first_token = False
            print(frame.text, end="", flush=True)
        elif isinstance(frame, UserStartedSpeakingFrame):
            self.first_token = True
            
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class FrameDebugger(FrameProcessor):
    def __init__(self, name: str, **kwargs):
        super().__init__(**kwargs)
        self.debug_name = name

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        print(f"[{self.debug_name}] Received frame: {frame.__class__.__name__} (direction: {direction})", flush=True)
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


async def run_test():
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("Error: OPENAI_API_KEY is not set.")
        return

    # Load Acme Corp Config
    with open("configs/acme_corp.json", "r") as f:
        client_config = json.load(f)
        
    client_id = client_config["client_id"]
    
    # 1. Setup Local Vector Store and Re-Index
    vector_store = LocalVectorStore(cache_file=f"data/{client_id}_vectors.json")
    await index_client_flow(client_config, openai_api_key, vector_store)

    # 2. Build map and pipeline
    nodes_map = build_nodes_map(client_config)
    context = LLMContext()
    context_aggregator = LLMContextAggregatorPair(context)
    user_aggregator, assistant_aggregator = context_aggregator
    
    rag_router = RAGRouterProcessor(
        vector_store=vector_store,
        client_id=client_id,
        openai_api_key=openai_api_key,
        flow_manager=None,
        llm_context=context,
        nodes_map=nodes_map,
        node_threshold=0.50,
        faq_threshold=0.60
    )

    from pipecat.services.openai.llm import OpenAILLMService
    llm = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4o"), api_key=openai_api_key)
    
    done_event = asyncio.Event()
    
    # Mock inputs to send
    test_inputs = [
        "What is Acme Corp's return policy?",  # 1. Trigger FAQ Injection
        "I'd like to check my order status.",  # 2. Trigger RAG Context Switch
        "12345",                               # 3. Trigger Order Lookup Mock Action
        "all set, goodbye!"                    # 4. Finish session
    ]
    
    input_sim = MockInputProcessor(test_inputs, done_event)
    output_sim = MockOutputProcessor()
    
    pipeline = Pipeline([
        input_sim,
        FrameDebugger("After Input"),
        rag_router,
        FrameDebugger("After Router"),
        user_aggregator,
        FrameDebugger("After User Agg"),
        llm,
        FrameDebugger("After LLM"),
        output_sim,
        FrameDebugger("After Output Sim"),
        assistant_aggregator,
        FrameDebugger("After Assistant Agg")
    ])

    task = PipelineTask(pipeline)
    
    flow_manager = FlowManager(
        worker=task,
        llm=llm,
        context_aggregator=context_aggregator
    )
    flow_manager.nodes_map = nodes_map
    rag_router.flow_manager = flow_manager
    
    await flow_manager.initialize(nodes_map[client_config["initial_node"]])
    
    input_task = asyncio.create_task(input_sim.run_loop())
    
    runner = PipelineRunner()
    
    # Wait for inputs to complete in parallel
    async def wait_for_done():
        await done_event.wait()
        input_sim.running = False
        await task.cancel()

    print("\n=== STARTING AUTOMATED TEST SESSION ===")
    await asyncio.gather(
        runner.run(task),
        wait_for_done(),
        return_exceptions=True
    )
    
    # Cleanup input task
    input_task.cancel()
    print("\n=== AUTOMATED TEST SESSION CONCLUDED ===")

if __name__ == "__main__":
    asyncio.run(run_test())
