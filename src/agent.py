import asyncio
from typing import Dict, Any
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.workers.runner import WorkerRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMAssistantAggregator, LLMContextAggregatorPair
from pipecat.frames.frames import Frame, StartFrame, TranscriptionFrame, TextFrame, TTSSpeakFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection

from pipecat_flows import FlowManager, NodeConfig, FlowsFunctionSchema
from src.actions import get_action_handler
from src.rag_router import RAGRouterProcessor
from src.vector_store import VectorStore
from src.flow_config import GraphFlow, client_id_for, is_graph_config


def make_voice_user_params(barge_in: bool):
    """Create voice turn-taking settings; laptop speakers default to feedback-safe mode."""
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
    from pipecat.turns.user_mute.always_user_mute_strategy import AlwaysUserMuteStrategy

    return LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(),
        user_mute_strategies=[] if barge_in else [AlwaysUserMuteStrategy()],
    )

# ----------------- Text Mode Simulators -----------------

class ConsoleInputProcessor(FrameProcessor):
    """Simulates speech-to-text input by reading from the console stdin."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.running = True
        self.started = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.started.set()

    async def run_loop(self):
        await self.started.wait()
        loop = asyncio.get_event_loop()
        print("\n=== Agent Session Started (Type 'exit' or 'quit' to end) ===")
        # Wait a moment for flow manager initialization logs to output
        await asyncio.sleep(0.2)
        
        while self.running:
            try:
                # Read user text without blocking the main event loop
                user_text = await loop.run_in_executor(None, lambda: input("\nYou: "))
                user_text = user_text.strip()
                if not user_text:
                    continue
                
                if user_text.lower() in ["exit", "quit", "bye"]:
                    print("Ending session. Goodbye!")
                    self.running = False
                    break
                
                # Simulate speech start, transcription, and speech stop
                await self.push_frame(UserStartedSpeakingFrame())
                await self.push_frame(TranscriptionFrame(text=user_text, user_id="user", timestamp=""))
                await self.push_frame(UserStoppedSpeakingFrame())
                
                # Bounded wait to let LLM generate and print output before next prompt
                await asyncio.sleep(0.5)
            except (KeyboardInterrupt, EOFError):
                print("\nSession interrupted.")
                self.running = False
                break
            except Exception as e:
                print(f"[ConsoleInput] Error: {e}")
                break


class ConsoleOutputProcessor(FrameProcessor):
    """Simulates text-to-speech output by printing LLM tokens to stdout."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.first_token = True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, TTSSpeakFrame):
            print(f"Agent: {frame.text}")
            self.first_token = True
        elif isinstance(frame, TextFrame):
            if self.first_token:
                print("Agent: ", end="", flush=True)
                self.first_token = False
            print(frame.text, end="", flush=True)
        elif isinstance(frame, UserStartedSpeakingFrame):
            self.first_token = True
            
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class PipelineReadyProcessor(FrameProcessor):
    """Signals only after StartFrame has traversed every application processor."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ready = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.ready.set()


# ----------------- Agent Construction & Running -----------------

def build_nodes_map(client_config: Dict[str, Any]) -> Dict[str, NodeConfig]:
    """Parses JSON configuration nodes and constructs pipecat-flows NodeConfig mapping."""
    if is_graph_config(client_config):
        return GraphFlow.from_config(client_config).compile()
    nodes_map = {}
    for node_id, node_data in client_config["nodes"].items():
        functions = []
        for func_data in node_data.get("functions", []):
            handler_fn = get_action_handler(func_data["name"])
            
            func_schema = FlowsFunctionSchema(
                name=func_data["name"],
                description=func_data["description"],
                properties=func_data.get("properties", {}),
                required=func_data.get("required", []),
                handler=handler_fn,
            )
            functions.append(func_schema)
            
        node_config = NodeConfig(
            name=node_data["name"],
            role_message=node_data["role_message"],
            task_messages=node_data["task_messages"],
            functions=functions,
        )
        nodes_map[node_id] = node_config
        
    return nodes_map


async def run_agent(
    client_config: Dict[str, Any],
    mode: str,
    openai_api_key: str,
    vector_store: VectorStore,
    input_device: int | None = None,
    output_device: int | None = None,
    barge_in: bool = False,
):
    """Builds and runs the Pipecat pipeline based on client config and mode (voice/text)."""
    # 1. Parse nodes
    nodes_map = build_nodes_map(client_config)
    client_id = client_id_for(client_config)
    
    # 2. Context setup
    context = LLMContext()
    user_params = None
    if mode == "voice":
        user_params = make_voice_user_params(barge_in)
    context_aggregator = LLMContextAggregatorPair(context, user_params=user_params)
    user_aggregator, assistant_aggregator = context_aggregator
    
    # 3. Create RAG Router (flow manager is set later due to circular dependency)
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

    # 4. Construct Mode-Specific Pipelines
    pipeline_elements = []
    transport = None
    input_sim = None
    
    if mode == "voice":
        from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
        from pipecat.services.openai.stt import OpenAISTTService
        from pipecat.services.openai.llm import OpenAILLMService
        from pipecat.services.openai.tts import OpenAITTSService
        
        # Setup Local Audio Devices
        transport = LocalAudioTransport(
            LocalAudioTransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                input_device_index=input_device,
                output_device_index=output_device,
            )
        )
        
        # Setup Services
        stt = OpenAISTTService(api_key=openai_api_key)
        llm = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4o"), api_key=openai_api_key)
        tts = OpenAITTSService(settings=OpenAITTSService.Settings(voice="alloy"), api_key=openai_api_key)
        
        pipeline_elements = [
            transport.input(),
            stt,
            rag_router,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator
        ]
    else:
        # Text Mode Simulation
        from pipecat.services.openai.llm import OpenAILLMService
        
        llm = OpenAILLMService(settings=OpenAILLMService.Settings(model="gpt-4o"), api_key=openai_api_key)
        input_sim = ConsoleInputProcessor()
        output_sim = ConsoleOutputProcessor()
        
        pipeline_elements = [
            input_sim,
            rag_router,
            user_aggregator,
            llm,
            output_sim,
            assistant_aggregator
        ]

    # 5. Build Pipeline and worker. Flow initialization must wait until StartFrame
    # has crossed the pipeline; graph pre-actions otherwise deadlock in the queue.
    ready_processor = PipelineReadyProcessor()
    pipeline_elements.append(ready_processor)
    pipeline = Pipeline(pipeline_elements)
    task = PipelineWorker(pipeline)
    
    # 6. Initialize FlowManager
    flow_manager = FlowManager(
        worker=task,
        llm=llm,
        context_aggregator=context_aggregator
    )
    flow_manager.nodes_map = nodes_map
    
    # Bind flow manager back to the RAG Router
    rag_router.flow_manager = flow_manager
    
    # 7. Resolve conversation starting node
    initial_node = (
        GraphFlow.from_config(client_config).initial_node
        if is_graph_config(client_config)
        else client_config["initial_node"]
    )
    # 8. Start worker, wait for readiness, then initialize the flow.
    input_task = None
    if mode == "voice":
        duplex = "full duplex / barge-in" if barge_in else "half duplex / feedback safe"
        print(f"[Voice] Starting with {duplex}...")
    runner = WorkerRunner()
    runner_task = asyncio.create_task(runner.run(task))
    try:
        await asyncio.wait_for(ready_processor.ready.wait(), timeout=15)
        await flow_manager.initialize(nodes_map[initial_node])
        if mode == "text" and input_sim:
            input_task = asyncio.create_task(input_sim.run_loop())
        elif mode == "voice":
            print("[Voice] Listening is active. Speak after the greeting.")
        await runner_task
    except asyncio.CancelledError:
        await task.cancel()
    except Exception:
        await task.cancel()
        raise
    finally:
        # Cleanup
        if input_task:
            input_sim.running = False
            input_task.cancel()
        if not runner_task.done():
            await task.cancel()
        if transport and hasattr(transport, "_pyaudio"):
            transport._pyaudio.terminate()
            print("[Voice Mode] Audio devices closed.")
