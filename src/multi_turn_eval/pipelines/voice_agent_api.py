"""AssemblyAI Voice Agent API pipeline.

Uses AssemblyAI's Voice Agent API at wss://agents.assemblyai.com/v1/ws.

Protocol reference: https://www.assemblyai.com/docs/voice-agents/voice-agent-api

Client → Server events:
- session.update     Configure system_prompt, greeting, output.voice, tools
- session.resume     Reconnect via session_id (not used here)
- input.audio        Stream PCM16 24kHz audio as base64 ({"audio": ...})
- tool.result        Tool result keyed by call_id; sent on reply.done

Server → Client events:
- session.ready              Session established (carries session_id)
- session.updated            session.update applied
- input.speech.started       VAD detected user speech start
- input.speech.stopped       VAD detected user speech end
- transcript.user.delta      Partial user transcription
- transcript.user            Final user transcription ({"text": ...})
- reply.started              Agent begins formulating response
- reply.audio                PCM16 24kHz base64 audio segment ({"data": ...})
- transcript.agent           Agent's spoken text (interrupted: bool)
- reply.done                 Response complete (status: "interrupted" if barge-in)
- tool.call                  {"call_id", "name", "arguments": {...}}
- session.error              {"code", "message", ...}

Usage:
    uv run multi-turn-eval run aiwf_medium_context --model voice-agent-api --pipeline voice-agent-api
"""

import asyncio
import base64
import json
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import websockets
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from multi_turn_eval.pipelines.base import BasePipeline

VOICE_AGENT_URL = "wss://agents.assemblyai.com/v1/ws"
SAMPLE_RATE = 24000
DEFAULT_VOICE = "ivy"


class VoiceAgentService(FrameProcessor):
    """Direct WebSocket service for the AssemblyAI Voice Agent API."""

    def __init__(
        self,
        api_key: str,
        system_instruction: str = "",
        greeting: str = "",
        voice: str = DEFAULT_VOICE,
        tools: Optional[List[Dict]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._system_instruction = system_instruction
        self._greeting = greeting
        self._voice = voice
        self._tools = tools
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._receive_task: Optional[asyncio.Task] = None
        self._connected = False
        self._bot_speaking = False
        self._current_transcript = ""
        self._greeting_phase = bool(greeting)
        self._greeting_done = asyncio.Event()
        self._session_id: Optional[str] = None
        self._pending_tool_results: list = []  # send after reply.done per spec

        # Callbacks for pipeline coordination
        self._on_bot_started: Optional[Callable] = None
        self._on_bot_stopped: Optional[Callable] = None
        self._on_transcript_done: Optional[Callable[[str], None]] = None
        self._on_user_transcript: Optional[Callable[[str], None]] = None
        self._on_ttfb: Optional[Callable[[float], None]] = None
        self._on_function_call: Optional[Callable[[str, str, str], Any]] = None

        # Debug counters
        self._audio_frames_sent = 0
        self._audio_bytes_sent = 0

        # TTFB tracking (server-side speech_stopped → first reply.audio)
        self._request_time: Optional[float] = None
        self._ttfb_ms: Optional[float] = None

    def set_callbacks(
        self,
        on_bot_started: Optional[Callable] = None,
        on_bot_stopped: Optional[Callable] = None,
        on_transcript_done: Optional[Callable[[str], None]] = None,
        on_user_transcript: Optional[Callable[[str], None]] = None,
        on_ttfb: Optional[Callable[[float], None]] = None,
        on_function_call: Optional[Callable[[str, str, str], None]] = None,
    ):
        self._on_bot_started = on_bot_started
        self._on_bot_stopped = on_bot_stopped
        self._on_transcript_done = on_transcript_done
        self._on_user_transcript = on_user_transcript
        self._on_ttfb = on_ttfb
        self._on_function_call = on_function_call

    def _build_tools_payload(self) -> List[Dict]:
        """Normalize tool definitions for the Voice Agent API.

        Emits the Voice Agent API shape per docs:
            {"type": "function", "name": ..., "description": ..., "parameters": ...}

        Accepts inputs in either the flat form or the OpenAI chat-style
        wrapped form ({"type": "function", "function": {...}}).
        """
        if not self._tools:
            return []
        payload = []
        for t in self._tools:
            tool = dict(t)
            if "function" in tool and isinstance(tool["function"], dict):
                fn = tool["function"]
                tool = {
                    "name": fn.get("name", tool.get("name", "")),
                    "description": fn.get("description", tool.get("description", "")),
                    "parameters": fn.get("parameters", tool.get("parameters", {})),
                }
            tool["type"] = "function"
            payload.append(tool)
        return payload

    async def _connect(self):
        """Connect to the Voice Agent API and send the session config."""
        headers = {"Authorization": f"Bearer {self._api_key}"}

        logger.info(f"[VoiceAgent] Connecting to {VOICE_AGENT_URL}")
        self._ws = await websockets.connect(
            VOICE_AGENT_URL, additional_headers=headers, compression=None
        )
        logger.info("[VoiceAgent] WebSocket connected")

        session: Dict[str, Any] = {
            "system_prompt": self._system_instruction,
            "output": {"voice": self._voice},
        }
        if self._greeting:
            session["greeting"] = self._greeting

        tools_payload = self._build_tools_payload()
        if tools_payload:
            session["tools"] = tools_payload
            logger.info(
                f"[VoiceAgent] Sending {len(tools_payload)} tools: "
                f"{[t.get('name', 'unknown') for t in tools_payload]}"
            )

        session_update = {"type": "session.update", "session": session}
        logger.info(
            f"[VoiceAgent] Sending session.update "
            f"(system_prompt={len(self._system_instruction)} chars, "
            f"greeting={'yes' if self._greeting else 'no'}, voice={self._voice})"
        )
        await self._ws.send(json.dumps(session_update))

        self._receive_task = asyncio.create_task(self._receive_events())
        self._connected = True
        logger.info("[VoiceAgent] Connected, session.update sent, receive task started")

    async def _disconnect(self):
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        if self._ws:
            await self._ws.close()
            self._ws = None

        self._connected = False

    async def _signal_turn_complete(self):
        """Push frames + fire callbacks marking the end of an agent turn."""
        await self.push_frame(TTSStoppedFrame())
        await self.push_frame(BotStoppedSpeakingFrame())
        if self._on_transcript_done and self._current_transcript:
            self._on_transcript_done(self._current_transcript)
        self._bot_speaking = False
        self._current_transcript = ""
        if self._on_bot_stopped:
            self._on_bot_stopped()

    async def _receive_events(self):
        """Receive and handle events from the Voice Agent API."""
        try:
            async for message in self._ws:
                event = json.loads(message)
                event_type = event.get("type", "")

                # Skip logging high-frequency audio deltas
                if event_type not in ("reply.audio", "transcript.user.delta"):
                    logger.info(f"[VoiceAgent] Event: {event_type}")

                if event_type == "session.ready":
                    self._session_id = event.get("session_id")
                    logger.info(f"[VoiceAgent] session.ready id={self._session_id}")

                elif event_type == "session.error":
                    logger.error(f"[VoiceAgent] session.error: {event}")

                elif event_type == "input.speech.started":
                    logger.info("[VoiceAgent] User speech started")

                elif event_type == "input.speech.stopped":
                    self._request_time = time.time()
                    logger.info("[VoiceAgent] User speech stopped — TTFB timer started")

                elif event_type == "transcript.user":
                    transcript = event.get("text", "")
                    if transcript:
                        logger.info(f"[VoiceAgent] User transcript: {transcript[:100]}")
                        if self._on_user_transcript:
                            self._on_user_transcript(transcript)

                elif event_type == "reply.started":
                    logger.info("[VoiceAgent] Reply started")
                    self._current_transcript = ""
                    self._bot_speaking = False

                elif event_type == "reply.audio":
                    if not self._bot_speaking:
                        self._bot_speaking = True
                        if self._request_time:
                            self._ttfb_ms = (time.time() - self._request_time) * 1000
                            logger.info(
                                f"[VoiceAgent] Bot started speaking (TTFB: {self._ttfb_ms:.0f}ms)"
                            )
                            if self._on_ttfb:
                                self._on_ttfb(self._ttfb_ms)
                            self._request_time = None
                        else:
                            logger.info("[VoiceAgent] Bot started speaking")
                        await self.push_frame(BotStartedSpeakingFrame())
                        await self.push_frame(TTSStartedFrame())
                        if self._on_bot_started:
                            self._on_bot_started()

                    audio_b64 = event.get("data", "")
                    if audio_b64:
                        audio_bytes = base64.b64decode(audio_b64)
                        await self.push_frame(
                            OutputAudioRawFrame(
                                audio=audio_bytes,
                                sample_rate=SAMPLE_RATE,
                                num_channels=1,
                            )
                        )

                elif event_type == "transcript.agent":
                    text = event.get("text", "")
                    if text:
                        # Final agent text for this reply (may carry interrupted flag)
                        self._current_transcript = text
                        if event.get("interrupted"):
                            logger.info(f"[VoiceAgent] Agent transcript (interrupted): {text[:100]}")
                        else:
                            logger.info(f"[VoiceAgent] Agent transcript: {text[:100]}")

                elif event_type == "reply.done":
                    status = event.get("status", "completed")
                    if self._greeting_phase:
                        logger.info(
                            f"[VoiceAgent] Greeting reply.done ({len(self._current_transcript)} chars) - "
                            "ready for user audio"
                        )
                        self._greeting_phase = False
                        self._greeting_done.set()
                        self._bot_speaking = False
                        self._current_transcript = ""
                        continue

                    logger.info(f"[VoiceAgent] Reply done (status={status})")

                    # Per spec: tool.result is sent in the reply.done handler.
                    if self._pending_tool_results:
                        for tr in self._pending_tool_results:
                            await self._ws.send(json.dumps(tr))
                            logger.info(
                                f"[VoiceAgent] Sent tool.result for call_id={tr['call_id']}"
                            )
                        self._pending_tool_results.clear()
                        # Don't signal turn complete yet — wait for the follow-up
                        # reply that uses the tool result.
                        self._bot_speaking = False
                        self._current_transcript = ""
                        logger.info(
                            "[VoiceAgent] Waiting for post-tool reply before completing turn"
                        )
                        continue

                    if self._bot_speaking or self._current_transcript:
                        await self._signal_turn_complete()

                elif event_type == "tool.call":
                    call_id = event.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"
                    name = event.get("name", "")
                    args = event.get("arguments", {})
                    if isinstance(args, dict):
                        arguments = json.dumps(args)
                    else:
                        arguments = str(args)
                    logger.info(
                        f"[VoiceAgent] tool.call: {name}({arguments}) call_id={call_id}"
                    )
                    await self._handle_function_call(call_id, name, arguments)

        except websockets.exceptions.ConnectionClosed as e:
            logger.warning(f"[VoiceAgent] Connection closed: {e.code} {e.reason}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.exception(f"[VoiceAgent] Error in receive loop: {e}")

    async def _send_audio(self, audio_bytes: bytes):
        """Stream PCM16 audio as an input.audio event."""
        if not self._connected or not self._ws:
            return

        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
        msg = {"type": "input.audio", "audio": audio_b64}
        try:
            await self._ws.send(json.dumps(msg))
            self._audio_frames_sent += 1
            self._audio_bytes_sent += len(audio_bytes)
            if self._audio_frames_sent % 50 == 0:
                logger.info(
                    f"[VoiceAgent] Sent {self._audio_frames_sent} audio frames "
                    f"({self._audio_bytes_sent} bytes)"
                )
        except Exception as e:
            logger.warning(f"[VoiceAgent] Error sending audio: {e}")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            await self._connect()
            await self.push_frame(frame, direction)

        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._disconnect()
            await self.push_frame(frame, direction)

        elif isinstance(frame, InputAudioRawFrame):
            await self._send_audio(frame.audio)
            await self.push_frame(frame, direction)

        elif isinstance(frame, UserStoppedSpeakingFrame):
            # Voice Agent API handles VAD server-side; no commit needed.
            await self.push_frame(frame, direction)

        else:
            await self.push_frame(frame, direction)

    async def _handle_function_call(self, call_id: str, name: str, arguments: str):
        """Execute a tool call locally and send a tool.result back."""
        if not self._connected or not self._ws:
            logger.warning("[VoiceAgent] Cannot handle tool.call - not connected")
            return

        try:
            args = json.loads(arguments) if arguments else {}

            await self.push_frame(
                FunctionCallInProgressFrame(
                    function_name=name,
                    tool_call_id=call_id,
                    arguments=args,
                )
            )

            result: Any = {"status": "success"}
            if self._on_function_call:
                fn_result = self._on_function_call(call_id, name, arguments)
                if fn_result is not None:
                    result = fn_result

            result_str = json.dumps(result) if not isinstance(result, str) else result
            logger.info(f"[VoiceAgent] tool {name} result: {result_str}")

            await self.push_frame(
                FunctionCallResultFrame(
                    function_name=name,
                    tool_call_id=call_id,
                    arguments=args,
                    result=result,
                )
            )

            tool_result_msg = {
                "type": "tool.result",
                "call_id": call_id,
                "result": result_str,
            }
            self._pending_tool_results.append(tool_result_msg)
            logger.info(
                f"[VoiceAgent] Queued tool.result for {name} (call_id={call_id}) — "
                "sends on reply.done"
            )

        except Exception as e:
            logger.exception(f"[VoiceAgent] Error handling tool.call {name}: {e}")


class VoiceAgentAPIPipeline(BasePipeline):
    """Pipeline for the AssemblyAI Voice Agent API."""

    requires_service = False

    def __init__(self, benchmark):
        super().__init__(benchmark)
        self.service: Optional[VoiceAgentService] = None
        self.paced_input = None
        self.output_transport = None
        self.audio_buffer = None
        self._current_transcript = ""
        self._turn_complete = asyncio.Event()
        self._waiting_for_response = False

    def _create_llm(self, service_class, model: str) -> FrameProcessor:
        api_key = os.getenv("ASSEMBLYAI_API_KEY")
        if not api_key:
            raise EnvironmentError("ASSEMBLYAI_API_KEY environment variable is required")

        system_instruction = getattr(self.benchmark, "system_instruction", "")
        greeting = getattr(self.benchmark, "greeting", "") or os.getenv("VOICE_AGENT_GREETING", "")
        voice = os.getenv("VOICE_AGENT_VOICE", DEFAULT_VOICE)
        tools = getattr(self.benchmark, "tools_schema", None)

        logger.info(f"[Pipeline] System instruction length: {len(system_instruction)} chars")
        logger.info(f"[Pipeline] Greeting: {'yes' if greeting else 'no'}, voice: {voice}")

        # Convert tools to list format if needed
        tools_list = None
        if tools:
            from pipecat.adapters.schemas.tools_schema import ToolsSchema
            if isinstance(tools, ToolsSchema) and hasattr(tools, "standard_tools"):
                tools_list = []
                for tool in tools.standard_tools:
                    if hasattr(tool, "to_default_dict"):
                        tools_list.append(tool.to_default_dict())
                    else:
                        tools_list.append(
                            {
                                "name": getattr(tool, "name", ""),
                                "description": getattr(tool, "description", ""),
                            }
                        )
            elif isinstance(tools, list):
                tools_list = tools

        if tools_list:
            logger.info(f"[Pipeline] Converted {len(tools_list)} tools for Voice Agent API")
            for t in tools_list:
                logger.info(f"[Pipeline]   Tool: {t.get('name', 'unknown')}")
        else:
            logger.warning("[Pipeline] No tools configured for this benchmark")

        self.service = VoiceAgentService(
            api_key=api_key,
            system_instruction=system_instruction,
            greeting=greeting,
            voice=voice,
            tools=tools_list,
        )

        self.service.set_callbacks(
            on_bot_stopped=self._on_bot_stopped,
            on_transcript_done=self._on_transcript_done,
            on_ttfb=self._on_ttfb,
            on_function_call=self._on_function_call,
        )

        return self.service

    def _on_bot_stopped(self):
        if self._waiting_for_response:
            logger.info(
                f"[Pipeline] Bot stopped speaking for turn {self.turn_idx}, signaling turn complete"
            )
            self._turn_complete.set()
        else:
            logger.info("[Pipeline] Bot stopped speaking (not waiting for response, ignoring)")

    def _on_transcript_done(self, transcript: str):
        self._current_transcript = transcript

    def _on_ttfb(self, ttfb_ms: float):
        if self.recorder:
            self.recorder.record_ttfb(ttfb_ms / 1000.0)

    def _on_function_call(self, call_id: str, name: str, arguments: str):
        logger.info(f"[Pipeline] Function call: {name}")
        try:
            args = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            args = {"raw": arguments}

        if self.recorder:
            self.recorder.record_tool_call(name=name, args=args)

        result = {"status": "success"}

        if self.recorder:
            self.recorder.record_tool_result(name=name, response=result)

        if name == "end_session":
            logger.info("end_session tool called - will end run")
            self.done = True

        return result

    def _setup_context(self) -> None:
        pass

    def _setup_llm(self) -> None:
        pass

    def _build_task(self) -> None:
        import soundfile as sf
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.transports.base_transport import TransportParams

        from multi_turn_eval.processors.audio_buffer import WallClockAlignedAudioBufferProcessor
        from multi_turn_eval.transports.null_audio_output import NullAudioOutputTransport
        from multi_turn_eval.transports.paced_input import PacedInputTransport

        default_sr = SAMPLE_RATE
        t0_audio = self._get_audio_path_for_turn(0)
        if t0_audio:
            try:
                _, t0_sr = sf.read(t0_audio, dtype="int16", always_2d=True)
                default_sr = int(t0_sr)
            except Exception as e:
                logger.warning(f"Could not read sample rate from {t0_audio}: {e}")

        input_params = TransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=default_sr,
            audio_in_channels=1,
            audio_in_passthrough=True,
        )
        self.paced_input = PacedInputTransport(
            input_params,
            pre_roll_ms=100,
            continuous_silence=True,
            emit_user_stopped_speaking=True,
        )

        self.audio_buffer = WallClockAlignedAudioBufferProcessor(
            sample_rate=default_sr,
            num_channels=2,
        )

        self.output_transport = NullAudioOutputTransport(
            TransportParams(
                audio_out_enabled=True,
                audio_out_sample_rate=default_sr,
            )
        )

        pipeline = Pipeline(
            [
                self.paced_input,
                self.llm,
                self.output_transport,
                self.audio_buffer,
            ]
        )

        self.task = PipelineTask(
            pipeline,
            idle_timeout_secs=None,
            params=PipelineParams(enable_metrics=True),
        )

        @self.audio_buffer.event_handler("on_track_audio_data")
        async def on_track_audio_data(processor, user_audio, bot_audio, sample_rate, num_channels):
            import wave
            if not self.recorder or not hasattr(self.recorder, "run_dir"):
                return

            user_np = np.frombuffer(user_audio, dtype=np.int16)
            bot_np = np.frombuffer(bot_audio, dtype=np.int16)

            max_len = max(len(user_np), len(bot_np))
            if len(user_np) < max_len:
                user_np = np.concatenate([user_np, np.zeros(max_len - len(user_np), dtype=np.int16)])
            if len(bot_np) < max_len:
                bot_np = np.concatenate([bot_np, np.zeros(max_len - len(bot_np), dtype=np.int16)])

            stereo = np.zeros(max_len * 2, dtype=np.int16)
            stereo[0::2] = user_np
            stereo[1::2] = bot_np

            output_path = self.recorder.run_dir / "conversation.wav"
            with wave.open(str(output_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(stereo.tobytes())

            logger.info(f"[AudioRecording] Saved conversation audio to {output_path}")

    def _get_audio_path_for_turn(self, turn_index: int) -> Optional[str]:
        if hasattr(self.benchmark, "get_audio_path"):
            actual_index = self._get_actual_turn_index(turn_index)
            path = self.benchmark.get_audio_path(actual_index)
            if path and path.exists():
                return str(path)
        turn = self.effective_turns[turn_index]
        return turn.get("audio_file")

    async def _queue_first_turn(self) -> None:
        if self.output_transport:
            self.output_transport.reset_recording_baseline(
                recording_sample_rate=self.audio_buffer._init_sample_rate
            )

        if self.paced_input:
            self.paced_input.set_recording_baseline()

        await self.audio_buffer.start_recording()

        if self.service._greeting_phase:
            logger.info("[Pipeline] Waiting for greeting reply.done...")
            try:
                await asyncio.wait_for(self.service._greeting_done.wait(), timeout=15.0)
                logger.info("[Pipeline] Greeting finished, queuing first turn")
            except asyncio.TimeoutError:
                logger.warning("[Pipeline] Greeting timeout after 15s, proceeding anyway")
        await self._queue_turn_audio()

    async def _queue_turn_audio(self):
        try:
            audio_path = self._get_audio_path_for_turn(self.turn_idx)
            if audio_path:
                logger.info(f"[Pipeline] Queuing audio for turn {self.turn_idx}: {audio_path}")
                self.paced_input.enqueue_wav_file(audio_path)
            else:
                logger.warning(f"[Pipeline] No audio file for turn {self.turn_idx}")
        except Exception as e:
            logger.exception(f"[Pipeline] Error queuing audio for turn {self.turn_idx}: {e}")

    async def _queue_next_turn(self) -> None:
        await self._queue_turn_audio()

    async def _on_turn_end(self, assistant_text: str) -> None:
        if self.done:
            return
        await super()._on_turn_end(assistant_text)

    async def run(
        self,
        recorder,
        model: str,
        service_class=None,
        service_name: Optional[str] = None,
        turn_indices: Optional[List[int]] = None,
    ):
        self.recorder = recorder
        self.model_name = model
        self._turn_indices = turn_indices

        self.llm = self._create_llm(service_class, model)
        self._build_task()

        from pipecat.pipeline.runner import PipelineRunner

        try:
            async def run_turns():
                await asyncio.sleep(0.5)

                self.recorder.start_turn(self._get_actual_turn_index(0))
                await self._queue_first_turn()

                while self.turn_idx < len(self.effective_turns):
                    logger.info(f"[Pipeline] Waiting for turn {self.turn_idx} response...")
                    self._waiting_for_response = True

                    waited = 0
                    while not self._turn_complete.is_set() and waited < 60:
                        await asyncio.sleep(0.5)
                        waited += 0.5

                    if not self._turn_complete.is_set():
                        logger.warning(f"[Pipeline] Turn {self.turn_idx} timeout after {waited}s")

                    self._waiting_for_response = False

                    turn = self._get_current_turn()
                    transcript = self._current_transcript or "[NO RESPONSE]"
                    logger.info(f"[Pipeline] Turn {self.turn_idx} complete: {transcript[:50]}...")
                    self.recorder.write_turn(
                        user_text=turn.get("input", ""),
                        assistant_text=transcript,
                    )

                    self._current_transcript = ""
                    self._turn_complete.clear()

                    self.turn_idx += 1
                    if self.turn_idx < len(self.effective_turns):
                        self.recorder.start_turn(self._get_actual_turn_index(self.turn_idx))
                        await asyncio.sleep(1.0)
                        await self._queue_next_turn()

                logger.info("[Pipeline] All turns complete")
                self.done = True
                self.recorder.write_summary()
                await self.task.cancel()

            asyncio.create_task(run_turns())
            runner = PipelineRunner(handle_sigint=True)
            await runner.run(self.task)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.exception(f"Pipeline error: {e}")
            raise
        finally:
            if self.audio_buffer:
                await self.audio_buffer.stop_recording()
