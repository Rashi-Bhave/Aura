"""
Real-Time Voice Bridge for Bravebird

Provides WebSocket-based real-time communication between the voice agent
and the executor. Enables live transcription streaming and answer collection.

Architecture:
- Executor starts a WebSocket server
- Voice agent connects and streams transcription + collected answers
- Executor receives answers in real-time and can fill forms immediately
"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import signal
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import queue

# WebSocket support
try:
    import websockets
    from websockets.sync.client import connect as ws_connect
    from websockets.sync.server import serve as ws_serve
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    print("⚠️ websockets not installed. Run: pip install websockets")


class MessageType(str, Enum):
    """Types of real-time messages."""
    # From executor to agent
    START_SESSION = "start_session"
    CANCEL_SESSION = "cancel_session"
    
    # From agent to executor
    SESSION_STARTED = "session_started"
    TRANSCRIPTION = "transcription"  # Live speech transcription
    ANSWER_COLLECTED = "answer_collected"  # A field answer was collected
    QUESTION_ASKED = "question_asked"  # Agent asked a question
    SESSION_COMPLETED = "session_completed"
    SESSION_FAILED = "session_failed"
    HEARTBEAT = "heartbeat"


@dataclass
class RealtimeMessage:
    """A real-time message between voice agent and executor."""
    type: MessageType
    session_id: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    data: Dict[str, Any] = field(default_factory=dict)
    
    def to_json(self) -> str:
        return json.dumps({
            "type": self.type.value,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "data": self.data
        })
    
    @classmethod
    def from_json(cls, json_str: str) -> "RealtimeMessage":
        data = json.loads(json_str)
        return cls(
            type=MessageType(data["type"]),
            session_id=data["session_id"],
            timestamp=data.get("timestamp", ""),
            data=data.get("data", {})
        )


class VoiceAgentServer:
    """
    WebSocket server that runs in the executor process.
    Receives real-time updates from the voice agent.
    """
    
    def __init__(self, port: int = 8765):
        self.port = port
        self.host = "localhost"
        self._server = None
        self._server_thread: Optional[threading.Thread] = None
        self._running = False
        
        # Collected data
        self.collected_answers: Dict[str, str] = {}
        self.transcriptions: List[Dict[str, str]] = []
        self.current_question: Optional[str] = None
        self.session_completed = threading.Event()
        self.session_status: Optional[str] = None
        
        # Message queue for async processing
        self._message_queue: queue.Queue = queue.Queue()
        
        # Callbacks
        self._on_answer_callback: Optional[Callable[[str, str], None]] = None
        self._on_transcription_callback: Optional[Callable[[str, str], None]] = None
    
    def set_on_answer_callback(self, callback: Callable[[str, str], None]):
        """Set callback for when an answer is collected."""
        self._on_answer_callback = callback
    
    def set_on_transcription_callback(self, callback: Callable[[str, str], None]):
        """Set callback for live transcription."""
        self._on_transcription_callback = callback
    
    def _handle_message(self, message: RealtimeMessage):
        """Process an incoming message from the voice agent."""
        if message.type == MessageType.SESSION_STARTED:
            print(f"   📞 Voice session started: {message.session_id}")
            
        elif message.type == MessageType.TRANSCRIPTION:
            speaker = message.data.get("speaker", "unknown")
            text = message.data.get("text", "")
            is_final = message.data.get("is_final", True)
            
            if is_final:
                self.transcriptions.append({
                    "speaker": speaker,
                    "text": text,
                    "timestamp": message.timestamp
                })
                
                if self._on_transcription_callback:
                    self._on_transcription_callback(speaker, text)
                
                # Show live transcription
                icon = "🎤" if speaker == "candidate" else "🤖"
                print(f"   {icon} {speaker}: {text}")
        
        elif message.type == MessageType.ANSWER_COLLECTED:
            field_name = message.data.get("field_name", "")
            value = message.data.get("value", "")
            
            self.collected_answers[field_name] = value
            print(f"   ✅ Collected '{field_name}': {value[:50]}{'...' if len(value) > 50 else ''}")
            
            if self._on_answer_callback:
                self._on_answer_callback(field_name, value)
        
        elif message.type == MessageType.QUESTION_ASKED:
            question = message.data.get("question", "")
            field_name = message.data.get("field_name", "")
            self.current_question = field_name
            print(f"   ❓ Asking about: {field_name}")
        
        elif message.type == MessageType.SESSION_COMPLETED:
            self.session_status = "completed"
            self.session_completed.set()
            print(f"   ✅ Voice session completed!")
        
        elif message.type == MessageType.SESSION_FAILED:
            self.session_status = "failed"
            error = message.data.get("error", "Unknown error")
            self.session_completed.set()
            print(f"   ❌ Voice session failed: {error}")
    
    async def _handler(self, websocket):
        """Handle incoming WebSocket connections."""
        print(f"   🔗 Voice agent connected")
        try:
            async for message in websocket:
                try:
                    msg = RealtimeMessage.from_json(message)
                    self._handle_message(msg)
                except Exception as e:
                    print(f"   ⚠️ Error processing message: {e}")
        except Exception as e:
            print(f"   ⚠️ WebSocket error: {e}")
        finally:
            print(f"   🔌 Voice agent disconnected")
    
    async def _run_server(self):
        """Run the WebSocket server."""
        try:
            async with websockets.serve(self._handler, self.host, self.port):
                print(f"   🌐 Voice server listening on ws://{self.host}:{self.port}")
                self._running = True
                while self._running:
                    await asyncio.sleep(0.1)
        except Exception as e:
            print(f"   ❌ Server error: {e}")
    
    def start(self):
        """Start the WebSocket server in a background thread."""
        if self._server_thread and self._server_thread.is_alive():
            return
        
        def run():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._run_server())
        
        self._server_thread = threading.Thread(target=run, daemon=True)
        self._server_thread.start()
        time.sleep(0.5)  # Wait for server to start
    
    def stop(self):
        """Stop the WebSocket server."""
        self._running = False
        if self._server_thread:
            self._server_thread.join(timeout=2.0)
    
    def reset(self):
        """Reset state for a new session."""
        self.collected_answers = {}
        self.transcriptions = []
        self.current_question = None
        self.session_completed.clear()
        self.session_status = None
    
    def wait_for_completion(self, timeout: float = 300) -> bool:
        """Wait for the voice session to complete."""
        return self.session_completed.wait(timeout=timeout)


class VoiceAgentClient:
    """
    WebSocket client that runs in the voice agent process.
    Sends real-time updates to the executor.
    """
    
    def __init__(self, server_url: str = "ws://localhost:8765"):
        self.server_url = server_url
        self._websocket = None
        self._connected = False
        self._session_id: Optional[str] = None
    
    def connect(self, session_id: str) -> bool:
        """Connect to the executor's WebSocket server."""
        if not WEBSOCKETS_AVAILABLE:
            print("   ⚠️ websockets not available")
            return False
        
        try:
            self._websocket = ws_connect(self.server_url)
            self._session_id = session_id
            self._connected = True
            
            # Send session started message
            self.send_message(RealtimeMessage(
                type=MessageType.SESSION_STARTED,
                session_id=session_id
            ))
            
            return True
        except Exception as e:
            print(f"   ⚠️ Failed to connect to executor: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from the server."""
        if self._websocket:
            try:
                self._websocket.close()
            except:
                pass
        self._connected = False
    
    def send_message(self, message: RealtimeMessage):
        """Send a message to the executor."""
        if self._websocket and self._connected:
            try:
                self._websocket.send(message.to_json())
            except Exception as e:
                print(f"   ⚠️ Failed to send message: {e}")
    
    def send_transcription(self, speaker: str, text: str, is_final: bool = True):
        """Send a transcription update."""
        if not self._session_id:
            return
        self.send_message(RealtimeMessage(
            type=MessageType.TRANSCRIPTION,
            session_id=self._session_id,
            data={"speaker": speaker, "text": text, "is_final": is_final}
        ))
    
    def send_answer_collected(self, field_name: str, value: str):
        """Notify that an answer was collected."""
        if not self._session_id:
            return
        self.send_message(RealtimeMessage(
            type=MessageType.ANSWER_COLLECTED,
            session_id=self._session_id,
            data={"field_name": field_name, "value": value}
        ))
    
    def send_question_asked(self, field_name: str, question: str):
        """Notify that a question was asked."""
        if not self._session_id:
            return
        self.send_message(RealtimeMessage(
            type=MessageType.QUESTION_ASKED,
            session_id=self._session_id,
            data={"field_name": field_name, "question": question}
        ))
    
    def send_session_completed(self, collected_data: Dict[str, str]):
        """Notify that the session completed successfully."""
        if not self._session_id:
            return
        self.send_message(RealtimeMessage(
            type=MessageType.SESSION_COMPLETED,
            session_id=self._session_id,
            data={"collected_data": collected_data}
        ))
        self.disconnect()
    
    def send_session_failed(self, error: str):
        """Notify that the session failed."""
        if not self._session_id:
            return
        self.send_message(RealtimeMessage(
            type=MessageType.SESSION_FAILED,
            session_id=self._session_id,
            data={"error": error}
        ))
        self.disconnect()


class VoiceAgentLauncher:
    """
    Launches and manages the voice agent subprocess.
    """
    
    def __init__(self):
        self._process: Optional[subprocess.Popen] = None
        self._agent_script = Path(__file__).parent / "agent_runner.py"
    
    def launch(
        self,
        session_id: str,
        questions: List[Dict[str, str]],
        job_title: str = "",
        company_name: str = "",
        mode: str = "simulated",
        server_url: str = "ws://localhost:8765"
    ) -> bool:
        """
        Launch the voice agent as a subprocess.
        
        Args:
            session_id: Unique session identifier
            questions: Questions to ask
            job_title: Job title for context
            company_name: Company name for context
            mode: "simulated" or "livekit"
            server_url: WebSocket server URL to connect to
            
        Returns:
            True if launched successfully
        """
        # Create session config file
        config = {
            "session_id": session_id,
            "questions": questions,
            "job_title": job_title,
            "company_name": company_name,
            "mode": mode,
            "server_url": server_url
        }
        
        config_path = Path.home() / ".bravebird" / "voice_sessions" / f"{session_id}_config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump(config, f)
        
        print(f"   🚀 Launching voice agent (mode: {mode})...")
        
        try:
            # Launch the agent runner script
            self._process = subprocess.Popen(
                [sys.executable, str(self._agent_script), str(config_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(Path(__file__).parent.parent)
            )
            
            # Give it time to start
            time.sleep(1)
            
            if self._process.poll() is not None:
                # Process already exited
                stdout, stderr = self._process.communicate()
                print(f"   ❌ Voice agent failed to start: {stderr.decode()}")
                return False
            
            print(f"   ✅ Voice agent launched (PID: {self._process.pid})")
            return True
            
        except Exception as e:
            print(f"   ❌ Failed to launch voice agent: {e}")
            return False
    
    def is_running(self) -> bool:
        """Check if the voice agent is still running."""
        if self._process:
            return self._process.poll() is None
        return False
    
    def terminate(self):
        """Terminate the voice agent process."""
        if self._process:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except:
                self._process.kill()
            self._process = None


class RealtimeVoiceBridge:
    """
    Main interface for real-time voice collection.
    Combines server, launcher, and manages the complete flow.
    """
    
    def __init__(self, port: int = 8765):
        self.server = VoiceAgentServer(port=port)
        self.launcher = VoiceAgentLauncher()
        self.port = port
    
    def collect_answers(
        self,
        questions: List[Dict[str, str]],
        job_title: str = "",
        company_name: str = "",
        mode: str = "simulated",
        timeout: float = 300,
        on_answer: Optional[Callable[[str, str], None]] = None,
        on_transcription: Optional[Callable[[str, str], None]] = None
    ) -> Dict[str, str]:
        """
        Collect answers via voice conversation.
        
        This is the main entry point for voice collection.
        
        Args:
            questions: List of questions to ask
            job_title: Job title for context
            company_name: Company name for context
            mode: "simulated" (GPT generates responses) or "livekit" (real voice)
            timeout: Maximum time to wait
            on_answer: Callback when an answer is collected
            on_transcription: Callback for live transcription
            
        Returns:
            Dictionary of field_name -> answer
        """
        import uuid
        session_id = f"rt_{uuid.uuid4().hex[:8]}"
        
        print("\n" + "="*60)
        print("🎤 REAL-TIME VOICE COLLECTION")
        print("="*60)
        print(f"   Session: {session_id}")
        print(f"   Mode: {mode}")
        print(f"   Questions: {len(questions)}")
        print("="*60)
        
        # Reset and start server
        self.server.reset()
        if on_answer:
            self.server.set_on_answer_callback(on_answer)
        if on_transcription:
            self.server.set_on_transcription_callback(on_transcription)
        
        self.server.start()
        
        try:
            # Launch voice agent
            if not self.launcher.launch(
                session_id=session_id,
                questions=questions,
                job_title=job_title,
                company_name=company_name,
                mode=mode,
                server_url=f"ws://localhost:{self.port}"
            ):
                print("   ❌ Failed to launch voice agent")
                return {}
            
            # Wait for completion
            print("\n   ⏳ Waiting for voice collection...")
            if self.server.wait_for_completion(timeout=timeout):
                if self.server.session_status == "completed":
                    print("\n   ✅ Voice collection successful!")
                    return self.server.collected_answers
                else:
                    print("\n   ❌ Voice session failed")
                    return self.server.collected_answers
            else:
                print("\n   ⏰ Voice collection timed out")
                return self.server.collected_answers
                
        finally:
            self.launcher.terminate()
            self.server.stop()
            print("="*60 + "\n")
    
    def cleanup(self):
        """Clean up resources."""
        self.launcher.terminate()
        self.server.stop()
