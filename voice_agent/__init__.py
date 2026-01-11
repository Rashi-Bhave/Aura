"""
Voice Agent Module for Bravebird

Provides voice-based data collection for form filling automation.
Uses LiveKit for real-time WebRTC transport, Deepgram for STT,
OpenAI GPT-4o for conversation, and ElevenLabs for TTS.

Supports two modes:
1. Simulated: Uses GPT-4o to generate realistic candidate responses (for demos)
2. LiveKit: Real voice calls via WebRTC (requires LiveKit server)

Dynamic Mode:
- Analyzes form screenshots to detect questions automatically
- Generates voice prompts based on detected fields
- Fills form with collected responses

Real-Time Mode:
- WebSocket-based live transcription streaming
- Answers collected in real-time as candidate speaks
- Form fields filled immediately as answers come in
"""

from .state import ConversationState, ConversationStep, CollectedField
from .shared_state import (
    SharedStateManager,
    SessionStatus,
    VoiceSessionState,
    get_shared_state_manager
)
from .form_analyzer import (
    FormAnalyzer,
    DetectedField,
    FormAnalysisResult,
    analyze_form_screenshot
)
from .livekit_controller import (
    LiveKitController,
    LiveKitConfig,
    collect_form_data_dynamically
)
from .bridge import VoiceBridge, collect_form_data_via_voice

# Real-time voice bridge
try:
    from .realtime_bridge import (
        RealtimeVoiceBridge,
        VoiceAgentServer,
        VoiceAgentClient,
        VoiceAgentLauncher,
        MessageType,
        RealtimeMessage
    )
    REALTIME_AVAILABLE = True
except ImportError:
    REALTIME_AVAILABLE = False
    RealtimeVoiceBridge = None

# Agent requires LiveKit SDK - import conditionally
try:
    from .agent import JobApplicationAgent
    LIVEKIT_AVAILABLE = True
except ImportError:
    JobApplicationAgent = None
    LIVEKIT_AVAILABLE = False

__all__ = [
    # State management
    "ConversationState",
    "ConversationStep",
    "CollectedField",
    "SharedStateManager",
    "SessionStatus",
    "VoiceSessionState",
    "get_shared_state_manager",
    # Form analysis
    "FormAnalyzer",
    "DetectedField",
    "FormAnalysisResult",
    "analyze_form_screenshot",
    # LiveKit control
    "LiveKitController",
    "LiveKitConfig",
    "collect_form_data_dynamically",
    # Bridge
    "VoiceBridge",
    "collect_form_data_via_voice",
    # Real-time bridge
    "RealtimeVoiceBridge",
    "VoiceAgentServer",
    "VoiceAgentClient",
    "VoiceAgentLauncher",
    "MessageType",
    "RealtimeMessage",
    "REALTIME_AVAILABLE",
    # Agent (if available)
    "JobApplicationAgent",
    "LIVEKIT_AVAILABLE",
]
