"""
Recorder Module - Captures multimodal demonstration data.

This module handles:
- Audio recording with voice commands/guidance
- Mouse/keyboard event tracking
- Screenshot capture on user interactions
"""

from .audio import AudioRecorder
from .tracker import InteractionTracker, DemoRecorder

__all__ = ["AudioRecorder", "InteractionTracker", "DemoRecorder"]
