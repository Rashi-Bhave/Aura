"""
Compiler Module - Transforms raw recordings into executable workflows.

This module handles:
- Audio transcription with Deepgram
- Timestamp alignment between audio and visual events
- Workflow generation using GPT-4o
"""

from .transcriber import DeepgramTranscriber, TranscriptSegment
from .reasoning import WorkflowCompiler, Workflow, WorkflowStep

__all__ = [
    "DeepgramTranscriber",
    "TranscriptSegment", 
    "WorkflowCompiler",
    "Workflow",
    "WorkflowStep"
]
