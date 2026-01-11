"""
Job Application Voice Agent

A voice agent that collects job application information from candidates
using natural conversation. Uses GPT-4o for conversation, Deepgram for STT,
and ElevenLabs for TTS via LiveKit Agents SDK.

Supports dynamic questions detected from form screenshots.
"""

import asyncio
import os
import logging
import uuid
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import (
    AgentSession,
    Agent,
    JobContext,
    function_tool,
    RunContext,
    WorkerOptions,
    cli,
    RoomInputOptions,
)
from livekit.plugins import deepgram, openai, elevenlabs, silero

# Handle both relative and absolute imports
try:
    from .state import ConversationState, ConversationStep, CollectedField
    from .shared_state import (
        SharedStateManager,
        SessionStatus,
        VoiceSessionState,
        get_shared_state_manager
    )
except ImportError:
    from state import ConversationState, ConversationStep, CollectedField
    from shared_state import (
        SharedStateManager,
        SessionStatus,
        VoiceSessionState,
        get_shared_state_manager
    )

# Load environment variables
env_path = Path(__file__).parent / ".env.local"
if env_path.exists():
    load_dotenv(env_path)
else:
    # Try parent Bravebird .env
    load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger("job-application-agent")
logger.setLevel(logging.INFO)


# Global state reference (set by bridge before starting agent)
_current_state: Optional[ConversationState] = None
_current_session_id: Optional[str] = None
_shared_state_manager: Optional[SharedStateManager] = None


def set_conversation_state(state: ConversationState) -> None:
    """Set the current conversation state (called by bridge)."""
    global _current_state
    _current_state = state


def get_conversation_state() -> Optional[ConversationState]:
    """Get the current conversation state."""
    return _current_state


def set_session_id(session_id: str) -> None:
    """Set the current session ID for shared state updates."""
    global _current_session_id, _shared_state_manager
    _current_session_id = session_id
    _shared_state_manager = get_shared_state_manager()


class JobApplicationAgent(Agent):
    """
    Voice agent that interviews candidates for job applications.

    Collects information through natural conversation and stores
    responses in ConversationState for form filling.

    Supports dynamic questions loaded from form analysis.
    """

    def __init__(
        self,
        state: Optional[ConversationState] = None,
        session_id: Optional[str] = None,
        custom_instructions: Optional[str] = None
    ) -> None:
        self.state = state or _current_state or ConversationState()
        self.session_id = session_id or _current_session_id
        self.shared_manager = get_shared_state_manager() if self.session_id else None
        self._custom_instructions = custom_instructions

        super().__init__(
            instructions=custom_instructions or self._get_system_instructions(),
        )

    def _get_system_instructions(self) -> str:
        """Generate dynamic system instructions based on fields to collect."""
        fields_list = ""
        if self.state and self.state.fields_to_collect:
            fields_list = "\n".join([
                f"- {f.field_name}: {f.field_description}"
                for f in self.state.fields_to_collect
            ])
        else:
            # Default fields for job application
            fields_list = """- full_name: The candidate's full legal name
- email: Email address for communication
- phone: Phone number with country code
- current_role: Current job title and company
- years_experience: Years of relevant experience
- why_interested: Why they're interested in this role
- availability: When they can start
- salary_expectation: Expected salary range"""

        job_context = ""
        if self.state:
            if self.state.job_title:
                job_context += f"\nJob Title: {self.state.job_title}"
            if self.state.company_name:
                job_context += f"\nCompany: {self.state.company_name}"

        return f"""You are a friendly and professional HR assistant conducting a phone screening for a job application.
{job_context}

YOUR GOAL: Collect the following information from the candidate through natural conversation:
{fields_list}

CONVERSATION GUIDELINES:
1. Start with a brief, professional greeting - do NOT ask "how are you doing" or similar small talk
2. Do NOT ask for the candidate's name - we already have it
3. Jump straight into explaining you need to collect a few details for their application
4. Ask questions ONE AT A TIME in a conversational manner
5. After each response, briefly acknowledge and move to the next question
6. If a response is unclear, politely ask for clarification
7. Keep responses SHORT and concise - this is a phone call
8. After collecting all information, briefly confirm and thank them

IMPORTANT RULES:
- Always call the appropriate function tool after receiving each piece of information
- Be empathetic and patient
- If the candidate seems hesitant, reassure them about data privacy
- Keep responses concise - this is a phone call, not an email
- Use natural speech patterns, not robotic responses

FUNCTION TOOLS:
- Call record_field_response() after the candidate provides each piece of information
- Call confirm_all_responses() when summarizing to confirm accuracy
- Call end_conversation() when the call is complete"""

    def _update_shared_state(self, field_name: str = None, value: str = None):
        """Update the shared state file for executor to read."""
        if self.shared_manager and self.session_id:
            if field_name and value:
                self.shared_manager.record_response(self.session_id, field_name, value)

    def _add_transcript(self, speaker: str, text: str):
        """Add to conversation transcript."""
        if self.shared_manager and self.session_id:
            self.shared_manager.add_transcript_entry(self.session_id, speaker, text)

    @function_tool()
    async def record_field_response(
        self,
        ctx: RunContext,
        field_name: str,
        value: str,
    ) -> str:
        """
        Record a candidate's response for a specific field.

        Args:
            field_name: Name of the field (e.g., 'full_name', 'email')
            value: The candidate's response
        """
        if self.state:
            self.state.record_response(field_name, value)
            logger.info(f"Recorded {field_name}: {value}")

        # Update shared state for executor
        self._update_shared_state(field_name, value)
        self._add_transcript("candidate", f"[{field_name}]: {value}")

        # Check if we have more fields
        if self.state:
            remaining = self.state.get_missing_fields()
            if remaining:
                return f"Got it, recorded {field_name}. {len(remaining)} more fields to collect."
            else:
                return "All fields collected! Please summarize and confirm with the candidate."

        return f"Recorded {field_name}: {value}"

    @function_tool()
    async def confirm_all_responses(
        self,
        ctx: RunContext,
        confirmed: bool,
    ) -> str:
        """
        Mark all responses as confirmed by the candidate.

        Args:
            confirmed: Whether the candidate confirmed all information is correct
        """
        if self.state:
            if confirmed:
                for f in self.state.fields_to_collect:
                    if f.value:
                        f.confirmed = True
                self.state.current_step = ConversationStep.COMPLETED
                logger.info("All responses confirmed by candidate")

                # Update shared state
                if self.shared_manager and self.session_id:
                    self.shared_manager.update_status(self.session_id, SessionStatus.COMPLETED)

                return "All information confirmed. You can now end the conversation."
            else:
                self.state.clarifications_needed += 1
                return "Ask which information needs to be corrected."

        return "Confirmation recorded."

    @function_tool()
    async def request_clarification(
        self,
        ctx: RunContext,
        field_name: str,
        reason: str,
    ) -> str:
        """
        Request clarification for a field response.

        Args:
            field_name: Name of the field needing clarification
            reason: Why clarification is needed
        """
        if self.state:
            self.state.clarifications_needed += 1
            logger.info(f"Clarification needed for {field_name}: {reason}")

        self._add_transcript("agent", f"[Clarification needed for {field_name}: {reason}]")

        return f"Please ask the candidate to clarify their {field_name}. Reason: {reason}"

    @function_tool()
    async def end_conversation(
        self,
        ctx: RunContext,
        successful: bool,
        notes: str = "",
    ) -> str:
        """
        End the conversation and finalize the session.

        Args:
            successful: Whether all required information was collected
            notes: Any additional notes about the conversation
        """
        if self.state:
            self.state.completed_at = datetime.now()
            if self.state.started_at:
                delta = self.state.completed_at - self.state.started_at
                self.state.total_duration_seconds = delta.total_seconds()

            if successful:
                self.state.current_step = ConversationStep.COMPLETED
            else:
                self.state.current_step = ConversationStep.FAILED

            logger.info(f"Conversation ended. Successful: {successful}. Notes: {notes}")

        # Update shared state
        if self.shared_manager and self.session_id:
            status = SessionStatus.COMPLETED if successful else SessionStatus.FAILED
            self.shared_manager.update_status(self.session_id, status, notes if not successful else None)

        return "Conversation ended. Thank the candidate and say goodbye."


async def create_job_application_session(
    ctx: JobContext,
    state: ConversationState,
    session_id: Optional[str] = None,
    custom_instructions: Optional[str] = None,
) -> AgentSession:
    """
    Create and configure an AgentSession for job application collection.

    Args:
        ctx: LiveKit job context
        state: Conversation state with fields to collect
        session_id: Optional session ID for shared state
        custom_instructions: Optional custom system prompt

    Returns:
        Configured AgentSession ready to start
    """
    # Set global state for agent access
    set_conversation_state(state)
    if session_id:
        set_session_id(session_id)

    state.started_at = datetime.now()
    state.session_id = session_id or str(uuid.uuid4())

    # Update shared state to IN_PROGRESS
    if session_id:
        manager = get_shared_state_manager()
        manager.update_status(session_id, SessionStatus.IN_PROGRESS)

    # Create agent session with GPT-4o and voice components
    session = AgentSession(
        # Speech-to-Text: Deepgram Nova-3
        stt=deepgram.STT(
            model="nova-3",
            language="en-US",
            punctuate=True,
            smart_format=True,
            interim_results=True,
        ),
        # LLM: OpenAI GPT-4o
        llm=openai.LLM(
            model="gpt-4o",
            temperature=0.7,
        ),
        # Text-to-Speech: ElevenLabs
        tts=elevenlabs.TTS(
            voice_id="21m00Tcm4TlvDq8ikWAM",  # Rachel - professional, warm
            model="eleven_turbo_v2_5",
        ),
        # Voice Activity Detection: Silero
        vad=silero.VAD.load(
            min_speech_duration=0.05,
            min_silence_duration=0.55,
        ),
    )

    return session


async def entrypoint(ctx: JobContext):
    """
    LiveKit agent entrypoint.

    This is called when the agent worker receives a job to process.
    It checks for an active session in shared state to get dynamic questions.
    """
    await ctx.connect()

    # Check for active session with dynamic questions
    manager = get_shared_state_manager()
    active_session = manager.get_active_session()

    if active_session and active_session.status == SessionStatus.PENDING:
        # Use dynamic questions from the session
        logger.info(f"Found active session: {active_session.session_id}")
        logger.info(f"Questions to ask: {len(active_session.questions)}")

        # Convert session questions to CollectedField format
        fields = [
            CollectedField(
                q.get("name", f"field_{i}"),
                q.get("description", q.get("name", ""))
            )
            for i, q in enumerate(active_session.questions)
        ]

        state = ConversationState(
            job_title=active_session.job_title,
            company_name=active_session.company_name,
            fields_to_collect=fields,
        )

        session = await create_job_application_session(
            ctx, state, session_id=active_session.session_id
        )

        # Create agent with dynamic questions
        agent = JobApplicationAgent(
            state,
            session_id=active_session.session_id
        )
    else:
        # Use default fields
        logger.info("No active session, using default fields")

        state = ConversationState(
            job_title="",  # Will be filled from context
            company_name="",
            fields_to_collect=[
                CollectedField("full_name", "Your full legal name"),
                CollectedField("email", "Your email address"),
                CollectedField("phone", "Your phone number"),
                CollectedField("current_role", "Your current job title and company"),
                CollectedField("years_experience", "Years of relevant experience"),
                CollectedField("why_interested", "Why you're interested in this role"),
            ],
        )

        session = await create_job_application_session(ctx, state)
        agent = JobApplicationAgent(state)

    await session.start(
        room=ctx.room,
        agent=agent,
        room_input_options=RoomInputOptions(),
    )

    # Generate initial greeting
    await session.generate_reply(
        instructions="Give a brief professional greeting. Say you're calling to collect a few details for their job application. "
        "Do NOT ask how they are doing. Do NOT ask for their name. "
        "Immediately ask the first question from your list."
    )


# CLI entry point for standalone testing
if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
        ),
    )
