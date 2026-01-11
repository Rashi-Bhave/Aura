"""
Shared State for Voice Agent <-> Executor Communication

Provides file-based communication between the voice agent and the executor.
The voice agent writes collected data and status here, the executor reads it.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
import fcntl


class SessionStatus(str, Enum):
    """Status of a voice collection session."""
    PENDING = "pending"  # Session created, waiting to start
    CONNECTING = "connecting"  # Agent connecting to room
    IN_PROGRESS = "in_progress"  # Conversation happening
    CONFIRMING = "confirming"  # Confirming responses with candidate
    COMPLETED = "completed"  # Successfully collected all data
    FAILED = "failed"  # Session failed
    CANCELLED = "cancelled"  # Session was cancelled


@dataclass
class VoiceSessionState:
    """State of a voice collection session."""
    session_id: str
    status: SessionStatus
    job_title: str
    company_name: str
    questions: List[Dict[str, str]]  # Questions to ask
    collected_responses: Dict[str, str]  # field_name -> response
    current_question_index: int
    transcript: List[Dict[str, str]]  # Full conversation transcript
    started_at: Optional[str]
    completed_at: Optional[str]
    error: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status.value if isinstance(self.status, SessionStatus) else self.status,
            "job_title": self.job_title,
            "company_name": self.company_name,
            "questions": self.questions,
            "collected_responses": self.collected_responses,
            "current_question_index": self.current_question_index,
            "transcript": self.transcript,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceSessionState":
        return cls(
            session_id=data.get("session_id", ""),
            status=SessionStatus(data.get("status", "pending")),
            job_title=data.get("job_title", ""),
            company_name=data.get("company_name", ""),
            questions=data.get("questions", []),
            collected_responses=data.get("collected_responses", {}),
            current_question_index=data.get("current_question_index", 0),
            transcript=data.get("transcript", []),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            error=data.get("error")
        )


class SharedStateManager:
    """
    Manages shared state between voice agent and executor.

    Uses file-based storage with file locking for safe concurrent access.
    """

    def __init__(self, state_dir: Optional[str] = None):
        """
        Initialize the shared state manager.

        Args:
            state_dir: Directory to store state files. Defaults to ~/.bravebird/voice_sessions/
        """
        if state_dir:
            self.state_dir = Path(state_dir)
        else:
            self.state_dir = Path.home() / ".bravebird" / "voice_sessions"

        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _get_session_path(self, session_id: str) -> Path:
        """Get path to session state file."""
        return self.state_dir / f"{session_id}.json"

    def _get_active_session_path(self) -> Path:
        """Get path to the active session marker file."""
        return self.state_dir / "active_session.txt"

    def create_session(
        self,
        session_id: str,
        questions: List[Dict[str, str]],
        job_title: str = "",
        company_name: str = ""
    ) -> VoiceSessionState:
        """
        Create a new voice session.

        Args:
            session_id: Unique session identifier
            questions: List of questions to ask
            job_title: Job title for context
            company_name: Company name for context

        Returns:
            The created session state
        """
        state = VoiceSessionState(
            session_id=session_id,
            status=SessionStatus.PENDING,
            job_title=job_title,
            company_name=company_name,
            questions=questions,
            collected_responses={},
            current_question_index=0,
            transcript=[],
            started_at=None,
            completed_at=None,
            error=None
        )

        self._write_state(state)

        # Mark as active session
        with open(self._get_active_session_path(), 'w') as f:
            f.write(session_id)

        return state

    def get_session(self, session_id: str) -> Optional[VoiceSessionState]:
        """Get session state by ID."""
        path = self._get_session_path(session_id)
        if not path.exists():
            return None

        try:
            with open(path, 'r') as f:
                data = json.load(f)
            return VoiceSessionState.from_dict(data)
        except Exception as e:
            print(f"Error reading session state: {e}")
            return None

    def get_active_session(self) -> Optional[VoiceSessionState]:
        """Get the currently active session."""
        active_path = self._get_active_session_path()
        if not active_path.exists():
            return None

        try:
            with open(active_path, 'r') as f:
                session_id = f.read().strip()
            return self.get_session(session_id)
        except Exception:
            return None

    def update_status(self, session_id: str, status: SessionStatus, error: str = None):
        """Update session status."""
        state = self.get_session(session_id)
        if state:
            state.status = status
            if error:
                state.error = error
            if status == SessionStatus.IN_PROGRESS and not state.started_at:
                state.started_at = datetime.now().isoformat()
            elif status in (SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.CANCELLED):
                state.completed_at = datetime.now().isoformat()
            self._write_state(state)

    def record_response(self, session_id: str, field_name: str, value: str):
        """Record a collected response."""
        state = self.get_session(session_id)
        if state:
            state.collected_responses[field_name] = value
            state.current_question_index = len(state.collected_responses)
            self._write_state(state)

    def add_transcript_entry(
        self,
        session_id: str,
        speaker: str,  # "agent" or "candidate"
        text: str
    ):
        """Add an entry to the conversation transcript."""
        state = self.get_session(session_id)
        if state:
            state.transcript.append({
                "speaker": speaker,
                "text": text,
                "timestamp": datetime.now().isoformat()
            })
            self._write_state(state)

    def _write_state(self, state: VoiceSessionState):
        """Write state to file with locking."""
        path = self._get_session_path(state.session_id)

        # Write atomically using temp file
        temp_path = path.with_suffix('.tmp')
        with open(temp_path, 'w') as f:
            json.dump(state.to_dict(), f, indent=2)

        # Atomic rename
        temp_path.rename(path)

    def wait_for_completion(
        self,
        session_id: str,
        timeout_seconds: int = 300,
        poll_interval: float = 0.5
    ) -> Optional[VoiceSessionState]:
        """
        Wait for a session to complete.

        Args:
            session_id: Session to wait for
            timeout_seconds: Maximum time to wait
            poll_interval: How often to check status

        Returns:
            Final session state, or None if timeout
        """
        start_time = time.time()

        while time.time() - start_time < timeout_seconds:
            state = self.get_session(session_id)

            if state is None:
                return None

            if state.status in (SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.CANCELLED):
                return state

            time.sleep(poll_interval)

        return self.get_session(session_id)

    def cleanup_session(self, session_id: str):
        """Remove session files."""
        path = self._get_session_path(session_id)
        if path.exists():
            path.unlink()

        active_path = self._get_active_session_path()
        if active_path.exists():
            with open(active_path, 'r') as f:
                if f.read().strip() == session_id:
                    active_path.unlink()

    def list_sessions(self) -> List[VoiceSessionState]:
        """List all sessions."""
        sessions = []
        for path in self.state_dir.glob("*.json"):
            if path.name != "active_session.txt":
                state = self.get_session(path.stem)
                if state:
                    sessions.append(state)
        return sessions


# Global instance for convenience
_manager: Optional[SharedStateManager] = None


def get_shared_state_manager() -> SharedStateManager:
    """Get the global shared state manager."""
    global _manager
    if _manager is None:
        _manager = SharedStateManager()
    return _manager
