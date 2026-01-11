"""
Conversation State Management for Voice Agent

Tracks the state of voice-based data collection conversations.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, List, Any
from datetime import datetime


class ConversationStep(Enum):
    """Steps in the voice data collection conversation."""
    INTRO = "intro"
    COLLECTING = "collecting"
    CONFIRMING = "confirming"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class CollectedField:
    """Represents a single collected form field."""
    field_name: str
    field_description: str
    value: Optional[str] = None
    confirmed: bool = False
    attempts: int = 0
    raw_responses: List[str] = field(default_factory=list)


@dataclass
class ConversationState:
    """
    Tracks the complete state of a voice data collection session.

    This state is passed between the voice agent and Bravebird
    to coordinate form filling.
    """
    # Session info
    session_id: str = ""
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    # Conversation flow
    current_step: ConversationStep = ConversationStep.INTRO
    current_field_index: int = 0

    # Fields to collect
    fields_to_collect: List[CollectedField] = field(default_factory=list)

    # Collected data (field_name -> value)
    collected_data: Dict[str, str] = field(default_factory=dict)

    # Context
    job_title: str = ""
    company_name: str = ""
    candidate_name: str = ""

    # Session references
    session_ref: Optional[Any] = None

    # Metadata
    total_duration_seconds: float = 0.0
    interruptions: int = 0
    clarifications_needed: int = 0

    def get_current_field(self) -> Optional[CollectedField]:
        """Get the current field being collected."""
        if 0 <= self.current_field_index < len(self.fields_to_collect):
            return self.fields_to_collect[self.current_field_index]
        return None

    def advance_to_next_field(self) -> bool:
        """Move to the next field. Returns False if no more fields."""
        self.current_field_index += 1
        if self.current_field_index >= len(self.fields_to_collect):
            self.current_step = ConversationStep.CONFIRMING
            return False
        return True

    def record_response(self, field_name: str, value: str) -> None:
        """Record a response for a field."""
        self.collected_data[field_name] = value
        for f in self.fields_to_collect:
            if f.field_name == field_name:
                f.value = value
                f.raw_responses.append(value)
                f.attempts += 1
                break

    def mark_field_confirmed(self, field_name: str) -> None:
        """Mark a field as confirmed by the user."""
        for f in self.fields_to_collect:
            if f.field_name == field_name:
                f.confirmed = True
                break

    def get_unconfirmed_fields(self) -> List[CollectedField]:
        """Get all fields that haven't been confirmed yet."""
        return [f for f in self.fields_to_collect if not f.confirmed and f.value]

    def get_missing_fields(self) -> List[CollectedField]:
        """Get all fields that still need values."""
        return [f for f in self.fields_to_collect if not f.value]

    def is_complete(self) -> bool:
        """Check if all fields have been collected."""
        return all(f.value for f in self.fields_to_collect)

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            "session_id": self.session_id,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "current_step": self.current_step.value,
            "job_title": self.job_title,
            "company_name": self.company_name,
            "candidate_name": self.candidate_name,
            "collected_data": self.collected_data,
            "fields": [
                {
                    "name": f.field_name,
                    "description": f.field_description,
                    "value": f.value,
                    "confirmed": f.confirmed,
                    "attempts": f.attempts,
                }
                for f in self.fields_to_collect
            ],
            "total_duration_seconds": self.total_duration_seconds,
            "interruptions": self.interruptions,
            "clarifications_needed": self.clarifications_needed,
        }
