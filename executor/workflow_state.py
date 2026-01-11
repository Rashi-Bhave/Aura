"""
Workflow State Manager

Manages shared state between workflows for inter-workflow communication.
Supports passing variables, form questions, and collected answers between
parent and child workflows.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import threading


class WorkflowStatus(str, Enum):
    """Status of a workflow execution."""
    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_CHILD = "waiting_for_child"
    WAITING_FOR_VOICE = "waiting_for_voice"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class FormQuestion:
    """Represents a detected form question."""
    field_name: str
    description: str
    field_type: str = "text"  # text, textarea, select, checkbox, etc.
    required: bool = False
    options: List[str] = field(default_factory=list)  # For select fields
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "description": self.description,
            "field_type": self.field_type,
            "required": self.required,
            "options": self.options,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FormQuestion":
        return cls(
            field_name=data.get("field_name", ""),
            description=data.get("description", ""),
            field_type=data.get("field_type", "text"),
            required=data.get("required", False),
            options=data.get("options", []),
        )


@dataclass
class WorkflowState:
    """
    Shared state for a workflow execution.
    
    Contains:
    - Variables passed to the workflow
    - Detected form questions (from analyze_form)
    - Collected answers (from voice session)
    - Job context (job_title, company_name)
    - Execution status
    """
    workflow_id: str
    workflow_name: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    
    # Variables passed to this workflow
    variables: Dict[str, str] = field(default_factory=dict)
    
    # Job context (shared between workflows)
    job_title: str = ""
    company_name: str = ""
    
    # Form analysis results
    detected_questions: List[FormQuestion] = field(default_factory=list)
    
    # Voice session results
    collected_answers: Dict[str, str] = field(default_factory=dict)
    voice_session_id: Optional[str] = None
    voice_session_status: str = "pending"
    
    # Parent/child workflow relationship
    parent_workflow_id: Optional[str] = None
    child_workflow_ids: List[str] = field(default_factory=list)
    
    # Timestamps
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    
    # Error tracking
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "workflow_name": self.workflow_name,
            "status": self.status.value,
            "variables": self.variables,
            "job_title": self.job_title,
            "company_name": self.company_name,
            "detected_questions": [q.to_dict() for q in self.detected_questions],
            "collected_answers": self.collected_answers,
            "voice_session_id": self.voice_session_id,
            "voice_session_status": self.voice_session_status,
            "parent_workflow_id": self.parent_workflow_id,
            "child_workflow_ids": self.child_workflow_ids,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowState":
        return cls(
            workflow_id=data.get("workflow_id", ""),
            workflow_name=data.get("workflow_name", ""),
            status=WorkflowStatus(data.get("status", "pending")),
            variables=data.get("variables", {}),
            job_title=data.get("job_title", ""),
            company_name=data.get("company_name", ""),
            detected_questions=[
                FormQuestion.from_dict(q) for q in data.get("detected_questions", [])
            ],
            collected_answers=data.get("collected_answers", {}),
            voice_session_id=data.get("voice_session_id"),
            voice_session_status=data.get("voice_session_status", "pending"),
            parent_workflow_id=data.get("parent_workflow_id"),
            child_workflow_ids=data.get("child_workflow_ids", []),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            error=data.get("error"),
        )


class WorkflowStateManager:
    """
    Manages workflow states with file-based persistence.
    
    Provides:
    - State creation and retrieval
    - Inter-workflow data sharing
    - Voice session state integration
    - Thread-safe file operations
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, state_dir: Optional[str] = None):
        """Singleton pattern for global state access."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, state_dir: Optional[str] = None):
        if self._initialized:
            return
            
        if state_dir:
            self.state_dir = Path(state_dir)
        else:
            self.state_dir = Path.home() / ".bravebird" / "workflow_states"
        
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True
        self._current_workflow_id: Optional[str] = None
    
    def _get_state_path(self, workflow_id: str) -> Path:
        """Get path to workflow state file."""
        return self.state_dir / f"{workflow_id}.json"
    
    def _get_active_path(self) -> Path:
        """Get path to active workflow marker."""
        return self.state_dir / "active_workflow.txt"
    
    def create_state(
        self,
        workflow_name: str,
        variables: Dict[str, str] = None,
        parent_workflow_id: Optional[str] = None,
    ) -> WorkflowState:
        """
        Create a new workflow state.
        
        Args:
            workflow_name: Name of the workflow
            variables: Initial variables
            parent_workflow_id: ID of parent workflow (if this is a sub-workflow)
            
        Returns:
            Created WorkflowState
        """
        import uuid
        workflow_id = f"{workflow_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        state = WorkflowState(
            workflow_id=workflow_id,
            workflow_name=workflow_name,
            status=WorkflowStatus.RUNNING,
            variables=variables or {},
            parent_workflow_id=parent_workflow_id,
            started_at=datetime.now().isoformat(),
        )
        
        # If this is a child workflow, inherit context from parent
        if parent_workflow_id:
            parent_state = self.get_state(parent_workflow_id)
            if parent_state:
                state.job_title = parent_state.job_title
                state.company_name = parent_state.company_name
                state.detected_questions = parent_state.detected_questions.copy()
                # Add child to parent's list
                parent_state.child_workflow_ids.append(workflow_id)
                self._write_state(parent_state)
        
        self._write_state(state)
        self._set_active(workflow_id)
        self._current_workflow_id = workflow_id
        
        return state
    
    def get_state(self, workflow_id: str) -> Optional[WorkflowState]:
        """Get workflow state by ID."""
        path = self._get_state_path(workflow_id)
        if not path.exists():
            return None
        
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            return WorkflowState.from_dict(data)
        except Exception as e:
            print(f"Error reading workflow state: {e}")
            return None
    
    def get_active_state(self) -> Optional[WorkflowState]:
        """Get the currently active workflow state."""
        active_path = self._get_active_path()
        if not active_path.exists():
            return None
        
        try:
            with open(active_path, 'r') as f:
                workflow_id = f.read().strip()
            return self.get_state(workflow_id)
        except Exception:
            return None
    
    def get_current_state(self) -> Optional[WorkflowState]:
        """Get the current workflow state (cached ID)."""
        if self._current_workflow_id:
            return self.get_state(self._current_workflow_id)
        return self.get_active_state()
    
    def _write_state(self, state: WorkflowState):
        """Write state to file."""
        path = self._get_state_path(state.workflow_id)
        with open(path, 'w') as f:
            json.dump(state.to_dict(), f, indent=2)
    
    def _set_active(self, workflow_id: str):
        """Set the active workflow."""
        with open(self._get_active_path(), 'w') as f:
            f.write(workflow_id)
    
    def update_status(self, workflow_id: str, status: WorkflowStatus, error: str = None):
        """Update workflow status."""
        state = self.get_state(workflow_id)
        if state:
            state.status = status
            if error:
                state.error = error
            if status in (WorkflowStatus.COMPLETED, WorkflowStatus.FAILED):
                state.completed_at = datetime.now().isoformat()
            self._write_state(state)
    
    def set_job_context(self, workflow_id: str, job_title: str, company_name: str):
        """Set job context for the workflow."""
        state = self.get_state(workflow_id)
        if state:
            state.job_title = job_title
            state.company_name = company_name
            self._write_state(state)
    
    def set_detected_questions(self, workflow_id: str, questions: List[FormQuestion]):
        """Set detected form questions."""
        state = self.get_state(workflow_id)
        if state:
            state.detected_questions = questions
            self._write_state(state)
    
    def add_detected_question(self, workflow_id: str, question: FormQuestion):
        """Add a detected question."""
        state = self.get_state(workflow_id)
        if state:
            state.detected_questions.append(question)
            self._write_state(state)
    
    def set_collected_answer(self, workflow_id: str, field_name: str, value: str):
        """Set a collected answer."""
        state = self.get_state(workflow_id)
        if state:
            state.collected_answers[field_name] = value
            self._write_state(state)
    
    def set_collected_answers(self, workflow_id: str, answers: Dict[str, str]):
        """Set all collected answers."""
        state = self.get_state(workflow_id)
        if state:
            state.collected_answers = answers
            self._write_state(state)
    
    def set_variable(self, workflow_id: str, name: str, value: str):
        """Set a workflow variable."""
        state = self.get_state(workflow_id)
        if state:
            state.variables[name] = value
            self._write_state(state)
    
    def get_variable(self, workflow_id: str, name: str) -> Optional[str]:
        """Get a workflow variable."""
        state = self.get_state(workflow_id)
        if state:
            return state.variables.get(name)
        return None
    
    def set_voice_session(self, workflow_id: str, session_id: str, status: str = "pending"):
        """Set voice session info."""
        state = self.get_state(workflow_id)
        if state:
            state.voice_session_id = session_id
            state.voice_session_status = status
            self._write_state(state)
    
    def get_questions_for_voice(self, workflow_id: str) -> List[Dict[str, str]]:
        """Get questions formatted for voice agent."""
        state = self.get_state(workflow_id)
        if not state:
            return []
        
        return [
            {"name": q.field_name, "description": q.description}
            for q in state.detected_questions
        ]
    
    def copy_answers_to_parent(self, child_workflow_id: str):
        """Copy collected answers from child to parent workflow."""
        child_state = self.get_state(child_workflow_id)
        if not child_state or not child_state.parent_workflow_id:
            return
        
        parent_state = self.get_state(child_state.parent_workflow_id)
        if parent_state:
            parent_state.collected_answers.update(child_state.collected_answers)
            self._write_state(parent_state)
    
    def cleanup_old_states(self, max_age_hours: int = 24):
        """Remove state files older than max_age_hours."""
        cutoff = datetime.now().timestamp() - (max_age_hours * 3600)
        
        for state_file in self.state_dir.glob("*.json"):
            if state_file.stat().st_mtime < cutoff:
                try:
                    state_file.unlink()
                except Exception:
                    pass


def get_workflow_state_manager() -> WorkflowStateManager:
    """Get the singleton workflow state manager instance."""
    return WorkflowStateManager()
