"""
Executor Module - Runs workflows autonomously with visual grounding.

This module handles:
- Set-of-Mark visual grounding
- PyAutoGUI execution
- Self-correction and verification
- macOS window management
"""

from .vision import VisualGrounder, SetOfMark
from .driver import WorkflowExecutor, ExecutionResult
from .window_manager import WindowManager, activate_application, get_active_window_info
from .workflow_state import (
    WorkflowStateManager,
    WorkflowState,
    WorkflowStatus,
    FormQuestion,
    get_workflow_state_manager
)

__all__ = [
    "VisualGrounder",
    "SetOfMark",
    "WorkflowExecutor",
    "ExecutionResult",
    "WindowManager",
    "activate_application",
    "get_active_window_info",
    "WorkflowStateManager",
    "WorkflowState",
    "WorkflowStatus",
    "FormQuestion",
    "get_workflow_state_manager",
]
