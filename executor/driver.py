"""
Workflow Execution Driver

Executes compiled workflows with visual grounding and self-correction.
Uses PyAutoGUI for OS-level automation.
"""

import os
import io
import time
import json
import base64
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from enum import Enum

from PIL import Image

import pyautogui
import mss

from compiler.reasoning import Workflow, WorkflowStep, ActionType
from .vision import VisualGrounder, GroundingResult, detect_input_fields_cv
from .window_manager import WindowManager, activate_application, MACOS_AVAILABLE

# Import for query expansion
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# GPT Call Tracker for debugging API usage
class GPTCallTracker:
    """Tracks all GPT API calls for debugging and cost monitoring."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.calls = []
            cls._instance.total_calls = 0
            cls._instance.enabled = os.getenv("GPT_CALL_LOGGING", "true").lower() == "true"
        return cls._instance

    def log_call(self, caller: str, model: str, purpose: str, tokens_estimate: int = 0):
        """Log a GPT API call."""
        self.total_calls += 1
        call_info = {
            "call_number": self.total_calls,
            "timestamp": time.strftime("%H:%M:%S"),
            "caller": caller,
            "model": model,
            "purpose": purpose,
            "tokens_estimate": tokens_estimate
        }
        self.calls.append(call_info)

        if self.enabled:
            print(f"\n   🔷 GPT CALL #{self.total_calls}: {caller}")
            print(f"      Model: {model} | Purpose: {purpose}")

    def get_summary(self):
        """Get summary of all calls."""
        return {
            "total_calls": self.total_calls,
            "calls_by_caller": {},
            "calls_by_model": {}
        }

    def print_summary(self):
        """Print a summary of all GPT calls."""
        print("\n" + "="*60)
        print(f"📊 GPT API CALL SUMMARY: {self.total_calls} total calls")
        print("="*60)

        # Group by caller
        by_caller = {}
        by_model = {}
        for call in self.calls:
            caller = call["caller"]
            model = call["model"]
            by_caller[caller] = by_caller.get(caller, 0) + 1
            by_model[model] = by_model.get(model, 0) + 1

        print("\nBy function:")
        for caller, count in sorted(by_caller.items(), key=lambda x: -x[1]):
            print(f"   {caller}: {count} calls")

        print("\nBy model:")
        for model, count in sorted(by_model.items(), key=lambda x: -x[1]):
            print(f"   {model}: {count} calls")
        print("="*60)

# Global tracker instance
gpt_tracker = GPTCallTracker()

# Import voice agent modules
try:
    from voice_agent.bridge import VoiceBridge
    from voice_agent.form_analyzer import FormAnalyzer, FormAnalysisResult, DetectedField
    from voice_agent.livekit_controller import LiveKitController, collect_form_data_dynamically
    from voice_agent.realtime_bridge import RealtimeVoiceBridge, VoiceAgentServer
    from voice_agent.shared_state import get_shared_state_manager, SessionStatus
    VOICE_AGENT_AVAILABLE = True
    REALTIME_VOICE_AVAILABLE = True
except ImportError:
    VOICE_AGENT_AVAILABLE = False
    REALTIME_VOICE_AVAILABLE = False
    FormAnalyzer = None
    LiveKitController = None
    RealtimeVoiceBridge = None

# Import workflow state manager
try:
    from .workflow_state import (
        WorkflowStateManager, 
        WorkflowState, 
        WorkflowStatus,
        FormQuestion,
        get_workflow_state_manager
    )
    WORKFLOW_STATE_AVAILABLE = True
except ImportError:
    WORKFLOW_STATE_AVAILABLE = False
    WorkflowStateManager = None

# Safety settings for PyAutoGUI
pyautogui.FAILSAFE = True  # Move mouse to corner to abort
pyautogui.PAUSE = 0.1  # Small pause between actions


class StepStatus(str, Enum):
    """Status of a workflow step execution."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    RETRIED = "retried"


@dataclass
class StepResult:
    """Result of executing a single step."""
    step_number: int
    status: StepStatus
    action_taken: str
    target_found: bool
    coordinates: Optional[tuple] = None
    error: Optional[str] = None
    retries: int = 0
    duration: float = 0


@dataclass
class ExecutionResult:
    """Result of executing a complete workflow."""
    workflow_name: str
    success: bool
    total_steps: int
    completed_steps: int
    failed_steps: int
    step_results: List[StepResult] = field(default_factory=list)
    variables_used: Dict[str, str] = field(default_factory=dict)
    total_duration: float = 0
    error: Optional[str] = None


class WorkflowExecutor:
    """
    Executes workflows with visual grounding and self-correction.
    
    Features:
    - Semantic element targeting (not coordinate-based)
    - Automatic retry on failure
    - Verification after each step
    - Self-correction with LLM feedback
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        verify_steps: bool = True,
        execution_model: str = "gpt-4o",
        voice_mode: str = "simulated"
    ):
        """
        Initialize the executor.

        Args:
            max_retries: Maximum retries per step
            verify_steps: Whether to verify each step succeeded
            execution_model: Model to use for visual grounding
            voice_mode: Voice collection mode - "simulated" or "livekit"
        """
        self.max_retries = max_retries
        self.verify_steps = verify_steps
        self.grounder = VisualGrounder(model=execution_model)
        self._sct = mss.mss()
        self._window_manager = WindowManager() if MACOS_AVAILABLE else None
        self._openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if OPENAI_AVAILABLE else None
        self.voice_mode = voice_mode

        # Voice agent components
        self._form_analyzer = FormAnalyzer() if VOICE_AGENT_AVAILABLE and FormAnalyzer else None
        self._livekit_controller = LiveKitController() if VOICE_AGENT_AVAILABLE and LiveKitController else None
        
        # Real-time voice bridge for live transcription streaming
        self._realtime_voice_bridge = RealtimeVoiceBridge() if REALTIME_VOICE_AVAILABLE and RealtimeVoiceBridge else None

        # Workflow state manager for inter-workflow communication
        self._workflow_state_manager = get_workflow_state_manager() if WORKFLOW_STATE_AVAILABLE else None
        self._current_workflow_state: Optional[WorkflowState] = None

        # Storage for detected form fields (persists across steps)
        self._detected_form_fields: List[Dict] = []
        self._detected_form_analysis: Optional[Any] = None

    def _ensure_app_focused(self, app_name: str, max_attempts: int = 3) -> bool:
        """
        Ensure the specified app is focused and frontmost.

        Args:
            app_name: Name of the application
            max_attempts: Maximum attempts to focus the app

        Returns:
            True if app is focused, False otherwise
        """
        for attempt in range(max_attempts):
            if self._window_manager:
                frontmost = self._window_manager.get_frontmost_app()
                if frontmost and app_name.lower() in frontmost.get("name", "").lower():
                    return True

                # Try to activate the app
                if activate_application(app_name):
                    time.sleep(0.5)
                    continue
            else:
                # Fallback: use subprocess to activate
                import subprocess
                subprocess.run(['open', '-a', app_name], capture_output=True)
                time.sleep(0.5)
                return True  # Assume success on non-macOS

        return False

    def expand_query(self, query: str, context: str = "") -> dict:
        """
        Use LLM to expand and improve a search query.

        Args:
            query: The original query from user
            context: Additional context about what we're searching for

        Returns:
            Dict with 'expanded_query' and 'extracted_variables'
        """
        if not self._openai_client:
            return {"expanded_query": query, "extracted_variables": {}}

        prompt = f"""You are a helpful assistant that improves search queries.

Given a user's search query, do the following:
1. Expand the query to be more specific and likely to return good results
2. Extract any implicit variables (like location, type of place, preferences)

User Query: "{query}"
{f'Context: {context}' if context else ''}

Respond in JSON format:
{{
    "expanded_query": "the improved, more specific search query",
    "extracted_variables": {{
        "location": "extracted location if any",
        "category": "type of thing being searched",
        "preferences": "any preferences mentioned"
    }},
    "reasoning": "brief explanation of changes made"
}}

Only include variables that are actually present in the query. Keep the expanded query natural and concise."""

        try:
            gpt_tracker.log_call("_expand_query_with_llm", "gpt-4o-mini", f"Expand query: {query[:30]}...")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=300,
                timeout=15
            )

            result = json.loads(response.choices[0].message.content)
            print(f"   🔍 Query expanded: \"{query}\" → \"{result.get('expanded_query', query)}\"")
            if result.get('reasoning'):
                print(f"   💡 {result['reasoning']}")
            return result

        except Exception as e:
            print(f"   ⚠️ Query expansion failed: {e}")
            return {"expanded_query": query, "extracted_variables": {}}

    def preprocess_variables(self, variables: Dict[str, str], workflow_description: str = "") -> Dict[str, str]:
        """
        Preprocess variables before execution - expand queries and extract additional info.

        Args:
            variables: Original variables dict
            workflow_description: Description of what the workflow does

        Returns:
            Enhanced variables dict
        """
        enhanced = variables.copy()

        # Look for search-related variables to expand
        search_keys = ['search_query', 'query', 'search', 'search_term']
        for key in search_keys:
            if key in enhanced and enhanced[key]:
                expansion = self.expand_query(enhanced[key], workflow_description)
                enhanced[key] = expansion.get('expanded_query', enhanced[key])

                # Merge extracted variables (don't override existing ones)
                for var_key, var_value in expansion.get('extracted_variables', {}).items():
                    if var_key not in enhanced and var_value:
                        enhanced[var_key] = var_value

        return enhanced

    def _capture_screen_base64(self, max_size: int = 1024) -> str:
        """Capture the current screen and return as base64-encoded JPEG."""
        screenshot = self._sct.grab(self._sct.monitors[0])
        img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

        # Resize for faster processing
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=80)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode('utf-8')

    def _analyze_screen_and_plan(
        self,
        goal: str,
        missing_variables: List[str],
        context: str = "",
        attempts_made: List[str] = None
    ) -> dict:
        """
        Use GPT-4o vision to analyze the current screen and suggest next actions.

        Args:
            goal: What we're trying to achieve
            missing_variables: Variables we still need to find
            context: Additional context about the workflow
            attempts_made: List of actions already tried

        Returns:
            Dict with 'action', 'target', 'reasoning', and optionally 'extracted_data'
        """
        if not self._openai_client:
            return {"action": "fail", "reasoning": "OpenAI client not available"}

        img_base64 = self._capture_screen_base64()
        attempts_str = "\n".join(f"- {a}" for a in (attempts_made or []))

        prompt = f"""You are an autonomous AI agent helping to complete a task on a computer.

GOAL: {goal}

MISSING INFORMATION NEEDED:
{chr(10).join(f'- {v}' for v in missing_variables)}

CONTEXT: {context}

ACTIONS ALREADY TRIED:
{attempts_str if attempts_str else "None yet"}

Look at this screenshot and determine the BEST next action to find the missing information.

AVAILABLE ACTIONS:
1. "scroll_down" - Scroll down to see more content
2. "scroll_up" - Scroll up to see previous content
3. "click_result" - Click on a search result to get more details (specify which one: 1st, 2nd, 3rd, etc.)
4. "go_back" - Go back to previous page (if on a detail page)
5. "extract" - The information is visible on screen, extract it now
6. "new_search" - Current page doesn't have info, need to search differently
7. "fail" - Cannot find the information after exhausting options

Respond in JSON format:
{{
    "action": "one of the actions above",
    "target": "specific target if clicking (e.g., '2nd search result', 'Reviews section')",
    "reasoning": "brief explanation of why this action",
    "extracted_data": {{
        "variable_name": "value if you can see it on screen"
    }},
    "confidence": 0.0-1.0
}}

If you can ALREADY SEE any of the missing information on the current screen, include it in extracted_data and set action to "extract".
Be specific about what you see and where."""

        try:
            gpt_tracker.log_call("_autonomous_adapt", "gpt-4o", "Autonomous mode - analyze screen for missing data")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",  # Use full GPT-4o for better reasoning
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                response_format={"type": "json_object"},
                max_tokens=500,
                timeout=30
            )

            result = json.loads(response.choices[0].message.content)
            print(f"   🤖 AI suggests: {result.get('action')} - {result.get('reasoning', '')[:50]}...")
            return result

        except Exception as e:
            print(f"   ❌ AI analysis failed: {e}")
            return {"action": "fail", "reasoning": str(e)}

    def _execute_adaptive_extraction(
        self,
        variables_needed: Dict[str, str],
        current_variables: Dict[str, str],
        workflow_context: str,
        max_attempts: int = 10,
        dry_run: bool = False
    ) -> Tuple[Dict[str, str], bool]:
        """
        Adaptively extract missing variables using AI-guided exploration.

        Args:
            variables_needed: Dict of variable_name -> description
            current_variables: Current variable values
            workflow_context: Description of what we're doing
            max_attempts: Maximum number of exploration attempts
            dry_run: If True, don't actually perform actions

        Returns:
            Tuple of (updated_variables, all_found)
        """
        print("\n" + "="*60)
        print("🔍 ADAPTIVE EXTRACTION MODE")
        print("="*60)

        # Identify what's missing
        missing = {}
        for var_name, description in variables_needed.items():
            current_val = current_variables.get(var_name, "")
            # Consider a variable missing if it's empty, NOT_FOUND, or pending extraction
            if not current_val or current_val in ("NOT_FOUND", "__PENDING_EXTRACTION__"):
                missing[var_name] = description

        if not missing:
            print("   ✅ All variables already found!")
            return current_variables, True

        print(f"   📋 Missing variables: {list(missing.keys())}")

        attempts_made = []
        updated_vars = current_variables.copy()

        for attempt in range(max_attempts):
            print(f"\n   🔄 Attempt {attempt + 1}/{max_attempts}")

            # Check what's still missing
            still_missing = {k: v for k, v in missing.items()
                           if not updated_vars.get(k) or updated_vars.get(k) in ("NOT_FOUND", "__PENDING_EXTRACTION__")}

            if not still_missing:
                print("   ✅ All variables found!")
                return updated_vars, True

            # Ask AI what to do next
            plan = self._analyze_screen_and_plan(
                goal=f"Find information: {', '.join(still_missing.keys())}",
                missing_variables=list(still_missing.keys()),
                context=workflow_context,
                attempts_made=attempts_made
            )

            action = plan.get("action", "fail")
            target = plan.get("target", "")
            reasoning = plan.get("reasoning", "")

            # Check if AI found data directly
            extracted = plan.get("extracted_data", {})
            if extracted:
                for var_name, value in extracted.items():
                    if var_name in still_missing and value and value != "NOT_FOUND":
                        updated_vars[var_name] = value
                        print(f"   📋 Extracted '{var_name}': \"{value}\"")

            if dry_run:
                print(f"   [DRY RUN] Would execute: {action} on {target}")
                attempts_made.append(f"{action}: {target} (dry run)")
                continue

            # Execute the suggested action
            if action == "scroll_down":
                pyautogui.scroll(-5)
                time.sleep(1)
                attempts_made.append("Scrolled down")

            elif action == "scroll_up":
                pyautogui.scroll(5)
                time.sleep(1)
                attempts_made.append("Scrolled up")

            elif action == "click_result":
                # Use visual grounding to click the specified result
                click_target = target or "first search result"
                result = self.grounder.ground(click_target, f"Click on {click_target}")
                if result.success and result.element:
                    x, y = result.element.center
                    pyautogui.click(x, y)
                    print(f"   🖱️  Clicked on {click_target} at ({x}, {y})")
                    time.sleep(2)  # Wait for page to load
                    attempts_made.append(f"Clicked: {click_target}")
                else:
                    print(f"   ⚠️  Could not find: {click_target}")
                    attempts_made.append(f"Failed to click: {click_target}")

            elif action == "go_back":
                # Press browser back button
                pyautogui.keyDown('command')
                time.sleep(0.1)
                pyautogui.press('[')
                time.sleep(0.05)
                pyautogui.keyUp('command')
                time.sleep(1.5)
                attempts_made.append("Went back")

            elif action == "extract":
                # AI says data is visible, try to extract each missing variable
                for var_name in still_missing:
                    img_base64 = self._capture_screen_base64()
                    extract_prompt = f"""Extract the {var_name} ({still_missing[var_name]}) from this screenshot.
Return ONLY the value, nothing else. If not visible, return "NOT_FOUND"."""

                    try:
                        gpt_tracker.log_call("_autonomous_extract", "gpt-4o-mini", f"Extract variable: {var_name}")
                        response = self._openai_client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": extract_prompt},
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/jpeg;base64,{img_base64}",
                                                "detail": "high"
                                            }
                                        }
                                    ]
                                }
                            ],
                            max_tokens=100,
                            timeout=15
                        )
                        value = response.choices[0].message.content.strip()
                        if value and value != "NOT_FOUND":
                            updated_vars[var_name] = value
                            print(f"   📋 Extracted '{var_name}': \"{value}\"")
                    except Exception as e:
                        print(f"   ⚠️  Extraction failed for {var_name}: {e}")

                attempts_made.append("Attempted extraction")

            elif action == "new_search":
                print(f"   💡 AI suggests new search: {reasoning}")
                attempts_made.append(f"Suggested new search: {reasoning}")
                # For now, we don't automatically do new searches - could be added

            elif action == "fail":
                print(f"   ❌ AI determined info cannot be found: {reasoning}")
                break

            else:
                print(f"   ⚠️  Unknown action: {action}")
                attempts_made.append(f"Unknown action: {action}")

        # Final check
        final_missing = [k for k, v in missing.items()
                        if not updated_vars.get(k) or updated_vars.get(k) in ("NOT_FOUND", "__PENDING_EXTRACTION__")]

        if final_missing:
            print(f"\n   ⚠️  Could not find: {final_missing}")
            return updated_vars, False
        else:
            print("\n   ✅ All variables successfully extracted!")
            return updated_vars, True

    def execute(
        self,
        workflow: Workflow,
        variables: Optional[Dict[str, str]] = None,
        dry_run: bool = False,
        expand_queries: bool = True,
        autonomous: bool = True,
        parent_workflow_id: Optional[str] = None
    ) -> ExecutionResult:
        """
        Execute a workflow with the given variables.

        Args:
            workflow: The workflow to execute
            variables: Variable values (overrides defaults)
            dry_run: If True, don't actually perform actions
            expand_queries: If True, use LLM to expand search queries
            autonomous: If True, use AI to adaptively find missing info
            parent_workflow_id: ID of parent workflow (for sub-workflow execution)

        Returns:
            ExecutionResult with detailed results
        """
        print("\n" + "="*60)
        print(f"🚀 EXECUTING WORKFLOW: {workflow.name}")
        print("="*60)

        # Merge variables with defaults (user-supplied variables take precedence)
        final_variables = {**workflow.default_values}
        if variables:
            final_variables.update(variables)

        # Store workflow context for recovery mode
        self._current_workflow_name = workflow.name
        self._current_workflow_description = workflow.description
        self._current_variables = final_variables
        self._current_step_info = None

        # Initialize workflow state for inter-workflow communication
        if self._workflow_state_manager and WORKFLOW_STATE_AVAILABLE:
            self._current_workflow_state = self._workflow_state_manager.create_state(
                workflow_name=workflow.name,
                variables=final_variables.copy(),
                parent_workflow_id=parent_workflow_id
            )
            print(f"   📋 Workflow State ID: {self._current_workflow_state.workflow_id}")

        # Expand search queries using LLM if enabled
        if expand_queries and not dry_run:
            print("\n🔄 Preprocessing variables...")
            final_variables = self.preprocess_variables(final_variables, workflow.description)

        print(f"\nVariables: {final_variables}")
        print(f"Autonomous Mode: {'Enabled' if autonomous else 'Disabled'}")
        print("-"*60 + "\n")

        start_time = time.time()
        step_results = []

        # Track extraction steps and their failures for autonomous mode
        extraction_steps = []
        failed_extractions = {}  # variable_name -> description

        # Clear default values for extraction variables so we know what's actually extracted
        extraction_var_names = set()
        for step in workflow.steps:
            if step.action_type == ActionType.EXTRACT and step.variable_name:
                extraction_var_names.add(step.variable_name)
                # Mark as pending extraction (will be filled by extract or autonomous mode)
                final_variables[step.variable_name] = "__PENDING_EXTRACTION__"

        # Find the last extraction step index to know when to trigger autonomous mode
        last_extraction_idx = -1
        for i, step in enumerate(workflow.steps):
            if step.action_type == ActionType.EXTRACT:
                last_extraction_idx = i

        for step_idx, step in enumerate(workflow.steps):
            print(f"\n📍 Step {step.step_number}: {step.intent}")

            # Update current step info for recovery context
            self._current_step_info = f"Step {step.step_number}/{len(workflow.steps)}: {step.intent}"

            step_start_time = time.time()
            result = self._execute_step(step, final_variables, dry_run)
            step_duration = time.time() - step_start_time
            step_results.append(result)

            # Track extraction steps and failures
            if step.action_type == ActionType.EXTRACT:
                extraction_steps.append(step)
                if result.status == StepStatus.FAILED and step.variable_name:
                    failed_extractions[step.variable_name] = step.target_description or step.intent

            if result.status == StepStatus.FAILED:
                print(f"❌ Step failed: {result.error} ({step_duration:.1f}s)")

                # In autonomous mode, if extraction fails, don't abort
                if autonomous and step.action_type == ActionType.EXTRACT:
                    print("   🤖 Autonomous mode: Will attempt adaptive extraction")
                    # Don't break, continue to collect all failed extractions
                elif not self._should_continue(step, result):
                    break
            else:
                print(f"✅ Step completed successfully ({step_duration:.1f}s)")

            # Wait after action
            time.sleep(step.wait_after)

            # AUTONOMOUS MODE: After last extraction step, if any failed, run adaptive extraction NOW
            # This happens BEFORE the remaining steps (like Notes) run
            if autonomous and not dry_run and step_idx == last_extraction_idx and failed_extractions:
                print("\n" + "="*60)
                print("🤖 AUTONOMOUS MODE: Attempting to find missing information")
                print("="*60)
                print(f"   📋 Failed extractions: {list(failed_extractions.keys())}")

                # Make sure we're in Chrome/browser for extraction
                print("   🔄 Switching to browser for extraction...")
                self._ensure_app_focused("Google Chrome")
                time.sleep(0.5)

                # Run adaptive extraction
                final_variables, all_found = self._execute_adaptive_extraction(
                    variables_needed=failed_extractions,
                    current_variables=final_variables,
                    workflow_context=workflow.description,
                    max_attempts=10,
                    dry_run=dry_run
                )

                if all_found:
                    # Update failed extraction step results to success
                    for i, sr in enumerate(step_results):
                        if sr.status == StepStatus.FAILED and "extract" in sr.action_taken.lower():
                            step_results[i] = StepResult(
                                step_number=sr.step_number,
                                status=StepStatus.SUCCESS,
                                action_taken=f"{sr.action_taken} (autonomous recovery)",
                                target_found=True,
                                retries=sr.retries
                            )
                    # Clear the failed extractions since they're now recovered
                    failed_extractions.clear()

                # Clean up any remaining __PENDING_EXTRACTION__ markers
                for var_name in extraction_var_names:
                    if final_variables.get(var_name) == "__PENDING_EXTRACTION__":
                        final_variables[var_name] = "[Not found]"
                        print(f"   ⚠️  {var_name} could not be extracted, using placeholder")

                print("\n" + "="*60)
                print("📍 Continuing with remaining workflow steps...")
                print(f"   Final variables: {final_variables}")
                print("="*60)

        # Calculate results
        completed = sum(1 for r in step_results if r.status == StepStatus.SUCCESS)
        failed = sum(1 for r in step_results if r.status == StepStatus.FAILED)
        
        execution_result = ExecutionResult(
            workflow_name=workflow.name,
            success=failed == 0,
            total_steps=len(workflow.steps),
            completed_steps=completed,
            failed_steps=failed,
            step_results=step_results,
            variables_used=final_variables,
            total_duration=time.time() - start_time
        )
        
        # Update workflow state with completion status
        if self._workflow_state_manager and self._current_workflow_state and WORKFLOW_STATE_AVAILABLE:
            status = WorkflowStatus.COMPLETED if execution_result.success else WorkflowStatus.FAILED
            self._workflow_state_manager.update_status(
                self._current_workflow_state.workflow_id,
                status,
                error=execution_result.error
            )
        
        print("\n" + "="*60)
        print("📊 EXECUTION SUMMARY")
        print("="*60)
        print(f"Status: {'✅ SUCCESS' if execution_result.success else '❌ FAILED'}")
        print(f"Steps: {completed}/{len(workflow.steps)} completed")
        print(f"Duration: {execution_result.total_duration:.2f}s")
        print("="*60 + "\n")

        # Print GPT call summary
        gpt_tracker.print_summary()

        return execution_result
    
    def _execute_step(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """Execute a single workflow step."""
        start_time = time.time()
        
        # Substitute variables in value
        value = step.value
        if value:
            # Replace all {{variable}} patterns with their values
            for var_name, var_value in variables.items():
                if var_value is not None:
                    value = value.replace(f"{{{{{var_name}}}}}", str(var_value))
        
        # Execute based on action type
        for retry in range(self.max_retries):
            try:
                if step.action_type == ActionType.CLICK:
                    result = self._execute_click(step, dry_run)
                elif step.action_type == ActionType.DOUBLE_CLICK:
                    result = self._execute_double_click(step, dry_run)
                elif step.action_type == ActionType.TYPE:
                    result = self._execute_type(step, value, dry_run)
                elif step.action_type == ActionType.KEY:
                    result = self._execute_key(step, value, dry_run)
                elif step.action_type == ActionType.HOTKEY:
                    result = self._execute_hotkey(step, value, dry_run)
                elif step.action_type == ActionType.SCROLL:
                    result = self._execute_scroll(step, dry_run)
                elif step.action_type == ActionType.WAIT:
                    result = self._execute_wait(step)
                elif step.action_type == ActionType.NAVIGATE:
                    result = self._execute_navigate(step, value, dry_run)
                elif step.action_type == ActionType.OPEN_APP:
                    result = self._execute_open_app(step, value, dry_run)
                elif step.action_type == ActionType.ACTIVATE_APP:
                    result = self._execute_activate_app(step, value, dry_run)
                elif step.action_type == ActionType.EXTRACT:
                    result = self._execute_extract(step, variables, dry_run)
                elif step.action_type == ActionType.VERIFY:
                    result = self._execute_verify(step)
                elif step.action_type == ActionType.VOICE_COLLECT:
                    result = self._execute_voice_collect(step, variables, dry_run)
                elif step.action_type == ActionType.ANALYZE_FORM:
                    result = self._execute_analyze_form(step, variables, dry_run)
                elif step.action_type == ActionType.FILL_DETECTED_FORM:
                    result = self._execute_fill_detected_form(step, variables, dry_run)
                elif step.action_type == ActionType.CONDITIONAL:
                    result = self._execute_conditional(step, variables, dry_run)
                elif step.action_type == ActionType.UPLOAD_FILE:
                    result = self._execute_upload_file(step, variables, dry_run)
                elif step.action_type == ActionType.SMART_FORM_FILL:
                    result = self._execute_smart_form_fill(step, variables, dry_run)
                elif step.action_type == ActionType.CALL_WORKFLOW:
                    result = self._execute_call_workflow(step, variables, dry_run)
                elif step.action_type == ActionType.WAIT_VOICE_SESSION:
                    result = self._execute_wait_voice_session(step, variables, dry_run)
                elif step.action_type == ActionType.DYNAMIC_FORM_LOOP:
                    result = self._execute_dynamic_form_loop(step, variables, dry_run)
                elif step.action_type == ActionType.ROBUST_CLICK:
                    result = self._execute_robust_click(step, variables, dry_run)
                elif step.action_type == ActionType.LOOP_INGREDIENTS:
                    result = self._execute_loop_ingredients(step, variables, dry_run)
                else:
                    result = StepResult(
                        step_number=step.step_number,
                        status=StepStatus.FAILED,
                        action_taken="unknown",
                        target_found=False,
                        error=f"Unknown action type: {step.action_type}"
                    )
                
                # Verify if enabled and step has verification
                if self.verify_steps and step.verification and result.status == StepStatus.SUCCESS:
                    verified, explanation = self.grounder.verify_action(step.verification)
                    if not verified:
                        print(f"   ⚠️  Verification failed: {explanation}")
                        if retry < self.max_retries - 1:
                            print(f"   🔄 Retrying ({retry + 1}/{self.max_retries})...")
                            time.sleep(1)
                            continue
                        result.status = StepStatus.FAILED
                        result.error = f"Verification failed: {explanation}"
                
                result.duration = time.time() - start_time
                result.retries = retry
                return result
                
            except Exception as e:
                if retry < self.max_retries - 1:
                    print(f"   ⚠️  Error: {e}. Retrying...")
                    time.sleep(1)
                    continue
                
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken=step.action_type.value,
                    target_found=False,
                    error=str(e),
                    retries=retry,
                    duration=time.time() - start_time
                )
        
        # Should not reach here
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.FAILED,
            action_taken=step.action_type.value,
            target_found=False,
            error="Max retries exceeded"
        )
    
    def _execute_click(self, step: WorkflowStep, dry_run: bool) -> StepResult:
        """Execute a click action."""
        # Ground the target
        result = self.grounder.ground(step.target_description, step.intent)

        if not result.success or result.element is None:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="click",
                target_found=False,
                error=f"Could not find: {step.target_description}. {result.reasoning}"
            )

        selected_element = result.element

        # Check if we have exclude_text and the selected element matches it
        if step.exclude_text and step.exclude_text.lower() in selected_element.text.lower():
            print(f"   ⚠️  Selected element '{selected_element.text}' matches exclude_text '{step.exclude_text}', finding alternative...")

            # Find an alternative element that doesn't match the exclude text
            alternative_found = False
            for alt_element in result.alternatives:
                if step.exclude_text.lower() not in alt_element.text.lower():
                    # Additional check: prefer elements containing keywords from target description
                    target_keywords = ["cloud", "livekit cloud"]
                    has_target_keyword = any(kw in alt_element.text.lower() for kw in target_keywords)

                    if has_target_keyword or alt_element != selected_element:
                        print(f"   ✅ Found alternative: '{alt_element.text}' at ({alt_element.center[0]}, {alt_element.center[1]})")
                        selected_element = alt_element
                        alternative_found = True
                        break

            if not alternative_found:
                print(f"   ⚠️  No alternative found, will try clicking to the right of '{step.exclude_text}'")
                # Fallback: click ~150 pixels to the right of the excluded element
                # This works for tab layouts where tabs are side by side
                x_offset = selected_element.center[0] + 150
                y_pos = selected_element.center[1]

                if not dry_run:
                    pyautogui.click(x_offset, y_pos)

                print(f"   🖱️  Clicked at offset ({x_offset}, {y_pos}) - right of '{step.exclude_text}'")

                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.SUCCESS,
                    action_taken="click",
                    target_found=True,
                    coordinates=(x_offset, y_pos)
                )

        x, y = selected_element.center

        if not dry_run:
            pyautogui.click(x, y)

        print(f"   🖱️  Clicked at ({x}, {y}) - {selected_element.text}")

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken="click",
            target_found=True,
            coordinates=(x, y)
        )
    
    def _execute_double_click(self, step: WorkflowStep, dry_run: bool) -> StepResult:
        """Execute a double-click action."""
        result = self.grounder.ground(step.target_description, step.intent)
        
        if not result.success or result.element is None:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="double_click",
                target_found=False,
                error=f"Could not find: {step.target_description}"
            )
        
        x, y = result.element.center
        
        if not dry_run:
            pyautogui.doubleClick(x, y)
        
        print(f"   🖱️🖱️ Double-clicked at ({x}, {y})")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken="double_click",
            target_found=True,
            coordinates=(x, y)
        )
    
    def _execute_type(
        self,
        step: WorkflowStep,
        value: Optional[str],
        dry_run: bool
    ) -> StepResult:
        """Execute a type action."""
        if not value:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="type",
                target_found=False,
                error="No value to type"
            )
        
        # First click the target if specified
        if step.target_description:
            result = self.grounder.ground(step.target_description, step.intent)
            
            if result.success and result.element:
                x, y = result.element.center
                if not dry_run:
                    pyautogui.click(x, y)
                    time.sleep(0.3)
                print(f"   🖱️  Clicked input at ({x}, {y})")
        
        # Type the value using clipboard for reliability with special characters
        if not dry_run:
            import pyperclip
            # First select all existing text (Cmd+A) to replace it
            pyautogui.keyDown('command')
            time.sleep(0.1)
            pyautogui.press('a')
            time.sleep(0.05)
            pyautogui.keyUp('command')
            time.sleep(0.1)

            # Now paste the new value (will replace selected text)
            pyperclip.copy(value)
            pyautogui.keyDown('command')
            time.sleep(0.1)
            pyautogui.press('v')
            time.sleep(0.05)
            pyautogui.keyUp('command')
        
        print(f"   ⌨️  Typed: \"{value}\"")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"type: {value}",
            target_found=True
        )
    
    def _execute_key(
        self,
        step: WorkflowStep,
        value: Optional[str],
        dry_run: bool
    ) -> StepResult:
        """Execute a key press action."""
        key = value or step.value or "enter"
        
        if not dry_run:
            pyautogui.press(key)
        
        print(f"   ⌨️  Pressed: {key}")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"key: {key}",
            target_found=True
        )
    
    def _execute_hotkey(
        self,
        step: WorkflowStep,
        value: Optional[str],
        dry_run: bool
    ) -> StepResult:
        """Execute a hotkey/keyboard shortcut action."""
        hotkey = value or step.value or ""

        if not hotkey:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="hotkey",
                target_found=False,
                error="No hotkey specified"
            )

        # Parse hotkey string like "command+tab" or "cmd+space"
        keys = hotkey.lower().replace("cmd", "command").replace("ctrl", "control").split("+")
        keys = [k.strip() for k in keys]

        if not dry_run:
            # Use keyDown/keyUp for more reliable hotkey execution on macOS
            # pyautogui.hotkey() often fails to synchronize modifier keys properly
            modifier_keys = {'command', 'control', 'shift', 'alt', 'option', 'fn'}

            modifiers = [k for k in keys if k in modifier_keys]
            main_keys = [k for k in keys if k not in modifier_keys]

            if modifiers and main_keys:
                # Hold all modifiers, press main key(s), then release modifiers
                for mod in modifiers:
                    pyautogui.keyDown(mod)
                time.sleep(0.1)  # Small delay for macOS to register modifier
                for key in main_keys:
                    pyautogui.press(key)
                time.sleep(0.05)
                for mod in reversed(modifiers):
                    pyautogui.keyUp(mod)
            else:
                # Fallback for edge cases (e.g., just modifier keys or just regular keys)
                pyautogui.hotkey(*keys, interval=0.1)

            # Edge case: After Cmd+N (new document/note), click center of screen
            # to ensure the new element is focused
            if 'command' in modifiers and 'n' in main_keys:
                time.sleep(0.3)  # Wait for new element to appear
                # Click in the center-right area where new notes/documents typically appear
                screen_size = pyautogui.size()
                click_x = int(screen_size[0] * 0.6)  # 60% from left
                click_y = int(screen_size[1] * 0.4)  # 40% from top
                pyautogui.click(click_x, click_y)
                print(f"   🖱️  Clicked to focus new element at ({click_x}, {click_y})")
                time.sleep(0.2)

            # Edge case: After Cmd+T (new tab), wait a bit for the tab to open
            if 'command' in modifiers and 't' in main_keys:
                time.sleep(0.3)  # Extra wait for new tab to be ready

        print(f"   ⌨️  Hotkey: {'+'.join(keys)}")

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"hotkey: {hotkey}",
            target_found=True
        )
    
    def _execute_open_app(
        self,
        step: WorkflowStep,
        value: Optional[str],
        dry_run: bool
    ) -> StepResult:
        """Execute an open application action."""
        app_name = value or step.value or step.target_description
        
        if not app_name:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="open_app",
                target_found=False,
                error="No application name specified"
            )
        
        # Clean up app name
        app_name = app_name.strip()
        
        if not dry_run:
            import subprocess
            try:
                # Try to open the app using macOS 'open' command
                result = subprocess.run(
                    ['open', '-a', app_name],
                    capture_output=True,
                    text=True
                )
                
                if result.returncode != 0:
                    # Try using Spotlight (Cmd+Space)
                    # Use keyDown/keyUp for reliable hotkeys on macOS
                    pyautogui.keyDown('command')
                    time.sleep(0.1)
                    pyautogui.press('space')
                    time.sleep(0.05)
                    pyautogui.keyUp('command')
                    time.sleep(0.5)
                    import pyperclip
                    pyperclip.copy(app_name)
                    pyautogui.keyDown('command')
                    time.sleep(0.1)
                    pyautogui.press('v')
                    time.sleep(0.05)
                    pyautogui.keyUp('command')
                    time.sleep(0.3)
                    pyautogui.press('enter')
                
                time.sleep(1.5)  # Wait for app to open

                # Ensure it's activated and in front with verification
                if not self._ensure_app_focused(app_name):
                    print(f"   ⚠️ Warning: Could not verify {app_name} is focused, continuing anyway")

            except Exception as e:
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken=f"open_app: {app_name}",
                    target_found=False,
                    error=str(e)
                )

        print(f"   🚀 Opened app: {app_name}")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"open_app: {app_name}",
            target_found=True
        )

    def _execute_activate_app(
        self,
        step: WorkflowStep,
        value: Optional[str],
        dry_run: bool
    ) -> StepResult:
        """Execute an activate/focus application action."""
        app_name = value or step.value or step.target_description
        
        if not app_name:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="activate_app",
                target_found=False,
                error="No application name specified"
            )
        
        # Clean up app name
        app_name = app_name.strip()
        
        if not dry_run:
            try:
                # Use the window manager to activate the app
                if MACOS_AVAILABLE:
                    success = activate_application(app_name)
                else:
                    # Fallback to using Cmd+Tab cycling or open -a
                    import subprocess
                    result = subprocess.run(['open', '-a', app_name], capture_output=True)
                    success = result.returncode == 0
                    time.sleep(0.5)
                
                if not success:
                    return StepResult(
                        step_number=step.step_number,
                        status=StepStatus.FAILED,
                        action_taken=f"activate_app: {app_name}",
                        target_found=False,
                        error=f"Failed to activate app: {app_name}"
                    )
                    
            except Exception as e:
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken=f"activate_app: {app_name}",
                    target_found=False,
                    error=str(e)
                )
        
        print(f"   🔄 Activated app: {app_name}")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"activate_app: {app_name}",
            target_found=True
        )

    def _execute_scroll(self, step: WorkflowStep, dry_run: bool) -> StepResult:
        """Execute a scroll action."""
        # Default scroll amount
        amount = -3  # Scroll down
        
        if step.value:
            try:
                amount = int(step.value)
            except ValueError:
                pass
        
        if not dry_run:
            pyautogui.scroll(amount)
        
        direction = "down" if amount < 0 else "up"
        print(f"   📜 Scrolled {direction}")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"scroll: {amount}",
            target_found=True
        )
    
    def _execute_wait(self, step: WorkflowStep) -> StepResult:
        """Execute a wait action."""
        wait_time = step.wait_after or 1.0
        
        if step.value:
            try:
                wait_time = float(step.value)
            except ValueError:
                pass
        
        print(f"   ⏳ Waiting {wait_time}s...")
        time.sleep(wait_time)
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"wait: {wait_time}s",
            target_found=True
        )
    
    def _execute_navigate(
        self,
        step: WorkflowStep,
        value: Optional[str],
        dry_run: bool
    ) -> StepResult:
        """Execute a navigation action (typically URL in browser)."""
        url = value or step.value
        
        if not url:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="navigate",
                target_found=False,
                error="No URL provided"
            )
        
        # On macOS, use 'open' command to open URL in default browser
        if not dry_run:
            import subprocess
            try:
                # This opens the URL in the default browser
                subprocess.run(['open', url], check=True)
                time.sleep(2)  # Wait for browser to open and load
            except subprocess.CalledProcessError:
                # Fallback: try using keyboard shortcuts
                # Use keyDown/keyUp for reliable hotkeys on macOS
                pyautogui.keyDown('command')
                time.sleep(0.1)
                pyautogui.press('space')  # Open Spotlight
                time.sleep(0.05)
                pyautogui.keyUp('command')
                time.sleep(0.5)
                pyautogui.keyDown('command')
                time.sleep(0.1)
                pyautogui.press('a')  # Select all
                time.sleep(0.05)
                pyautogui.keyUp('command')
                # Use write() with pyperclip for special characters
                import pyperclip
                pyperclip.copy(url)
                pyautogui.keyDown('command')
                time.sleep(0.1)
                pyautogui.press('v')  # Paste
                time.sleep(0.05)
                pyautogui.keyUp('command')
                time.sleep(0.2)
                pyautogui.press('enter')
                time.sleep(2)
        
        print(f"   🌐 Navigating to: {url}")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"navigate: {url}",
            target_found=True
        )
    
    def _execute_extract(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Execute an extract action - read data from screen using GPT-4o vision.
        
        This can extract specific information like:
        - Restaurant name from search results
        - Opening hours
        - Ratings
        - Any visible text matching a description
        
        The extracted value is stored in variables[step.variable_name]
        """
        if dry_run:
            print(f"   📋 Would extract: {step.target_description}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"extract (dry-run)",
                target_found=True
            )
        
        # Capture current screen
        screenshot = self._sct.grab(self._sct.monitors[0])
        
        # Convert to base64 for GPT-4o
        import io
        from PIL import Image
        import base64
        
        img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
        
        # Resize for faster processing
        max_size = 1024
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=80)
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        
        # Use GPT-4o to extract the specific information
        from openai import OpenAI
        import os
        
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        extraction_prompt = f"""Look at this screenshot and extract the following information:

Target: {step.target_description}
Context: {step.intent}

Return ONLY the extracted value, nothing else. If you cannot find it, return "NOT_FOUND".

Examples:
- If asked for "restaurant name from first search result", return just the name like "Tony's Pizza"
- If asked for "opening hours", return just the hours like "11:00 AM - 10:00 PM"
- If asked for "rating", return just the number like "4.5"
"""

        try:
            gpt_tracker.log_call("_execute_extract_text", "gpt-4o-mini", f"Extract: {step.target_description[:30]}...")
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": extraction_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}",
                                    "detail": "low"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=100,
                timeout=30
            )
            
            extracted_value = response.choices[0].message.content.strip()
            
            if extracted_value and extracted_value != "NOT_FOUND":
                # Store in variables for later use
                if step.variable_name:
                    variables[step.variable_name] = extracted_value
                
                print(f"   📋 Extracted '{step.variable_name}': \"{extracted_value}\"")
                
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.SUCCESS,
                    action_taken=f"extract: {extracted_value}",
                    target_found=True
                )
            else:
                print(f"   ⚠️  Could not extract: {step.target_description}")
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken="extract: NOT_FOUND",
                    target_found=False,
                    error=f"Could not find: {step.target_description}"
                )
                
        except Exception as e:
            print(f"   ❌ Extraction error: {e}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="extract",
                target_found=False,
                error=str(e)
            )
    
    def _execute_verify(self, step: WorkflowStep) -> StepResult:
        """Execute a verification action."""
        verified, explanation = self.grounder.verify_action(
            step.target_description or step.verification or step.intent
        )

        print(f"   🔍 Verification: {explanation}")

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS if verified else StepStatus.FAILED,
            action_taken=f"verify: {explanation}",
            target_found=verified,
            error=None if verified else explanation
        )

    def _execute_voice_collect(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Execute a voice collection action - collect data via voice conversation.

        Supports two modes:
        1. Static: Use predefined fields from step.value
        2. Dynamic: Analyze current screen to detect form fields automatically

        The step can have:
        - target_description: "dynamic" for auto-detection, or description of fields
        - value: JSON string with field details, or "dynamic" for auto-detection
        - variable_name: Optional - if set, stores all collected data as JSON

        Collected fields are added directly to the variables dict.
        """
        if not VOICE_AGENT_AVAILABLE:
            print("   ⚠️ Voice agent not available. Install voice_agent module.")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="voice_collect",
                target_found=False,
                error="Voice agent module not available"
            )

        if dry_run:
            print(f"   🎤 Would collect via voice: {step.target_description}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="voice_collect (dry-run)",
                target_found=True
            )

        # Check if this is dynamic mode (analyze screen for questions)
        is_dynamic = (
            step.value == "dynamic" or
            step.target_description == "dynamic" or
            (not step.value and not step.target_description)
        )

        fields_to_collect = []

        if is_dynamic:
            # Dynamic mode: analyze current screen for form fields
            print("\n" + "="*60)
            print("🔍 DYNAMIC VOICE COLLECTION")
            print("="*60)
            print("   Analyzing screen for form fields...")

            if not self._form_analyzer:
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken="voice_collect",
                    target_found=False,
                    error="Form analyzer not available"
                )

            # Capture current screen
            screenshot = self._sct.grab(self._sct.monitors[0])

            # Analyze for form fields
            job_title = variables.get("job_title") or variables.get("job_role", "")
            company_name = variables.get("company_name", "")
            analysis = self._form_analyzer.analyze_form(
                screenshot,
                context=f"Job application for {job_title} at {company_name}"
            )

            # Store analysis for later use by fill_detected_form
            self._detected_form_analysis = analysis
            self._detected_form_fields = [
                {
                    "name": f.field_name,
                    "label": f.field_label,
                    "description": f.question_text,
                    "type": f.field_type,
                    "options": f.options,
                    "required": f.is_required
                }
                for f in analysis.fields
            ]

            print(f"   Form detected: {analysis.has_form}")
            print(f"   Has questions: {analysis.has_questions}")
            print(f"   Fields found: {len(analysis.fields)}")

            if not analysis.has_form or not analysis.has_questions:
                print("   ℹ️ No questions to collect via voice")
                # Store empty result
                if step.variable_name:
                    variables[step.variable_name] = json.dumps({})
                variables["__form_has_questions__"] = "false"
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.SUCCESS,
                    action_taken="voice_collect: no questions detected",
                    target_found=True
                )

            variables["__form_has_questions__"] = "true"

            # Convert to voice agent format (skip file uploads)
            fields_to_collect = self._form_analyzer.generate_voice_questions(analysis.fields)

            print(f"\n   📝 Questions to ask via voice:")
            for q in fields_to_collect:
                print(f"      - {q['name']}: {q['description'][:60]}...")

        else:
            # Static mode: use predefined fields
            if step.value:
                try:
                    fields_to_collect = json.loads(step.value)
                except json.JSONDecodeError:
                    field_names = [f.strip() for f in step.value.split(",")]
                    fields_to_collect = [{"name": f, "description": f} for f in field_names]

            if not fields_to_collect and step.target_description:
                field_names = [f.strip() for f in step.target_description.split(",")]
                fields_to_collect = [{"name": f, "description": f} for f in field_names]

        if not fields_to_collect:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="voice_collect",
                target_found=False,
                error="No fields to collect"
            )

        # Get context from variables
        job_title = variables.get("job_title") or variables.get("job_role", "")
        company_name = variables.get("company_name", "")
        candidate_context = variables.get("candidate_context", "")

        print(f"\n   🎤 Starting voice collection for {len(fields_to_collect)} fields...")
        print(f"   Mode: {self.voice_mode}")

        try:
            # Use the real-time voice bridge for live transcription streaming
            if self._realtime_voice_bridge:
                # Define callback to fill form fields as answers come in
                def on_answer_collected(field_name: str, value: str):
                    variables[field_name] = value
                
                collected_data = self._realtime_voice_bridge.collect_answers(
                    questions=fields_to_collect,
                    job_title=job_title,
                    company_name=company_name,
                    mode=self.voice_mode,
                    timeout=300,
                    on_answer=on_answer_collected
                )
            elif self.voice_mode == "livekit" and self._livekit_controller:
                # LiveKit mode: create session and wait for real voice call
                session_id = self._livekit_controller.create_voice_session(
                    questions=fields_to_collect,
                    job_title=job_title,
                    company_name=company_name
                )

                print("\n   🌐 Opening LiveKit voice call interface...")
                self._livekit_controller.open_livekit_in_browser(session_id)

                # Wait for completion
                print("   ⏳ Waiting for voice call to complete...")
                final_state = self._livekit_controller.wait_for_completion(
                    session_id,
                    timeout_seconds=300
                )

                if final_state and final_state.status.value == "completed":
                    collected_data = final_state.collected_responses
                else:
                    collected_data = self._livekit_controller.get_collected_responses(session_id)

            else:
                # Simulated mode: use GPT-4o to generate responses
                if self._livekit_controller:
                    collected_data = self._livekit_controller.simulate_voice_collection(
                        questions=fields_to_collect,
                        job_title=job_title,
                        company_name=company_name,
                        candidate_context=candidate_context
                    )
                else:
                    # Fallback to VoiceBridge
                    bridge = VoiceBridge(mode="simulated")
                    collected_data = bridge.collect_form_data(
                        fields_to_collect=fields_to_collect,
                        job_title=job_title,
                        company_name=company_name,
                        candidate_context=candidate_context,
                    )

            # Add collected data to variables
            for field_name, value in collected_data.items():
                variables[field_name] = value
                print(f"   📋 Collected '{field_name}': \"{value[:50]}{'...' if len(str(value)) > 50 else ''}\"")

            # Store all data as JSON if variable_name is set
            if step.variable_name:
                variables[step.variable_name] = json.dumps(collected_data)

            print("\n" + "="*60)

            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"voice_collect: {len(collected_data)} fields",
                target_found=True
            )

        except Exception as e:
            print(f"   ❌ Voice collection error: {e}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="voice_collect",
                target_found=False,
                error=str(e)
            )

    def _should_continue(self, step: WorkflowStep, result: StepResult) -> bool:
        """Decide whether to continue after a failed step."""
        # For now, continue on non-critical failures
        critical_actions = [ActionType.CLICK, ActionType.NAVIGATE]

        if step.action_type in critical_actions:
            return False

        return True

    def _execute_analyze_form(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Analyze the current screen for form fields.

        Stores detected fields in self._detected_form_fields and sets variables:
        - __form_detected__: "true" or "false"
        - __form_has_questions__: "true" or "false"
        - __form_field_count__: number of detected fields
        """
        if not VOICE_AGENT_AVAILABLE or not self._form_analyzer:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="analyze_form",
                target_found=False,
                error="Form analyzer not available"
            )

        if dry_run:
            print(f"   🔍 Would analyze form on screen")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="analyze_form (dry-run)",
                target_found=True
            )

        print("\n   🔍 Analyzing screen for form fields...")

        # Capture screen
        screenshot = self._sct.grab(self._sct.monitors[0])

        # Get context
        job_title = variables.get("job_title") or variables.get("job_role", "")
        company_name = variables.get("company_name", "")
        context = step.target_description or f"Job application for {job_title} at {company_name}"

        # Analyze
        analysis = self._form_analyzer.analyze_form(screenshot, context)

        # Store results
        self._detected_form_analysis = analysis
        self._detected_form_fields = [
            {
                "name": f.field_name,
                "label": f.field_label,
                "description": f.question_text,
                "type": f.field_type,
                "options": f.options,
                "required": f.is_required
            }
            for f in analysis.fields
        ]

        # Set variables for conditional use
        variables["__form_detected__"] = "true" if analysis.has_form else "false"
        variables["__form_has_questions__"] = "true" if analysis.has_questions else "false"
        variables["__form_field_count__"] = str(len(analysis.fields))
        variables["__form_is_file_upload__"] = "true" if analysis.is_file_upload else "false"

        # Store field names as JSON
        if step.variable_name:
            variables[step.variable_name] = json.dumps(self._detected_form_fields)

        # Store questions in workflow state for inter-workflow communication
        if self._workflow_state_manager and self._current_workflow_state and WORKFLOW_STATE_AVAILABLE:
            questions = [
                FormQuestion(
                    field_name=f.field_name,
                    description=f.question_text or f.field_label,
                    field_type=f.field_type,
                    required=f.is_required,
                    options=f.options or []
                )
                for f in analysis.fields
                if f.field_type != "file"  # Don't include file uploads in voice questions
            ]
            self._workflow_state_manager.set_detected_questions(
                self._current_workflow_state.workflow_id,
                questions
            )
            
            # Also set job context if available
            if job_title or company_name:
                self._workflow_state_manager.set_job_context(
                    self._current_workflow_state.workflow_id,
                    job_title,
                    company_name
                )
            
            print(f"   📤 Stored {len(questions)} questions in shared state")

        print(f"   Form detected: {analysis.has_form}")
        print(f"   Has questions: {analysis.has_questions}")
        print(f"   Is file upload: {analysis.is_file_upload}")
        print(f"   Fields found: {len(analysis.fields)}")

        for f in analysis.fields[:5]:  # Show first 5
            print(f"      - {f.field_name}: {f.field_label[:40]}...")

        if len(analysis.fields) > 5:
            print(f"      ... and {len(analysis.fields) - 5} more")

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"analyze_form: {len(analysis.fields)} fields",
            target_found=analysis.has_form
        )

    def _execute_fill_detected_form(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Fill detected form fields using visual grounding.

        Uses previously detected fields (from analyze_form or voice_collect)
        and fills them with values from variables.
        """
        if not self._detected_form_fields:
            print("   ⚠️ No detected form fields. Run analyze_form or voice_collect first.")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="fill_detected_form",
                target_found=False,
                error="No detected form fields"
            )

        if dry_run:
            print(f"   📝 Would fill {len(self._detected_form_fields)} form fields")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="fill_detected_form (dry-run)",
                target_found=True
            )

        print(f"\n   📝 Filling {len(self._detected_form_fields)} form fields...")

        filled_count = 0
        failed_fields = []

        for field in self._detected_form_fields:
            field_name = field["name"]
            field_label = field["label"]
            field_type = field["type"]

            # Skip file upload fields
            if field_type == "file":
                print(f"   ⏭️  Skipping file field: {field_label}")
                continue

            # Get value from variables
            value = variables.get(field_name, "")

            if not value:
                print(f"   ⚠️ No value for field: {field_name}")
                continue

            print(f"\n   📋 Filling '{field_label}' with: {value[:30]}...")

            try:
                # Use visual grounding to find the field
                target_desc = f"input field labeled '{field_label}' or '{field_name}'"
                result = self.grounder.ground(target_desc, f"Fill {field_label}")

                if result.success and result.element:
                    x, y = result.element.center

                    # Click the field
                    pyautogui.click(x, y)
                    time.sleep(0.3)

                    # Handle different field types
                    if field_type in ("select", "radio"):
                        # For dropdowns/radios, try to select the matching option
                        # First click to open dropdown
                        time.sleep(0.2)
                        # Type to filter/select
                        import pyperclip
                        pyperclip.copy(value)
                        pyautogui.keyDown('command')
                        time.sleep(0.1)
                        pyautogui.press('a')
                        pyautogui.press('v')
                        time.sleep(0.05)
                        pyautogui.keyUp('command')
                        time.sleep(0.2)
                        pyautogui.press('enter')
                    else:
                        # Text input - select all and paste
                        import pyperclip
                        pyperclip.copy(value)
                        pyautogui.keyDown('command')
                        time.sleep(0.1)
                        pyautogui.press('a')
                        time.sleep(0.05)
                        pyautogui.keyUp('command')
                        time.sleep(0.1)
                        pyautogui.keyDown('command')
                        time.sleep(0.1)
                        pyautogui.press('v')
                        time.sleep(0.05)
                        pyautogui.keyUp('command')

                    filled_count += 1
                    print(f"   ✅ Filled at ({x}, {y})")
                    time.sleep(0.3)

                else:
                    print(f"   ❌ Could not find field: {field_label}")
                    failed_fields.append(field_name)

            except Exception as e:
                print(f"   ❌ Error filling {field_name}: {e}")
                failed_fields.append(field_name)

        print(f"\n   📊 Filled {filled_count}/{len(self._detected_form_fields)} fields")

        if failed_fields:
            print(f"   ⚠️ Failed fields: {failed_fields}")

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS if filled_count > 0 else StepStatus.FAILED,
            action_taken=f"fill_detected_form: {filled_count} filled",
            target_found=filled_count > 0,
            error=f"Failed: {failed_fields}" if failed_fields else None
        )

    def _execute_conditional(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Execute conditional logic based on variables.

        The step.value should contain a condition like:
        - "__form_has_questions__ == true"
        - "__form_field_count__ > 0"

        The step.target_description can contain action to take if condition is true.
        """
        condition = step.value or ""
        action_if_true = step.target_description or ""

        if dry_run:
            print(f"   🔀 Would check condition: {condition}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"conditional (dry-run): {condition}",
                target_found=True
            )

        print(f"\n   🔀 Evaluating condition: {condition}")

        # Simple condition evaluation
        # Replace variable placeholders
        eval_condition = condition
        for var_name, var_value in variables.items():
            eval_condition = eval_condition.replace(f"{{{{{var_name}}}}}", f'"{var_value}"')
            eval_condition = eval_condition.replace(var_name, f'"{var_value}"')

        # Evaluate
        try:
            # Simple evaluation for basic conditions
            # Supports: ==, !=, >, <, >=, <=
            result = False

            if "==" in eval_condition:
                parts = eval_condition.split("==")
                left = parts[0].strip().strip('"')
                right = parts[1].strip().strip('"')
                result = left == right
            elif "!=" in eval_condition:
                parts = eval_condition.split("!=")
                left = parts[0].strip().strip('"')
                right = parts[1].strip().strip('"')
                result = left != right
            elif ">" in eval_condition:
                parts = eval_condition.split(">")
                left = int(parts[0].strip().strip('"'))
                right = int(parts[1].strip().strip('"'))
                result = left > right

            print(f"   Result: {result}")

            # Store result
            variables["__condition_result__"] = "true" if result else "false"

            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"conditional: {condition} = {result}",
                target_found=result
            )

        except Exception as e:
            print(f"   ❌ Condition evaluation error: {e}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken=f"conditional: {condition}",
                target_found=False,
                error=str(e)
            )

    def _execute_upload_file(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Execute a file upload action.

        The step.value should contain the file path or variable reference.
        The step.target_description describes the upload button/area.
        """
        file_path = step.value or ""
        
        # Substitute variables
        for var_name, var_value in variables.items():
            if var_value:
                file_path = file_path.replace(f"{{{{{var_name}}}}}", str(var_value))
        
        if not file_path:
            file_path = variables.get("resume_path", "")
        
        if not file_path or not Path(file_path).exists():
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="upload_file",
                target_found=False,
                error=f"File not found: {file_path}"
            )

        if dry_run:
            print(f"   📎 Would upload: {file_path}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"upload_file (dry-run): {file_path}",
                target_found=True
            )

        print(f"   📎 Uploading file: {file_path}")

        try:
            # Click the upload button/area
            target = step.target_description or "upload button or file input"
            result = self.grounder.ground(target, "Click to upload file")

            if result.success and result.element:
                x, y = result.element.center
                pyautogui.click(x, y)
                time.sleep(1)

                # The file dialog should open - type the path and press enter
                import pyperclip
                pyperclip.copy(file_path)
                
                # Press Cmd+Shift+G to go to folder path in macOS file dialog
                pyautogui.keyDown('command')
                pyautogui.keyDown('shift')
                time.sleep(0.1)
                pyautogui.press('g')
                time.sleep(0.05)
                pyautogui.keyUp('shift')
                pyautogui.keyUp('command')
                time.sleep(0.5)

                # Paste the path
                pyautogui.keyDown('command')
                time.sleep(0.1)
                pyautogui.press('v')
                time.sleep(0.05)
                pyautogui.keyUp('command')
                time.sleep(0.3)

                # Press Enter twice (once to go, once to select)
                pyautogui.press('enter')
                time.sleep(0.5)
                pyautogui.press('enter')
                time.sleep(1)

                print(f"   ✅ File uploaded: {Path(file_path).name}")

                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.SUCCESS,
                    action_taken=f"upload_file: {Path(file_path).name}",
                    target_found=True,
                    coordinates=(x, y)
                )
            else:
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken="upload_file",
                    target_found=False,
                    error=f"Could not find upload button: {target}"
                )

        except Exception as e:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="upload_file",
                target_found=False,
                error=str(e)
            )

    def _execute_robust_click(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Robustly click on a target by trying multiple variations until success.
        
        The step.target_description should contain comma-separated target variations to try.
        The step.value can contain a success condition (what screen element indicates success).
        
        This will:
        1. Try each target variation in order
        2. After each click, check if the screen changed or success condition is met
        3. Retry with different targets if screen didn't change
        4. Support for clicking multiple times (e.g., Easy Apply needs job click first)
        """
        if dry_run:
            print(f"   🎯 Would robustly click: {step.target_description}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="robust_click (dry-run)",
                target_found=True
            )
        
        print("\n" + "="*60)
        print("🎯 ROBUST CLICK")
        print("="*60)
        
        # Parse target variations (comma or | separated)
        targets = [t.strip() for t in step.target_description.replace("|", ",").split(",")]
        success_condition = step.value or ""
        max_attempts = 5
        
        # Take initial screenshot for comparison
        initial_screenshot = self._capture_screen_base64()
        
        for attempt in range(max_attempts):
            print(f"\n   🔄 Attempt {attempt + 1}/{max_attempts}")
            
            for target in targets:
                print(f"   🎯 Trying: {target[:50]}...")
                
                result = self.grounder.ground(target, step.intent)
                
                if result.success and result.element:
                    x, y = result.element.center
                    print(f"   🖱️ Clicking at ({x}, {y})")
                    pyautogui.click(x, y)
                    time.sleep(1.5)
                    
                    # Check if screen changed
                    new_screenshot = self._capture_screen_base64()
                    
                    # Simple comparison - if screenshots differ significantly, we succeeded
                    if new_screenshot != initial_screenshot:
                        # Verify success condition if provided
                        if success_condition:
                            success_result = self.grounder.ground(success_condition, "Check success")
                            if success_result.success:
                                print(f"   ✅ Success condition met: {success_condition[:40]}...")
                                return StepResult(
                                    step_number=step.step_number,
                                    status=StepStatus.SUCCESS,
                                    action_taken=f"robust_click: {target[:30]}",
                                    target_found=True,
                                    coordinates=(x, y)
                                )
                        else:
                            # No specific condition, but screen changed - likely success
                            # Use GPT-4o to verify if we're on a form/modal
                            screen_check = self._check_if_form_opened()
                            if screen_check:
                                print(f"   ✅ Form/modal detected - click succeeded!")
                                return StepResult(
                                    step_number=step.step_number,
                                    status=StepStatus.SUCCESS,
                                    action_taken=f"robust_click: {target[:30]}",
                                    target_found=True,
                                    coordinates=(x, y)
                                )
                        
                        # Update baseline for next comparison
                        initial_screenshot = new_screenshot
                else:
                    print(f"   ⚠️ Target not found: {target[:40]}...")
            
            # If we've tried all targets, wait and retry
            if attempt < max_attempts - 1:
                print(f"   ⏳ Waiting before retry...")
                time.sleep(1)
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.FAILED,
            action_taken="robust_click",
            target_found=False,
            error=f"Could not successfully click any target after {max_attempts} attempts"
        )

    def _execute_loop_ingredients(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        AI-powered ingredient ordering loop.

        Takes a recipe name, uses GPT to generate ingredient list, then for each ingredient:
        1. Click on search bar
        2. Type ingredient name
        3. Click Add button
        4. Clear search (click X or clear)
        5. Repeat for next ingredient
        """
        # Get recipe from variables (handle {{recipe}} template or direct value)
        recipe_value = step.value or ""
        if "{{" in recipe_value and "}}" in recipe_value:
            # Extract variable name and get from variables dict
            var_name = recipe_value.replace("{{", "").replace("}}", "").strip()
            recipe = variables.get(var_name, variables.get("recipe", "pasta"))
        else:
            recipe = recipe_value or variables.get("recipe", "pasta")

        if dry_run:
            print(f"   🛒 Would order ingredients for: {recipe}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"loop_ingredients (dry-run): {recipe}",
                target_found=True
            )

        print("\n" + "=" * 60)
        print(f"🛒 ORDERING INGREDIENTS FOR: {recipe.upper()}")
        print("=" * 60)

        # Step 1: Use GPT to generate ingredient list
        if not self._openai_client:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="loop_ingredients",
                target_found=False,
                error="OpenAI client not available for ingredient generation"
            )

        try:
            response = self._openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{
                    "role": "user",
                    "content": f"""List the main ingredients needed to make {recipe}.
Return ONLY a JSON array of ingredient names, nothing else.
Keep it simple - just the basic ingredients (5-8 items max).
Example: ["pasta", "butter", "garlic", "parmesan", "salt", "pepper"]

Recipe: {recipe}"""
                }],
                max_tokens=200
            )

            import json
            ingredients_text = response.choices[0].message.content.strip()
            # Clean up response - remove markdown code blocks if present
            if "```" in ingredients_text:
                ingredients_text = ingredients_text.split("```")[1]
                if ingredients_text.startswith("json"):
                    ingredients_text = ingredients_text[4:]
            ingredients = json.loads(ingredients_text)

            print(f"   📝 Ingredients: {', '.join(ingredients)}")

        except Exception as e:
            print(f"   ❌ Failed to generate ingredients: {e}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="loop_ingredients",
                target_found=False,
                error=f"Failed to generate ingredient list: {e}"
            )

        # Step 2: Loop through each ingredient
        added_count = 0

        for i, ingredient in enumerate(ingredients):
            print(f"\n   [{i+1}/{len(ingredients)}] Adding: {ingredient}")

            try:
                # Click on search bar
                search_result = self.grounder.ground(
                    "search input field with placeholder text, search bar at top",
                    f"Click search bar to type {ingredient}"
                )

                if not search_result.success or not search_result.element:
                    print(f"      ⚠️ Could not find search bar, skipping {ingredient}")
                    continue

                x, y = search_result.element.center

                # Sanity check - Blinkit search bar should be around y=150-300, not URL bar (y<100) or lower elements (y>400)
                if y < 100 or y > 400:
                    print(f"      ⚠️ Found wrong element (y={y}), skipping {ingredient}")
                    continue

                # Click to focus search bar
                pyautogui.click(x, y)
                time.sleep(0.2)

                # Select all text in search bar with Cmd+A, then delete
                pyautogui.hotkey('command', 'a')
                time.sleep(0.1)
                pyautogui.press('backspace')
                time.sleep(0.1)

                # Type ingredient
                pyautogui.write(ingredient, interval=0.02)
                pyautogui.press('enter')
                time.sleep(1.5)

                # Click Add button
                add_result = self.grounder.ground(
                    "green Add button, ADD button",
                    f"Add {ingredient} to cart"
                )
                if add_result.success and add_result.element:
                    pyautogui.click(add_result.element.center[0], add_result.element.center[1])
                    added_count += 1
                    print(f"      ✅ Added {ingredient}")
                else:
                    print(f"      ⚠️ Could not find Add button for {ingredient}")

                time.sleep(0.5)

            except Exception as e:
                print(f"      ❌ Error adding {ingredient}: {e}")
                continue

        print(f"\n   🛒 Added {added_count}/{len(ingredients)} ingredients to cart")

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS if added_count > 0 else StepStatus.FAILED,
            action_taken=f"loop_ingredients: {added_count}/{len(ingredients)} added",
            target_found=True,
            error=None if added_count > 0 else "Could not add any ingredients"
        )

    def _check_if_form_opened(self) -> bool:
        """Use GPT-4o to check if an application form or modal has opened."""
        if not self._openai_client:
            return True  # Assume success if no AI available
        
        img_base64 = self._capture_screen_base64()
        
        prompt = """Look at this screenshot and determine if a job application form or modal dialog has opened.

Signs of an application form:
- A modal/popup overlay on the page
- Form fields (text inputs, dropdowns, checkboxes)
- "Next", "Submit", "Apply" buttons
- Resume upload section
- Progress indicator (Step 1 of 3, etc.)
- Close/X button in corner of modal

Return JSON:
{
    "form_opened": true/false,
    "form_type": "application_form|modal|popup|none",
    "confidence": 0.0-1.0,
    "reason": "brief explanation"
}"""

        try:
            gpt_tracker.log_call("_verify_form_opened", "gpt-4o-mini", "Verify form modal opened")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}",
                                    "detail": "low"
                                }
                            }
                        ]
                    }
                ],
                response_format={"type": "json_object"},
                max_tokens=200,
                timeout=15
            )
            
            result = json.loads(response.choices[0].message.content)
            return result.get("form_opened", False) and result.get("confidence", 0) > 0.6
            
        except Exception as e:
            print(f"   ⚠️ Form check failed: {e}")
            return True  # Assume success on error

    def _execute_dynamic_form_loop(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Dynamically loop through a multi-page form (like LinkedIn Easy Apply).

        Uses a 4-phase approach:
        1. SCAN: Click Next through all pages, collecting empty questions
        2. VOICE: Make ONE voice call with ALL collected questions
        3. BACKTRACK: Click Back until reaching first page
        4. FILL: Fill each page with collected answers, then Submit

        The step.value can specify the voice workflow to call (default: livekit_voice_agent)
        """
        if dry_run:
            print(f"   🔄 Would dynamically loop through form pages")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="dynamic_form_loop (dry-run)",
                target_found=True
            )

        voice_workflow = step.value or "livekit_voice_agent"
        max_pages = 10  # Safety limit
        max_scroll_attempts = 30  # High limit - keep scrolling until button found
        all_questions = []  # Collect ALL questions across ALL pages
        all_collected_answers = {}
        dummy_filled_fields = []  # Track fields filled with dummy values during scan phase

        print("\n" + "="*60)
        print("🔄 DYNAMIC FORM LOOP (4-Phase)")
        print("="*60)

        # First, verify we're actually on a form modal
        print("\n   🔍 Verifying application form is open...")
        time.sleep(2)  # Wait for modal to fully load

        screenshot = self._sct.grab(self._sct.monitors[0])
        initial_analysis = self._analyze_form_page_gpt4o(screenshot, variables)

        # Check if we're on a form (should have Next, Submit, or form fields)
        is_on_form = (
            initial_analysis.get('screen_type') in ('resume_upload', 'contact_info', 'questions', 'review') or
            initial_analysis.get('has_next') or
            initial_analysis.get('has_submit') or
            initial_analysis.get('has_questions')
        )

        if not is_on_form:
            print("   ❌ Application form not detected! Easy Apply may not have opened.")
            print(f"   Screen type detected: {initial_analysis.get('screen_type', 'unknown')}")
            print("   Attempting to find and click Easy Apply button again...")

            # Try to find and click Easy Apply again
            for retry in range(3):
                print(f"\n   🔄 Retry {retry + 1}/3: Looking for Easy Apply button...")

                result = self.grounder.ground(
                    "Easy Apply button in the job details area, the teal/green Easy Apply button next to Save",
                    "Click Easy Apply to start application"
                )

                if result.success and result.element:
                    x, y = result.element.center
                    print(f"   🖱️ Clicking Easy Apply at ({x}, {y})")
                    pyautogui.click(x, y)
                    time.sleep(3)

                    screenshot = self._sct.grab(self._sct.monitors[0])
                    check = self._analyze_form_page_gpt4o(screenshot, variables)

                    if check.get('has_next') or check.get('has_submit') or check.get('screen_type') in ('resume_upload', 'contact_info', 'questions'):
                        print("   ✅ Application form now open!")
                        initial_analysis = check
                        is_on_form = True
                        break
                else:
                    print(f"   ⚠️ Could not find Easy Apply button")

            if not is_on_form:
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.FAILED,
                    action_taken="dynamic_form_loop",
                    target_found=False,
                    error="Could not open application form - Easy Apply button not clicked successfully"
                )

        # ========== PHASE 1: SCAN ALL PAGES ==========
        print("\n" + "="*60)
        print("🔍 PHASE 1: SCANNING ALL PAGES")
        print("="*60)

        pages_scanned = 0
        for page_num in range(1, max_pages + 1):
            pages_scanned = page_num

            # Capture and analyze current screen
            if page_num > 1:
                time.sleep(1.0)  # Reduced from 1.5s
                screenshot = self._sct.grab(self._sct.monitors[0])
                analysis = self._analyze_form_page_gpt4o(screenshot, variables)
            else:
                analysis = initial_analysis

            screen_type = analysis.get('screen_type', 'unknown')
            print(f"\n   📄 Page {page_num}: {screen_type}")

            # Collect empty questions from this page
            if analysis.get('has_questions') and analysis.get('questions'):
                questions = analysis['questions']
                empty_qs = [q for q in questions if not q.get('current_value')]
                if empty_qs:
                    all_questions.extend(empty_qs)
                    print(f"   📝 Found {len(empty_qs)} empty questions")
                    for q in empty_qs:
                        print(f"      - {q.get('label', 'Unknown')}")
                else:
                    print(f"   ✅ All {len(questions)} fields pre-filled")

            # Stop at Review/Submit page
            if analysis.get('has_review') or analysis.get('has_submit'):
                print(f"\n   🏁 Reached review/submit page - stopping scan")
                break

            # Scroll to find navigation buttons if not visible
            analysis = self._scroll_until_nav_button(analysis, variables, context="Phase 1")

            # Click Next to continue scanning
            if analysis.get('has_next'):
                print(f"   ➡️ Clicking Next to continue scan...")
                next_result = self.grounder.ground(
                    "Next button, Continue button",
                    "Click Next to scan next page"
                )
                if next_result.success and next_result.element:
                    x, y = next_result.element.center
                    pyautogui.click(x, y)
                    time.sleep(1.0)  # Reduced from 1.5s - wait for page transition

                    # Check if page actually changed (detect blocked Next)
                    new_screenshot = self._sct.grab(self._sct.monitors[0])
                    new_analysis = self._analyze_form_page_gpt4o(new_screenshot, variables)

                    # Compare - if same screen type and same questions, Next was blocked
                    old_questions = set(q.get('label', '').lower() for q in analysis.get('questions', []))
                    new_questions = set(q.get('label', '').lower() for q in new_analysis.get('questions', []))

                    page_changed = (
                        new_analysis.get('screen_type') != analysis.get('screen_type') or
                        new_questions != old_questions or
                        new_analysis.get('has_review') or
                        new_analysis.get('has_submit')
                    )

                    if not page_changed:
                        print("   ⚠️ Next button blocked - required fields may be empty")
                        # Trigger GPT-4o dummy fill recovery
                        max_recovery_attempts = 3
                        for recovery_attempt in range(max_recovery_attempts):
                            print(f"\n   🔄 Recovery attempt {recovery_attempt + 1}/{max_recovery_attempts}")

                            if self._handle_blocked_next_with_dummy_fill(analysis, dummy_filled_fields):
                                # Successfully filled dummy values, try Next again
                                time.sleep(0.5)
                                print("   ➡️ Retrying Next after dummy fill...")
                                pyautogui.click(x, y)  # Click Next again
                                time.sleep(1.5)

                                # Check if we advanced now
                                retry_screenshot = self._sct.grab(self._sct.monitors[0])
                                retry_analysis = self._analyze_form_page_gpt4o(retry_screenshot, variables)

                                retry_questions = set(q.get('label', '').lower() for q in retry_analysis.get('questions', []))
                                advanced = (
                                    retry_analysis.get('screen_type') != analysis.get('screen_type') or
                                    retry_questions != old_questions or
                                    retry_analysis.get('has_review') or
                                    retry_analysis.get('has_submit')
                                )

                                if advanced:
                                    print("   ✅ Successfully advanced after dummy fill!")
                                    # Update analysis for next iteration
                                    analysis = retry_analysis
                                    break
                                else:
                                    print("   ⚠️ Still blocked, trying again...")
                            else:
                                print("   ❌ Dummy fill recovery failed")
                                break
                        else:
                            print("   ❌ Could not proceed after max recovery attempts")
                            break
                else:
                    print("   ⚠️ Could not find Next button")
                    break
            elif analysis.get('has_review') or analysis.get('has_submit'):
                print(f"\n   🏁 Found review/submit button after scrolling - stopping scan")
                break

        print(f"\n   📊 Scan complete: {pages_scanned} pages, {len(all_questions)} questions found")

        # Add dummy-filled fields to the questions list (so voice agent asks for real answers)
        if dummy_filled_fields:
            print(f"   📝 Adding {len(dummy_filled_fields)} dummy-filled field(s) to question list")
            for df in dummy_filled_fields:
                # Add to all_questions if not already present
                all_questions.append({
                    "label": df["label"],
                    "field_type": df["field_type"],
                    "required": True,
                    "current_value": None,  # Mark as needing real value
                    "was_dummy_filled": True
                })
                print(f"      + {df['label']} (was filled with dummy: '{df['dummy_value']}')")

        # Dedup questions by label (keep first occurrence)
        seen_labels = set()
        unique_questions = []
        for q in all_questions:
            label = q.get('label', '').lower().strip()
            if label and label not in seen_labels:
                seen_labels.add(label)
                unique_questions.append(q)

        if len(unique_questions) < len(all_questions):
            print(f"   🔄 Deduped: {len(all_questions)} → {len(unique_questions)} unique questions")
        all_questions = unique_questions

        # ========== PHASE 2: ONE VOICE CALL ==========
        if all_questions:
            print("\n" + "="*60)
            print(f"🎤 PHASE 2: VOICE CALL ({len(all_questions)} questions)")
            print("="*60)

            # Create a session in SharedStateManager for voice agent
            try:
                from voice_agent.shared_state import get_shared_state_manager
                import uuid

                voice_shared_state = get_shared_state_manager()
                session_id = f"voice_{uuid.uuid4().hex[:8]}"

                # Convert questions to the format expected by voice agent
                voice_questions = [
                    {
                        "name": q.get("label", "").lower().replace(" ", "_"),
                        "field_name": q.get("label", "").lower().replace(" ", "_"),
                        "description": q.get("label", ""),
                        "field_type": q.get("field_type", "text"),
                        "required": q.get("required", True)
                    }
                    for q in all_questions
                ]

                voice_shared_state.create_session(
                    session_id=session_id,
                    questions=voice_questions,
                    job_title=variables.get("job_title") or variables.get("job_role", ""),
                    company_name=variables.get("company_name", "")
                )
                print(f"   📋 Created voice session: {session_id}")
                print(f"   📋 Questions for voice agent:")
                for q in voice_questions:
                    print(f"      - {q['description']}")
            except Exception as e:
                print(f"   ⚠️ Could not create voice session: {e}")

            # Store questions in workflow state
            if self._workflow_state_manager and self._current_workflow_state:
                self._workflow_state_manager.set_variable(
                    self._current_workflow_state.workflow_id,
                    "form_questions",
                    json.dumps(all_questions)
                )

            variables["__form_questions__"] = json.dumps(all_questions)
            variables["__form_has_questions__"] = "true"

            # Call the LiveKit voice workflow
            call_step = WorkflowStep(
                step_number=step.step_number,
                intent="Call voice agent to collect all answers",
                action_type=ActionType.CALL_WORKFLOW,
                value=voice_workflow
            )
            call_result = self._execute_call_workflow(call_step, variables, dry_run=False)

            if call_result.status == StepStatus.SUCCESS:
                # Get collected answers from SharedStateManager
                try:
                    from voice_agent.shared_state import get_shared_state_manager, SessionStatus
                    voice_shared_state = get_shared_state_manager()
                    active_session = voice_shared_state.get_active_session()

                    if active_session and active_session.collected_responses:
                        all_collected_answers = active_session.collected_responses
                        variables.update(all_collected_answers)
                        print(f"\n   ✅ Collected {len(all_collected_answers)} answers from voice agent:")
                        for field, value in all_collected_answers.items():
                            print(f"      - {field}: {value}")
                except Exception as e:
                    print(f"   ⚠️ Error reading voice answers: {e}")

            # Close the LiveKit tab and return to LinkedIn tab
            print("\n   🔙 Switching back to LinkedIn tab...")
            time.sleep(0.5)
            pyautogui.hotkey('command', 'w')  # Close current tab (LiveKit)
            time.sleep(1.5)  # Wait for tab to close and focus to shift
        else:
            print("\n" + "="*60)
            print("✅ PHASE 2: SKIPPED (No questions to collect)")
            print("="*60)

        # ========== PHASE 3: BACKTRACK TO FIRST PAGE ==========
        print("\n" + "="*60)
        print("⬅️ PHASE 3: BACKTRACKING TO FIRST PAGE")
        print("="*60)

        backtrack_count = 0
        max_backtracks = 15  # Safety limit

        while backtrack_count < max_backtracks:
            time.sleep(1.0)

            # Check if Back button exists
            back_result = self.grounder.ground(
                "Back button in the form modal, Back text button",
                "Check for Back button"
            )

            if not back_result.success or not back_result.element:
                print(f"   🏠 Reached first page (no Back button found)")
                break

            # Click Back
            x, y = back_result.element.center
            pyautogui.click(x, y)
            backtrack_count += 1
            print(f"   ⬅️ Clicked Back ({backtrack_count})")

        print(f"   📊 Backtracked {backtrack_count} pages")

        # ========== PHASE 4: FILL AND SUBMIT ==========
        print("\n" + "="*60)
        print("📝 PHASE 4: FILLING FORMS AND SUBMITTING")
        print("="*60)

        time.sleep(1.0)  # Reduced from 1.5s - wait for page to stabilize

        for page_num in range(1, max_pages + 1):
            # Capture and analyze current screen
            screenshot = self._sct.grab(self._sct.monitors[0])
            analysis = self._analyze_form_page_gpt4o(screenshot, variables)

            screen_type = analysis.get('screen_type', 'unknown')
            print(f"\n   📄 Page {page_num}: {screen_type}")

            # Fill empty fields AND dummy-filled fields on this page
            if analysis.get('has_questions') and analysis.get('questions'):
                questions = analysis['questions']
                empty_qs = [q for q in questions if not q.get('current_value')]

                # Also identify fields that were dummy-filled during scan phase
                dummy_labels = set(df['label'].lower() for df in dummy_filled_fields)
                dummy_qs = [q for q in questions
                           if q.get('current_value') and q.get('label', '').lower() in dummy_labels]

                # Combine empty and dummy-filled fields
                fields_to_fill = empty_qs + dummy_qs
                if fields_to_fill and all_collected_answers:
                    if dummy_qs:
                        print(f"   📝 Filling {len(empty_qs)} empty + {len(dummy_qs)} dummy-filled fields...")
                    else:
                        print(f"   📝 Filling {len(empty_qs)} fields...")
                    self._fill_form_fields_on_page(fields_to_fill, all_collected_answers)

            # Scroll to find navigation buttons if not visible
            analysis = self._scroll_until_nav_button(analysis, variables, context="Phase 4")

            # Check for Review or Submit button
            if analysis.get('has_review') or analysis.get('has_submit'):
                # First, try to find a Review button (not Submit)
                review_result = self.grounder.ground(
                    "Review button, the blue Review button at the bottom",
                    "Click Review button"
                )

                if review_result.success and review_result.element:
                    # Found Review button - click it first
                    print("\n   📋 Clicking Review button...")
                    x, y = review_result.element.center
                    pyautogui.click(x, y)
                    time.sleep(1.5)  # Reduced from 2.0s

                    # Now on review page - ALWAYS scroll first to reveal Submit button
                    # The Submit button is at the BOTTOM of the form, never visible initially
                    print("   📜 Scrolling down on review page to find Submit button...")
                    screen_height = self._sct.monitors[0]['height']

                    for scroll_try in range(max_scroll_attempts):
                        pyautogui.scroll(-5)
                        time.sleep(0.3)

                        # Look for Submit application button
                        submit_result = self.grounder.ground(
                            "Submit application button - the BLUE button with text 'Submit application'. Must have the word 'Submit' in it. NOT the X button.",
                            "Click Submit application"
                        )

                        if submit_result.success and submit_result.element:
                            elem_text = (submit_result.element.text or "").lower()
                            x, y = submit_result.element.center

                            # STRICT validation: must contain "submit" AND be in bottom half
                            has_submit_text = "submit" in elem_text
                            is_bottom_half = y > screen_height * 0.5

                            if has_submit_text and is_bottom_half:
                                print(f"   🚀 Found Submit button: '{submit_result.element.text}' at y={y}")
                                pyautogui.click(x, y)
                                time.sleep(1.5)
                                print("   ✅ Application submitted!")
                                break
                            else:
                                if not has_submit_text:
                                    print(f"   ⚠️ Found '{elem_text}' - not Submit button, scrolling...")
                                else:
                                    print(f"   ⚠️ Submit at y={y} (top half) - scrolling more...")
                        else:
                            print(f"   📜 Scrolling more (attempt {scroll_try + 1})...")
                    else:
                        print("   ⚠️ Could not find Submit application button after scrolling")
                        self._gpt4o_recover_and_proceed(
                            context="On review page, looking for Submit button",
                            goal="Click the Submit application button to complete the application",
                            specific_issue="Could not find Submit application button after scrolling"
                        )
                else:
                    # No Review button - scroll to find Submit button at bottom
                    print("\n   📜 Scrolling to find Submit button...")
                    screen_height = self._sct.monitors[0]['height']

                    for scroll_try in range(max_scroll_attempts):
                        pyautogui.scroll(-5)
                        time.sleep(0.3)

                        submit_result = self.grounder.ground(
                            "Submit application button - the BLUE button with text 'Submit application'. Must have word 'Submit'. NOT the X button.",
                            "Click Submit application"
                        )

                        if submit_result.success and submit_result.element:
                            elem_text = (submit_result.element.text or "").lower()
                            x, y = submit_result.element.center

                            # STRICT validation: must contain "submit" AND be in bottom half
                            has_submit_text = "submit" in elem_text
                            is_bottom_half = y > screen_height * 0.5

                            if has_submit_text and is_bottom_half:
                                print(f"   🚀 Found Submit button: '{submit_result.element.text}' at y={y}")
                                pyautogui.click(x, y)
                                time.sleep(1.5)
                                print("   ✅ Application submitted!")
                                break
                            else:
                                if not has_submit_text:
                                    print(f"   ⚠️ Found '{elem_text}' - not Submit button, scrolling...")
                                else:
                                    print(f"   ⚠️ Submit at y={y} (top half) - scrolling more...")
                        else:
                            print(f"   📜 Scrolling more (attempt {scroll_try + 1})...")
                    else:
                        print("   ⚠️ Could not find Submit button after scrolling")
                        self._gpt4o_recover_and_proceed(
                            context="Looking for Submit button on form page",
                            goal="Click Submit button to submit the application",
                            specific_issue="Could not find Submit button after scrolling"
                        )

                break

            # Click Next to continue
            elif analysis.get('has_next'):
                print(f"   ➡️ Clicking Next...")
                next_result = self.grounder.ground(
                    "Next button, Continue button",
                    "Click Next to proceed"
                )
                if next_result.success and next_result.element:
                    x, y = next_result.element.center
                    pyautogui.click(x, y)
                    time.sleep(1.0)  # Reduced from 1.5s
                else:
                    # Button detected but not found by grounder - try scrolling
                    print("   📜 Scrolling to find Next button...")
                    for scroll_try in range(max_scroll_attempts):
                        pyautogui.scroll(-5)  # Increased from -3
                        time.sleep(0.3)  # Reduced from 1.0s
                        next_result = self.grounder.ground(
                            "Next button, Continue button",
                            "Click Next"
                        )
                        if next_result.success and next_result.element:
                            x, y = next_result.element.center
                            pyautogui.click(x, y)
                            time.sleep(1.0)  # Reduced from 1.5s
                            break
                    else:
                        print("   ⚠️ Could not find Next button after scrolling")
                        # Try GPT-4o recovery
                        recovery = self._gpt4o_recover_and_proceed(
                            context="On form page, looking for Next button",
                            goal="Click Next button to proceed to next page",
                            specific_issue="Could not find Next button after scrolling"
                        )
                        if not recovery or not recovery.get('can_proceed'):
                            break
            else:
                print("   ℹ️ No navigation buttons found after scrolling")
                # Try GPT-4o recovery for general navigation issues
                recovery = self._gpt4o_recover_and_proceed(
                    context="On form page, no navigation buttons visible",
                    goal="Find and click appropriate navigation button (Next, Review, or Submit)",
                    specific_issue="No Next, Review, or Submit button detected by form analyzer"
                )
                if not recovery or not recovery.get('can_proceed'):
                    break

        print("\n" + "="*60)
        print(f"✅ Form loop completed - {len(all_collected_answers)} answers collected")
        print("="*60)

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"dynamic_form_loop: {pages_scanned} pages scanned, {len(all_collected_answers)} answers",
            target_found=True
        )

    def _scroll_until_nav_button(
        self,
        analysis: Dict[str, Any],
        variables: Dict[str, str],
        max_attempts: int = 5,
        context: str = ""
    ) -> Dict[str, Any]:
        """
        Scroll down until a navigation button (Next, Review, Submit) is found.
        Uses visual grounder (gpt-4o-mini) for button detection instead of full GPT-4o analysis.

        Args:
            analysis: Current GPT-4o analysis of the page
            variables: Workflow variables
            max_attempts: Maximum scroll attempts
            context: Context string for logging (e.g., "Phase 1", "Phase 4")

        Returns:
            Updated analysis dict with navigation buttons detected
        """
        # If already has navigation buttons, return as-is
        if analysis.get('has_next') or analysis.get('has_review') or analysis.get('has_submit'):
            return analysis

        scroll_attempt = 0
        while scroll_attempt < max_attempts:
            scroll_attempt += 1
            print(f"   📜 Scrolling to find navigation buttons (attempt {scroll_attempt})...")
            pyautogui.scroll(-5)  # Increased from -3 for faster scrolling
            time.sleep(0.3)  # Reduced from 1.0s for faster iteration

            # Use visual grounder (gpt-4o-mini) to check for buttons - much cheaper than GPT-4o
            next_result = self.grounder.ground(
                "Next button, Continue button, Review button, Submit button, Submit application button",
                "Find navigation button"
            )

            if next_result.success and next_result.element:
                button_text = next_result.element.text.lower() if next_result.element.text else ""
                # Update analysis based on what button was found
                if 'submit' in button_text:
                    analysis['has_submit'] = True
                    analysis['submit_button_text'] = next_result.element.text
                elif 'review' in button_text:
                    analysis['has_review'] = True
                    analysis['review_button_text'] = next_result.element.text
                else:
                    analysis['has_next'] = True
                    analysis['next_button_text'] = next_result.element.text
                break

        if scroll_attempt >= max_attempts:
            print(f"   ⚠️ Max scroll attempts reached{' in ' + context if context else ''}, no navigation buttons found")

        return analysis

    def _analyze_form_page_gpt4o(
        self,
        screenshot,
        variables: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        Use GPT-4o vision to analyze a form page and detect:
        - Questions/form fields
        - Next button
        - Submit/Review button
        - Screen type (resume upload, questions, review, etc.)
        """
        if not self._openai_client:
            return {"screen_type": "unknown", "has_questions": False, "questions": [], "has_next": False, "has_review": False, "has_submit": False, "has_back": False}
        
        # Convert screenshot to base64
        from PIL import Image
        import io
        import base64
        
        if hasattr(screenshot, 'bgra'):
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
        elif isinstance(screenshot, Image.Image):
            img = screenshot
        else:
            img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        
        # Resize for API
        max_size = 1536
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        buffer = io.BytesIO()
        img.convert('RGB').save(buffer, format='JPEG', quality=85)
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        
        job_title = variables.get("job_title") or variables.get("job_role", "")
        company_name = variables.get("company_name", "")

        prompt = f"""Analyze this job application form screenshot.

Context: User is applying for {job_title or 'a job'} at {company_name or 'a company'}.

SCREEN TYPE DEFINITIONS:
- "contact_info": Page showing name, email, phone fields that are ALREADY FILLED with user's profile data
- "resume_upload": Page for uploading resume/CV file
- "questions": Page with EMPTY text fields, dropdowns, radio buttons, or checkboxes requiring user input
- "review": Final review page before submission
- "confirmation": Success/thank you page after submission

FIELD TYPE DEFINITIONS:
- "text": Single-line text input field
- "textarea": Multi-line text area
- "select": Dropdown menu with options
- "radio": Radio buttons (circular buttons where only one can be selected, like Yes/No questions)
- "checkbox": Checkboxes (square boxes that can be checked/unchecked)

Identify:
1. Screen type based on definitions above
2. Are there EMPTY form fields that need answers? (NOT pre-filled fields)
3. For each field, note the label, type (use field type definitions above), and CURRENT VALUE if any
4. For radio buttons: if neither option is selected, current_value is null. The field_type MUST be "radio"
5. Is there a "Next" or "Continue" button?
6. Is there a "Review" button? (blue button that says "Review" - leads to review page before final submit)
7. Is there a "Submit application" or "Submit" button? (final submit button)
8. Is there a "Back" button for navigation to previous page?

Return JSON:
{{
    "screen_type": "contact_info|resume_upload|questions|review|confirmation|other",
    "has_questions": true/false,
    "questions": [
        {{"label": "Field label", "field_type": "text|textarea|select|radio|checkbox", "required": true/false, "current_value": "existing value or null if empty"}}
    ],
    "has_next": true/false,
    "has_review": true/false,
    "has_submit": true/false,
    "has_back": true/false,
    "next_button_text": "text on Next button if visible",
    "review_button_text": "text on Review button if visible",
    "submit_button_text": "text on Submit button if visible"
}}

IMPORTANT RULES:
- Set screen_type to "contact_info" if fields like email/phone are PRE-FILLED from profile
- Set has_questions to TRUE only if there are EMPTY required fields
- Include current_value for each field (null if empty, actual value if pre-filled)
- If all fields are pre-filled, set has_questions to FALSE"""

        try:
            gpt_tracker.log_call("_analyze_form_page_gpt4o", "gpt-4o", "Analyze form page structure")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                response_format={"type": "json_object"},
                max_tokens=1000,
                timeout=30
            )
            
            content = response.choices[0].message.content
            if content is None:
                print(f"   ⚠️ GPT-4o returned empty content")
                return {"screen_type": "unknown", "has_questions": False, "questions": [], "has_next": False, "has_review": False, "has_submit": False, "has_back": False}
            
            result = json.loads(content)
            return result
            
        except Exception as e:
            print(f"   ⚠️ GPT-4o analysis failed: {e}")
            return {"screen_type": "unknown", "has_questions": False, "questions": [], "has_next": False, "has_review": False, "has_submit": False, "has_back": False}
    
    def _fill_form_fields_on_page(
        self,
        questions: List[Dict],
        variables: Dict[str, str]
    ) -> int:
        """Fill form fields on the current page using visual grounding and GPT-4o matching."""
        filled = 0

        # Text-to-number mapping for numeric fields
        text_to_number = {
            "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
            "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
            "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
            "eighteen": "18", "nineteen": "19", "twenty": "20"
        }

        # Use GPT-4o to match answers to questions
        matched_answers = self._match_answers_to_questions_gpt4o(questions, variables)

        # Separate text fields from radio/checkbox/select for sequential filling
        text_questions = []
        other_questions = []
        for q in questions:
            field_type = q.get("field_type", "text")
            if field_type in ("radio", "checkbox", "select"):
                other_questions.append(q)
            else:
                text_questions.append(q)

        # Fill text fields by finding labels and clicking 20px below
        if text_questions:
            print(f"   📝 Filling {len(text_questions)} text field(s)...")

            for i, q in enumerate(text_questions):
                label = q.get("label", "")
                answer = matched_answers.get(label)

                if not answer or answer in ("__PENDING_EXTRACTION__", "NOT_FOUND", "null", "None"):
                    print(f"   ⚠️ No answer for: {label[:40]}...")
                    continue

                # Normalize the answer
                answer = self._normalize_answer_for_field(label, answer, q.get("field_type", "text"), text_to_number)

                # Find the label text and click 20px below it (where input field is)
                label_result = self.grounder.ground(
                    f"the text '{label[:60]}' - find this question label on the form",
                    f"Find label: {label[:30]}"
                )

                clicked = False
                if label_result.success and label_result.element:
                    x, y = label_result.element.center
                    # Click 20px below the label (inside the input field)
                    pyautogui.click(x, y + 20)
                    time.sleep(0.3)
                    clicked = True
                    print(f"   🎯 Found label at ({x}, {y}), clicking ({x}, {y + 20})")

                if not clicked:
                    print(f"   ⚠️ Could not find field for: {label[:40]}...")
                    continue

                # Clear existing text and type new value
                # Triple-click to select all text in the field
                pyautogui.click(clicks=3, interval=0.05)
                time.sleep(0.15)
                # Type the answer (will replace selected text)
                pyautogui.typewrite(str(answer), interval=0.02)
                print(f"   ✅ Filled: {label[:40]}... = {answer}")
                filled += 1
                time.sleep(0.2)

        # Fill radio/checkbox/select fields (these need specific targeting)
        for q in other_questions:
            label = q.get("label", "")
            field_type = q.get("field_type", "text")
            current_value = q.get("current_value")

            answer = matched_answers.get(label)

            if not answer or answer in ("__PENDING_EXTRACTION__", "NOT_FOUND", "null", "None"):
                print(f"   ⚠️ No answer found for: {label[:40]}...")
                continue

            # Normalize the answer
            answer = self._normalize_answer_for_field(label, answer, field_type, text_to_number)

            # Skip if current value already matches
            if current_value and current_value.lower().strip() == answer.lower().strip():
                print(f"   ✓ Already set: {label[:30]}... = {answer}")
                filled += 1
                continue

            try:
                if field_type in ("radio", "checkbox"):
                    self._fill_radio_or_checkbox(label, answer)
                    filled += 1
                elif field_type == "select":
                    self._fill_dropdown(label, answer)
                    filled += 1

                time.sleep(0.3)

            except Exception as e:
                print(f"   ⚠️ Error filling {label[:30]}: {e}")
                # Try GPT-4o error recovery
                self._try_gpt4o_error_recovery(label, answer, field_type)

        # After filling, check for validation errors
        self._check_and_fix_validation_errors(questions, matched_answers)

        return filled

    def _match_answers_to_questions_gpt4o(
        self,
        questions: List[Dict],
        variables: Dict[str, str]
    ) -> Dict[str, str]:
        """Use GPT-4o to match collected answers to form questions."""
        if not self._openai_client or not questions or not variables:
            # Fallback to simple matching
            return self._simple_match_answers(questions, variables)

        # Filter out system variables
        user_answers = {k: v for k, v in variables.items()
                       if not k.startswith("__") and v not in ("__PENDING_EXTRACTION__", "NOT_FOUND")}

        if not user_answers:
            return {}

        question_labels = [q.get("label", "") for q in questions]

        prompt = f"""Match the collected answers to the form questions. Each answer should match exactly one question.

FORM QUESTIONS:
{json.dumps(question_labels, indent=2)}

COLLECTED ANSWERS:
{json.dumps(user_answers, indent=2)}

Return a JSON object mapping each question label to its matched answer value.
For questions about years/numbers, match to numeric answers.
For Yes/No questions, match to Yes/No answers.
If no match found for a question, use null.

Example output:
{{
    "How many years of experience do you have?": "5",
    "Have you completed a Bachelor's Degree?": "Yes"
}}"""

        try:
            gpt_tracker.log_call("_match_answers_to_questions_gpt4o", "gpt-4o", f"Match {len(questions)} questions to answers")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=500,
                timeout=15
            )
            content = response.choices[0].message.content
            if content:
                result = json.loads(content)
                print(f"   🧠 GPT-4o matched {len([v for v in result.values() if v])} answers to questions")
                return result
        except Exception as e:
            print(f"   ⚠️ GPT-4o matching failed: {e}")

        # Fallback to simple matching
        return self._simple_match_answers(questions, variables)

    def _simple_match_answers(
        self,
        questions: List[Dict],
        variables: Dict[str, str]
    ) -> Dict[str, str]:
        """Simple keyword-based matching as fallback."""
        matched = {}
        used_answers = set()

        for q in questions:
            label = q.get("label", "").lower()
            best_match = None
            best_score = 0

            for var_name, var_value in variables.items():
                if var_name in used_answers:
                    continue
                if var_name.startswith("__"):
                    continue

                var_words = set(var_name.lower().replace("_", " ").replace("'", "").split())
                label_words = set(label.replace("?", "").replace(":", "").replace("'", "").split())

                # Calculate word overlap
                common_words = var_words & label_words
                # Remove common stop words
                stop_words = {"the", "a", "an", "do", "you", "have", "of", "to", "is", "are", "been", "has", "what", "how", "many", "your", "following", "level", "completed"}
                common_words -= stop_words

                score = len(common_words)
                if score > best_score:
                    best_score = score
                    best_match = (var_name, var_value)

            if best_match and best_score >= 1:
                matched[q.get("label", "")] = best_match[1]
                used_answers.add(best_match[0])

        return matched

    def _normalize_answer_for_field(
        self,
        label: str,
        answer: str,
        field_type: str,
        text_to_number: Dict[str, str]
    ) -> str:
        """Normalize an answer based on the field type and question context."""

        # Check if this is a numeric question
        numeric_keywords = ["how many", "years", "number", "count", "quantity", "age", "salary", "amount",
                          "compensation", "ctc", "notice period", "days", "months", "experience"]
        is_numeric_question = any(kw in label.lower() for kw in numeric_keywords)

        # Simple text-to-number conversion first
        answer_lower = answer.lower().strip()
        if answer_lower in text_to_number:
            result = text_to_number[answer_lower]
            print(f"   🔢 Converting '{answer}' to '{result}'")
            return result

        # Handle Indian number system (lakhs, crores)
        if "lakh" in answer_lower or "crore" in answer_lower:
            result = self._convert_indian_number(answer)
            if result:
                print(f"   🔢 Converting '{answer}' to '{result}'")
                return result

        # If it's a numeric question and answer contains non-numeric text, use GPT-4o
        if is_numeric_question and not answer.strip().isdigit():
            extracted = self._extract_numeric_value_gpt4o(label, answer)
            if extracted and extracted != answer:
                print(f"   🔢 Extracted '{extracted}' from '{answer}'")
                return extracted

        # For Yes/No questions, normalize to Yes/No
        if field_type == "radio":
            answer_lower = answer.lower().strip()
            if answer_lower in ("yes", "yeah", "yep", "correct", "true", "affirmative"):
                return "Yes"
            elif answer_lower in ("no", "nope", "nah", "incorrect", "false", "negative"):
                return "No"

        return answer

    def _convert_indian_number(self, answer: str) -> Optional[str]:
        """Convert Indian number format (lakhs, crores) to numeric value."""
        import re
        answer_lower = answer.lower().strip()

        # Extract number and unit
        # Pattern: "10 lakhs", "1.5 crore", "10lakh", etc.
        match = re.search(r'(\d+(?:\.\d+)?)\s*(lakh|lac|crore|cr)', answer_lower)
        if match:
            num = float(match.group(1))
            unit = match.group(2)

            if unit in ("lakh", "lac"):
                result = int(num * 100000)
            elif unit in ("crore", "cr"):
                result = int(num * 10000000)
            else:
                return None

            return str(result)
        return None

    def _extract_numeric_value_gpt4o(self, question: str, answer: str) -> str:
        """Use GPT-4o to extract a numeric value from a verbose answer."""
        if not self._openai_client:
            # Try simple extraction
            import re
            numbers = re.findall(r'\d+', answer)
            if numbers:
                return numbers[0]
            return answer

        prompt = f"""Extract ONLY the numeric value from this answer. Return just the number, nothing else.

Question: {question}
Answer: {answer}

Examples:
- "Two years" → "2"
- "I have 5 years of experience" → "5"
- "About 3 years in databases" → "3"
- "2 years of experience in relational databases" → "2"
- "Five" → "5"
- "Around ten years" → "10"

Return JSON: {{"number": "extracted_number_as_string"}}
If no number found, return {{"number": "0"}}"""

        try:
            gpt_tracker.log_call("_extract_numeric_value_gpt4o", "gpt-4o-mini", f"Extract number from: {answer[:30]}...")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o-mini",  # Use mini for speed
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=50,
                timeout=10
            )
            content = response.choices[0].message.content
            if content:
                result = json.loads(content)
                return result.get("number", answer)
        except Exception as e:
            print(f"   ⚠️ Numeric extraction failed: {e}")
            # Fallback: try regex
            import re
            numbers = re.findall(r'\d+', answer)
            if numbers:
                return numbers[0]

        return answer

    def _fill_radio_or_checkbox(self, label: str, answer: str):
        """Fill a radio button or checkbox field."""
        # First try to find the specific option near the question
        target = f"'{answer}' radio button or '{answer}' option for the question about '{label[:40]}'"
        result = self.grounder.ground(target, f"Select {answer}")

        if result.success and result.element:
            x, y = result.element.center
            pyautogui.click(x, y)
            print(f"   ✅ Selected: {answer} for {label[:30]}...")
        else:
            # Try just clicking the answer text
            target = f"clickable '{answer}' text or '{answer}' button"
            result = self.grounder.ground(target, f"Click {answer}")
            if result.success and result.element:
                x, y = result.element.center
                pyautogui.click(x, y)
                print(f"   ✅ Selected: {answer} for {label[:30]}...")
            else:
                print(f"   ⚠️ Could not find option '{answer}' for {label[:30]}")
                raise Exception(f"Option not found: {answer}")

    def _fill_dropdown(self, label: str, answer: str):
        """Fill a dropdown/select field."""
        target = f"dropdown or select field for '{label[:40]}'"
        result = self.grounder.ground(target, f"Open dropdown")

        if result.success and result.element:
            x, y = result.element.center
            pyautogui.click(x, y)
            time.sleep(0.5)

            # Click on the option
            option_target = f"'{answer}' option in dropdown"
            option_result = self.grounder.ground(option_target, f"Select {answer}")
            if option_result.success and option_result.element:
                x, y = option_result.element.center
                pyautogui.click(x, y)
                print(f"   ✅ Selected: {answer} for {label[:30]}...")
            else:
                # Try typing the answer
                pyautogui.typewrite(answer, interval=0.05)
                pyautogui.press('enter')
                print(f"   ✅ Typed: {answer} for {label[:30]}...")
        else:
            print(f"   ⚠️ Could not find dropdown for {label[:30]}")
            raise Exception(f"Dropdown not found")

    def _fill_text_input(self, label: str, answer: str):
        """Fill a text input or textarea field."""
        target = f"input field or text box for '{label}'"
        result = self.grounder.ground(target, f"Fill: {label}")

        if result.success and result.element:
            x, y = result.element.center
            pyautogui.click(x, y)
            time.sleep(0.2)

            # Select all and type new value
            pyautogui.hotkey('command', 'a')
            time.sleep(0.1)
            pyautogui.typewrite(str(answer), interval=0.02)
            print(f"   ✅ Filled: {label[:30]}... = {answer}")
        else:
            # Try clicking near the label text
            label_target = f"text '{label}'"
            label_result = self.grounder.ground(label_target, f"Find: {label}")
            if label_result.success and label_result.element:
                x, y = label_result.element.center
                # Click below the label (where input usually is)
                pyautogui.click(x, y + 40)
                time.sleep(0.2)
                pyautogui.hotkey('command', 'a')
                time.sleep(0.1)
                pyautogui.typewrite(str(answer), interval=0.02)
                print(f"   ✅ Filled: {label[:50]}... = {answer}")
            else:
                print(f"   ⚠️ Could not find input for '{label}'")
                raise Exception(f"Input not found")

    def _try_gpt4o_error_recovery(self, label: str, answer: str, field_type: str):
        """Use GPT-4o to analyze the screen and recover from field-specific errors."""
        recovery_result = self._gpt4o_recover_and_proceed(
            context=f"Filling form field: {label}",
            goal=f"Enter '{answer}' into the {field_type} field",
            specific_issue=f"Could not fill the field with value '{answer}'"
        )

        if recovery_result and recovery_result.get("corrected_value"):
            corrected = recovery_result["corrected_value"]
            print(f"   🔧 GPT-4o suggests value: '{corrected}'")
            try:
                if field_type == "text":
                    self._fill_text_input(label, corrected)
                elif field_type in ("radio", "checkbox"):
                    self._fill_radio_or_checkbox(label, corrected)
            except:
                pass

    def _gpt4o_recover_and_proceed(
        self,
        context: str,
        goal: str,
        specific_issue: str = None
    ) -> Optional[Dict[str, Any]]:
        """
        General GPT-4o recovery mechanism.
        Analyzes the current screen and provides recovery steps for ANY failure.

        Args:
            context: What we were trying to do
            goal: What we want to achieve
            specific_issue: Optional specific error/issue encountered

        Returns:
            Dictionary with recovery actions or None
        """
        if not self._openai_client:
            return None

        print(f"\n   🤖 GPT-4o RECOVERY MODE")
        print(f"      Context: {context}")
        print(f"      Goal: {goal}")
        if specific_issue:
            print(f"      Issue: {specific_issue}")

        try:
            # Capture current screen
            screenshot = self._sct.grab(self._sct.monitors[0])
            from PIL import Image
            import io
            import base64

            if hasattr(screenshot, 'bgra'):
                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            else:
                img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

            # Resize for API
            max_size = 1280
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                img = img.resize((int(img.size[0] * ratio), int(img.size[1] * ratio)), Image.Resampling.LANCZOS)

            buffer = io.BytesIO()
            img.convert('RGB').save(buffer, format='JPEG', quality=85)
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode('utf-8')

            # Build workflow context from instance variables
            workflow_info = ""
            if hasattr(self, '_current_workflow_name') and self._current_workflow_name:
                workflow_info += f"\nWORKFLOW: {self._current_workflow_name}"
            if hasattr(self, '_current_workflow_description') and self._current_workflow_description:
                workflow_info += f"\nDESCRIPTION: {self._current_workflow_description}"
            if hasattr(self, '_current_variables') and self._current_variables:
                # Include key variables like job_role
                key_vars = {k: v for k, v in self._current_variables.items()
                           if k in ('job_role', 'job_title', 'company', 'job_portal_url') and v}
                if key_vars:
                    workflow_info += f"\nVARIABLES: {key_vars}"
            if hasattr(self, '_current_step_info') and self._current_step_info:
                workflow_info += f"\nCURRENT STEP: {self._current_step_info}"

            prompt = f"""You are a UI automation recovery assistant. Analyze this screenshot and help me recover from an issue.
{workflow_info}
IMMEDIATE CONTEXT: {context}
IMMEDIATE GOAL: {goal}
{f"ISSUE ENCOUNTERED: {specific_issue}" if specific_issue else ""}

Analyze the screenshot and provide:
1. What is currently visible on the screen?
2. Are there any error messages, validation errors, or popups?
3. What specific actions should I take to recover and proceed?

Return JSON:
{{
    "screen_state": "description of what's visible",
    "errors_visible": ["list of any error messages seen"],
    "current_blocker": "what's preventing progress",
    "recovery_actions": [
        {{
            "action": "click|type|scroll|press_key|wait",
            "target": "description of element to interact with",
            "value": "value to type or key to press (if applicable)",
            "reason": "why this action helps"
        }}
    ],
    "corrected_value": "if the issue is about a wrong value, provide the correct one",
    "can_proceed": true/false,
    "next_step_hint": "what should happen after recovery"
}}

IMPORTANT:
- Provide SPECIFIC, ACTIONABLE recovery steps
- For numeric fields, extract the actual number (e.g., "Two years" → "2")
- If there's a validation error, provide the corrected value
- If a button isn't found, suggest where to look or scroll
- Be concise but complete"""

            gpt_tracker.log_call("_gpt4o_recover_and_proceed", "gpt-4o", f"Recovery: {context[:30]}...")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"}}
                    ]
                }],
                response_format={"type": "json_object"},
                max_tokens=800,
                timeout=30
            )

            content = response.choices[0].message.content
            if content:
                result = json.loads(content)

                # Log the analysis
                print(f"      📊 Screen state: {result.get('screen_state', 'unknown')[:60]}...")
                if result.get('errors_visible'):
                    print(f"      ❌ Errors: {result['errors_visible']}")
                if result.get('current_blocker'):
                    print(f"      🚧 Blocker: {result['current_blocker']}")

                # Execute recovery actions
                if result.get('recovery_actions'):
                    print(f"      🔧 Executing {len(result['recovery_actions'])} recovery action(s)...")
                    for i, action in enumerate(result['recovery_actions']):
                        action_type = action.get('action', '')
                        target = action.get('target', '')
                        value = action.get('value', '')
                        reason = action.get('reason', '')

                        print(f"         [{i+1}] {action_type}: {target[:40]}... ({reason[:30]}...)")

                        try:
                            if action_type == "click":
                                click_result = self.grounder.ground(target, f"Recovery: {reason[:20]}")
                                if click_result.success and click_result.element:
                                    x, y = click_result.element.center
                                    pyautogui.click(x, y)
                                    time.sleep(0.5)
                                    print(f"            ✅ Clicked")

                            elif action_type == "type":
                                if value:
                                    pyautogui.hotkey('command', 'a')
                                    time.sleep(0.1)
                                    pyautogui.typewrite(str(value), interval=0.02)
                                    print(f"            ✅ Typed: {value}")

                            elif action_type == "scroll":
                                direction = -3 if "down" in target.lower() else 3
                                pyautogui.scroll(direction)
                                time.sleep(0.5)
                                print(f"            ✅ Scrolled")

                            elif action_type == "press_key":
                                if value:
                                    pyautogui.press(value.lower())
                                    time.sleep(0.3)
                                    print(f"            ✅ Pressed: {value}")

                            elif action_type == "wait":
                                wait_time = float(value) if value else 1.0
                                time.sleep(wait_time)
                                print(f"            ✅ Waited {wait_time}s")

                        except Exception as e:
                            print(f"            ⚠️ Action failed: {e}")

                if result.get('can_proceed'):
                    print(f"      ✅ Recovery complete - can proceed")
                else:
                    print(f"      ⚠️ May need manual intervention")

                return result

        except Exception as e:
            print(f"      ❌ Recovery failed: {e}")

        return None

    def _check_and_fix_validation_errors(self, questions: List[Dict], matched_answers: Dict[str, str]):
        """Check for validation errors on the page and attempt to fix them."""
        if not self._openai_client:
            return

        try:
            # Capture screen and check for errors
            screenshot = self._sct.grab(self._sct.monitors[0])
            from PIL import Image
            import io
            import base64

            if hasattr(screenshot, 'bgra'):
                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            else:
                img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

            max_size = 1024
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                img = img.resize((int(img.size[0] * ratio), int(img.size[1] * ratio)), Image.Resampling.LANCZOS)

            buffer = io.BytesIO()
            img.convert('RGB').save(buffer, format='JPEG', quality=80)
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode('utf-8')

            prompt = """Look at this form screenshot and identify any validation errors (usually in red text).

For each error, provide the ACTUAL VALUE to enter, not instructions.

Return JSON:
{
    "has_validation_errors": true/false,
    "errors": [
        {
            "field_label": "exact field label text",
            "error_message": "the validation error text",
            "current_wrong_value": "what's currently in the field",
            "correct_value": "THE ACTUAL VALUE TO TYPE (e.g., '2' not 'enter a number')"
        }
    ]
}

IMPORTANT:
- "correct_value" must be the ACTUAL value to enter, like "2" or "5", NOT instructions like "enter a number"
- For numeric fields, extract the number from verbose text (e.g., "Two years" → "2")
- If you can't determine the correct value, set correct_value to null

If no errors, return {"has_validation_errors": false, "errors": []}"""

            gpt_tracker.log_call("_check_and_fix_validation_errors", "gpt-4o", "Check for validation errors on form")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
                    ]
                }],
                response_format={"type": "json_object"},
                max_tokens=500,
                timeout=20
            )

            content = response.choices[0].message.content
            if content:
                result = json.loads(content)
                if result.get("has_validation_errors") and result.get("errors"):
                    print(f"   ⚠️ Found {len(result['errors'])} validation error(s)")
                    for err in result["errors"]:
                        field = err.get("field_label", "")
                        msg = err.get("error_message", "")
                        wrong_value = err.get("current_wrong_value", "")
                        correct_value = err.get("correct_value")
                        print(f"      - {field}: {msg}")
                        print(f"        Current: '{wrong_value}'")

                        # Only apply fix if we have an actual value (not null/None/instructions)
                        if correct_value and correct_value not in ("null", "None", None):
                            # Make sure it's not an instruction
                            if not any(word in correct_value.lower() for word in ["enter", "replace", "type", "input", "provide"]):
                                print(f"        Fixing with: '{correct_value}'")
                                # Find matching question and fill
                                for q in questions:
                                    if field.lower() in q.get("label", "").lower() or q.get("label", "").lower() in field.lower():
                                        self._fill_text_input(q.get("label", ""), correct_value)
                                        break
                            else:
                                # GPT returned instructions, try to extract number
                                import re
                                numbers = re.findall(r'\d+', wrong_value)
                                if numbers:
                                    print(f"        Extracting number: '{numbers[0]}'")
                                    for q in questions:
                                        if field.lower() in q.get("label", "").lower():
                                            self._fill_text_input(q.get("label", ""), numbers[0])
                                            break

        except Exception as e:
            print(f"   ⚠️ Validation check failed: {e}")

    def _handle_blocked_next_with_dummy_fill(
        self,
        analysis: Dict[str, Any],
        dummy_filled_fields: List[Dict[str, Any]]
    ) -> bool:
        """
        Handle blocked Next button by filling required fields with dummy values.

        When the Next button can't proceed due to required fields, this method:
        1. Uses GPT-4o to identify blocking required fields
        2. Fills them with appropriate dummy values
        3. Tracks which fields were dummy-filled for later replacement

        Args:
            analysis: Current GPT-4o analysis of the page
            dummy_filled_fields: List to track dummy-filled fields (modified in place)

        Returns:
            True if recovery was successful and can proceed, False otherwise
        """
        if not self._openai_client:
            print("   ⚠️ GPT-4o not available for dummy fill recovery")
            return False

        print("\n   🤖 GPT-4o DUMMY FILL RECOVERY")
        print("      Analyzing required fields blocking progress...")

        try:
            # Capture current screen
            screenshot = self._sct.grab(self._sct.monitors[0])
            from PIL import Image
            import io
            import base64

            if hasattr(screenshot, 'bgra'):
                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            else:
                img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

            # Resize for API
            max_size = 1280
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                img = img.resize((int(img.size[0] * ratio), int(img.size[1] * ratio)), Image.Resampling.LANCZOS)

            buffer = io.BytesIO()
            img.convert('RGB').save(buffer, format='JPEG', quality=85)
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode('utf-8')

            prompt = """You are analyzing a job application form where the "Next" button is blocked because of required fields.

Identify ALL required fields that are currently EMPTY and blocking progress. For each field, provide a reasonable DUMMY VALUE that will allow us to proceed (we'll replace it with real data later).

Return JSON:
{
    "blocking_fields": [
        {
            "label": "exact field label text",
            "field_type": "text|number|select|radio|checkbox|textarea",
            "dummy_value": "appropriate dummy value to enter",
            "reason": "why this value is appropriate"
        }
    ],
    "can_proceed_after_fill": true/false,
    "additional_notes": "any other observations"
}

DUMMY VALUE GUIDELINES:
- For "years of experience" type questions: use "1" or "2"
- For Yes/No questions: use "Yes"
- For salary/compensation: use a reasonable number like "100000"
- For text questions like "Why interested?": use "Interested in this opportunity"
- For select/dropdown: use the first reasonable option visible
- For phone numbers: use "5551234567"
- For dates: use current or recent date
- For URLs (portfolio/LinkedIn): use "https://linkedin.com/in/example"

Be specific and provide ACTUAL VALUES, not instructions."""

            gpt_tracker.log_call("_handle_blocked_next_with_dummy_fill", "gpt-4o", "Identify blocking fields for dummy fill")
            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"}}
                    ]
                }],
                response_format={"type": "json_object"},
                max_tokens=800,
                timeout=30
            )

            content = response.choices[0].message.content
            if not content:
                print("      ❌ No response from GPT-4o")
                return False

            result = json.loads(content)
            blocking_fields = result.get("blocking_fields", [])

            if not blocking_fields:
                print("      ℹ️ No blocking fields identified")
                return False

            print(f"      Found {len(blocking_fields)} blocking field(s)")

            # Fill each blocking field with dummy value
            filled_count = 0
            for field in blocking_fields:
                label = field.get("label", "")
                field_type = field.get("field_type", "text")
                dummy_value = field.get("dummy_value", "")

                if not label or not dummy_value:
                    continue

                print(f"      📝 Filling '{label}' with dummy: '{dummy_value}'")

                try:
                    if field_type in ("select", "dropdown"):
                        # For dropdowns, click and select
                        self._fill_dropdown_field(label, dummy_value)
                    elif field_type in ("radio", "checkbox"):
                        self._fill_radio_or_checkbox(label, dummy_value)
                    else:
                        # Text/number/textarea
                        self._fill_text_input(label, dummy_value)

                    # Track this dummy-filled field
                    dummy_filled_fields.append({
                        "label": label,
                        "field_type": field_type,
                        "dummy_value": dummy_value,
                        "page_context": analysis.get("screen_type", "unknown")
                    })
                    filled_count += 1
                    time.sleep(0.3)

                except Exception as e:
                    print(f"      ⚠️ Failed to fill '{label}': {e}")

            if filled_count > 0:
                print(f"      ✅ Filled {filled_count} field(s) with dummy values")
                return True
            else:
                print("      ❌ Could not fill any blocking fields")
                return False

        except Exception as e:
            print(f"      ❌ Dummy fill recovery failed: {e}")
            return False

    def _fill_dropdown_field(self, label: str, value: str):
        """Fill a dropdown/select field by clicking it and selecting an option."""
        # First, click on the dropdown to open it
        dropdown_result = self.grounder.ground(
            f"{label} dropdown, {label} select field, dropdown field labeled {label}",
            f"Click dropdown for {label}"
        )

        if dropdown_result.success and dropdown_result.element:
            x, y = dropdown_result.element.center
            pyautogui.click(x, y)
            time.sleep(0.5)

            # Now click on the option
            option_result = self.grounder.ground(
                f"{value} option, option containing {value}, menu item {value}",
                f"Select {value}"
            )

            if option_result.success and option_result.element:
                x, y = option_result.element.center
                pyautogui.click(x, y)
                time.sleep(0.3)
            else:
                # If can't find option, try typing it
                pyautogui.typewrite(value, interval=0.02)
                pyautogui.press('enter')
        else:
            # Fallback: try to find any field with the label and type
            self._fill_text_input(label, value)

    def _execute_smart_form_fill(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Intelligently handle form filling with conditional voice collection.

        This is the main action for job applications that:
        1. Analyzes the current screen for form fields
        2. If it's a file upload form → uploads resume
        3. If it has questions → triggers voice collection
        4. Fills detected fields with collected answers
        5. Looks for and clicks submit/apply button

        The step.value can be "analyze_only" to just detect without filling.
        """
        if dry_run:
            print(f"   🧠 Would smart-fill form")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="smart_form_fill (dry-run)",
                target_found=True
            )

        print("\n" + "="*60)
        print("🧠 SMART FORM FILL")
        print("="*60)

        # Step 1: Analyze current screen
        print("\n   📋 Analyzing form...")
        screenshot = self._sct.grab(self._sct.monitors[0])

        if not self._form_analyzer:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="smart_form_fill",
                target_found=False,
                error="Form analyzer not available"
            )

        job_title = variables.get("job_title") or variables.get("job_role", "")
        company_name = variables.get("company_name", "")
        analysis = self._form_analyzer.analyze_form(
            screenshot,
            context=f"Job application for {job_title} at {company_name}"
        )

        print(f"   Form detected: {analysis.has_form}")
        print(f"   Is file upload: {analysis.is_file_upload}")
        print(f"   Has questions: {analysis.has_questions}")
        print(f"   Apply button visible: {analysis.apply_button_visible}")

        if not analysis.has_form:
            print("   ℹ️ No form detected on this screen")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="smart_form_fill: no form detected",
                target_found=False
            )

        # Store analysis
        self._detected_form_analysis = analysis
        self._detected_form_fields = [
            {
                "name": f.field_name,
                "label": f.field_label,
                "description": f.question_text,
                "type": f.field_type,
                "options": f.options,
                "required": f.is_required
            }
            for f in analysis.fields
        ]

        # Step 2: Handle file upload if detected
        if analysis.is_file_upload:
            print("\n   📎 File upload form detected")
            resume_path = variables.get("resume_path", "")

            if resume_path and Path(resume_path).exists():
                # Find and click upload button
                upload_result = self.grounder.ground(
                    "upload button, choose file button, or drag and drop area",
                    "Upload resume"
                )

                if upload_result.success and upload_result.element:
                    x, y = upload_result.element.center
                    pyautogui.click(x, y)
                    time.sleep(1)

                    # Handle file dialog
                    import pyperclip
                    pyperclip.copy(resume_path)

                    pyautogui.keyDown('command')
                    pyautogui.keyDown('shift')
                    time.sleep(0.1)
                    pyautogui.press('g')
                    time.sleep(0.05)
                    pyautogui.keyUp('shift')
                    pyautogui.keyUp('command')
                    time.sleep(0.5)

                    pyautogui.keyDown('command')
                    time.sleep(0.1)
                    pyautogui.press('v')
                    time.sleep(0.05)
                    pyautogui.keyUp('command')
                    time.sleep(0.3)

                    pyautogui.press('enter')
                    time.sleep(0.5)
                    pyautogui.press('enter')
                    time.sleep(2)

                    print(f"   ✅ Resume uploaded: {Path(resume_path).name}")
                else:
                    print("   ⚠️ Could not find upload button")
            else:
                print(f"   ⚠️ No resume path provided or file not found: {resume_path}")

            # Check if just file upload (no questions)
            if not analysis.has_questions:
                print("   ℹ️ No questions to fill - just file upload")
                variables["__form_has_questions__"] = "false"
                return StepResult(
                    step_number=step.step_number,
                    status=StepStatus.SUCCESS,
                    action_taken="smart_form_fill: file upload only",
                    target_found=True
                )

        # Step 3: Handle questions via voice if detected
        if analysis.has_questions:
            print("\n   🎤 Questions detected - starting voice collection...")
            variables["__form_has_questions__"] = "true"

            # Get questions to ask
            questions = self._form_analyzer.generate_voice_questions(analysis.fields)

            if questions:
                print(f"   📝 {len(questions)} questions to collect via voice")

                # Use real-time voice bridge
                if self._realtime_voice_bridge:
                    def on_answer(field_name: str, value: str):
                        variables[field_name] = value

                    collected = self._realtime_voice_bridge.collect_answers(
                        questions=questions,
                        job_title=job_title,
                        company_name=company_name,
                        mode=self.voice_mode,
                        timeout=300,
                        on_answer=on_answer
                    )

                    # Update variables with collected data
                    for field_name, value in collected.items():
                        variables[field_name] = value

                    print(f"\n   ✅ Collected {len(collected)} answers via voice")
                else:
                    print("   ⚠️ Voice bridge not available")

        # Step 4: Fill the form fields
        if self._detected_form_fields:
            print("\n   📝 Filling form fields...")
            filled = 0

            for field in self._detected_form_fields:
                field_name = field["name"]
                field_label = field["label"]
                field_type = field["type"]

                # Skip file fields
                if field_type == "file":
                    continue

                value = variables.get(field_name, "")
                if not value:
                    continue

                try:
                    target = f"input field labeled '{field_label}'"
                    result = self.grounder.ground(target, f"Fill {field_label}")

                    if result.success and result.element:
                        x, y = result.element.center
                        pyautogui.click(x, y)
                        time.sleep(0.2)

                        import pyperclip
                        pyperclip.copy(value)
                        pyautogui.keyDown('command')
                        time.sleep(0.1)
                        pyautogui.press('a')
                        pyautogui.press('v')
                        time.sleep(0.05)
                        pyautogui.keyUp('command')

                        filled += 1
                        time.sleep(0.2)

                except Exception as e:
                    print(f"   ⚠️ Error filling {field_name}: {e}")

            print(f"   ✅ Filled {filled} fields")

        # Step 5: Click apply/submit if visible
        if analysis.apply_button_visible:
            print("\n   🚀 Looking for apply/submit button...")
            time.sleep(0.5)

            apply_result = self.grounder.ground(
                "apply button, submit button, or next button",
                "Submit application"
            )

            if apply_result.success and apply_result.element:
                if step.value != "analyze_only":
                    x, y = apply_result.element.center
                    pyautogui.click(x, y)
                    print(f"   ✅ Clicked apply/submit at ({x}, {y})")
                else:
                    print("   ℹ️ Apply button found (not clicking - analyze_only mode)")

        print("\n" + "="*60)

        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"smart_form_fill: analyzed and filled",
            target_found=True
        )

    def _execute_call_workflow(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Execute another workflow as a sub-step.
        
        The child workflow inherits:
        - All current variables
        - Job context (job_title, company_name)
        - Detected form questions
        
        After completion, collected answers are copied back.
        """
        workflow_name = step.value or step.target_description
        
        if not workflow_name:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="call_workflow",
                target_found=False,
                error="No workflow name specified"
            )
        
        print(f"\n{'='*60}")
        print(f"📞 CALLING SUB-WORKFLOW: {workflow_name}")
        print(f"{'='*60}")
        
        if dry_run:
            print(f"   [DRY RUN] Would execute workflow: {workflow_name}")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken=f"call_workflow: {workflow_name} (dry run)",
                target_found=True
            )
        
        # Find the workflow file
        from pathlib import Path
        workflows_dir = Path(__file__).parent.parent / "data" / "workflows"
        
        # Try with and without .json extension
        workflow_path = workflows_dir / workflow_name
        if not workflow_path.exists():
            workflow_path = workflows_dir / f"{workflow_name}.json"
        
        if not workflow_path.exists():
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="call_workflow",
                target_found=False,
                error=f"Workflow not found: {workflow_name}"
            )
        
        # Load the child workflow
        from compiler.reasoning import WorkflowCompiler
        child_workflow = WorkflowCompiler.load_workflow(str(workflow_path))
        
        print(f"   📂 Loaded: {child_workflow.name}")
        print(f"   📋 Steps: {len(child_workflow.steps)}")
        
        # Get parent workflow state
        parent_state = self._current_workflow_state
        parent_workflow_id = parent_state.workflow_id if parent_state else None
        
        # Create child workflow state
        if self._workflow_state_manager:
            child_state = self._workflow_state_manager.create_state(
                workflow_name=child_workflow.name,
                variables=variables.copy(),
                parent_workflow_id=parent_workflow_id
            )
            
            # Update parent status
            if parent_state:
                self._workflow_state_manager.update_status(
                    parent_workflow_id,
                    WorkflowStatus.WAITING_FOR_CHILD
                )
        
        # Create child executor (or reuse self)
        child_executor = WorkflowExecutor(
            max_retries=self.max_retries,
            verify_steps=self.verify_steps,
            voice_mode=self.voice_mode
        )
        
        # Pass current state to child
        if self._workflow_state_manager and child_state:
            child_executor._current_workflow_state = child_state
            child_executor._workflow_state_manager = self._workflow_state_manager
        
        # Execute child workflow
        print(f"\n   🚀 Executing {child_workflow.name}...")
        child_result = child_executor.execute(
            child_workflow,
            variables,
            dry_run=dry_run
        )
        
        # Copy collected answers back to parent
        if self._workflow_state_manager and child_state:
            self._workflow_state_manager.copy_answers_to_parent(child_state.workflow_id)
            
            # Update variables with collected answers
            updated_state = self._workflow_state_manager.get_state(parent_workflow_id) if parent_workflow_id else None
            if updated_state:
                for field_name, value in updated_state.collected_answers.items():
                    variables[field_name] = value
                    print(f"   📥 Imported: {field_name} = {value[:50]}..." if len(value) > 50 else f"   📥 Imported: {field_name} = {value}")
            
            # Resume parent status
            if parent_workflow_id:
                self._workflow_state_manager.update_status(
                    parent_workflow_id,
                    WorkflowStatus.RUNNING
                )
        
        print(f"\n{'='*60}")
        status_icon = "✅" if child_result.success else "❌"
        print(f"{status_icon} SUB-WORKFLOW COMPLETE: {workflow_name}")
        print(f"{'='*60}\n")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS if child_result.success else StepStatus.FAILED,
            action_taken=f"call_workflow: {workflow_name}",
            target_found=True,
            error=child_result.error if not child_result.success else None
        )

    def _execute_wait_voice_session(
        self,
        step: WorkflowStep,
        variables: Dict[str, str],
        dry_run: bool
    ) -> StepResult:
        """
        Wait for a voice session to complete and read answers from shared state.
        
        This is used after connecting to the LiveKit playground.
        The voice agent runs independently, and this step waits for:
        1. Voice session to be created (by the agent)
        2. All questions to be answered
        3. Session to complete
        
        Collected answers are then stored in variables.
        """
        print(f"\n{'='*60}")
        print("🎙️ WAITING FOR VOICE SESSION")
        print(f"{'='*60}")
        
        if dry_run:
            print("   [DRY RUN] Would wait for voice session to complete")
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.SUCCESS,
                action_taken="wait_voice_session (dry run)",
                target_found=True
            )
        
        timeout = 300  # 5 minutes default
        if step.value and step.value.isdigit():
            timeout = int(step.value)
        
        print(f"   ⏱️ Timeout: {timeout}s")
        print(f"   📝 Waiting for voice agent to collect answers...")
        print(f"   💡 Speak into the microphone when prompted\n")
        
        # Get questions from workflow state
        questions = []
        if self._current_workflow_state:
            questions = [q.to_dict() for q in self._current_workflow_state.detected_questions]
            print(f"   📋 Questions to answer: {len(questions)}")
            for i, q in enumerate(questions, 1):
                print(f"      {i}. {q.get('description', q.get('field_name', 'Unknown'))}")
        
        # Poll shared state for voice session completion
        if not VOICE_AGENT_AVAILABLE:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="wait_voice_session",
                target_found=False,
                error="Voice agent modules not available"
            )
        
        from voice_agent.shared_state import get_shared_state_manager, SessionStatus
        voice_state_manager = get_shared_state_manager()
        
        start_time = time.time()
        collected = {}
        last_count = 0
        
        while time.time() - start_time < timeout:
            # Check for active voice session
            active_session = voice_state_manager.get_active_session()
            
            if active_session:
                # Print progress
                current_count = len(active_session.collected_responses)
                if current_count > last_count:
                    for field, value in active_session.collected_responses.items():
                        if field not in collected:
                            collected[field] = value
                            print(f"   ✅ Collected: {field}")
                    last_count = current_count
                
                # Check if completed
                if active_session.status == SessionStatus.COMPLETED:
                    collected = active_session.collected_responses
                    print(f"\n   🎉 Voice session completed!")
                    break
                elif active_session.status == SessionStatus.FAILED:
                    return StepResult(
                        step_number=step.step_number,
                        status=StepStatus.FAILED,
                        action_taken="wait_voice_session",
                        target_found=True,
                        error=active_session.error or "Voice session failed"
                    )
            
            # Print waiting indicator
            elapsed = int(time.time() - start_time)
            if elapsed % 10 == 0 and elapsed > 0:
                remaining = timeout - elapsed
                print(f"   ⏳ Still waiting... ({remaining}s remaining)")
            
            time.sleep(1)
        
        if not collected:
            return StepResult(
                step_number=step.step_number,
                status=StepStatus.FAILED,
                action_taken="wait_voice_session",
                target_found=False,
                error="Timeout waiting for voice session"
            )
        
        # Store collected answers in variables
        for field_name, value in collected.items():
            variables[field_name] = value
        
        # Also update workflow state
        if self._workflow_state_manager and self._current_workflow_state:
            self._workflow_state_manager.set_collected_answers(
                self._current_workflow_state.workflow_id,
                collected
            )
        
        print(f"\n   📦 Stored {len(collected)} answers in variables")
        print(f"{'='*60}\n")
        
        return StepResult(
            step_number=step.step_number,
            status=StepStatus.SUCCESS,
            action_taken=f"wait_voice_session: collected {len(collected)} answers",
            target_found=True
        )

    def save_result(
        self,
        result: ExecutionResult,
        output_path: str
    ) -> str:
        """Save execution result to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to serializable format
        data = {
            "workflow_name": result.workflow_name,
            "success": result.success,
            "total_steps": result.total_steps,
            "completed_steps": result.completed_steps,
            "failed_steps": result.failed_steps,
            "variables_used": result.variables_used,
            "total_duration": result.total_duration,
            "error": result.error,
            "step_results": [
                {
                    "step_number": sr.step_number,
                    "status": sr.status.value,
                    "action_taken": sr.action_taken,
                    "target_found": sr.target_found,
                    "coordinates": sr.coordinates,
                    "error": sr.error,
                    "retries": sr.retries,
                    "duration": sr.duration
                }
                for sr in result.step_results
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Execution result saved to: {output_path}")
        return output_path
