"""
Workflow Reasoning Module

Uses GPT-4o to analyze demonstrations and generate semantic workflows.
Identifies variables, actions, and creates generalizable automation recipes.
"""

import os
import json
import base64
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from enum import Enum

from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class ActionType(str, Enum):
    """Types of actions in a workflow."""
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    TYPE = "type"
    KEY = "key"
    HOTKEY = "hotkey"  # For keyboard shortcuts like Cmd+Tab, Cmd+Space
    SCROLL = "scroll"
    WAIT = "wait"
    NAVIGATE = "navigate"
    OPEN_APP = "open_app"  # For opening applications
    ACTIVATE_APP = "activate_app"  # For switching to/focusing an already running app
    EXTRACT = "extract"
    VERIFY = "verify"
    REPEAT_LAST = "repeat_last"  # For repeating previous action (e.g., adding multiple items)

    # Voice agent actions
    VOICE_COLLECT = "voice_collect"  # Collect data via voice agent (can be dynamic)
    
    # Form handling actions
    ANALYZE_FORM = "analyze_form"  # Analyze screen for form fields, store in shared state
    FILL_DETECTED_FORM = "fill_detected_form"  # Fill form fields using visual grounding
    SMART_FORM_FILL = "smart_form_fill"  # Intelligently detect and fill forms, with voice if needed
    UPLOAD_FILE = "upload_file"  # Upload a file (resume, etc.)
    
    # Workflow orchestration actions
    CALL_WORKFLOW = "call_workflow"  # Execute another workflow as a sub-step
    WAIT_VOICE_SESSION = "wait_voice_session"  # Wait for voice session to complete, read answers from shared state
    DYNAMIC_FORM_LOOP = "dynamic_form_loop"  # Loop through multi-page forms, analyze each, collect voice answers if needed
    ROBUST_CLICK = "robust_click"  # Try multiple target variations until success or screen changes
    
    # Control flow actions
    CONDITIONAL = "conditional"  # Conditional branching based on screen state

    # Shopping/ordering actions
    LOOP_INGREDIENTS = "loop_ingredients"  # AI generates ingredient list for a recipe, then loops: search, add, clear


class WorkflowStep(BaseModel):
    """Represents a single step in the workflow."""
    step_number: int = Field(description="Sequential step number")
    intent: str = Field(description="Human-readable intent of this step")
    action_type: ActionType = Field(description="Type of action to perform")
    target_description: Optional[str] = Field(default=None, description="Semantic description of the target element (optional for type/key actions)")
    value: Optional[str] = Field(default=None, description="Value to input (for type actions)")
    value_is_variable: bool = Field(default=False, description="Whether value is a variable placeholder")
    variable_name: Optional[str] = Field(default=None, description="Variable name if value_is_variable is true")
    wait_after: float = Field(default=0.5, description="Seconds to wait after action")
    fallback: Optional[str] = Field(default=None, description="Alternative action if primary fails")
    verification: Optional[str] = Field(default=None, description="How to verify success")
    exclude_text: Optional[str] = Field(default=None, description="Text to explicitly exclude from matching (e.g., 'Manual' to avoid clicking the wrong tab)")


class Workflow(BaseModel):
    """Complete workflow definition."""
    name: str = Field(description="Name of the workflow")
    description: str = Field(description="What this workflow accomplishes")
    variables: Dict[str, str] = Field(default_factory=dict, description="Variable names and their descriptions")
    default_values: Dict[str, str] = Field(default_factory=dict, description="Default values for variables")
    steps: List[WorkflowStep] = Field(default_factory=list, description="Ordered list of steps")
    created_from: Optional[str] = Field(default=None, description="Recording this was created from")


class WorkflowCompiler:
    """
    Compiles recorded demonstrations into semantic workflows using GPT-4o.
    
    Features:
    - Multimodal analysis (screenshots + voice + events)
    - Variable extraction for generalization
    - Semantic action descriptions
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o"
    ):
        """
        Initialize the workflow compiler.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: OpenAI model to use (gpt-4o recommended for vision)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
    
    def _encode_image(self, image_path: str, max_size: int = 1024) -> str:
        """Encode and resize image to base64 for API."""
        from PIL import Image
        import io
        
        # Open and resize image to reduce upload size
        with Image.open(image_path) as img:
            # Resize if larger than max_size
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert to JPEG for smaller size
            buffer = io.BytesIO()
            img.convert('RGB').save(buffer, format='JPEG', quality=70)
            buffer.seek(0)
            return base64.b64encode(buffer.read()).decode("utf-8")
    
    def _select_key_frames(
        self,
        events: List[Dict[str, Any]],
        max_frames: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Select key frames from events for analysis.
        
        Args:
            events: All recorded events
            max_frames: Maximum number of frames to analyze
            
        Returns:
            Selected key events with screenshots
        """
        # Filter events that have screenshots and are meaningful
        key_events = [
            e for e in events
            if e.get("screenshot_path") and e.get("event_type") in [
                "click", "type", "key", "start", "end"
            ]
        ]
        
        # If too many, sample evenly
        if len(key_events) > max_frames:
            step = len(key_events) / max_frames
            key_events = [key_events[int(i * step)] for i in range(max_frames)]
        
        return key_events
    
    def compile(
        self,
        recording_dir: str,
        workflow_name: Optional[str] = None
    ) -> Workflow:
        """
        Compile a recording into a workflow.
        
        Args:
            recording_dir: Directory containing recording data
            workflow_name: Name for the workflow
            
        Returns:
            Compiled Workflow object
        """
        recording_path = Path(recording_dir)
        
        print(f"🔧 Compiling workflow from: {recording_dir}")
        
        # Load metadata
        metadata_path = recording_path / "metadata.json"
        with open(metadata_path) as f:
            metadata = json.load(f)
        
        # Load interactions
        interactions_path = recording_path / "interactions.json"
        with open(interactions_path) as f:
            interactions = json.load(f)
        
        # Load transcript if available
        transcript_path = recording_path / "transcript.json"
        transcript = None
        if transcript_path.exists():
            with open(transcript_path) as f:
                transcript = json.load(f)
        
        # Select key frames
        events = interactions.get("events", [])
        key_frames = self._select_key_frames(events)
        
        print(f"   Selected {len(key_frames)} key frames for analysis")
        
        # Build the prompt with images
        messages = self._build_analysis_prompt(key_frames, transcript, metadata)
        
        # Call GPT-4o
        print("   Analyzing with GPT-4o...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096,
            response_format={"type": "json_object"},
            timeout=120  # 2 minute timeout
        )
        
        # Parse response
        result = json.loads(response.choices[0].message.content)
        
        # Create workflow - use provided name or derive from recording directory
        if workflow_name is None:
            # Use the recording folder name as the workflow name
            workflow_name = Path(recording_dir).name
        
        workflow = self._parse_workflow_response(
            result,
            workflow_name,
            recording_dir
        )
        
        print(f"✅ Workflow compiled: {workflow.name}")
        print(f"   Steps: {len(workflow.steps)}")
        print(f"   Variables: {list(workflow.variables.keys())}")
        
        return workflow
    
    def _build_analysis_prompt(
        self,
        key_frames: List[Dict[str, Any]],
        transcript: Optional[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Build the multimodal prompt for GPT-4o."""
        
        system_prompt = """You are an expert at analyzing user interface demonstrations and creating automation workflows for macOS.

Your task is to analyze a sequence of screenshots and interaction events from a recorded task demonstration, 
and produce a generalized, semantic workflow that can be replayed with different inputs.

CRITICAL RULES FOR ACCURATE WORKFLOWS:

1. **VARIABLES**: Identify values that should change between runs (search queries, names, data to extract)
   - Use {{variable_name}} syntax in the value field
   - Set value_is_variable to true when using variables

2. **SEMANTIC TARGETS**: Use descriptions like "Google search input field" not coordinates

3. **macOS NOTES APP SPECIFICS**:
   - To create a NEW note: Use "hotkey" with "command+n" - this ALWAYS creates a fresh note
   - The first line typed becomes the note title automatically
   - Press "enter" key to move from title to body
   - Do NOT click in Notes - just type after creating new note

4. **BROWSER SPECIFICS**:
   - To go to a URL: Use "navigate" action with the full URL (e.g., "https://www.google.com")
   - To search: First navigate to the search engine, then type in the search bar, then press enter
   - Always add a "key" action with "enter" after typing a search query

5. **EXTRACTING DATA FROM SCREEN**:
   - Use "extract" action to read text from a specific area of the screen
   - The extracted value is stored in the variable specified by variable_name
   - Example: Extract restaurant name, hours, rating from search results

6. **ACTION SEQUENCE**:
   - Always navigate to a page BEFORE trying to interact with it
   - Add wait_after of at least 1.5s after navigate actions
   - Add wait_after of at least 1.0s after open_app actions

7. **SET verification TO null** unless absolutely necessary (verification is slow and expensive)

AVAILABLE ACTION TYPES:
- click: Click on a UI element (requires target_description)
- double_click: Double-click on a UI element
- type: Type text into a field (types at current cursor position)
- key: Press a single key (enter, tab, escape, etc.)
- hotkey: Press a keyboard shortcut (command+n, command+t, command+v, etc.)
- scroll: Scroll up or down
- wait: Wait for a specified time
- navigate: Open a URL in the browser
- open_app: Open/launch an application by name
- activate_app: Switch to an already running application
- extract: Read text from the screen and store in a variable
- verify: Check something on screen (expensive, use sparingly)
- voice_collect: Collect information via voice agent (for form questions)
- analyze_form: Analyze the current screen for form fields and questions, store in shared state
- fill_detected_form: Fill form fields with previously collected answers
- upload_file: Upload a file (e.g., resume) - value should be file path variable
- call_workflow: Execute another workflow as a sub-step (value = workflow name)
- wait_voice_session: Wait for voice session to complete and collect answers

VOICE AGENT / FORM HANDLING PATTERNS:
- When user says "voice input" or "voice agent" or "these questions need to be answered via voice":
  Use analyze_form first to detect questions, then call_workflow for voice_agent_livekit
- When user shows a form with multiple questions and says they need voice answers:
  1. Use analyze_form to detect and store questions
  2. Use call_workflow with "voice_agent_livekit" to collect answers
  3. Use fill_detected_form to fill the answers back
- When user navigates to agents-playground.livekit.io:
  This is a voice agent workflow - use click for Manual, type for URL, click for Connect, then wait_voice_session
- The call_workflow action passes all current variables AND detected questions to the child workflow

OUTPUT FORMAT (JSON):
{
    "name": "workflow_name_snake_case",
    "description": "Clear description of what this workflow accomplishes",
    "variables": {"var_name": "Description of this variable"},
    "default_values": {"var_name": "Default value from the demo"},
    "steps": [
        {
            "step_number": 1,
            "intent": "What this step does",
            "action_type": "action_type_here",
            "target_description": "Semantic description of target element",
            "value": "Value or {{variable_name}}",
            "value_is_variable": false,
            "variable_name": null,
            "wait_after": 0.5,
            "fallback": null,
            "verification": null
        }
    ]
}

IMPORTANT: Set verification to null for all steps to ensure fast execution."""

        # Build content with images
        content = []
        
        # Add text description
        description = f"""I recorded myself performing a computer task. Here are the key moments:

Duration: {metadata.get('duration', 0):.1f} seconds
Total events: {metadata.get('event_count', 0)}

"""
        
        # Add transcript if available
        if transcript and transcript.get("full_text"):
            description += f"My voice guidance during the recording:\n\"{transcript['full_text']}\"\n\n"
        
        description += "Key frames from the recording (in order):\n"
        content.append({"type": "text", "text": description})
        
        # Add key frames with context
        for i, frame in enumerate(key_frames):
            # Add frame description
            frame_desc = f"\n--- Frame {i+1} ---\n"
            frame_desc += f"Time: {frame.get('relative_time', 0):.1f}s\n"
            frame_desc += f"Event: {frame.get('event_type', 'unknown')}"
            
            if frame.get("coords"):
                frame_desc += f" at ({frame['coords'][0]}, {frame['coords'][1]})"
            if frame.get("text"):
                frame_desc += f"\nTyped: \"{frame['text']}\""
            if frame.get("key"):
                frame_desc += f"\nKey: {frame['key']}"
            if frame.get("voice_context"):
                for vc in frame["voice_context"]:
                    frame_desc += f"\nVoice: \"{vc['text']}\""
            
            content.append({"type": "text", "text": frame_desc})
            
            # Add screenshot
            if frame.get("screenshot_path") and Path(frame["screenshot_path"]).exists():
                img_data = self._encode_image(frame["screenshot_path"])
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_data}",
                        "detail": "low"  # Use low detail to save tokens
                    }
                })
        
        content.append({
            "type": "text",
            "text": "\n\nAnalyze these frames and create a semantic workflow. Identify any values that should be variables (like search queries, names, etc.)."
        })
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]
    
    def _parse_workflow_response(
        self,
        response: Dict[str, Any],
        workflow_name: str,
        recording_dir: str
    ) -> Workflow:
        """Parse GPT-4o response into Workflow object."""

        steps = []
        for step_data in response.get("steps", []):
            # Handle unknown action types gracefully
            action_type_str = step_data.get("action_type", "click")
            try:
                action_type = ActionType(action_type_str)
            except ValueError:
                print(f"⚠️  Unknown action type '{action_type_str}', defaulting to 'click'")
                action_type = ActionType.CLICK

            step = WorkflowStep(
                step_number=step_data.get("step_number", len(steps) + 1),
                intent=step_data.get("intent", ""),
                action_type=action_type,
                target_description=step_data.get("target_description", ""),
                value=step_data.get("value"),
                value_is_variable=step_data.get("value_is_variable", False),
                variable_name=step_data.get("variable_name"),
                wait_after=step_data.get("wait_after", 0.5),
                fallback=step_data.get("fallback"),
                verification=step_data.get("verification")
            )
            steps.append(step)
        
        workflow = Workflow(
            name=workflow_name,  # Always use the provided name (from recording)
            description=response.get("description", ""),
            variables=response.get("variables", {}),
            default_values=response.get("default_values", {}),
            steps=steps,
            created_from=recording_dir
        )
        
        return workflow
    
    def save_workflow(
        self,
        workflow: Workflow,
        output_path: str
    ) -> str:
        """
        Save workflow to JSON file.
        
        Args:
            workflow: Workflow to save
            output_path: Path to save
            
        Returns:
            Path to saved file
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(workflow.model_dump(), f, indent=2)
        
        print(f"💾 Workflow saved to: {output_path}")
        return output_path
    
    @staticmethod
    def load_workflow(workflow_path: str) -> Workflow:
        """Load workflow from JSON file."""
        with open(workflow_path) as f:
            data = json.load(f)
        return Workflow(**data)
