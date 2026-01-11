"""
Form Analyzer for Dynamic Question Detection

Uses GPT-4o vision to analyze screenshots and detect form fields/questions
that need to be filled. Returns structured field information for voice collection.
"""

import os
import io
import json
import base64
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from PIL import Image

from openai import OpenAI

# Import GPT call tracker
try:
    from executor.driver import gpt_tracker
except ImportError:
    # Fallback: create a dummy tracker if import fails
    class DummyTracker:
        def log_call(self, *args, **kwargs):
            pass
    gpt_tracker = DummyTracker()


@dataclass
class DetectedField:
    """A form field detected on screen."""
    field_name: str  # Machine-readable name (e.g., "years_experience")
    field_label: str  # Human-readable label from the form
    field_type: str  # text, textarea, select, radio, checkbox, file
    is_required: bool
    options: List[str]  # For select/radio/checkbox fields
    placeholder: str  # Placeholder text if visible
    question_text: str  # The full question to ask the candidate


@dataclass
class FormAnalysisResult:
    """Result of analyzing a form screenshot."""
    has_form: bool
    form_title: str
    fields: List[DetectedField]
    is_file_upload: bool  # True if this is primarily a file upload form
    has_questions: bool  # True if form has text questions to answer
    apply_button_visible: bool
    reasoning: str


class FormAnalyzer:
    """
    Analyzes screenshots to detect form fields and questions.

    Uses GPT-4o vision to understand form structure and extract
    questions that need to be answered via voice.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None

    def _encode_screenshot(self, screenshot, max_size: int = 1536) -> str:
        """Convert screenshot to base64 for API."""
        if isinstance(screenshot, str):
            # It's a file path
            img = Image.open(screenshot)
        elif isinstance(screenshot, Image.Image):
            # It's already a PIL Image
            img = screenshot
        elif hasattr(screenshot, 'bgra'):
            # It's raw screenshot data from mss
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
        elif hasattr(screenshot, 'rgb'):
            # It's mss screenshot with rgb attribute
            img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        else:
            # Fallback - try to convert from size and raw data
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

        # Resize for API
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.convert('RGB').save(buffer, format='JPEG', quality=85)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode('utf-8')

    def analyze_form(self, screenshot, context: str = "") -> FormAnalysisResult:
        """
        Analyze a screenshot to detect form fields.

        Args:
            screenshot: PIL Image, file path, or mss screenshot
            context: Additional context about what we're looking for

        Returns:
            FormAnalysisResult with detected fields
        """
        if not self.client:
            return FormAnalysisResult(
                has_form=False,
                form_title="",
                fields=[],
                is_file_upload=False,
                has_questions=False,
                apply_button_visible=False,
                reasoning="OpenAI client not available"
            )

        img_base64 = self._encode_screenshot(screenshot)

        analysis_prompt = f"""Analyze this screenshot of a job application form.

CONTEXT: {context if context else "User is applying for a job and needs to fill out this form."}

Your task:
1. Determine if there is a form on this page
2. Identify ALL form fields that need to be filled
3. For each field, extract:
   - The question/label text
   - The type of input (text, textarea, select, radio, checkbox, file upload)
   - Whether it appears required
   - Any dropdown options if visible
   - Placeholder text if any

4. Determine if this is primarily a file upload form (resume/CV upload) or a questions form
5. Check if there's an Apply/Submit button visible

IMPORTANT: Focus on fields that require TEXT INPUT or SELECTION.
For questions like "Why do you want this job?" or "Years of experience",
generate a natural conversational question to ask the candidate.

Respond in JSON format:
{{
    "has_form": true/false,
    "form_title": "Title of the form section if visible",
    "is_file_upload": true/false,
    "has_questions": true/false,
    "apply_button_visible": true/false,
    "reasoning": "Brief explanation of what you see",
    "fields": [
        {{
            "field_name": "machine_readable_name",
            "field_label": "Label text from form",
            "field_type": "text|textarea|select|radio|checkbox|file",
            "is_required": true/false,
            "options": ["option1", "option2"],
            "placeholder": "placeholder text if any",
            "question_text": "Natural question to ask candidate verbally"
        }}
    ]
}}

Examples of question_text conversion:
- "Years of experience" -> "How many years of relevant experience do you have?"
- "Why are you interested in this role?" -> "What interests you about this particular role?"
- "Expected salary" -> "What is your expected salary range for this position?"
- "Notice period" -> "What is your notice period at your current job?"
"""

        try:
            gpt_tracker.log_call("FormAnalyzer.analyze_form", "gpt-4o", f"Analyze form: {context[:30]}...")
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": analysis_prompt},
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
                max_tokens=2000,
                timeout=60
            )

            result = json.loads(response.choices[0].message.content)

            # Parse fields
            fields = []
            for f in result.get("fields", []):
                fields.append(DetectedField(
                    field_name=f.get("field_name", ""),
                    field_label=f.get("field_label", ""),
                    field_type=f.get("field_type", "text"),
                    is_required=f.get("is_required", False),
                    options=f.get("options", []),
                    placeholder=f.get("placeholder", ""),
                    question_text=f.get("question_text", f.get("field_label", ""))
                ))

            return FormAnalysisResult(
                has_form=result.get("has_form", False),
                form_title=result.get("form_title", ""),
                fields=fields,
                is_file_upload=result.get("is_file_upload", False),
                has_questions=result.get("has_questions", False),
                apply_button_visible=result.get("apply_button_visible", False),
                reasoning=result.get("reasoning", "")
            )

        except Exception as e:
            print(f"Form analysis error: {e}")
            return FormAnalysisResult(
                has_form=False,
                form_title="",
                fields=[],
                is_file_upload=False,
                has_questions=False,
                apply_button_visible=False,
                reasoning=f"Analysis failed: {str(e)}"
            )

    def generate_voice_questions(self, fields: List[DetectedField]) -> List[Dict[str, str]]:
        """
        Convert detected fields to voice agent question format.

        Args:
            fields: List of detected form fields

        Returns:
            List of dicts with 'name' and 'description' for voice agent
        """
        questions = []

        # Skip file upload fields - those are handled differently
        text_fields = [f for f in fields if f.field_type not in ('file',)]

        for field in text_fields:
            questions.append({
                "name": field.field_name,
                "description": field.question_text,
                "label": field.field_label,
                "type": field.field_type,
                "options": field.options,
                "required": field.is_required
            })

        return questions

    def create_voice_agent_prompt(
        self,
        fields: List[DetectedField],
        job_title: str = "",
        company_name: str = ""
    ) -> str:
        """
        Generate a custom system prompt for the voice agent based on detected fields.

        Args:
            fields: Detected form fields
            job_title: Job title being applied for
            company_name: Company name

        Returns:
            System prompt for the voice agent
        """
        questions_list = "\n".join([
            f"- {f.field_name}: {f.question_text}"
            for f in fields
            if f.field_type not in ('file',)
        ])

        prompt = f"""You are a friendly HR assistant conducting a phone screening for a job application.

JOB DETAILS:
- Position: {job_title or 'the open position'}
- Company: {company_name or 'the company'}

YOUR TASK: Collect the following information from the candidate through natural conversation:

{questions_list}

CONVERSATION FLOW:
1. Give a brief professional greeting - do NOT ask "how are you" or similar small talk
2. Do NOT ask for the candidate's name - jump straight to the questions
3. Ask each question naturally, ONE AT A TIME
4. After each response, briefly acknowledge and move on
5. If a response is unclear, politely ask for clarification
6. Keep responses SHORT - this is a phone call
7. After collecting all info, briefly confirm and thank them

GUIDELINES:
- Keep responses concise - this is a phone call
- Be professional but warm and encouraging
- If they seem nervous, reassure them
- For multiple choice questions, read out the options clearly

After receiving each answer, call record_field_response() with the field name and value.
When all questions are answered, call confirm_all_responses() to verify.
When done, call end_conversation() to finish the call."""

        return prompt


# Convenience function
def analyze_form_screenshot(screenshot, context: str = "") -> FormAnalysisResult:
    """Analyze a screenshot for form fields."""
    analyzer = FormAnalyzer()
    return analyzer.analyze_form(screenshot, context)
