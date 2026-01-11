"""
LiveKit Controller for Voice Agent Sessions

Manages LiveKit voice sessions from the executor side.
Creates sessions, generates join URLs, and monitors completion.
"""

import os
import uuid
import time
import json
import webbrowser
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from .shared_state import (
    SharedStateManager,
    SessionStatus,
    VoiceSessionState,
    get_shared_state_manager
)
from .form_analyzer import FormAnalyzer, DetectedField, FormAnalysisResult


@dataclass
class LiveKitConfig:
    """LiveKit server configuration."""
    url: str  # e.g., "wss://your-app.livekit.cloud"
    api_key: str
    api_secret: str
    room_prefix: str = "bravebird-"


class LiveKitController:
    """
    Controls LiveKit voice sessions from the executor.

    Responsibilities:
    1. Analyze forms to detect questions
    2. Create voice sessions with detected questions
    3. Generate LiveKit room join URLs
    4. Monitor session progress
    5. Retrieve collected responses
    """

    def __init__(
        self,
        livekit_config: Optional[LiveKitConfig] = None,
        openai_api_key: Optional[str] = None
    ):
        """
        Initialize the controller.

        Args:
            livekit_config: LiveKit server configuration
            openai_api_key: OpenAI API key for form analysis and simulation
        """
        self.livekit_config = livekit_config or self._load_config_from_env()
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.shared_state = get_shared_state_manager()
        self.form_analyzer = FormAnalyzer(api_key=self.openai_api_key)
        self._openai_client = OpenAI(api_key=self.openai_api_key) if self.openai_api_key else None

    def _load_config_from_env(self) -> Optional[LiveKitConfig]:
        """Load LiveKit config from environment variables."""
        url = os.getenv("LIVEKIT_URL")
        api_key = os.getenv("LIVEKIT_API_KEY")
        api_secret = os.getenv("LIVEKIT_API_SECRET")

        if url and api_key and api_secret:
            return LiveKitConfig(
                url=url,
                api_key=api_key,
                api_secret=api_secret
            )
        return None

    def analyze_current_form(self, screenshot, context: str = "") -> FormAnalysisResult:
        """
        Analyze a screenshot to detect form fields.

        Args:
            screenshot: Screenshot (PIL Image, path, or mss data)
            context: Additional context

        Returns:
            FormAnalysisResult with detected fields
        """
        return self.form_analyzer.analyze_form(screenshot, context)

    def create_voice_session(
        self,
        questions: List[Dict[str, str]],
        job_title: str = "",
        company_name: str = ""
    ) -> str:
        """
        Create a new voice collection session.

        Args:
            questions: List of questions to ask (name, description format)
            job_title: Job title for context
            company_name: Company name for context

        Returns:
            Session ID
        """
        session_id = f"session_{uuid.uuid4().hex[:8]}_{int(time.time())}"

        self.shared_state.create_session(
            session_id=session_id,
            questions=questions,
            job_title=job_title,
            company_name=company_name
        )

        print(f"   📞 Created voice session: {session_id}")
        print(f"   📋 Questions to collect: {len(questions)}")

        return session_id

    def get_livekit_join_url(self, session_id: str, participant_name: str = "Candidate") -> Optional[str]:
        """
        Generate a LiveKit room join URL.

        Note: This requires LiveKit server to be configured.
        For demo purposes, returns a placeholder URL.

        Args:
            session_id: Voice session ID
            participant_name: Name for the participant

        Returns:
            Join URL or None if not configured
        """
        if not self.livekit_config:
            # Return demo URL placeholder
            return f"https://meet.livekit.io/bravebird-demo-{session_id}"

        # In production, generate a proper token using livekit-server-sdk
        # token = api.AccessToken(self.livekit_config.api_key, self.livekit_config.api_secret)
        # token.with_identity(participant_name)
        # token.with_name(participant_name)
        # room_name = f"{self.livekit_config.room_prefix}{session_id}"
        # token.with_grants(api.VideoGrants(room_join=True, room=room_name))
        # jwt = token.to_jwt()
        # return f"{self.livekit_config.url}/room/{room_name}?token={jwt}"

        room_name = f"{self.livekit_config.room_prefix}{session_id}"
        return f"{self.livekit_config.url}/room/{room_name}"

    def open_livekit_in_browser(self, session_id: str) -> bool:
        """
        Open LiveKit room in browser for the candidate to join.

        Args:
            session_id: Voice session ID

        Returns:
            True if successful
        """
        url = self.get_livekit_join_url(session_id)
        if url:
            print(f"   🌐 Opening LiveKit room: {url}")
            webbrowser.open(url)
            return True
        return False

    def wait_for_completion(
        self,
        session_id: str,
        timeout_seconds: int = 300,
        poll_interval: float = 1.0
    ) -> Optional[VoiceSessionState]:
        """
        Wait for a voice session to complete.

        Args:
            session_id: Session to wait for
            timeout_seconds: Maximum wait time
            poll_interval: Polling interval

        Returns:
            Final session state
        """
        print(f"   ⏳ Waiting for voice collection to complete (timeout: {timeout_seconds}s)...")

        return self.shared_state.wait_for_completion(
            session_id,
            timeout_seconds=timeout_seconds,
            poll_interval=poll_interval
        )

    def get_collected_responses(self, session_id: str) -> Dict[str, str]:
        """
        Get collected responses from a session.

        Args:
            session_id: Voice session ID

        Returns:
            Dict of field_name -> response
        """
        state = self.shared_state.get_session(session_id)
        if state:
            return state.collected_responses
        return {}

    def simulate_voice_collection(
        self,
        questions: List[Dict[str, str]],
        job_title: str = "",
        company_name: str = "",
        candidate_context: str = ""
    ) -> Dict[str, str]:
        """
        Simulate voice collection using GPT-4o (for demos/testing).

        This generates realistic candidate responses without actual voice.

        Args:
            questions: Questions to answer
            job_title: Job title for context
            company_name: Company name for context
            candidate_context: Context about the simulated candidate

        Returns:
            Dict of field_name -> simulated response
        """
        if not self._openai_client:
            print("   ⚠️ OpenAI client not available for simulation")
            return {q.get("name", f"field_{i}"): f"[Placeholder for {q.get('name', 'field')}]"
                    for i, q in enumerate(questions)}

        print("\n   🎤 VOICE COLLECTION (Simulated Mode)")
        print("   " + "="*50)

        # Build simulation prompt
        questions_desc = "\n".join([
            f"- {q.get('name', 'field')}: {q.get('description', q.get('name', ''))}"
            for q in questions
        ])

        prompt = f"""You are simulating a job candidate responding to an HR phone screening.

JOB CONTEXT:
- Position: {job_title or 'the position'}
- Company: {company_name or 'the company'}

CANDIDATE CONTEXT:
{candidate_context or 'A qualified professional actively looking for new opportunities. Has relevant experience and is enthusiastic about the role.'}

QUESTIONS TO ANSWER:
{questions_desc}

Generate realistic, professional responses for each question as if you were a real candidate on a phone call.
Responses should be natural and conversational, varied (not generic templates).

Respond in JSON format with field names as keys:
{{
    "field_name": "natural response as spoken on phone",
    ...
}}"""

        try:
            print("   📞 Simulating candidate responses...")

            response = self._openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "Generate realistic job candidate responses for testing."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                max_tokens=1500,
                temperature=0.8,
            )

            result = json.loads(response.choices[0].message.content)

            for field_name, value in result.items():
                print(f"   ✅ {field_name}: {value}")

            print("   " + "="*50)
            print("   📋 Voice collection complete!\n")

            return result

        except Exception as e:
            print(f"   ❌ Simulation error: {e}")
            return {}

    def run_dynamic_voice_collection(
        self,
        screenshot,
        job_title: str = "",
        company_name: str = "",
        candidate_context: str = "",
        mode: str = "simulated",
        timeout_seconds: int = 300
    ) -> Dict[str, str]:
        """
        Run the complete dynamic voice collection flow.

        1. Analyze screenshot for form fields
        2. If questions detected, either:
           - Simulated mode: Generate responses with GPT-4o
           - LiveKit mode: Create session, open browser, wait for completion
        3. Return collected responses

        Args:
            screenshot: Current screen screenshot
            job_title: Job title for context
            company_name: Company name for context
            candidate_context: Context for simulation
            mode: "simulated" or "livekit"
            timeout_seconds: Timeout for LiveKit mode

        Returns:
            Dict of collected responses
        """
        print("\n" + "="*60)
        print("🔍 DYNAMIC VOICE COLLECTION")
        print("="*60)

        # Step 1: Analyze form
        print("\n📋 Analyzing form for questions...")
        analysis = self.analyze_current_form(
            screenshot,
            context=f"Job application for {job_title} at {company_name}"
        )

        print(f"   Form detected: {analysis.has_form}")
        print(f"   Has questions: {analysis.has_questions}")
        print(f"   Fields found: {len(analysis.fields)}")

        if not analysis.has_form or not analysis.has_questions:
            print("   ℹ️ No questions to collect - form may be file upload only")
            return {}

        # Convert detected fields to question format
        questions = self.form_analyzer.generate_voice_questions(analysis.fields)
        print(f"\n   📝 Questions to ask:")
        for q in questions:
            print(f"      - {q['name']}: {q['description'][:50]}...")

        # Step 2: Collect responses
        if mode == "simulated":
            return self.simulate_voice_collection(
                questions=questions,
                job_title=job_title,
                company_name=company_name,
                candidate_context=candidate_context
            )

        elif mode == "livekit":
            # Create session
            session_id = self.create_voice_session(
                questions=questions,
                job_title=job_title,
                company_name=company_name
            )

            # Open LiveKit in browser
            print("\n   🌐 Opening voice call interface...")
            self.open_livekit_in_browser(session_id)

            # Wait for completion
            final_state = self.wait_for_completion(session_id, timeout_seconds)

            if final_state and final_state.status == SessionStatus.COMPLETED:
                print("   ✅ Voice collection completed successfully!")
                return final_state.collected_responses
            else:
                print("   ⚠️ Voice collection did not complete")
                return self.get_collected_responses(session_id)

        else:
            raise ValueError(f"Unknown mode: {mode}")


# Convenience function
def collect_form_data_dynamically(
    screenshot,
    job_title: str = "",
    company_name: str = "",
    candidate_context: str = "",
    mode: str = "simulated"
) -> Dict[str, str]:
    """
    Convenience function for dynamic voice collection.

    Args:
        screenshot: Current screen screenshot
        job_title: Job title for context
        company_name: Company name for context
        candidate_context: Context for simulation
        mode: "simulated" or "livekit"

    Returns:
        Collected responses
    """
    controller = LiveKitController()
    return controller.run_dynamic_voice_collection(
        screenshot=screenshot,
        job_title=job_title,
        company_name=company_name,
        candidate_context=candidate_context,
        mode=mode
    )
