"""
Voice Agent Bridge for Bravebird Integration

Provides the interface between Bravebird's workflow executor and the
voice agent. Supports both real LiveKit calls and simulated mode for testing.
"""

import asyncio
import os
import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from .state import ConversationState, ConversationStep, CollectedField


class VoiceBridge:
    """
    Bridge between Bravebird executor and voice agent.

    Supports two modes:
    1. Simulated: Uses GPT-4o to simulate a voice conversation (for demos/testing)
    2. LiveKit: Real voice call via LiveKit WebRTC (requires microphone)
    """

    def __init__(
        self,
        mode: str = "simulated",
        openai_api_key: Optional[str] = None,
    ):
        """
        Initialize the voice bridge.

        Args:
            mode: "simulated" for GPT-based simulation, "livekit" for real calls
            openai_api_key: OpenAI API key (uses env var if not provided)
        """
        self.mode = mode
        self.api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None
        self.state: Optional[ConversationState] = None

    def collect_form_data(
        self,
        fields_to_collect: List[Dict[str, str]],
        job_title: str = "",
        company_name: str = "",
        candidate_context: str = "",
        timeout_seconds: int = 300,
    ) -> Dict[str, str]:
        """
        Collect form data via voice conversation.

        Args:
            fields_to_collect: List of dicts with 'name' and 'description' keys
            job_title: Job title for context
            company_name: Company name for context
            candidate_context: Additional context about the candidate
            timeout_seconds: Maximum time for collection

        Returns:
            Dictionary mapping field names to collected values
        """
        # Initialize state
        self.state = ConversationState(
            job_title=job_title,
            company_name=company_name,
            started_at=datetime.now(),
            fields_to_collect=[
                CollectedField(f["name"], f.get("description", f["name"]))
                for f in fields_to_collect
            ],
        )

        if self.mode == "simulated":
            return self._collect_simulated(candidate_context, timeout_seconds)
        elif self.mode == "livekit":
            return self._collect_livekit(timeout_seconds)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _collect_simulated(
        self,
        candidate_context: str,
        timeout_seconds: int,
    ) -> Dict[str, str]:
        """
        Simulate voice collection using GPT-4o text conversation.

        This mode simulates what a candidate would say based on context,
        useful for demos and testing without actual voice input.
        """
        if not self.client:
            print("   ⚠️ OpenAI client not available, using placeholder data")
            return self._generate_placeholder_data()

        print("\n   🎤 VOICE COLLECTION (Simulated Mode)")
        print("   " + "="*50)

        # Build the simulation prompt
        fields_desc = "\n".join([
            f"- {f.field_name}: {f.field_description}"
            for f in self.state.fields_to_collect
        ])

        simulation_prompt = f"""You are simulating a job candidate responding to an HR phone screening.

JOB CONTEXT:
- Position: {self.state.job_title or 'the position'}
- Company: {self.state.company_name or 'the company'}

CANDIDATE CONTEXT:
{candidate_context or 'A qualified professional actively looking for new opportunities.'}

INFORMATION TO PROVIDE:
{fields_desc}

Generate realistic, professional responses for each field as if you were a real candidate.
The responses should be natural and conversational, as if spoken on a phone call.

Respond in JSON format with field names as keys and responses as values.
Make the responses realistic and varied - not generic templates.

Example format:
{{
    "full_name": "Sarah Chen",
    "email": "sarah.chen@email.com",
    "phone": "+1 (555) 123-4567",
    ...
}}
"""

        try:
            print("   📞 Simulating candidate responses...")

            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are simulating a job candidate for testing purposes. Generate realistic responses."},
                    {"role": "user", "content": simulation_prompt}
                ],
                response_format={"type": "json_object"},
                max_tokens=1000,
                temperature=0.8,
            )

            result = json.loads(response.choices[0].message.content)

            # Store in state
            for field_name, value in result.items():
                self.state.record_response(field_name, str(value))
                print(f"   ✅ {field_name}: {value}")

            self.state.current_step = ConversationStep.COMPLETED
            self.state.completed_at = datetime.now()

            print("   " + "="*50)
            print("   📋 Voice collection complete!\n")

            return self.state.collected_data

        except Exception as e:
            print(f"   ❌ Simulation error: {e}")
            return self._generate_placeholder_data()

    def _collect_livekit(self, timeout_seconds: int) -> Dict[str, str]:
        """
        Collect data via real LiveKit voice call.

        This requires LiveKit server setup and microphone access.
        """
        print("\n   🎤 VOICE COLLECTION (LiveKit Mode)")
        print("   " + "="*50)
        print("   ⚠️ LiveKit mode requires additional setup.")
        print("   Please ensure LiveKit server is running and configured.")
        print("   " + "="*50)

        # For now, fall back to simulated mode
        # Full LiveKit integration would require:
        # 1. Starting LiveKit server
        # 2. Creating a room
        # 3. Connecting the agent
        # 4. Waiting for user to join and speak
        # 5. Collecting responses in real-time

        print("   📝 Falling back to simulated mode for demo...")
        return self._collect_simulated("", timeout_seconds)

    def _generate_placeholder_data(self) -> Dict[str, str]:
        """Generate placeholder data when no API is available."""
        placeholders = {
            "full_name": "John Smith",
            "email": "john.smith@example.com",
            "phone": "+1 (555) 000-0000",
            "current_role": "Software Developer at Tech Corp",
            "years_experience": "5 years",
            "why_interested": "Excited about the role and company mission",
            "availability": "2 weeks notice",
            "salary_expectation": "$100,000 - $120,000",
        }

        result = {}
        for field in self.state.fields_to_collect:
            if field.field_name in placeholders:
                result[field.field_name] = placeholders[field.field_name]
            else:
                result[field.field_name] = f"[Placeholder for {field.field_name}]"

        return result

    def get_state(self) -> Optional[ConversationState]:
        """Get the current conversation state."""
        return self.state


def collect_form_data_via_voice(
    fields: List[Dict[str, str]],
    job_title: str = "",
    company_name: str = "",
    candidate_context: str = "",
    mode: str = "simulated",
) -> Dict[str, str]:
    """
    Convenience function to collect form data via voice.

    Args:
        fields: List of dicts with 'name' and 'description' keys
        job_title: Job title for context
        company_name: Company name for context
        candidate_context: Additional context about the candidate
        mode: "simulated" or "livekit"

    Returns:
        Dictionary of collected field values
    """
    bridge = VoiceBridge(mode=mode)
    return bridge.collect_form_data(
        fields_to_collect=fields,
        job_title=job_title,
        company_name=company_name,
        candidate_context=candidate_context,
    )


# Demo/test function
if __name__ == "__main__":
    # Test the voice bridge in simulated mode
    print("Testing Voice Bridge...")

    fields = [
        {"name": "full_name", "description": "Your full legal name"},
        {"name": "email", "description": "Your email address"},
        {"name": "phone", "description": "Your phone number"},
        {"name": "years_experience", "description": "Years of relevant experience"},
        {"name": "why_interested", "description": "Why are you interested in this role"},
    ]

    result = collect_form_data_via_voice(
        fields=fields,
        job_title="Senior Software Engineer",
        company_name="Acme Corp",
        candidate_context="Experienced backend developer with Python expertise",
    )

    print("\nCollected Data:")
    for key, value in result.items():
        print(f"  {key}: {value}")
