#!/usr/bin/env python3
"""
Voice Agent Runner

This script is launched as a subprocess by the executor.
It runs the voice agent (simulated or LiveKit) and streams
results back via WebSocket.
"""

import sys
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Import our realtime client
from voice_agent.realtime_bridge import VoiceAgentClient, MessageType


def run_simulated_voice_session(
    client: VoiceAgentClient,
    questions: List[Dict[str, str]],
    job_title: str,
    company_name: str
) -> Dict[str, str]:
    """
    Run a simulated voice session using GPT-4o.
    
    This simulates what a candidate would say, useful for demos and testing.
    Streams results back to the executor in real-time.
    """
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    collected = {}
    
    # Simulate agent greeting
    greeting = f"Hi, I'm calling about your application for the {job_title} position{f' at {company_name}' if company_name else ''}. I just need to collect a few details."
    client.send_transcription("agent", greeting)
    time.sleep(0.5)
    
    # Ask each question and simulate response
    for i, q in enumerate(questions):
        field_name = q.get("name", f"field_{i}")
        description = q.get("description", field_name)
        
        # Agent asks the question
        question_text = _generate_question(description, field_name)
        client.send_question_asked(field_name, question_text)
        client.send_transcription("agent", question_text)
        time.sleep(0.3)
        
        # Simulate candidate response using GPT
        response = _simulate_candidate_response(
            openai_client,
            field_name,
            description,
            job_title,
            company_name
        )
        
        # Stream the response
        client.send_transcription("candidate", response)
        time.sleep(0.2)
        
        # Record the answer
        collected[field_name] = response
        client.send_answer_collected(field_name, response)
        
        # Agent acknowledgment
        if i < len(questions) - 1:
            ack = _generate_acknowledgment(field_name, response)
            client.send_transcription("agent", ack)
            time.sleep(0.2)
    
    # Final summary
    summary = "Thank you for providing all that information! Let me confirm what I have..."
    client.send_transcription("agent", summary)
    time.sleep(0.3)
    
    closing = "Everything looks great. We'll be in touch soon about next steps. Have a wonderful day!"
    client.send_transcription("agent", closing)
    
    return collected


def _generate_question(description: str, field_name: str) -> str:
    """Generate a natural question from a field description."""
    # Map common field names to natural questions
    question_templates = {
        "full_name": "Could you please tell me your full name?",
        "name": "What's your name?",
        "email": "What's the best email address to reach you at?",
        "phone": "What phone number should we use to contact you?",
        "current_role": "What's your current role and company?",
        "years_experience": "How many years of relevant experience do you have?",
        "why_interested": "What interests you about this particular role?",
        "availability": "When would you be able to start if selected?",
        "salary_expectation": "What are your salary expectations for this position?",
        "notice_period": "What's your notice period at your current job?",
        "location": "Where are you currently located?",
        "work_authorization": "Are you authorized to work in this location?",
        "remote_preference": "Do you prefer remote, hybrid, or on-site work?",
    }
    
    # Check for exact match
    if field_name.lower() in question_templates:
        return question_templates[field_name.lower()]
    
    # Check for partial match
    for key, question in question_templates.items():
        if key in field_name.lower():
            return question
    
    # Fall back to description
    if description and description != field_name:
        return f"Could you tell me about {description.lower()}?"
    
    return f"Could you tell me about your {field_name.replace('_', ' ')}?"


def _generate_acknowledgment(field_name: str, response: str) -> str:
    """Generate a natural acknowledgment of the response."""
    acks = [
        "Great, thank you!",
        "Perfect, got it.",
        "Thanks for sharing that.",
        "Excellent, that's helpful.",
        "Wonderful, thank you.",
        "Got it, thank you!",
    ]
    import random
    return random.choice(acks)


def _simulate_candidate_response(
    client: OpenAI,
    field_name: str,
    description: str,
    job_title: str,
    company_name: str
) -> str:
    """Use GPT to simulate a realistic candidate response."""
    
    prompt = f"""You are simulating a job candidate in a phone screening interview.

Position: {job_title}
Company: {company_name}

The HR assistant just asked about: {description}
Field name: {field_name}

Generate a realistic, natural spoken response as if you were a qualified candidate.
Keep it conversational and brief (1-2 sentences for simple fields, 2-3 for complex ones).
Don't use quotation marks around your response.

Response:"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Generate realistic job candidate responses. Be natural and conversational."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.8,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error generating response: {e}")
        return f"[Response for {field_name}]"


def check_livekit_agent_running() -> bool:
    """Check if the LiveKit agent is running by checking for the process."""
    import subprocess
    try:
        result = subprocess.run(
            ["pgrep", "-f", "agent.py.*dev"],
            capture_output=True,
            text=True
        )
        return result.returncode == 0
    except:
        return False


def start_livekit_agent() -> Optional[int]:
    """
    Start the LiveKit agent in a new terminal window.
    Returns the process ID if successful.
    """
    import subprocess
    import platform
    
    agent_path = Path(__file__).parent / "agent.py"
    
    print(f"\n{'='*60}")
    print("STARTING LIVEKIT VOICE AGENT")
    print(f"{'='*60}")
    
    if platform.system() == "Darwin":  # macOS
        # Use osascript to open a new terminal
        script = f'''
        tell application "Terminal"
            activate
            do script "cd {agent_path.parent} && python3 agent.py dev"
        end tell
        '''
        subprocess.run(["osascript", "-e", script])
        print("✓ Opened new Terminal window with LiveKit agent")
        
    elif platform.system() == "Linux":
        # Try common terminal emulators
        terminals = [
            ["gnome-terminal", "--", "python3", str(agent_path), "dev"],
            ["xterm", "-e", f"cd {agent_path.parent} && python3 agent.py dev"],
            ["konsole", "-e", f"cd {agent_path.parent} && python3 agent.py dev"],
        ]
        for term_cmd in terminals:
            try:
                subprocess.Popen(term_cmd, cwd=agent_path.parent)
                print(f"✓ Opened {term_cmd[0]} with LiveKit agent")
                break
            except FileNotFoundError:
                continue
    else:
        print("⚠ Please manually run the LiveKit agent in a separate terminal:")
        print(f"   cd {agent_path.parent}")
        print(f"   python3 agent.py dev")
    
    # Give the agent time to start
    print("Waiting for agent to initialize...")
    time.sleep(5)
    return None


def run_livekit_voice_session(
    client: VoiceAgentClient,
    session_id: str,
    questions: List[Dict[str, str]],
    job_title: str,
    company_name: str,
    auto_start_agent: bool = True
) -> Dict[str, str]:
    """
    Run a real LiveKit voice session.
    
    This starts the actual voice agent and waits for user voice input.
    Results are streamed back via WebSocket.
    
    IMPORTANT: The LiveKit agent must be running! Either:
    1. Set auto_start_agent=True (default) to auto-launch it
    2. Or manually run: cd voice_agent && python3 agent.py dev
    """
    # Check if LiveKit is available
    try:
        from livekit import agents
        LIVEKIT_AVAILABLE = True
    except ImportError:
        LIVEKIT_AVAILABLE = False
    
    if not LIVEKIT_AVAILABLE:
        print("⚠ LiveKit SDK not installed!")
        print("  Install with: pip install livekit-agents livekit-plugins-deepgram livekit-plugins-openai livekit-plugins-elevenlabs livekit-plugins-silero")
        print("  Falling back to simulated mode...")
        return run_simulated_voice_session(client, questions, job_title, company_name)
    
    # Check if agent is running
    if not check_livekit_agent_running():
        if auto_start_agent:
            print("LiveKit agent not running, starting it...")
            start_livekit_agent()
        else:
            print("\n" + "="*60)
            print("⚠ LIVEKIT AGENT NOT RUNNING!")
            print("="*60)
            print("Please run in a separate terminal:")
            print("  cd voice_agent")
            print("  python3 agent.py dev")
            print("="*60 + "\n")
            
            # Wait and check again
            print("Waiting 30 seconds for agent to start...")
            for i in range(30):
                time.sleep(1)
                if check_livekit_agent_running():
                    print("✓ Agent detected!")
                    break
                if i % 5 == 0:
                    print(f"  Still waiting... ({30-i}s)")
            else:
                print("Agent not started. Falling back to simulated mode.")
                return run_simulated_voice_session(client, questions, job_title, company_name)
    
    # Set up shared state for the agent to use
    from voice_agent.shared_state import get_shared_state_manager, SessionStatus
    
    manager = get_shared_state_manager()
    manager.create_session(
        session_id=session_id,
        questions=questions,
        job_title=job_title,
        company_name=company_name
    )
    
    # Open browser for user to join
    import webbrowser
    livekit_url = os.getenv("LIVEKIT_URL", "https://meet.livekit.io")
    room_url = f"{livekit_url}/bravebird-{session_id}"
    
    print(f"\n{'='*60}")
    print("VOICE CALL READY")
    print(f"{'='*60}")
    print(f"Room URL: {room_url}")
    print("Opening browser...")
    print(f"{'='*60}\n")
    
    webbrowser.open(room_url)
    
    client.send_transcription("system", f"Please join the voice call at: {room_url}")
    
    # Poll shared state for updates and stream them back
    collected = {}
    start_time = time.time()
    timeout = 300  # 5 minutes
    
    last_response_count = 0
    
    while time.time() - start_time < timeout:
        state = manager.get_session(session_id)
        
        if state is None:
            time.sleep(1)
            continue
        
        # Check for new responses
        if len(state.collected_responses) > last_response_count:
            for field_name, value in state.collected_responses.items():
                if field_name not in collected:
                    collected[field_name] = value
                    client.send_answer_collected(field_name, value)
                    print(f"  ✓ Collected: {field_name}")
            last_response_count = len(state.collected_responses)
        
        # Check for completion
        if state.status == SessionStatus.COMPLETED:
            collected = state.collected_responses
            print("\n✓ Voice session completed!")
            break
        elif state.status == SessionStatus.FAILED:
            client.send_session_failed(state.error or "Session failed")
            return collected
        
        time.sleep(0.5)
    
    return collected


def main():
    if len(sys.argv) < 2:
        print("Usage: agent_runner.py <config_path>")
        sys.exit(1)
    
    config_path = Path(sys.argv[1])
    
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)
    
    # Load config
    with open(config_path) as f:
        config = json.load(f)
    
    session_id = config["session_id"]
    questions = config["questions"]
    job_title = config.get("job_title", "")
    company_name = config.get("company_name", "")
    mode = config.get("mode", "simulated")
    server_url = config.get("server_url", "ws://localhost:8765")
    auto_start_agent = config.get("auto_start_agent", True)
    
    print(f"\n{'='*60}")
    print(f"VOICE AGENT RUNNER")
    print(f"{'='*60}")
    print(f"  Session: {session_id}")
    print(f"  Mode: {mode}")
    print(f"  Questions: {len(questions)}")
    print(f"  Server: {server_url}")
    if mode == "livekit":
        print(f"  Auto-start agent: {auto_start_agent}")
    print(f"{'='*60}\n")
    
    # Connect to executor's WebSocket server
    client = VoiceAgentClient(server_url=server_url)
    
    if not client.connect(session_id):
        print("Failed to connect to executor")
        sys.exit(1)
    
    try:
        # Run the appropriate mode
        if mode == "simulated":
            collected = run_simulated_voice_session(
                client, questions, job_title, company_name
            )
        elif mode == "livekit":
            collected = run_livekit_voice_session(
                client, session_id, questions, job_title, company_name,
                auto_start_agent=auto_start_agent
            )
        else:
            print(f"Unknown mode: {mode}")
            client.send_session_failed(f"Unknown mode: {mode}")
            sys.exit(1)
        
        # Send completion
        client.send_session_completed(collected)
        print(f"Voice session completed. Collected {len(collected)} answers.")
        
    except Exception as e:
        print(f"Error in voice session: {e}")
        import traceback
        traceback.print_exc()
        client.send_session_failed(str(e))
        sys.exit(1)
    finally:
        client.disconnect()
    
    # Cleanup config file
    try:
        config_path.unlink()
    except:
        pass


if __name__ == "__main__":
    main()
