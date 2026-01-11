"""
Aura: Multimodal Semantic Task Agent

Main entry point for the Aura agent system.
Provides CLI interface for recording, learning, and executing workflows.
"""

import os
import sys
import json
import signal
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from recorder import DemoRecorder
from compiler import DeepgramTranscriber, WorkflowCompiler, Workflow
from executor import WorkflowExecutor

console = Console()


def get_data_dir() -> Path:
    """Get the data directory path."""
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


def get_recordings_dir() -> Path:
    """Get the recordings directory path."""
    recordings_dir = get_data_dir() / "recordings"
    recordings_dir.mkdir(exist_ok=True)
    return recordings_dir


def get_workflows_dir() -> Path:
    """Get the workflows directory path."""
    workflows_dir = get_data_dir() / "workflows"
    workflows_dir.mkdir(exist_ok=True)
    return workflows_dir


@click.group()
@click.version_option(version="1.0.0", prog_name="Aura")
def cli():
    """
    🦅 Aura: Multimodal Semantic Task Agent
    
    A system that learns computer tasks from demonstrations and automates them.
    
    \b
    Commands:
      record  - Record a new task demonstration
      learn   - Learn a workflow from a recording
      execute - Execute a learned workflow
      list    - List available recordings and workflows
    """
    pass


@cli.command()
@click.option(
    "--name", "-n",
    default=None,
    help="Name for the recording (default: timestamp)"
)
@click.option(
    "--output", "-o",
    default=None,
    help="Output directory (default: data/recordings/<name>)"
)
def record(name: Optional[str], output: Optional[str]):
    """
    📹 Record a new task demonstration.
    
    This will capture:
    - Your voice (for guidance and intent)
    - Mouse clicks and keyboard events
    - Screenshots at key moments
    
    Press Ctrl+C to stop recording.
    """
    # Generate name if not provided
    if name is None:
        name = datetime.now().strftime("demo_%Y%m%d_%H%M%S")
    
    # Set output directory
    if output is None:
        output = str(get_recordings_dir() / name)
    
    console.print(Panel.fit(
        "[bold green]🎬 AURA DEMO RECORDER[/bold green]\n\n"
        f"Recording: [cyan]{name}[/cyan]\n"
        f"Output: [dim]{output}[/dim]\n\n"
        "[yellow]Perform your task and speak to provide guidance.[/yellow]\n"
        "[red]Press Ctrl+C to stop recording.[/red]",
        title="Ready to Record"
    ))
    
    recorder = DemoRecorder(output_dir=output)
    
    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        console.print("\n[yellow]Stopping recording...[/yellow]")
        try:
            metadata = recorder.stop()
            console.print(Panel.fit(
                f"[green]✅ Recording saved![/green]\n\n"
                f"Duration: {metadata['duration']:.1f}s\n"
                f"Events: {metadata['event_count']}\n"
                f"Location: [dim]{output}[/dim]",
                title="Recording Complete"
            ))
        except Exception as e:
            console.print(f"[red]Error stopping recording: {e}[/red]")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Start recording
    recorder.start()
    
    # Keep running until interrupted
    console.print("\n[bold]Recording in progress...[/bold]\n")
    try:
        signal.pause()
    except AttributeError:
        # Windows doesn't have signal.pause
        import time
        while recorder.is_recording:
            time.sleep(0.1)


@cli.command()
@click.argument("recording_path")
@click.option(
    "--name", "-n",
    default=None,
    help="Name for the workflow (default: derived from recording)"
)
@click.option(
    "--output", "-o",
    default=None,
    help="Output path for workflow (default: data/workflows/<name>.json)"
)
def learn(recording_path: str, name: Optional[str], output: Optional[str]):
    """
    🧠 Learn a workflow from a recording.
    
    RECORDING_PATH: Path to the recording directory
    
    This will:
    1. Transcribe the audio using Deepgram
    2. Align voice guidance with visual events
    3. Use GPT-4o to generate a semantic workflow
    """
    recording_dir = Path(recording_path)
    
    if not recording_dir.exists():
        # Try looking in recordings directory
        recording_dir = get_recordings_dir() / recording_path
        if not recording_dir.exists():
            console.print(f"[red]Recording not found: {recording_path}[/red]")
            return
    
    console.print(Panel.fit(
        f"[bold blue]🧠 AURA LEARNING[/bold blue]\n\n"
        f"Recording: [cyan]{recording_dir}[/cyan]",
        title="Learning from Demonstration"
    ))
    
    import time
    start_time = time.time()
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        # Step 1: Transcribe audio (skip if already exists)
        task1 = progress.add_task("[cyan]Transcribing audio...", total=None)
        
        transcribe_start = time.time()
        audio_path = recording_dir / "audio.wav"
        transcript_path = recording_dir / "transcript.json"
        
        if transcript_path.exists():
            progress.update(task1, description="[green]✓ Audio transcribed (cached)")
        elif audio_path.exists():
            try:
                transcriber = DeepgramTranscriber()
                transcript = transcriber.transcribe(str(audio_path))
                transcriber.save_transcript(
                    transcript,
                    str(transcript_path)
                )
                transcribe_time = time.time() - transcribe_start
                progress.update(task1, description=f"[green]✓ Audio transcribed ({transcribe_time:.1f}s)")
            except Exception as e:
                console.print(f"[yellow]Warning: Transcription failed: {e}[/yellow]")
                progress.update(task1, description="[yellow]⚠ Transcription skipped")
        else:
            progress.update(task1, description="[yellow]⚠ No audio file found")
        
        # Step 2: Compile workflow
        task2 = progress.add_task("[cyan]Generating workflow...", total=None)
        
        compile_start = time.time()
        try:
            # Use recording folder name as workflow name if not provided
            workflow_name = name or recording_dir.name
            
            compiler = WorkflowCompiler()
            workflow = compiler.compile(str(recording_dir), workflow_name)
            
            # Determine output path - use recording name, not GPT-generated name
            if output is None:
                output = str(get_workflows_dir() / f"{workflow_name}.json")
            
            compiler.save_workflow(workflow, output)
            compile_time = time.time() - compile_start
            progress.update(task2, description=f"[green]✓ Workflow generated ({compile_time:.1f}s)")
            
        except Exception as e:
            console.print(f"[red]Error generating workflow: {e}[/red]")
            import traceback
            traceback.print_exc()
            return
    
    total_time = time.time() - start_time
    console.print(f"\n[bold]⏱️  Total time: {total_time:.1f}s[/bold]")
    
    # Display workflow summary
    table = Table(title="Generated Workflow")
    table.add_column("Step", style="cyan", width=6)
    table.add_column("Action", style="green", width=12)
    table.add_column("Intent", style="white")
    
    for step in workflow.steps:
        table.add_row(
            str(step.step_number),
            step.action_type.value,
            step.intent[:50] + "..." if len(step.intent) > 50 else step.intent
        )
    
    console.print(table)
    
    if workflow.variables:
        console.print("\n[bold]Variables:[/bold]")
        for var, desc in workflow.variables.items():
            default = workflow.default_values.get(var, "N/A")
            console.print(f"  • [cyan]{var}[/cyan]: {desc} (default: [dim]{default}[/dim])")
    
    console.print(f"\n[green]✅ Workflow saved to: {output}[/green]")


@cli.command()
@click.argument("workflow_path")
@click.option(
    "--var", "-v",
    multiple=True,
    help="Set a variable (format: name=value)"
)
@click.option(
    "--dry-run", "-d",
    is_flag=True,
    help="Show what would be done without actually executing"
)
@click.option(
    "--fast", "-f",
    is_flag=True,
    help="Fast mode: skip verification steps (much faster but no error checking)"
)
@click.option(
    "--expand/--no-expand", "-e/-E",
    default=False,
    help="Expand search queries using LLM (default: disabled)"
)
@click.option(
    "--autonomous/--no-autonomous", "-a/-A",
    default=True,
    help="Enable autonomous mode: AI will adaptively find missing info (default: enabled)"
)
@click.option(
    "--voice-mode", "-m",
    type=click.Choice(["simulated", "livekit"]),
    default="simulated",
    help="Voice collection mode: 'simulated' (GPT generates responses) or 'livekit' (real voice calls)"
)
def execute(workflow_path: str, var: tuple, dry_run: bool, fast: bool, expand: bool, autonomous: bool, voice_mode: str):
    """
    🚀 Execute a learned workflow.

    WORKFLOW_PATH: Path to the workflow JSON file

    \b
    Examples:
      aura execute search_workflow.json -v search_query="pizza in San Jose"
      aura execute my_workflow.json --dry-run
      aura execute my_workflow.json --fast  # Skip verification for speed
      aura execute my_workflow.json --no-expand  # Disable query expansion
      aura execute job_application_smart.json -m livekit  # Use real voice calls
    """
    workflow_file = Path(workflow_path)
    
    if not workflow_file.exists():
        # Try looking in workflows directory
        workflow_file = get_workflows_dir() / workflow_path
        if not workflow_file.exists():
            console.print(f"[red]Workflow not found: {workflow_path}[/red]")
            return
    
    # Load workflow
    workflow = WorkflowCompiler.load_workflow(str(workflow_file))
    
    # Parse variables
    variables = {}
    for v in var:
        if "=" in v:
            key, value = v.split("=", 1)
            variables[key] = value
    
    # Merge with defaults
    final_vars = {**workflow.default_values, **variables}
    
    console.print(Panel.fit(
        f"[bold green]🚀 AURA EXECUTION[/bold green]\n\n"
        f"Workflow: [cyan]{workflow.name}[/cyan]\n"
        f"Description: {workflow.description}\n"
        f"Steps: {len(workflow.steps)}\n"
        f"Dry Run: {'Yes' if dry_run else 'No'}\n"
        f"Fast Mode: {'Yes (no verification)' if fast else 'No'}\n"
        f"Query Expansion: {'Yes' if expand else 'No (user query unchanged)'}\n"
        f"Autonomous Mode: {'Yes (AI-guided recovery)' if autonomous else 'No'}\n"
        f"Voice Mode: {'🎙️ LiveKit (real voice)' if voice_mode == 'livekit' else '🤖 Simulated (GPT)'}",
        title="Ready to Execute"
    ))
    
    if final_vars:
        console.print("\n[bold]Variables:[/bold]")
        for key, value in final_vars.items():
            console.print(f"  • [cyan]{key}[/cyan] = [green]{value}[/green]")
    
    if voice_mode == "livekit":
        console.print("\n[bold yellow]🎙️  LiveKit Voice Mode[/bold yellow]")
        console.print("[dim]Make sure the LiveKit agent is running:[/dim]")
        console.print("[cyan]  cd voice_agent && python3 agent.py dev[/cyan]")
        console.print("[dim]Or it will be auto-started when needed.[/dim]")
    
    if not dry_run:
        console.print("\n[yellow]⚠️  Move mouse to screen corner to abort![/yellow]")
        console.print("[dim]Starting in 3 seconds...[/dim]\n")
        import time
        time.sleep(3)
    
    # Execute - pass verify_steps based on --fast flag
    executor = WorkflowExecutor(verify_steps=not fast, voice_mode=voice_mode)
    result = executor.execute(
        workflow,
        variables,
        dry_run=dry_run,
        expand_queries=expand,
        autonomous=autonomous
    )
    
    # Save result
    result_path = get_data_dir() / "executions" / f"{workflow.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    executor.save_result(result, str(result_path))
    
    # Display result
    status_color = "green" if result.success else "red"
    status_icon = "✅" if result.success else "❌"
    
    console.print(Panel.fit(
        f"[bold {status_color}]{status_icon} Execution {'Successful' if result.success else 'Failed'}[/bold {status_color}]\n\n"
        f"Steps Completed: {result.completed_steps}/{result.total_steps}\n"
        f"Duration: {result.total_duration:.2f}s\n"
        f"Result saved: [dim]{result_path}[/dim]",
        title="Execution Complete"
    ))


@cli.command("list")
@click.option(
    "--recordings", "-r",
    is_flag=True,
    help="List recordings only"
)
@click.option(
    "--workflows", "-w",
    is_flag=True,
    help="List workflows only"
)
def list_items(recordings: bool, workflows: bool):
    """
    📋 List available recordings and workflows.
    """
    show_all = not recordings and not workflows
    
    if show_all or recordings:
        recordings_dir = get_recordings_dir()
        recording_dirs = [d for d in recordings_dir.iterdir() if d.is_dir()]
        
        if recording_dirs:
            table = Table(title="📹 Recordings")
            table.add_column("Name", style="cyan")
            table.add_column("Date", style="dim")
            table.add_column("Events", style="green")
            table.add_column("Duration", style="yellow")
            
            for rec_dir in sorted(recording_dirs):
                metadata_file = rec_dir / "metadata.json"
                if metadata_file.exists():
                    with open(metadata_file) as f:
                        metadata = json.load(f)
                    table.add_row(
                        rec_dir.name,
                        metadata.get("recording_id", "N/A"),
                        str(metadata.get("event_count", 0)),
                        f"{metadata.get('duration', 0):.1f}s"
                    )
                else:
                    table.add_row(rec_dir.name, "N/A", "N/A", "N/A")
            
            console.print(table)
        else:
            console.print("[dim]No recordings found.[/dim]")
    
    if show_all or workflows:
        if show_all:
            console.print()
        
        workflows_dir = get_workflows_dir()
        workflow_files = list(workflows_dir.glob("*.json"))
        
        if workflow_files:
            table = Table(title="🔧 Workflows")
            table.add_column("Name", style="cyan")
            table.add_column("Description", style="white")
            table.add_column("Steps", style="green")
            table.add_column("Variables", style="yellow")
            
            for wf_file in sorted(workflow_files):
                try:
                    workflow = WorkflowCompiler.load_workflow(str(wf_file))
                    table.add_row(
                        wf_file.stem,
                        workflow.description[:40] + "..." if len(workflow.description) > 40 else workflow.description,
                        str(len(workflow.steps)),
                        ", ".join(workflow.variables.keys()) or "None"
                    )
                except Exception:
                    table.add_row(wf_file.stem, "[red]Error loading[/red]", "N/A", "N/A")
            
            console.print(table)
        else:
            console.print("[dim]No workflows found.[/dim]")


@cli.command()
@click.argument("workflow_path")
def show(workflow_path: str):
    """
    🔍 Show detailed information about a workflow.
    
    WORKFLOW_PATH: Path to the workflow JSON file
    """
    workflow_file = Path(workflow_path)
    
    if not workflow_file.exists():
        workflow_file = get_workflows_dir() / workflow_path
        if not workflow_file.exists():
            console.print(f"[red]Workflow not found: {workflow_path}[/red]")
            return
    
    workflow = WorkflowCompiler.load_workflow(str(workflow_file))
    
    console.print(Panel.fit(
        f"[bold cyan]{workflow.name}[/bold cyan]\n\n"
        f"{workflow.description}",
        title="Workflow Details"
    ))
    
    if workflow.variables:
        console.print("\n[bold]Variables:[/bold]")
        for var, desc in workflow.variables.items():
            default = workflow.default_values.get(var, "N/A")
            console.print(f"  • [cyan]{var}[/cyan]: {desc}")
            console.print(f"    Default: [dim]{default}[/dim]")
    
    console.print("\n[bold]Steps:[/bold]")
    for step in workflow.steps:
        console.print(f"\n  [cyan]Step {step.step_number}[/cyan]: {step.intent}")
        console.print(f"    Action: [green]{step.action_type.value}[/green]")
        console.print(f"    Target: [dim]{step.target_description}[/dim]")
        if step.value:
            console.print(f"    Value: [yellow]{step.value}[/yellow]")
        if step.verification:
            console.print(f"    Verify: [dim]{step.verification}[/dim]")


if __name__ == "__main__":
    cli()
