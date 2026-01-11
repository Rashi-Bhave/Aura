"""
Interaction Tracker Module

Captures mouse clicks, keyboard events, and screenshots during demonstration.
Creates a multimodal log for the learning phase.
"""

import os
import json
import time
import threading
import queue
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, asdict, field

import mss
import mss.tools
from PIL import Image
from pynput import mouse, keyboard

from .audio import AudioRecorder


@dataclass
class InteractionEvent:
    """Represents a single user interaction event."""
    timestamp: float  # Epoch time
    relative_time: float  # Time since recording started
    event_type: str  # "click", "double_click", "scroll", "key", "type"
    coords: Optional[Tuple[int, int]] = None  # Mouse coordinates
    button: Optional[str] = None  # Mouse button
    key: Optional[str] = None  # Key pressed
    text: Optional[str] = None  # Text typed (aggregated)
    screenshot_path: Optional[str] = None  # Path to screenshot
    metadata: Dict[str, Any] = field(default_factory=dict)


class InteractionTracker:
    """
    Tracks user interactions (mouse/keyboard) and captures screenshots.
    
    Features:
    - Mouse click detection with coordinates
    - Keyboard event logging
    - Automatic screenshot on click events
    - Thread-safe event logging
    """
    
    def __init__(
        self,
        output_dir: str,
        capture_screenshots: bool = True,
        screenshot_delay: float = 0.1  # Delay before screenshot to capture result
    ):
        """
        Initialize the interaction tracker.
        
        Args:
            output_dir: Directory to save screenshots and logs
            capture_screenshots: Whether to capture screenshots on events
            screenshot_delay: Delay before taking screenshot (to capture UI change)
        """
        self.output_dir = Path(output_dir)
        self.screenshots_dir = self.output_dir / "screenshots"
        self.capture_screenshots = capture_screenshots
        self.screenshot_delay = screenshot_delay
        
        self._tracking = False
        self._start_time: float = 0
        self._events: List[InteractionEvent] = []
        self._events_lock = threading.Lock()

        self._mouse_listener: Optional[mouse.Listener] = None
        self._keyboard_listener: Optional[keyboard.Listener] = None
        self._current_text_buffer: str = ""
        self._last_key_time: float = 0
        self._text_timeout: float = 1.0  # Aggregate typing within this window

        # Screenshot capture (non-blocking)
        self._sct = None
        self._screenshot_counter = 0
        self._screenshot_queue: queue.Queue = queue.Queue()
        self._screenshot_thread: Optional[threading.Thread] = None
        self._screenshot_stop_event = threading.Event()
        
    def _ensure_dirs(self):
        """Create output directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)

    def _screenshot_worker(self):
        """Background worker thread for capturing screenshots without blocking event handlers."""
        # Each thread needs its own mss instance
        worker_sct = mss.mss()

        while not self._screenshot_stop_event.is_set():
            try:
                # Wait for a screenshot request with timeout
                request = self._screenshot_queue.get(timeout=0.1)
                if request is None:  # Poison pill to stop
                    break

                event_index, event_type = request

                # Small delay to capture the result of the action
                time.sleep(self.screenshot_delay)

                # Capture the entire screen
                monitor = worker_sct.monitors[0]
                screenshot = worker_sct.grab(monitor)

                # Generate filename with timestamp
                with self._events_lock:
                    self._screenshot_counter += 1
                    counter = self._screenshot_counter

                timestamp = int(time.time() * 1000)
                filename = f"frame_{timestamp}_{counter:04d}.png"
                filepath = self.screenshots_dir / filename

                # Save screenshot
                mss.tools.to_png(screenshot.rgb, screenshot.size, output=str(filepath))

                # Update the event with the screenshot path
                with self._events_lock:
                    if event_index < len(self._events):
                        self._events[event_index].screenshot_path = str(filepath)

            except queue.Empty:
                continue
            except Exception as e:
                print(f"Screenshot worker error: {e}")

        worker_sct.close()

    def _queue_screenshot(self, event_index: int, event_type: str = "event"):
        """Queue a screenshot request to be processed by the background worker."""
        if self.capture_screenshots and self._screenshot_thread and self._screenshot_thread.is_alive():
            self._screenshot_queue.put((event_index, event_type))

    def _capture_screenshot_sync(self, event_type: str = "event") -> Optional[str]:
        """
        Capture a screenshot synchronously (for start/end events only).

        Args:
            event_type: Type of event triggering the screenshot

        Returns:
            Path to the saved screenshot
        """
        if not self.capture_screenshots:
            return None

        try:
            # Use a temporary mss instance for sync capture
            with mss.mss() as sct:
                # Small delay to capture the result of the action
                time.sleep(self.screenshot_delay)

                # Capture the entire screen
                monitor = sct.monitors[0]
                screenshot = sct.grab(monitor)

                # Generate filename with timestamp
                self._screenshot_counter += 1
                timestamp = int(time.time() * 1000)
                filename = f"frame_{timestamp}_{self._screenshot_counter:04d}.png"
                filepath = self.screenshots_dir / filename

                # Save screenshot
                mss.tools.to_png(screenshot.rgb, screenshot.size, output=str(filepath))

                return str(filepath)

        except Exception as e:
            print(f"Screenshot error: {e}")
            return None
    
    def _add_event(self, event: InteractionEvent):
        """Thread-safe event addition."""
        with self._events_lock:
            self._events.append(event)
    
    def _on_click(self, x: int, y: int, button: mouse.Button, pressed: bool):
        """Handle mouse click events (non-blocking)."""
        if not self._tracking or not pressed:
            return

        # Flush any pending text before logging the click
        # This ensures typed text is captured before clicks that follow typing
        self._flush_text_buffer()

        current_time = time.time()
        relative_time = current_time - self._start_time

        # Create event immediately without waiting for screenshot
        event = InteractionEvent(
            timestamp=current_time,
            relative_time=relative_time,
            event_type="click",
            coords=(x, y),
            button=button.name,
            screenshot_path=None  # Will be filled in asynchronously
        )

        # Add event and get its index for screenshot association
        with self._events_lock:
            event_index = len(self._events)
            self._events.append(event)

        # Queue screenshot capture (non-blocking)
        self._queue_screenshot(event_index, "click")

        print(f"🖱️  Click at ({x}, {y}) - {button.name}")
    
    def _on_scroll(self, x: int, y: int, dx: int, dy: int):
        """Handle mouse scroll events."""
        if not self._tracking:
            return
        
        relative_time = time.time() - self._start_time
        
        event = InteractionEvent(
            timestamp=time.time(),
            relative_time=relative_time,
            event_type="scroll",
            coords=(x, y),
            metadata={"dx": dx, "dy": dy}
        )
        
        self._add_event(event)
    
    def _flush_text_buffer(self):
        """Flush accumulated text as a single event (non-blocking)."""
        if self._current_text_buffer:
            current_time = time.time()
            relative_time = current_time - self._start_time

            event = InteractionEvent(
                timestamp=current_time,
                relative_time=relative_time,
                event_type="type",
                text=self._current_text_buffer,
                screenshot_path=None  # Will be filled in asynchronously
            )

            # Add event and get its index for screenshot association
            with self._events_lock:
                event_index = len(self._events)
                self._events.append(event)

            # Queue screenshot capture (non-blocking)
            self._queue_screenshot(event_index, "type")

            print(f"⌨️  Typed: '{self._current_text_buffer}'")
            self._current_text_buffer = ""
    
    def _on_key_press(self, key):
        """Handle keyboard press events (non-blocking)."""
        if not self._tracking:
            return

        current_time = time.time()
        relative_time = current_time - self._start_time

        # Check if we should flush the text buffer
        if current_time - self._last_key_time > self._text_timeout:
            self._flush_text_buffer()

        self._last_key_time = current_time

        try:
            # Regular character
            char = key.char
            if char:
                self._current_text_buffer += char
        except AttributeError:
            # Special key
            key_name = key.name if hasattr(key, 'name') else str(key)

            # Flush text buffer before special keys
            self._flush_text_buffer()

            # Handle special keys
            if key_name in ['enter', 'return']:
                event = InteractionEvent(
                    timestamp=current_time,
                    relative_time=relative_time,
                    event_type="key",
                    key="enter",
                    screenshot_path=None  # Will be filled in asynchronously
                )
                with self._events_lock:
                    event_index = len(self._events)
                    self._events.append(event)
                self._queue_screenshot(event_index, "key")
                print(f"⌨️  Key: Enter")

            elif key_name in ['tab', 'escape', 'backspace', 'delete']:
                event = InteractionEvent(
                    timestamp=current_time,
                    relative_time=relative_time,
                    event_type="key",
                    key=key_name
                )
                self._add_event(event)
    
    def start(self) -> float:
        """
        Start tracking interactions.

        Returns:
            Start timestamp
        """
        if self._tracking:
            raise RuntimeError("Already tracking")

        self._ensure_dirs()
        self._events = []
        self._tracking = True
        self._start_time = time.time()
        self._screenshot_counter = 0

        # Start screenshot worker thread (non-blocking captures)
        self._screenshot_stop_event.clear()
        self._screenshot_thread = threading.Thread(target=self._screenshot_worker, daemon=True)
        self._screenshot_thread.start()

        # Capture initial screenshot (sync, since this is startup)
        initial_screenshot = self._capture_screenshot_sync("start")
        if initial_screenshot:
            event = InteractionEvent(
                timestamp=self._start_time,
                relative_time=0,
                event_type="start",
                screenshot_path=initial_screenshot
            )
            self._add_event(event)

        # Start listeners
        self._mouse_listener = mouse.Listener(
            on_click=self._on_click,
            on_scroll=self._on_scroll
        )
        self._keyboard_listener = keyboard.Listener(
            on_press=self._on_key_press
        )

        self._mouse_listener.start()
        self._keyboard_listener.start()

        print(f"👁️  Interaction tracking started at {self._start_time}")
        return self._start_time
    
    def stop(self) -> float:
        """
        Stop tracking interactions.

        Returns:
            Stop timestamp
        """
        if not self._tracking:
            raise RuntimeError("Not currently tracking")

        # Flush any remaining text
        self._flush_text_buffer()

        self._tracking = False
        stop_time = time.time()

        # Stop listeners first
        if self._mouse_listener:
            self._mouse_listener.stop()
            self._mouse_listener = None

        if self._keyboard_listener:
            self._keyboard_listener.stop()
            self._keyboard_listener = None

        # Wait for pending screenshots to complete (with timeout)
        if self._screenshot_thread and self._screenshot_thread.is_alive():
            # Signal worker to stop
            self._screenshot_stop_event.set()
            self._screenshot_queue.put(None)  # Poison pill
            # Wait for thread to finish (max 2 seconds for pending screenshots)
            self._screenshot_thread.join(timeout=2.0)
            self._screenshot_thread = None

        # Capture final screenshot (sync, since worker is stopped)
        final_screenshot = self._capture_screenshot_sync("end")
        if final_screenshot:
            event = InteractionEvent(
                timestamp=stop_time,
                relative_time=stop_time - self._start_time,
                event_type="end",
                screenshot_path=final_screenshot
            )
            self._add_event(event)

        print(f"👁️  Interaction tracking stopped at {stop_time}")
        print(f"   Duration: {stop_time - self._start_time:.2f}s")
        print(f"   Events captured: {len(self._events)}")

        return stop_time
    
    def save_log(self, filepath: Optional[str] = None) -> str:
        """
        Save interaction log to JSON file.
        
        Args:
            filepath: Path to save the log (default: output_dir/log.json)
            
        Returns:
            Path to saved file
        """
        if filepath is None:
            filepath = str(self.output_dir / "interactions.json")
        
        # Convert events to dictionaries
        events_data = [asdict(event) for event in self._events]
        
        log_data = {
            "start_time": self._start_time,
            "duration": self._events[-1].timestamp - self._start_time if self._events else 0,
            "event_count": len(self._events),
            "events": events_data
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        print(f"💾 Interaction log saved to: {filepath}")
        return filepath
    
    @property
    def events(self) -> List[InteractionEvent]:
        """Get the list of recorded events."""
        return self._events.copy()
    
    @property
    def is_tracking(self) -> bool:
        """Check if currently tracking."""
        return self._tracking


class DemoRecorder:
    """
    Combined demo recorder that captures both audio and visual interactions.
    
    This is the main interface for recording a task demonstration.
    """
    
    def __init__(
        self,
        output_dir: str,
        sample_rate: int = 16000,
        capture_screenshots: bool = True
    ):
        """
        Initialize the demo recorder.
        
        Args:
            output_dir: Directory to save all recording data
            sample_rate: Audio sample rate
            capture_screenshots: Whether to capture screenshots
        """
        self.output_dir = Path(output_dir)
        self.audio_recorder = AudioRecorder(sample_rate=sample_rate)
        self.interaction_tracker = InteractionTracker(
            output_dir=output_dir,
            capture_screenshots=capture_screenshots
        )
        
        self._recording = False
        self._start_time: float = 0
        self._stop_time: float = 0
    
    def start(self) -> float:
        """
        Start recording the demonstration.
        
        Returns:
            Start timestamp
        """
        if self._recording:
            raise RuntimeError("Already recording")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*50)
        print("🎬 DEMO RECORDING STARTED")
        print("="*50)
        print("Perform your task now. Speak to provide guidance.")
        print("Press Ctrl+C or call stop() when finished.")
        print("="*50 + "\n")
        
        # Start both recorders
        self._start_time = time.time()
        self.audio_recorder.start()
        self.interaction_tracker.start()
        
        self._recording = True
        return self._start_time
    
    def stop(self) -> Dict[str, Any]:
        """
        Stop recording and save all data.
        
        Returns:
            Dictionary with paths to saved files
        """
        if not self._recording:
            raise RuntimeError("Not currently recording")
        
        self._recording = False
        self._stop_time = time.time()
        
        print("\n" + "="*50)
        print("🎬 STOPPING DEMO RECORDING...")
        print("="*50 + "\n")
        
        # Stop recorders
        self.audio_recorder.stop()
        self.interaction_tracker.stop()
        
        # Save files
        audio_path = self.audio_recorder.save(
            str(self.output_dir / "audio.wav")
        )
        log_path = self.interaction_tracker.save_log()
        
        # Save metadata
        metadata = {
            "recording_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "start_time": self._start_time,
            "stop_time": self._stop_time,
            "duration": self._stop_time - self._start_time,
            "audio_file": audio_path,
            "interactions_file": log_path,
            "screenshots_dir": str(self.interaction_tracker.screenshots_dir),
            "event_count": len(self.interaction_tracker.events)
        }
        
        metadata_path = self.output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("\n" + "="*50)
        print("✅ DEMO RECORDING COMPLETE")
        print(f"   Duration: {metadata['duration']:.2f}s")
        print(f"   Events: {metadata['event_count']}")
        print(f"   Output: {self.output_dir}")
        print("="*50 + "\n")
        
        return metadata
    
    @property
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._recording
