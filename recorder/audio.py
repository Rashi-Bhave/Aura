"""
Audio Recording Module

Captures voice-over guidance during task demonstration using sounddevice.
Supports real-time audio streaming for voice commands.
"""

import os
import time
import threading
import queue
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import sounddevice as sd
import soundfile as sf


class AudioRecorder:
    """
    Records audio from the default microphone.
    
    Features:
    - Continuous recording to WAV file
    - Thread-safe start/stop
    - Callback support for real-time processing
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = "int16"
    ):
        """
        Initialize the audio recorder.
        
        Args:
            sample_rate: Audio sample rate in Hz (default 16000 for speech)
            channels: Number of audio channels (1 for mono)
            dtype: Audio data type
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        
        self._recording = False
        self._audio_queue: queue.Queue = queue.Queue()
        self._audio_data: list = []
        self._stream: Optional[sd.InputStream] = None
        self._record_thread: Optional[threading.Thread] = None
        self._start_time: float = 0
        
    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: dict,
        status: sd.CallbackFlags
    ):
        """Callback function for audio stream."""
        if status:
            print(f"Audio status: {status}")
        if self._recording:
            self._audio_queue.put(indata.copy())
    
    def _process_audio_queue(self):
        """Process audio data from the queue."""
        while self._recording or not self._audio_queue.empty():
            try:
                data = self._audio_queue.get(timeout=0.1)
                self._audio_data.append(data)
            except queue.Empty:
                continue
    
    def start(self) -> float:
        """
        Start recording audio.
        
        Returns:
            Start timestamp (epoch time)
        """
        if self._recording:
            raise RuntimeError("Already recording")
        
        self._audio_data = []
        self._recording = True
        self._start_time = time.time()
        
        # Start the audio stream
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            callback=self._audio_callback
        )
        self._stream.start()
        
        # Start processing thread
        self._record_thread = threading.Thread(
            target=self._process_audio_queue,
            daemon=True
        )
        self._record_thread.start()
        
        print(f"🎤 Audio recording started at {self._start_time}")
        return self._start_time
    
    def stop(self) -> float:
        """
        Stop recording audio.
        
        Returns:
            Stop timestamp (epoch time)
        """
        if not self._recording:
            raise RuntimeError("Not currently recording")
        
        self._recording = False
        stop_time = time.time()
        
        # Stop the stream
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        
        # Wait for processing thread
        if self._record_thread:
            self._record_thread.join(timeout=2.0)
            self._record_thread = None
        
        print(f"🎤 Audio recording stopped at {stop_time}")
        print(f"   Duration: {stop_time - self._start_time:.2f}s")
        
        return stop_time
    
    def save(self, filepath: str) -> str:
        """
        Save recorded audio to a WAV file.
        
        Args:
            filepath: Path to save the audio file
            
        Returns:
            Absolute path to saved file
        """
        if not self._audio_data:
            raise ValueError("No audio data to save")
        
        # Concatenate all audio chunks
        audio_array = np.concatenate(self._audio_data, axis=0)
        
        # Ensure directory exists
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Save to file
        sf.write(filepath, audio_array, self.sample_rate)
        
        abs_path = os.path.abspath(filepath)
        print(f"💾 Audio saved to: {abs_path}")
        print(f"   Samples: {len(audio_array)}, Duration: {len(audio_array)/self.sample_rate:.2f}s")
        
        return abs_path
    
    def get_duration(self) -> float:
        """Get the duration of recorded audio in seconds."""
        if not self._audio_data:
            return 0.0
        total_samples = sum(len(chunk) for chunk in self._audio_data)
        return total_samples / self.sample_rate
    
    @property
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._recording


class AudioPlayer:
    """Simple audio playback for verification."""
    
    @staticmethod
    def play(filepath: str):
        """Play an audio file."""
        data, sample_rate = sf.read(filepath)
        sd.play(data, sample_rate)
        sd.wait()
