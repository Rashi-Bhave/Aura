"""
Deepgram Transcription Module

Transcribes audio recordings using Deepgram Nova-2 with timestamps.
Aligns voice guidance with visual events.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from deepgram import DeepgramClient
from dotenv import load_dotenv

load_dotenv()


@dataclass
class TranscriptSegment:
    """Represents a segment of transcribed speech."""
    text: str
    start: float  # Start time in seconds
    end: float  # End time in seconds
    confidence: float
    words: List[Dict[str, Any]]  # Individual word data


@dataclass 
class TranscriptResult:
    """Complete transcription result."""
    full_text: str
    segments: List[TranscriptSegment]
    duration: float
    language: str
    

class DeepgramTranscriber:
    """
    Transcribes audio using Deepgram Nova-2.
    
    Features:
    - High-accuracy speech recognition
    - Word-level timestamps for alignment
    - Utterance detection for natural segmentation
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Deepgram transcriber.
        
        Args:
            api_key: Deepgram API key (defaults to DEEPGRAM_API_KEY env var)
        """
        self.api_key = api_key or os.getenv("DEEPGRAM_API_KEY")
        if not self.api_key:
            raise ValueError("Deepgram API key not provided")
        
        self.client = DeepgramClient(api_key=self.api_key)
        
    def transcribe(
        self,
        audio_path: str,
        language: str = "en",
        punctuate: bool = True,
        utterances: bool = True,
        smart_format: bool = True
    ) -> TranscriptResult:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to the audio file
            language: Language code (default: en)
            punctuate: Add punctuation
            utterances: Detect utterance boundaries
            smart_format: Apply smart formatting
            
        Returns:
            TranscriptResult with segments and timestamps
        """
        print(f"🎙️  Transcribing: {audio_path}")
        
        # Read the audio file
        with open(audio_path, "rb") as f:
            audio_data = f.read()
        
        # Transcribe using the new SDK API (v5+)
        # All parameters are keyword-only now
        response = self.client.listen.v1.media.transcribe_file(
            request=audio_data,
            model="nova-2",
            language=language,
            punctuate=punctuate,
            utterances=utterances,
            smart_format=smart_format,
            diarize=False  # Single speaker assumed
        )
        
        # Try to get transcript directly from response object (SDK v5+)
        full_text = ""
        duration = 0.0
        segments = []
        
        try:
            # Direct attribute access for SDK v5+
            if hasattr(response, 'results') and response.results:
                results = response.results
                if hasattr(results, 'channels') and results.channels:
                    channel = results.channels[0]
                    if hasattr(channel, 'alternatives') and channel.alternatives:
                        alt = channel.alternatives[0]
                        full_text = alt.transcript if hasattr(alt, 'transcript') else ""
                        
                        # Extract words for segments
                        if hasattr(alt, 'words') and alt.words:
                            words = []
                            for w in alt.words:
                                words.append({
                                    "word": w.word if hasattr(w, 'word') else str(w),
                                    "start": w.start if hasattr(w, 'start') else 0,
                                    "end": w.end if hasattr(w, 'end') else 0,
                                    "confidence": w.confidence if hasattr(w, 'confidence') else 0
                                })
                            
                            # Create a single segment from all words
                            if words:
                                segments.append(TranscriptSegment(
                                    text=full_text,
                                    start=words[0]["start"],
                                    end=words[-1]["end"],
                                    confidence=sum(w["confidence"] for w in words) / len(words),
                                    words=words
                                ))
                
                # Try to get utterances for better segmentation
                if hasattr(results, 'utterances') and results.utterances:
                    segments = []  # Reset segments if we have utterances
                    for utt in results.utterances:
                        words = []
                        if hasattr(utt, 'words') and utt.words:
                            for w in utt.words:
                                words.append({
                                    "word": w.word if hasattr(w, 'word') else str(w),
                                    "start": w.start if hasattr(w, 'start') else 0,
                                    "end": w.end if hasattr(w, 'end') else 0,
                                    "confidence": w.confidence if hasattr(w, 'confidence') else 0
                                })
                        segments.append(TranscriptSegment(
                            text=utt.transcript if hasattr(utt, 'transcript') else "",
                            start=utt.start if hasattr(utt, 'start') else 0,
                            end=utt.end if hasattr(utt, 'end') else 0,
                            confidence=utt.confidence if hasattr(utt, 'confidence') else 0,
                            words=words
                        ))
            
            # Get duration from metadata
            if hasattr(response, 'metadata') and response.metadata:
                duration = response.metadata.duration if hasattr(response.metadata, 'duration') else 0
                
        except Exception as e:
            print(f"⚠️  Error parsing response: {e}")
            # Fallback: try to convert to dict
            if hasattr(response, 'model_dump'):
                result = response.model_dump()
                segments = self._extract_segments(result)
                results_data = result.get("results", {})
                channels = results_data.get("channels", [])
                if channels:
                    alternatives = channels[0].get("alternatives", [])
                    if alternatives:
                        full_text = alternatives[0].get("transcript", "")
                duration = result.get("metadata", {}).get("duration", 0)
        
        transcript_result = TranscriptResult(
            full_text=full_text,
            segments=segments,
            duration=duration,
            language=language
        )
        
        print(f"✅ Transcription complete: {len(segments)} segments, {duration:.2f}s")
        print(f"   Text: {full_text[:100]}..." if len(full_text) > 100 else f"   Text: {full_text}")
        
        return transcript_result
    
    def _extract_segments(self, result: Dict[str, Any]) -> List[TranscriptSegment]:
        """Extract transcript segments from Deepgram response."""
        segments = []
        
        # Try utterances first (better segmentation)
        utterances = result.get("results", {}).get("utterances", [])
        
        if utterances:
            for utt in utterances:
                segment = TranscriptSegment(
                    text=utt.get("transcript", ""),
                    start=utt.get("start", 0),
                    end=utt.get("end", 0),
                    confidence=utt.get("confidence", 0),
                    words=utt.get("words", [])
                )
                segments.append(segment)
        else:
            # Fall back to word-level data
            channels = result.get("results", {}).get("channels", [])
            if channels:
                alternatives = channels[0].get("alternatives", [])
                if alternatives:
                    words = alternatives[0].get("words", [])
                    
                    # Group words into sentences (simple heuristic)
                    current_segment_words = []
                    segment_start = 0
                    
                    for word in words:
                        if not current_segment_words:
                            segment_start = word.get("start", 0)
                        
                        current_segment_words.append(word)
                        
                        # Check for sentence end
                        word_text = word.get("punctuated_word", word.get("word", ""))
                        if word_text.endswith((".", "!", "?")):
                            segment = TranscriptSegment(
                                text=" ".join(
                                    w.get("punctuated_word", w.get("word", ""))
                                    for w in current_segment_words
                                ),
                                start=segment_start,
                                end=word.get("end", 0),
                                confidence=sum(w.get("confidence", 0) for w in current_segment_words) / len(current_segment_words),
                                words=current_segment_words
                            )
                            segments.append(segment)
                            current_segment_words = []
                    
                    # Don't forget remaining words
                    if current_segment_words:
                        segment = TranscriptSegment(
                            text=" ".join(
                                w.get("punctuated_word", w.get("word", ""))
                                for w in current_segment_words
                            ),
                            start=segment_start,
                            end=current_segment_words[-1].get("end", 0),
                            confidence=sum(w.get("confidence", 0) for w in current_segment_words) / len(current_segment_words),
                            words=current_segment_words
                        )
                        segments.append(segment)
        
        return segments
    
    def save_transcript(
        self,
        result: TranscriptResult,
        output_path: str
    ) -> str:
        """
        Save transcript to JSON file.
        
        Args:
            result: Transcription result
            output_path: Path to save
            
        Returns:
            Path to saved file
        """
        data = {
            "full_text": result.full_text,
            "duration": result.duration,
            "language": result.language,
            "segments": [asdict(seg) for seg in result.segments]
        }
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Transcript saved to: {output_path}")
        return output_path


def align_transcript_with_events(
    transcript: TranscriptResult,
    events: List[Dict[str, Any]],
    recording_start: float
) -> List[Dict[str, Any]]:
    """
    Align transcript segments with interaction events.
    
    Args:
        transcript: Transcription result
        events: List of interaction events
        recording_start: Start timestamp of recording
        
    Returns:
        List of events with aligned transcript segments
    """
    aligned_events = []
    
    for event in events:
        event_copy = event.copy()
        event_relative_time = event.get("relative_time", 0)
        
        # Find transcript segments that overlap with this event
        relevant_segments = []
        for segment in transcript.segments:
            # Check if segment overlaps with event (within a window)
            window = 3.0  # seconds
            if abs(segment.start - event_relative_time) < window:
                relevant_segments.append({
                    "text": segment.text,
                    "start": segment.start,
                    "end": segment.end
                })
        
        if relevant_segments:
            event_copy["voice_context"] = relevant_segments
        
        aligned_events.append(event_copy)
    
    return aligned_events
