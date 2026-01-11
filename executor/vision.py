"""
Visual Grounding Module

Implements Set-of-Mark (SoM) prompting for visual UI grounding.
Uses OCR and element detection to locate UI elements semantically.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import base64
import json

import mss
import mss.tools
from PIL import Image, ImageDraw, ImageFont
import easyocr

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Import GPT call tracker from driver
try:
    from .driver import gpt_tracker
except ImportError:
    # Fallback: create a dummy tracker if import fails
    class DummyTracker:
        def log_call(self, *args, **kwargs):
            pass
    gpt_tracker = DummyTracker()


@dataclass
class UIElement:
    """Represents a detected UI element."""
    id: int
    text: str
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    center: Tuple[int, int]
    confidence: float
    element_type: str  # "text", "button", "input", etc.


@dataclass
class GroundingResult:
    """Result of visual grounding."""
    success: bool
    element: Optional[UIElement]
    confidence: float
    reasoning: str
    alternatives: List[UIElement]


def check_mps_available() -> bool:
    """Check if MPS (Apple Silicon GPU) is available."""
    try:
        import torch
        return torch.backends.mps.is_available()
    except Exception:
        return False


def detect_input_fields_cv(image: np.ndarray, region: Optional[Tuple[int, int, int, int]] = None) -> List[Tuple[int, int]]:
    """
    Detect input fields using OpenCV contour detection.

    Looks for rectangular shapes that match typical input field dimensions:
    - Wide aspect ratio (width > 3x height)
    - Reasonable height (20-80 pixels)
    - Minimum width (150+ pixels)

    Args:
        image: Screenshot as numpy array (BGR format)
        region: Optional (x, y, w, h) to limit search area (e.g., form modal)

    Returns:
        List of (x, y) center coordinates, sorted top to bottom
    """
    # Crop to region if specified
    if region:
        rx, ry, rw, rh = region
        image = image[ry:ry+rh, rx:rx+rw]
        offset_x, offset_y = rx, ry
    else:
        offset_x, offset_y = 0, 0

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply edge detection
    edges = cv2.Canny(gray, 30, 100)

    # Dilate edges to close gaps in rectangles
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    input_fields = []
    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)

        # Filter by input field characteristics:
        # - Width > 150px (reasonably wide)
        # - Height between 20-80px (typical input height)
        # - Aspect ratio > 3 (wide rectangle)
        if w > 150 and 20 < h < 80 and w / h > 3:
            # Calculate center point
            center_x = offset_x + x + w // 2
            center_y = offset_y + y + h // 2
            input_fields.append((center_x, center_y, w, h))

    # Remove duplicates (fields that are very close to each other)
    filtered = []
    for field in input_fields:
        is_duplicate = False
        for existing in filtered:
            # If centers are within 30px, consider duplicate
            if abs(field[0] - existing[0]) < 30 and abs(field[1] - existing[1]) < 30:
                is_duplicate = True
                break
        if not is_duplicate:
            filtered.append(field)

    # Sort by y-coordinate (top to bottom) and return just (x, y) centers
    filtered.sort(key=lambda f: f[1])
    return [(f[0], f[1]) for f in filtered]


def detect_form_region(image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Try to detect the form/modal region on screen.

    Looks for a large white/light rectangular region that's likely a form modal.

    Args:
        image: Screenshot as numpy array

    Returns:
        (x, y, w, h) of form region, or None if not found
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Threshold to find light regions (forms are usually white/light)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the largest contour that looks like a form
    img_h, img_w = image.shape[:2]
    best_region = None
    best_area = 0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h

        # Form should be:
        # - Reasonably large (at least 20% of screen)
        # - Not the full screen
        # - More tall than wide or roughly square
        if area > img_w * img_h * 0.1 and area < img_w * img_h * 0.8:
            if w > 300 and h > 200:  # Minimum form size
                if area > best_area:
                    best_area = area
                    best_region = (x, y, w, h)

    return best_region


class SetOfMark:
    """
    Set-of-Mark visual grounding implementation.
    
    Detects UI elements, labels them with numbers, and uses
    an LLM to identify the correct target based on semantic description.
    """
    
    def __init__(self, languages: List[str] = ["en"]):
        """
        Initialize Set-of-Mark grounding.
        
        Args:
            languages: Languages for OCR
        """
        # Check for MPS (Apple Silicon GPU) support
        use_gpu = check_mps_available()
        device = "mps" if use_gpu else "cpu"
        
        print(f"🔧 Initializing OCR reader on {device.upper()}...")
        self.reader = easyocr.Reader(languages, gpu=use_gpu)
        self._sct = mss.mss()
        print(f"✅ OCR reader initialized ({device.upper()})")
    
    def capture_screen(self) -> np.ndarray:
        """Capture the current screen."""
        monitor = self._sct.monitors[0]
        screenshot = self._sct.grab(monitor)
        
        # Convert to numpy array (BGR format for OpenCV)
        img = np.array(screenshot)
        # Remove alpha channel and convert BGRA to BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        return img
    
    def detect_elements(
        self,
        image: np.ndarray,
        min_confidence: float = 0.3
    ) -> List[UIElement]:
        """
        Detect UI elements in the image using OCR.
        
        Args:
            image: Screenshot as numpy array
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of detected UI elements
        """
        # Run OCR
        results = self.reader.readtext(image)
        
        elements = []
        for i, (bbox, text, confidence) in enumerate(results):
            if confidence < min_confidence:
                continue
            
            # Convert bbox to x, y, width, height
            x_coords = [p[0] for p in bbox]
            y_coords = [p[1] for p in bbox]
            x = int(min(x_coords))
            y = int(min(y_coords))
            width = int(max(x_coords) - x)
            height = int(max(y_coords) - y)
            
            center = (x + width // 2, y + height // 2)
            
            # Simple element type detection
            element_type = self._classify_element(text, width, height)
            
            element = UIElement(
                id=i + 1,
                text=text,
                bbox=(x, y, width, height),
                center=center,
                confidence=confidence,
                element_type=element_type
            )
            elements.append(element)
        
        return elements
    
    def _classify_element(self, text: str, width: int, height: int) -> str:
        """Simple heuristic classification of UI element type."""
        text_lower = text.lower()
        
        # Button-like patterns
        if any(kw in text_lower for kw in ["submit", "ok", "cancel", "save", "close", "search", "sign", "log"]):
            return "button"
        
        # Link patterns
        if text.startswith("http") or "www." in text_lower:
            return "link"
        
        # Input field (usually wide and short)
        if width > height * 3 and len(text) < 50:
            return "input"
        
        return "text"
    
    def mark_image(
        self,
        image: np.ndarray,
        elements: List[UIElement],
        mark_size: int = 24
    ) -> np.ndarray:
        """
        Draw numbered marks on detected elements.
        
        Args:
            image: Original screenshot
            elements: Detected UI elements
            mark_size: Size of the mark labels
            
        Returns:
            Image with numbered marks
        """
        marked = image.copy()
        
        for element in elements:
            x, y, w, h = element.bbox
            
            # Draw bounding box
            color = (0, 255, 0)  # Green
            cv2.rectangle(marked, (x, y), (x + w, y + h), color, 2)
            
            # Draw number label
            label = str(element.id)
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            
            # Background for label
            cv2.rectangle(
                marked,
                (x - 2, y - label_size[1] - 10),
                (x + label_size[0] + 4, y - 2),
                (255, 0, 0),  # Blue background
                -1
            )
            
            # Label text
            cv2.putText(
                marked,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),  # White text
                2
            )
        
        return marked
    
    def save_marked_image(
        self,
        marked_image: np.ndarray,
        output_path: str
    ) -> str:
        """Save marked image to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, marked_image)
        return output_path


class VisualGrounder:
    """
    Visual grounding using Set-of-Mark and LLM reasoning.
    
    Features:
    - Captures current screen
    - Detects and marks UI elements
    - Uses LLM to identify target based on semantic description
    - Provides click coordinates
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize the visual grounder.
        
        Args:
            api_key: OpenAI API key
            model: Model to use (gpt-4o-mini for speed, gpt-4o for accuracy)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.som = SetOfMark()
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode numpy image to base64."""
        _, buffer = cv2.imencode('.png', image)
        return base64.b64encode(buffer).decode('utf-8')
    
    def ground(
        self,
        target_description: str,
        context: Optional[str] = None,
        image: Optional[np.ndarray] = None
    ) -> GroundingResult:
        """
        Find a UI element matching the semantic description.
        
        Args:
            target_description: Semantic description of the target element
            context: Additional context about the task
            image: Optional screenshot (captures current screen if not provided)
            
        Returns:
            GroundingResult with element location
        """
        # Capture screen if not provided
        if image is None:
            image = self.som.capture_screen()
        
        # Detect elements
        elements = self.som.detect_elements(image)
        
        if not elements:
            return GroundingResult(
                success=False,
                element=None,
                confidence=0,
                reasoning="No UI elements detected on screen",
                alternatives=[]
            )
        
        # Mark the image
        marked_image = self.som.mark_image(image, elements)
        
        # Get image dimensions for position context
        img_height, img_width = image.shape[:2]
        
        # Build element list for prompt with position info
        element_list = "\n".join([
            f"#{e.id}: \"{e.text}\" (type: {e.element_type}, position: {'LEFT' if e.center[0] < img_width/2 else 'RIGHT'} side, {'TOP' if e.center[1] < img_height/2 else 'BOTTOM'} half, x={e.center[0]}, y={e.center[1]})"
            for e in elements
        ])
        
        # Query LLM
        prompt = f"""Look at this screenshot with numbered UI elements.

I need to: {target_description}
{f'Context: {context}' if context else ''}

Available elements (with screen position - LEFT/RIGHT side, TOP/BOTTOM half):
{element_list}

Which numbered element should I interact with?

IMPORTANT: Pay attention to the POSITION of elements. If the description mentions "right side", "job details panel", "not the filter", etc., choose the element on the RIGHT side of the screen, not the LEFT.

Respond with JSON:
{{
    "element_number": <number>,
    "confidence": <0-1>,
    "reasoning": "<why this element, including position reasoning>"
}}

If no element matches, use element_number: 0"""

        gpt_tracker.log_call("VisualGrounder.ground", self.model, f"Ground: {target_description[:40]}...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{self._encode_image(marked_image)}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            max_tokens=256,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        element_num = result.get("element_number", 0)
        confidence = result.get("confidence", 0)
        reasoning = result.get("reasoning", "")
        
        # Find the matching element
        target_element = None
        if element_num > 0:
            for e in elements:
                if e.id == element_num:
                    target_element = e
                    break
        
        return GroundingResult(
            success=target_element is not None,
            element=target_element,
            confidence=confidence,
            reasoning=reasoning,
            alternatives=elements[:5]  # Top 5 alternatives
        )
    
    def verify_action(
        self,
        expected_result: str,
        before_image: Optional[np.ndarray] = None
    ) -> Tuple[bool, str]:
        """
        Verify if an action succeeded by analyzing the screen.
        
        Args:
            expected_result: What should have happened
            before_image: Screenshot before the action (optional)
            
        Returns:
            Tuple of (success, explanation)
        """
        # Capture current screen
        current_image = self.som.capture_screen()
        
        prompt = f"""Analyze this screenshot.

Expected result: {expected_result}

Did the expected action/result occur? 

Respond with JSON:
{{
    "success": true/false,
    "explanation": "<what you observe>"
}}"""

        content = [{"type": "text", "text": prompt}]
        
        if before_image is not None:
            content.append({
                "type": "text",
                "text": "Before the action:"
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{self._encode_image(before_image)}",
                    "detail": "low"
                }
            })
        
        content.append({"type": "text", "text": "After the action:"})
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{self._encode_image(current_image)}",
                "detail": "high"
            }
        })

        gpt_tracker.log_call("VisualGrounder.verify_action", self.model, f"Verify: {expected_result[:40]}...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=256,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        return result.get("success", False), result.get("explanation", "")
