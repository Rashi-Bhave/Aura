"""
macOS Window Manager Module

Provides native macOS window and application management using pyobjc.
Enables switching between windows, activating apps, and bringing windows to front.
"""

import time
import subprocess
from typing import Optional, List, Dict, Any

# macOS-specific imports using pyobjc
try:
    from AppKit import (
        NSWorkspace,
        NSRunningApplication,
        NSApplicationActivateIgnoringOtherApps,
        NSApplicationActivateAllWindows
    )
    from Quartz import (
        CGWindowListCopyWindowInfo,
        kCGWindowListOptionOnScreenOnly,
        kCGNullWindowID,
        kCGWindowOwnerName,
        kCGWindowName,
        kCGWindowNumber,
        kCGWindowBounds,
        kCGWindowLayer
    )
    MACOS_AVAILABLE = True
except ImportError:
    MACOS_AVAILABLE = False
    print("⚠️  Warning: pyobjc not available. Window management will be limited.")


class WindowManager:
    """
    Manages macOS windows and applications.
    
    Features:
    - List running applications
    - Activate/focus applications by name
    - List all windows
    - Activate specific windows
    - Switch between windows using keyboard
    """
    
    def __init__(self):
        """Initialize the window manager."""
        if not MACOS_AVAILABLE:
            raise RuntimeError("WindowManager requires pyobjc (macOS only)")
        
        self.workspace = NSWorkspace.sharedWorkspace()
    
    def get_running_apps(self) -> List[Dict[str, Any]]:
        """
        Get list of running applications.
        
        Returns:
            List of dicts with app info (name, pid, bundle_id, active)
        """
        apps = []
        for app in self.workspace.runningApplications():
            if app.activationPolicy() == 0:  # Regular apps (not background)
                apps.append({
                    "name": app.localizedName(),
                    "pid": app.processIdentifier(),
                    "bundle_id": app.bundleIdentifier(),
                    "active": app.isActive(),
                    "hidden": app.isHidden()
                })
        return apps
    
    def get_frontmost_app(self) -> Optional[Dict[str, Any]]:
        """Get the currently frontmost (active) application."""
        app = self.workspace.frontmostApplication()
        if app:
            return {
                "name": app.localizedName(),
                "pid": app.processIdentifier(),
                "bundle_id": app.bundleIdentifier()
            }
        return None
    
    def activate_app(self, app_name: str, timeout: float = 3.0) -> bool:
        """
        Activate (bring to front) an application by name.
        
        Args:
            app_name: Name of the application (e.g., "Chrome", "Safari", "Finder")
            timeout: How long to wait for activation
            
        Returns:
            True if successful, False otherwise
        """
        app_name_lower = app_name.lower()
        
        # Find the app
        for app in self.workspace.runningApplications():
            if app.localizedName() and app_name_lower in app.localizedName().lower():
                # Unhide if hidden
                if app.isHidden():
                    app.unhide()
                
                # Activate the app
                success = app.activateWithOptions_(
                    NSApplicationActivateIgnoringOtherApps | NSApplicationActivateAllWindows
                )
                
                if success:
                    # Wait for activation
                    start = time.time()
                    while time.time() - start < timeout:
                        if app.isActive():
                            time.sleep(0.2)  # Extra time for windows to appear
                            return True
                        time.sleep(0.1)
                
                return success
        
        # App not running - try to launch it
        return self.launch_app(app_name)
    
    def launch_app(self, app_name: str) -> bool:
        """
        Launch an application by name.
        
        Args:
            app_name: Name of the application
            
        Returns:
            True if successful
        """
        try:
            # Try using 'open -a' command
            result = subprocess.run(
                ['open', '-a', app_name],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0:
                time.sleep(1.5)  # Wait for app to launch
                return True
            
            return False
        except Exception:
            return False
    
    def get_windows(self, app_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get list of windows, optionally filtered by app name.
        
        Args:
            app_name: Optional filter by application name
            
        Returns:
            List of window info dicts
        """
        windows = []
        
        # Get window list from Quartz
        window_list = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly,
            kCGNullWindowID
        )
        
        for window in window_list:
            owner = window.get(kCGWindowOwnerName, "")
            name = window.get(kCGWindowName, "")
            
            # Filter by app name if provided
            if app_name and app_name.lower() not in owner.lower():
                continue
            
            # Skip windows without names or in certain layers
            layer = window.get(kCGWindowLayer, 0)
            if layer > 0:  # Skip menu bar, dock, etc.
                continue
            
            bounds = window.get(kCGWindowBounds, {})
            
            windows.append({
                "owner": owner,
                "name": name,
                "id": window.get(kCGWindowNumber),
                "bounds": {
                    "x": bounds.get("X", 0),
                    "y": bounds.get("Y", 0),
                    "width": bounds.get("Width", 0),
                    "height": bounds.get("Height", 0)
                }
            })
        
        return windows
    
    def focus_window(self, window_title: str, app_name: Optional[str] = None) -> bool:
        """
        Focus a specific window by title.
        
        Note: macOS doesn't allow direct window focusing via public APIs.
        This activates the app and relies on the window being visible.
        
        Args:
            window_title: Title of the window to focus
            app_name: Optional app name to narrow down search
            
        Returns:
            True if the owning app was activated
        """
        windows = self.get_windows(app_name)
        
        for window in windows:
            if window_title.lower() in window.get("name", "").lower():
                # Activate the owning app
                return self.activate_app(window["owner"])
        
        return False
    
    def switch_to_app_using_cmd_tab(self, target_app: str, max_switches: int = 10) -> bool:
        """
        Switch to an app using Cmd+Tab keyboard shortcut.
        
        This is useful when you need to cycle through recently used apps.
        
        Args:
            target_app: Name of the app to switch to
            max_switches: Maximum Cmd+Tab presses
            
        Returns:
            True if successfully switched to target app
        """
        import pyautogui
        
        for _ in range(max_switches):
            # Check if we're already on the target app
            frontmost = self.get_frontmost_app()
            if frontmost and target_app.lower() in frontmost["name"].lower():
                return True
            
            # Press Cmd+Tab (use keyDown/keyUp for reliable hotkeys on macOS)
            pyautogui.keyDown('command')
            time.sleep(0.1)
            pyautogui.press('tab')
            time.sleep(0.05)
            pyautogui.keyUp('command')
            time.sleep(0.3)
        
        return False


def activate_application(app_name: str) -> bool:
    """
    Convenience function to activate an application.
    
    Args:
        app_name: Name of the application
        
    Returns:
        True if successful
    """
    try:
        wm = WindowManager()
        return wm.activate_app(app_name)
    except Exception as e:
        print(f"⚠️  Failed to activate {app_name}: {e}")
        # Fallback to subprocess
        try:
            subprocess.run(['open', '-a', app_name], check=True)
            time.sleep(1)
            return True
        except Exception:
            return False


def get_active_window_info() -> Optional[Dict[str, Any]]:
    """
    Get information about the currently active window.
    
    Returns:
        Dict with window info or None
    """
    try:
        wm = WindowManager()
        app = wm.get_frontmost_app()
        if app:
            windows = wm.get_windows(app["name"])
            if windows:
                return {
                    "app": app["name"],
                    "window": windows[0].get("name", ""),
                    "bounds": windows[0].get("bounds", {})
                }
        return app
    except Exception:
        return None


def list_all_windows() -> List[Dict[str, Any]]:
    """
    List all visible windows.
    
    Returns:
        List of window info dicts
    """
    try:
        wm = WindowManager()
        return wm.get_windows()
    except Exception:
        return []
