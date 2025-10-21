import tkinter as tk
import threading
import time
import math
import numpy as np
import cv2
import mss
import ultralytics
import torch
import ctypes
from ctypes import wintypes

# SendInput structures
PUL = ctypes.POINTER(ctypes.c_ulong)

class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG))
    ]

class Input_I(ctypes.Union):
    _fields_ = [("mi", MouseInput)]

class Input(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("ii", Input_I)
    ]

# Constants
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001

class Config:
    def __init__(self):
        # Screen resolution
        self.width = 1920
        self.height = 1080
        # Crosshair center
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        # Default settings
        self.offset_x = 0
        self.offset_y = -32
        self.Sensitivity = 1.67  # Lower = faster
        self.delay = 0.003
        self.MovementCoefficientX = 1.0  # Increased for better response
        self.MovementCoefficientY = 1.0
        self.FOV = 150  # Larger for easier detection
        self.movementSteps = 3  # Smoother movement
        # Capture region
        self.capture_size = 300
        self.capture_left = self.center_x - self.capture_size // 2
        self.capture_top = self.center_y - self.capture_size // 2
        self.region = {
            "top": self.capture_top,
            "left": self.capture_left,
            "width": self.capture_size,
            "height": self.capture_size,
        }
        # Runtime flags
        self.Running = True
        self.AimEnabled = True
        # Stats
        self.detections = 0
        self.frames = 0

config = Config()

# Mouse movement function using SendInput
def move_mouse_sendinput(dx, dy):
    """
    Move mouse using SendInput (lower level than win32api)
    dx, dy: relative movement in pixels
    """
    if abs(dx) < 0.1 and abs(dy) < 0.1:
        return
    
    # Convert to integers
    move_x = int(round(dx))
    move_y = int(round(dy))
    
    if move_x == 0 and move_y == 0:
        return
    
    # Create input structure
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    ii_.mi = MouseInput(move_x, move_y, 0, MOUSEEVENTF_MOVE, 0, ctypes.pointer(extra))
    command = Input(INPUT_MOUSE, ii_)
    
    # Send input
    ctypes.windll.user32.SendInput(1, ctypes.pointer(command), ctypes.sizeof(command))

# === UI PANEL ===
def CreateUIPanel():
    root = tk.Tk()
    root.title("AimAssist Control")
    root.configure(bg="#1a1a1a")
    root.geometry("300x400")
    
    # Title
    tk.Label(root, text="AimAssist v3.0", 
             font=("Helvetica", 16, "bold"), 
             fg="#00ff00", bg="#1a1a1a").pack(pady=10)
    
    # Method label
    tk.Label(root, text="Using: SendInput (Low-Level)", 
             font=("Helvetica", 9, "italic"), 
             fg="#888888", bg="#1a1a1a").pack()
    
    # Stats frame
    stats_frame = tk.Frame(root, bg="#2a2a2a", relief=tk.RIDGE, bd=2)
    stats_frame.pack(pady=10, padx=10, fill=tk.BOTH)
    
    stats_label = tk.Label(stats_frame, text="Statistics", 
                          font=("Helvetica", 12, "bold"),
                          fg="#00ff00", bg="#2a2a2a")
    stats_label.pack(pady=5)
    
    frames_label = tk.Label(stats_frame, text="Frames: 0", 
                           fg="white", bg="#2a2a2a")
    frames_label.pack()
    
    detections_label = tk.Label(stats_frame, text="Detections: 0", 
                               fg="white", bg="#2a2a2a")
    detections_label.pack(pady=5)
    
    def updateStats():
        if config.Running:
            frames_label.config(text=f"Frames: {config.frames}")
            detections_label.config(text=f"Detections: {config.detections}")
            root.after(500, updateStats)
    
    updateStats()
    
    # Control frame
    control_frame = tk.Frame(root, bg="#1a1a1a")
    control_frame.pack(pady=10)
    
    def toggleAim():
        config.AimEnabled = not config.AimEnabled
        status = "ACTIVE" if config.AimEnabled else "PAUSED"
        color = "#00ff00" if config.AimEnabled else "#ff0000"
        aim_status.config(text=f"Status: {status}", fg=color)
    
    aim_status = tk.Label(control_frame, 
                         text=f"Status: {'ACTIVE' if config.AimEnabled else 'PAUSED'}", 
                         fg="#00ff00" if config.AimEnabled else "#ff0000",
                         bg="#1a1a1a",
                         font=("Helvetica", 12, "bold"))
    aim_status.pack(pady=5)
    
    tk.Button(control_frame, text="Toggle Aim (Pause/Resume)", 
             command=toggleAim, 
             bg="#8b00ff", fg="white", 
             font=("Helvetica", 10, "bold"),
             width=25, height=2).pack(pady=5)
    
    # Settings frame
    settings_frame = tk.Frame(root, bg="#2a2a2a", relief=tk.RIDGE, bd=2)
    settings_frame.pack(pady=10, padx=10, fill=tk.BOTH)
    
    tk.Label(settings_frame, text="Settings", 
            font=("Helvetica", 12, "bold"),
            fg="#00ff00", bg="#2a2a2a").pack(pady=5)
    
    tk.Label(settings_frame, 
            text=f"FOV: {config.FOV}px | Sensitivity: {config.Sensitivity}",
            fg="white", bg="#2a2a2a").pack(pady=2)
    
    tk.Label(settings_frame, 
            text=f"Smoothness: {config.movementSteps} steps",
            fg="white", bg="#2a2a2a").pack(pady=2)
    
    def quitProgram():
        config.AimEnabled = False
        config.Running = False
        root.quit()
    
    # Quit button
    tk.Button(root, text="QUIT", 
             command=quitProgram, 
             bg="#ff0000", fg="white",
             font=("Helvetica", 12, "bold"),
             width=20, height=2).pack(pady=20)
    
    root.mainloop()

# === CIRCLE OVERLAY ===
def CreateOverlay():
    overlay = tk.Tk()
    overlay.overrideredirect(True)
    overlay.attributes("-topmost", True)
    overlay.attributes("-transparentcolor", "black")
    overlay.attributes("-disabled", True)  # Click-through overlay
    overlay.attributes("-toolwindow", True)  # Hide from taskbar
    overlay.geometry(f"{config.width}x{config.height}+0+0")
    
    # Make window completely transparent to mouse events
    hwnd = ctypes.windll.user32.FindWindowW(None, None)
    hwnd = overlay.winfo_id()
    
    # Extended window style for click-through
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    
    style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    style = style | WS_EX_LAYERED | WS_EX_TRANSPARENT
    ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    
    canvas = tk.Canvas(overlay, width=config.width, height=config.height, 
                      bg="black", highlightthickness=0)
    canvas.pack()
    
    # FOV circle
    r = config.FOV
    cx, cy = config.center_x, config.center_y
    canvas.create_oval(cx-r, cy-r, cx+r, cy+r, outline="#8b00ff", width=2)
    
    # Center crosshair (removed - won't block game crosshair)
    # If you want to keep it, uncomment below:
    # size = 20
    # canvas.create_line(cx-size, cy, cx+size, cy, fill="#00ff00", width=2)
    # canvas.create_line(cx, cy-size, cx, cy+size, fill="#00ff00", width=2)
    
    overlay.mainloop()

# === AIM ASSIST ===
def AimAssist():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[+] Using device: {device}")
    print(f"[+] Mouse control: SendInput (ctypes)")
    
    model = ultralytics.YOLO("yolov8n.pt").to(device)
    screen = mss.mss()
    
    print(f"[+] AimAssist started!")
    print(f"[+] FOV: {config.FOV}px")
    print(f"[+] Sensitivity: {config.Sensitivity}")
    print(f"[+] Movement steps: {config.movementSteps}")
    
    while config.Running:
        time.sleep(config.delay)
        
        if not config.AimEnabled:
            continue
        
        # Capture frame
        frame = np.array(screen.grab(config.region))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        config.frames += 1
        
        # Run detection
        try:
            results = model.predict(frame, conf=0.5, classes=[0], 
                                   verbose=False, max_det=5, device=device)
            boxes = results[0].boxes.xyxy.cpu().numpy()
        except Exception as e:
            print(f"[!] Detection error: {e}")
            continue
        
        if len(boxes) == 0:
            continue
        
        config.detections += 1
        
        # Find closest target within FOV (FIXED: FOV check before selection)
        closest = None
        min_dist = float('inf')
        
        for box in boxes:
            x1, y1, x2, y2 = box
            tx = (x1 + x2) / 2 + config.capture_left + config.offset_x
            ty = (y1 + y2) / 2 + config.capture_top + config.offset_y
            dist = math.hypot(tx - config.center_x, ty - config.center_y)
            
            # Check FOV BEFORE selecting target (bug fix)
            if dist < config.FOV and dist < min_dist:
                min_dist = dist
                closest = (tx, ty)
        
        # Move mouse to target
        if closest:
            dx = closest[0] - config.center_x
            dy = closest[1] - config.center_y
            
            # Apply sensitivity
            moveX = dx / max(0.1, config.Sensitivity)
            moveY = dy / max(0.1, config.Sensitivity)
            
            # Apply coefficients
            moveX *= config.MovementCoefficientX
            moveY *= config.MovementCoefficientY
            
            # Safety clamp
            max_step = 200
            moveX = max(-max_step, min(max_step, moveX))
            moveY = max(-max_step, min(max_step, moveY))
            
            # Smooth movement with SendInput
            step_x = moveX / config.movementSteps
            step_y = moveY / config.movementSteps
            
            for i in range(config.movementSteps):
                move_mouse_sendinput(step_x, step_y)
                time.sleep(0.001)
            
            # Debug output (every 30 frames)
            if config.frames % 30 == 0:
                print(f"[>] Target at ({closest[0]:.0f}, {closest[1]:.0f}) "
                      f"| Dist: {min_dist:.1f}px | Move: ({moveX:.1f}, {moveY:.1f})")

# === MAIN ===
if __name__ == "__main__":
    print("=" * 60)
    print("AimAssist v3.0 - SendInput Edition")
    print("=" * 60)
    
    # Start UI Panel
    threading.Thread(target=CreateUIPanel, daemon=True).start()
    
    # Start Circle Overlay
    threading.Thread(target=CreateOverlay, daemon=True).start()
    
    # Small delay to let UI load
    time.sleep(0.5)
    
    # Start Aim Assist (main thread)
    try:
        AimAssist()
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user")
        config.Running = False
    except Exception as e:
        print(f"\n[!] Error: {e}")
        import traceback
        traceback.print_exc()
        config.Running = False