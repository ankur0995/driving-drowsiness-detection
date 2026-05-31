import cv2
import numpy as np
import threading
import mediapipe as mp
import pyttsx3
import csv
import os
import time
from datetime import datetime
from collections import deque

try:
    from playsound import playsound
    PLAYSOUND_OK = True
except:
    PLAYSOUND_OK = False

# ==========================
# MEDIAPIPE SETUP
# ==========================
BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

MODEL_PATH = "face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    import urllib.request
    print("Downloading face landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )
    print("Model downloaded!")

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)
landmarker = FaceLandmarker.create_from_options(options)

# ==========================
# TTS
# ==========================
_tts_lock = threading.Lock()

def _tts_say(text):
    with _tts_lock:
        try:
            eng = pyttsx3.init()
            eng.setProperty('rate', 155)
            eng.setProperty('volume', 1.0)
            eng.say(text)
            eng.runAndWait()
            eng.stop()
        except Exception as e:
            print(f"[TTS error] {e}")

def speak_async(text):
    threading.Thread(target=_tts_say, args=(text,), daemon=True).start()

def play_alarm_async():
    def _play():
        if PLAYSOUND_OK and os.path.exists("alarm.mp3"):
            try:
                playsound("alarm.mp3")
            except:
                pass
    threading.Thread(target=_play, daemon=True).start()

def trigger_alert(message):
    def _alert():
        play_alarm_async()
        time.sleep(0.6)
        _tts_say(message)
    threading.Thread(target=_alert, daemon=True).start()

# ==========================
# LANDMARK INDEXES
# ==========================
LEFT_EYE         = [33, 160, 158, 133, 153, 144]
RIGHT_EYE        = [362, 385, 387, 263, 373, 380]
MOUTH_TOP        = 13
MOUTH_BOTTOM     = 14
MOUTH_LEFT       = 78
MOUTH_RIGHT      = 308
NOSE_TIP         = 1
CHIN             = 152
LEFT_EYE_CORNER  = 33
RIGHT_EYE_CORNER = 263

# ==========================
# METRIC FUNCTIONS
# ==========================
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(lm, w, h):
    top    = np.array([lm[MOUTH_TOP].x*w,    lm[MOUTH_TOP].y*h])
    bottom = np.array([lm[MOUTH_BOTTOM].x*w, lm[MOUTH_BOTTOM].y*h])
    left   = np.array([lm[MOUTH_LEFT].x*w,   lm[MOUTH_LEFT].y*h])
    right  = np.array([lm[MOUTH_RIGHT].x*w,  lm[MOUTH_RIGHT].y*h])
    return np.linalg.norm(top-bottom) / (np.linalg.norm(left-right)+1e-6)

def get_head_pose(lm, w, h):
    nose  = np.array([lm[NOSE_TIP].x*w,         lm[NOSE_TIP].y*h])
    chin  = np.array([lm[CHIN].x*w,             lm[CHIN].y*h])
    l_eye = np.array([lm[LEFT_EYE_CORNER].x*w,  lm[LEFT_EYE_CORNER].y*h])
    r_eye = np.array([lm[RIGHT_EYE_CORNER].x*w, lm[RIGHT_EYE_CORNER].y*h])
    eye_c = (l_eye + r_eye) / 2
    pitch = (nose[1]-eye_c[1]) / (chin[1]-nose[1]+1e-6)
    yaw   = (nose[0]-eye_c[0]) / (np.linalg.norm(r_eye-l_eye)+1e-6)
    return pitch, yaw

# ==========================
# SESSION LOG
# ==========================
LOG_DIR  = os.path.join(os.path.expanduser("~"), "Desktop", "DrowsinessLogs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
with open(LOG_FILE, 'w', newline='') as f:
    csv.writer(f).writerow(["Time","EAR","MAR","Pitch","Yaw","Eyes","Yawn","Head","Drowsy"])

def log_row(ear, mar, pitch, yaw, es, ys, hs, ds):
    try:
        with open(LOG_FILE, 'a', newline='') as f:
            csv.writer(f).writerow([datetime.now().strftime('%H:%M:%S'),
                round(ear,3), round(mar,3), round(pitch,3), round(yaw,3), es, ys, hs, ds])
    except: pass

# ==========================
# CAMERA
# ==========================
cap   = cv2.VideoCapture(0)
CAM_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
CAM_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ==========================
# THRESHOLDS
# ==========================
EAR_THR        = 0.25
MAR_THR        = 0.55
NOD_THR        = 0.72
DROWSY_F       = 20
YAWN_F         = 15
NOD_F          = 18
ALERT_COOLDOWN = 7.0

# ==========================
# STATE
# ==========================
eye_closed_f  = 0
yawn_f        = 0
nod_f         = 0
eye_status    = "OPEN"
yawn_status   = "NORMAL"
head_status   = "NORMAL"
drowsy_status = "NORMAL"
drowsy_count  = 0
yawn_count    = 0
nod_count     = 0
last_yawn_t   = 0.0
last_nod_t    = 0.0
last_alert_t  = 0.0
session_start = time.time()
EAR_HISTORY   = deque([0.3]*80, maxlen=80)
LOG_TICK      = 0
FLASH_F       = 0
frame_count   = 0  # for animations

# ==============================================================
# ██████╗ ███████╗ █████╗ ██╗     ██╗███████╗████████╗██╗ ██████╗
# ██╔══██╗██╔════╝██╔══██╗██║     ██║██╔════╝╚══██╔══╝██║██╔════╝
# ██████╔╝█████╗  ███████║██║     ██║███████╗   ██║   ██║██║
# ██╔══██╗██╔══╝  ██╔══██║██║     ██║╚════██║   ██║   ██║██║
# ██║  ██║███████╗██║  ██║███████╗██║███████║   ██║   ██║╚██████╗
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚══════╝╚═╝╚══════╝   ╚═╝   ╚═╝ ╚═════╝
# CAR INTERIOR DRAWING FUNCTIONS
# ==============================================================

# Canvas size: camera feed sits in the top-centre
# Car interior fills the bottom strip + sides
TOTAL_W = CAM_W + 700   # extra width for side panels
TOTAL_H = CAM_H + 320   # extra height below for dashboard

# Layout regions
# Left panel  : 0          .. CAM_W//2-CAM_W//2  (steering, gears)
# Center top  : side_w     .. side_w+CAM_W        (camera feed)
# Right panel : side_w+CAM_W .. TOTAL_W           (HUD screen)
# Bottom strip: full width at bottom              (dashboard, pedals)

SIDE_W   = 280          # left / right side width
BOT_H    = 320          # bottom dashboard height
TOP_W    = TOTAL_W
TOP_H    = TOTAL_H - BOT_H

CAM_X    = SIDE_W       # where camera feed starts horizontally
CAM_Y    = 0            # camera feed starts at top


def draw_gradient_rect(img, x1, y1, x2, y2, col1, col2, vertical=True):
    """Draw a vertically or horizontally gradient rectangle."""
    for i in range(y2-y1 if vertical else x2-x1):
        t = i / max((y2-y1 if vertical else x2-x1)-1, 1)
        c = tuple(int(col1[j]*(1-t)+col2[j]*t) for j in range(3))
        if vertical:
            cv2.line(img, (x1, y1+i), (x2, y1+i), c, 1)
        else:
            cv2.line(img, (x1+i, y1), (x1+i, y2), c, 1)


def draw_steering_wheel(img, cx, cy, r_outer, angle_deg=0, alert=False):
    """Draw a realistic steering wheel."""
    # Steering wheel color
    rim_col  = (40, 38, 35)
    grip_col = (25, 22, 20)
    spoke_col= (60, 58, 55)
    hub_col  = (50, 48, 45)

    if alert:
        rim_col  = (30, 30, 80)
        spoke_col= (40, 40, 100)

    angle_rad = np.deg2rad(angle_deg)

    # Outer rim - thick
    cv2.circle(img, (cx, cy), r_outer,     rim_col,  18)
    cv2.circle(img, (cx, cy), r_outer,     (70,65,60), 2)
    cv2.circle(img, (cx, cy), r_outer-9,   (30,28,25), 1)

    # Grip sections (3 dark grips on rim)
    for a in [0, 120, 240]:
        a_r = np.deg2rad(a + angle_deg)
        gx  = int(cx + r_outer * np.cos(a_r))
        gy  = int(cy + r_outer * np.sin(a_r))
        cv2.circle(img, (gx, gy), 12, grip_col, -1)

    # 3 spokes
    for a in [270, 30, 150]:
        a_r  = np.deg2rad(a + angle_deg)
        # spoke end on rim
        ex   = int(cx + (r_outer-4) * np.cos(a_r))
        ey   = int(cy + (r_outer-4) * np.sin(a_r))
        # spoke root at hub
        hx   = int(cx + 28 * np.cos(a_r))
        hy   = int(cy + 28 * np.sin(a_r))
        cv2.line(img, (hx, hy), (ex, ey), spoke_col, 10)
        cv2.line(img, (hx, hy), (ex, ey), (80,75,70), 2)

    # Cross bar on bottom spoke (ergonomic grip)
    a_r  = np.deg2rad(270 + angle_deg)
    mx   = int(cx + (r_outer-30) * np.cos(a_r))
    my   = int(cy + (r_outer-30) * np.sin(a_r))
    perp = np.deg2rad(angle_deg)
    bx1  = int(mx + 22*np.cos(perp)); by1 = int(my + 22*np.sin(perp))
    bx2  = int(mx - 22*np.cos(perp)); by2 = int(my - 22*np.sin(perp))
    cv2.line(img, (bx1,by1),(bx2,by2), spoke_col, 8)

    # Hub / airbag center
    cv2.circle(img, (cx, cy), 30,  hub_col,  -1)
    cv2.circle(img, (cx, cy), 30,  (80,75,70), 2)
    cv2.circle(img, (cx, cy), 22,  (35,32,30), -1)
    # Brand mark on hub (just a simple horizontal bar)
    cv2.rectangle(img, (cx-14, cy-3), (cx+14, cy+3), (90,85,80), -1)


def draw_gear_shifter(img, x, y, gear, alert=False):
    """Draw gear shifter with current gear highlighted."""
    gears = ['R','1','2','3','4','5','6']
    base_col = (30,28,25)
    knob_col = (50,48,45)
    if alert:
        base_col = (30,20,20)

    # Shifter base plate
    cv2.rectangle(img, (x-40, y-10), (x+40, y+180), base_col, -1)
    cv2.rectangle(img, (x-40, y-10), (x+40, y+180), (60,55,50), 2)

    # Shifter stick
    cv2.line(img, (x, y+80), (x, y+160), (55,52,48), 8)
    # Knob
    cv2.circle(img, (x, y+75), 18, knob_col, -1)
    cv2.circle(img, (x, y+75), 18, (80,75,70), 2)
    cv2.circle(img, (x, y+75), 10, (40,38,35), -1)

    # Gear positions (H-pattern)
    positions = {
        'R':  (x-22, y+15),
        '1':  (x-22, y+40),
        '2':  (x+22, y+40),
        '3':  (x-22, y+65),
        '4':  (x+22, y+65),
        '5':  (x-22, y+90),
        '6':  (x+22, y+90),
    }
    for g, (gx, gy) in positions.items():
        active = (g == str(gear))
        col  = (0,200,100) if active else (70,65,60)
        bcol = (0,60,30)   if active else (25,22,20)
        cv2.circle(img, (gx, gy), 11, bcol, -1)
        cv2.circle(img, (gx, gy), 11, col, 1 if not active else 2)
        cv2.putText(img, g, (gx-5, gy+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    # Label
    cv2.putText(img, "GEAR", (x-18, y+175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100,95,90), 1, cv2.LINE_AA)


def draw_pedals(img, x, y, alert=False):
    """Draw 3 pedals: clutch, brake, accelerator."""
    labels    = ['C', 'B', 'A']
    full_lbls = ['CLUTCH', 'BRAKE', 'ACCEL']
    pressed   = [False, alert, False]   # brake light on alert
    spacing   = 62

    for i, (lbl, full, press) in enumerate(zip(labels, full_lbls, pressed)):
        px = x + i * spacing
        # Pedal arm
        cv2.line(img, (px+18, y-30), (px+18, y+10), (55,52,48), 5)
        # Pedal plate
        col  = (0,60,200)   if (press and lbl=='B') else (45,42,38)
        ecol = (0,120,255)  if (press and lbl=='B') else (75,70,65)
        pts  = np.array([[px,y],[px+36,y],[px+40,y+45],[px-4,y+45]], np.int32)
        cv2.fillPoly(img, [pts], col)
        cv2.polylines(img, [pts], True, ecol, 2)
        # Grip lines on pedal
        for gi in range(3):
            gy2 = y + 12 + gi*10
            cv2.line(img, (px+3, gy2), (px+33, gy2), (30,28,25), 2)
        # Label
        cv2.putText(img, full, (px-8, y+62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (90,85,80), 1, cv2.LINE_AA)


def draw_speedometer_gauge(img, cx, cy, r, speed, max_speed=200,
                            label="KM/H", col=(0,200,100)):
    """Full arc speedometer."""
    # Outer bezel
    cv2.circle(img, (cx,cy), r+6,  (30,28,25), -1)
    cv2.circle(img, (cx,cy), r+6,  (70,65,60), 2)
    cv2.circle(img, (cx,cy), r,    (18,16,14), -1)

    # Tick marks
    for i in range(0, max_speed+1, 20):
        a_r  = np.deg2rad(225 - (i/max_speed)*270)
        is_major = (i % 40 == 0)
        r1   = r - (12 if is_major else 7)
        x1   = int(cx + r1*np.cos(a_r));    y1 = int(cy - r1*np.sin(a_r))
        x2   = int(cx + (r-2)*np.cos(a_r)); y2 = int(cy - (r-2)*np.sin(a_r))
        tc   = (180,175,170) if is_major else (90,85,80)
        cv2.line(img, (x1,y1),(x2,y2), tc, 2 if is_major else 1)
        if is_major:
            tx = int(cx + (r-22)*np.cos(a_r))-10
            ty = int(cy - (r-22)*np.sin(a_r))+5
            cv2.putText(img, str(i), (tx,ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (140,135,130), 1, cv2.LINE_AA)

    # Speed arc
    end_a = 225 - (min(speed,max_speed)/max_speed)*270
    cv2.ellipse(img, (cx,cy), (r-4,r-4), 0, int(270-225), int(270-end_a), col, 5)

    # Needle
    needle_a = np.deg2rad(end_a)
    nx = int(cx + (r-14)*np.cos(needle_a))
    ny = int(cy - (r-14)*np.sin(needle_a))
    cv2.line(img, (cx,cy), (nx,ny), (0,180,255), 3)
    cv2.circle(img, (cx,cy), 8, (50,48,45), -1)
    cv2.circle(img, (cx,cy), 5, col, -1)

    # Speed value
    cv2.putText(img, str(int(speed)), (cx-18, cy+12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, label, (cx-18, cy+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (140,135,130), 1, cv2.LINE_AA)


def draw_hud_screen(img, x, y, w, h,
                    ear, mar, pitch,
                    eye_s, yawn_s, head_s, drowsy_s,
                    d_count, y_count, n_count,
                    elapsed, ear_history, flash_on, alert):
    """Central HUD / infotainment screen."""
    # Screen bezel
    cv2.rectangle(img, (x-6,y-6),   (x+w+6,y+h+6), (30,28,25), -1)
    cv2.rectangle(img, (x-6,y-6),   (x+w+6,y+h+6), (70,65,60), 2)
    # Screen background
    cv2.rectangle(img, (x,y), (x+w,y+h), (10,12,20), -1)

    # Scanline effect
    for sl in range(0, h, 4):
        cv2.line(img, (x, y+sl), (x+w, y+sl), (14,16,24), 1)

    # Title bar
    title_col = (0,0,160) if alert else (0,100,80)
    cv2.rectangle(img, (x,y), (x+w, y+28), title_col, -1)
    cv2.putText(img, "DRIVER SAFETY SYSTEM",
                (x+8, y+19), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (255,255,255), 1, cv2.LINE_AA)
    elapsed_str = time.strftime('%H:%M:%S', time.gmtime(elapsed))
    cv2.putText(img, elapsed_str,
                (x+w-75, y+19), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (180,230,200), 1, cv2.LINE_AA)

    sy = y + 38

    # Alert banner
    if drowsy_s == "WARNING":
        bc = (0,0,180) if flash_on else (0,0,100)
        cv2.rectangle(img, (x+4, sy), (x+w-4, sy+26), bc, -1)
        cv2.rectangle(img, (x+4, sy), (x+w-4, sy+26), (0,0,255), 1)
        cv2.putText(img, "!! DROWSINESS - PARK NEARBY !!",
                    (x+8, sy+18), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (255,255,255), 2, cv2.LINE_AA)
    elif yawn_s == "YAWNING":
        cv2.rectangle(img, (x+4, sy), (x+w-4, sy+26), (0,90,140), -1)
        cv2.putText(img, "  YAWN DETECTED  -  STAY ALERT",
                    (x+8, sy+18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255,255,255), 1, cv2.LINE_AA)
    elif head_s == "NODDING":
        cv2.rectangle(img, (x+4, sy), (x+w-4, sy+26), (60,0,130), -1)
        cv2.putText(img, "  HEAD NODDING DETECTED",
                    (x+8, sy+18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255,255,255), 1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (x+4, sy), (x+w-4, sy+26), (0,60,45), -1)
        cv2.putText(img, "  ALL SYSTEMS NORMAL",
                    (x+8, sy+18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (80,255,180), 1, cv2.LINE_AA)
    sy += 34

    # 4 status indicators in a row
    statuses = [
        ("EYES",  eye_s,    eye_s=="OPEN"),
        ("YAWN",  yawn_s,   yawn_s=="NORMAL"),
        ("HEAD",  head_s,   head_s=="NORMAL"),
        ("STATE", drowsy_s, drowsy_s=="NORMAL"),
    ]
    box_w = (w - 10) // 4
    for i, (lbl, val, ok) in enumerate(statuses):
        bx  = x + 4 + i*box_w
        bc  = (0,70,40)  if ok else (60,0,0)
        ec  = (0,160,90) if ok else (0,0,200)
        vc  = (0,210,110) if ok else (60,80,255)
        cv2.rectangle(img, (bx, sy), (bx+box_w-3, sy+36), bc, -1)
        cv2.rectangle(img, (bx, sy), (bx+box_w-3, sy+36), ec, 1)
        cv2.putText(img, lbl, (bx+4, sy+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (160,160,180), 1, cv2.LINE_AA)
        short = val[:6]
        cv2.putText(img, short, (bx+4, sy+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, vc, 2, cv2.LINE_AA)
    sy += 44

    # Metric bars
    def metric_bar(label, val, thr, max_val, yy, good_below=True):
        ratio = min(val/max_val, 1.0)
        ok    = (val <= thr) if good_below else (val >= thr)
        bc    = (0,180,90) if ok else (0,0,200)
        cv2.putText(img, label, (x+6, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (150,150,170), 1, cv2.LINE_AA)
        bw = w - 80
        cv2.rectangle(img, (x+55, yy-10), (x+55+bw, yy+3), (25,25,40), -1)
        cv2.rectangle(img, (x+55, yy-10), (x+55+int(bw*ratio), yy+3), bc, -1)
        cv2.putText(img, f"{val:.2f}", (x+55+bw+4, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, bc, 1, cv2.LINE_AA)

    metric_bar("EAR",   ear,         EAR_THR, 0.5,  sy,    good_below=False); sy += 18
    metric_bar("MAR",   mar,         MAR_THR, 0.8,  sy,    good_below=True);  sy += 18
    metric_bar("PITCH", abs(pitch),  NOD_THR, 1.0,  sy,    good_below=True);  sy += 22

    # Divider
    cv2.line(img, (x+4, sy), (x+w-4, sy), (35,40,55), 1); sy += 8

    # Event counters
    counters = [
        ("Drowsy", d_count, (60,80,255)),
        ("Yawns",  y_count, (0,200,200)),
        ("Nods",   n_count, (180,130,255)),
    ]
    cw = (w-10)//3
    for i,(lbl,val,col) in enumerate(counters):
        bx = x+4+i*cw
        cv2.rectangle(img, (bx, sy), (bx+cw-3, sy+30), (18,20,32), -1)
        cv2.putText(img, lbl,     (bx+4, sy+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130,130,150), 1, cv2.LINE_AA)
        cv2.putText(img, str(val),(bx+4, sy+26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)
    sy += 38

    # EAR Graph
    cv2.line(img, (x+4, sy), (x+w-4, sy), (35,40,55), 1); sy += 6
    cv2.putText(img, "EAR GRAPH", (x+6, sy+10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80,90,110), 1, cv2.LINE_AA)
    sy += 14
    gh = 38
    gw = w - 12
    cv2.rectangle(img, (x+4, sy), (x+4+gw, sy+gh), (16,18,28), -1)
    ty  = sy+gh - int(EAR_THR/0.5*gh)
    cv2.line(img, (x+4, ty), (x+4+gw, ty), (60,60,160), 1)
    pts = list(ear_history)
    for i in range(1,len(pts)):
        x1 = x+4 + int((i-1)/len(pts)*gw)
        x2 = x+4 + int(i    /len(pts)*gw)
        y1 = sy+gh - int(min(pts[i-1],0.5)/0.5*gh)
        y2 = sy+gh - int(min(pts[i],  0.5)/0.5*gh)
        lc = (0,50,200) if pts[i]<EAR_THR else (0,180,100)
        cv2.line(img, (x1,y1),(x2,y2), lc, 1)


def build_car_frame(cam_frame, ear, mar, pitch, yaw,
                    eye_s, yawn_s, head_s, drowsy_s,
                    d_count, y_count, n_count,
                    elapsed, ear_history, flash_on, fc):
    """
    Build the full car interior frame.
    Layout:
      ┌──────────┬────────────────┬──────────────────────┐
      │  LEFT    │  CAMERA FEED   │   RIGHT HUD SCREEN   │
      │ (280px)  │   (CAM_W px)   │      (420px)         │
      ├──────────┴────────────────┴──────────────────────┤
      │          BOTTOM DASHBOARD  (BOT_H px)             │
      └───────────────────────────────────────────────────┘
    """
    RIGHT_W  = 420
    total_w  = SIDE_W + CAM_W + RIGHT_W
    total_h  = CAM_H  + BOT_H

    canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)

    # ── Global car interior background ──
    draw_gradient_rect(canvas, 0, 0, total_w, total_h,
                       (20,18,15), (10,9,8))

    # ────────────────────────────────
    # 1.  CAMERA FEED (top centre)
    # ────────────────────────────────
    cam_x = SIDE_W
    cam_y = 0
    # Frame/bezel around camera
    cv2.rectangle(canvas, (cam_x-4, cam_y-4),
                  (cam_x+CAM_W+4, cam_y+CAM_H+4), (50,45,40), 4)
    canvas[cam_y:cam_y+CAM_H, cam_x:cam_x+CAM_W] = cam_frame

    # Red flash overlay on camera
    if flash_on and drowsy_s=="WARNING":
        ov = canvas[cam_y:cam_y+CAM_H, cam_x:cam_x+CAM_W].copy()
        ov[:] = (0,0,150)
        cv2.addWeighted(ov, 0.22, canvas[cam_y:cam_y+CAM_H, cam_x:cam_x+CAM_W],
                        0.78, 0, canvas[cam_y:cam_y+CAM_H, cam_x:cam_x+CAM_W])

    # Alert text on camera
    if drowsy_s=="WARNING":
        cv2.putText(canvas, "!! DROWSINESS ALERT !!",
                    (cam_x+15, cam_y+CAM_H//2-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "Please park the car nearby",
                    (cam_x+15, cam_y+CAM_H//2+35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,120,255), 2, cv2.LINE_AA)
    if yawn_s=="YAWNING":
        cv2.putText(canvas, "YAWN DETECTED",
                    (cam_x+15, cam_y+CAM_H-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0,200,255), 2, cv2.LINE_AA)
    if head_s=="NODDING":
        cv2.putText(canvas, "HEAD NODDING",
                    (cam_x+15, cam_y+CAM_H-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180,120,255), 2, cv2.LINE_AA)

    # ────────────────────────────────
    # 2.  LEFT PANEL — Steering + Gear
    # ────────────────────────────────
    # Left panel background (leather-ish dark brown)
    draw_gradient_rect(canvas, 0, 0, SIDE_W, total_h,
                       (22,18,14), (15,12,10))
    # Subtle vertical line separation
    cv2.line(canvas, (SIDE_W-2, 0), (SIDE_W-2, total_h), (50,44,38), 2)

    # A-pillar shape on left
    pts_pillar = np.array([[0,0],[60,0],[SIDE_W,CAM_H],[0,CAM_H]], np.int32)
    cv2.fillPoly(canvas, [pts_pillar], (18,15,12))

    # Steering wheel — centre left panel top area
    sw_cx = SIDE_W//2
    sw_cy = CAM_H//2 - 10
    sw_r  = 95
    wobble = int(6 * np.sin(fc * 0.05)) if drowsy_s=="WARNING" else 0
    draw_steering_wheel(canvas, sw_cx+wobble, sw_cy, sw_r,
                        angle_deg=fc*0.3, alert=(drowsy_s=="WARNING"))

    # Steering column
    col_x = sw_cx
    cv2.line(canvas, (col_x, sw_cy+sw_r+4), (col_x, CAM_H+80), (55,50,45), 14)
    cv2.line(canvas, (col_x, sw_cy+sw_r+4), (col_x, CAM_H+80), (75,70,65), 2)

    # Turn signal stalks
    cv2.line(canvas, (col_x-sw_r-10, sw_cy-10), (col_x-20, sw_cy-5),
             (60,55,50), 6)
    cv2.line(canvas, (col_x+20,      sw_cy-5),  (col_x+sw_r+10, sw_cy-10),
             (60,55,50), 6)

    # Gear shifter — bottom left of left panel
    draw_gear_shifter(canvas, SIDE_W//2, CAM_H+20,
                      gear='D', alert=(drowsy_s=="WARNING"))

    # ────────────────────────────────
    # 3.  RIGHT PANEL — HUD Screen
    # ────────────────────────────────
    rp_x = SIDE_W + CAM_W
    draw_gradient_rect(canvas, rp_x, 0, total_w, total_h,
                       (22,18,14), (15,12,10))
    cv2.line(canvas, (rp_x+2, 0), (rp_x+2, total_h), (50,44,38), 2)

    # A-pillar right
    pts_r = np.array([[rp_x,0],[total_w,0],[total_w,CAM_H],[rp_x+60,CAM_H]], np.int32)
    cv2.fillPoly(canvas, [pts_r], (18,15,12))

    # HUD screen inset
    scr_margin = 14
    draw_hud_screen(canvas,
                    rp_x+scr_margin, scr_margin,
                    RIGHT_W - 2*scr_margin, CAM_H - 2*scr_margin,
                    ear, mar, pitch,
                    eye_s, yawn_s, head_s, drowsy_s,
                    d_count, y_count, n_count,
                    elapsed, ear_history, flash_on, (drowsy_s=="WARNING"))

    # ────────────────────────────────
    # 4.  BOTTOM DASHBOARD STRIP
    # ────────────────────────────────
    db_y = CAM_H  # dashboard starts here
    db_h = BOT_H

    # Dashboard base — dark with gradient
    draw_gradient_rect(canvas, 0, db_y, total_w, total_h,
                       (25,20,16), (12,10,8))

    # Dashboard top ridge
    cv2.rectangle(canvas, (0, db_y), (total_w, db_y+8), (45,38,32), -1)
    cv2.line(canvas, (0, db_y+8), (total_w, db_y+8), (65,58,50), 1)

    # ── Instrument cluster (left of centre) ──
    # Speedometer
    spd_cx = total_w//2 - 130
    spd_cy = db_y + 95
    spd_r  = 75
    fake_speed = 60 + 20*np.sin(fc*0.02)   # animated fake speed
    draw_speedometer_gauge(canvas, spd_cx, spd_cy, spd_r,
                           fake_speed, 200, "KM/H",
                           (0,0,255) if drowsy_s=="WARNING" else (0,200,100))

    # RPM gauge
    rpm_cx = total_w//2 + 130
    rpm_cy = db_y + 95
    fake_rpm = 2500 + 500*np.sin(fc*0.025)
    draw_speedometer_gauge(canvas, rpm_cx, rpm_cy, spd_r,
                           fake_rpm, 8000, "RPM",
                           (0,0,255) if drowsy_s=="WARNING" else (0,180,255))

    # ── Pedals — right side of dashboard ──
    ped_x = total_w - 240
    ped_y = db_y + 165
    draw_pedals(canvas, ped_x, ped_y, alert=(drowsy_s=="WARNING"))

    # ── Small indicator lights row ──
    light_y = db_y + 195
    lights = [
        ("ENG", (0,200,0)),
        ("BAT", (0,200,200)),
        ("OIL", (0,180,255)),
        ("TMP", (0,0,255) if drowsy_s=="WARNING" else (60,60,80)),
        ("SRS", (0,0,255) if drowsy_s=="WARNING" else (60,60,80)),
    ]
    for li,(lbl,lc) in enumerate(lights):
        lx = total_w//2 - 60 + li*30
        cv2.circle(canvas, (lx, light_y), 8, lc, -1)
        cv2.circle(canvas, (lx, light_y), 8, (80,75,70), 1)
        cv2.putText(canvas, lbl, (lx-10, light_y+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.24, (90,85,80), 1, cv2.LINE_AA)

    # ── Vent slats on sides of dashboard ──
    for vi in range(6):
        vx1 = 30;  vx2 = 120
        vy  = db_y + 40 + vi*14
        cv2.line(canvas, (vx1,vy),(vx2,vy), (45,40,35), 3)
        cv2.line(canvas, (total_w-vx2,vy),(total_w-vx1,vy), (45,40,35), 3)

    # ── Dashboard bottom padding / floor mat ──
    cv2.rectangle(canvas, (0, total_h-40), (total_w, total_h), (18,15,12), -1)
    cv2.line(canvas, (0, total_h-40), (total_w, total_h-40), (35,30,25), 1)

    # ── ESC hint ──
    cv2.putText(canvas, "ESC = Quit   |   Log -> Desktop",
                (total_w//2 - 120, total_h-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55,50,45), 1, cv2.LINE_AA)

    return canvas


# ==========================
# MAIN LOOP
# ==========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame   = cv2.flip(frame, 1)
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = landmarker.detect(mp_img)

    ear, mar, pitch, yaw = 0.0, 0.0, 0.0, 0.0
    elapsed = time.time() - session_start
    now     = time.time()
    frame_count += 1

    if results.face_landmarks:
        for face_landmarks in results.face_landmarks:
            fh, fw, _ = frame.shape
            left_eye  = np.array([[int(face_landmarks[i].x*fw),
                                   int(face_landmarks[i].y*fh)] for i in LEFT_EYE])
            right_eye = np.array([[int(face_landmarks[i].x*fw),
                                   int(face_landmarks[i].y*fh)] for i in RIGHT_EYE])

            ear        = (eye_aspect_ratio(left_eye)+eye_aspect_ratio(right_eye))/2
            mar        = mouth_aspect_ratio(face_landmarks, fw, fh)
            pitch, yaw = get_head_pose(face_landmarks, fw, fh)

            # Eye contours on raw frame
            cv2.polylines(frame, [left_eye],  True, (0,230,150), 1)
            cv2.polylines(frame, [right_eye], True, (0,230,150), 1)

            # ── EYE ──
            if ear < EAR_THR:
                eye_closed_f += 1
                eye_status    = "CLOSED"
            else:
                eye_closed_f  = 0
                eye_status    = "OPEN"
                drowsy_status = "NORMAL"

            # ── YAWN ──
            if mar > MAR_THR:
                yawn_f     += 1
                yawn_status = "YAWNING"
            else:
                if yawn_f >= YAWN_F and (now-last_yawn_t) > ALERT_COOLDOWN:
                    yawn_count += 1; last_yawn_t = now
                    speak_async("Yawn detected. Stay alert.")
                yawn_f = 0; yawn_status = "NORMAL"

            # ── HEAD NOD ──
            if pitch > NOD_THR:
                nod_f += 1; head_status = "NODDING"
            else:
                if nod_f >= NOD_F and (now-last_nod_t) > ALERT_COOLDOWN:
                    nod_count += 1; last_nod_t = now
                    speak_async("Head nodding detected. Are you drowsy?")
                nod_f = 0; head_status = "NORMAL"

            # ── DROWSINESS ──
            if eye_closed_f > DROWSY_F:
                drowsy_status = "WARNING"
                if (now-last_alert_t) > ALERT_COOLDOWN:
                    drowsy_count += 1; last_alert_t = now
                    trigger_alert("Drowsiness detected. Please park the car nearby.")

    EAR_HISTORY.append(ear)

    # Flash control
    if drowsy_status == "WARNING":
        FLASH_F += 1
    else:
        FLASH_F = 0
    flash_on = drowsy_status=="WARNING" and (FLASH_F//8)%2==0

    # Build full car interior canvas
    canvas = build_car_frame(
        frame, ear, mar, pitch, yaw,
        eye_status, yawn_status, head_status, drowsy_status,
        drowsy_count, yawn_count, nod_count,
        elapsed, EAR_HISTORY, flash_on, frame_count
    )

    # Log
    LOG_TICK += 1
    if LOG_TICK >= 30:
        log_row(ear, mar, pitch, yaw,
                eye_status, yawn_status, head_status, drowsy_status)
        LOG_TICK = 0

    cv2.imshow("Driver Safety System — Car Interior View", canvas)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print(f"\n Session log saved to:\n  {LOG_FILE}")
