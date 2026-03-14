import cv2
import mediapipe as mp
import pyautogui
import time
import threading
import numpy as np

# ─── Threading Shared State ────────────────────────────────────────────────────
latest_frame     = None
latest_landmarks = None
frame_lock       = threading.Lock()
landmark_lock    = threading.Lock()

# ─── PyAutoGUI Config ──────────────────────────────────────────────────────────
pyautogui.PAUSE     = 0
pyautogui.FAILSAFE  = False

# ─── Active Zone (normalized 0‒1) ─────────────────────────────────────────────
ZONE_LEFT   = 0.10
ZONE_RIGHT  = 0.90
ZONE_TOP    = 0.10
ZONE_BOTTOM = 0.90
DEAD_ZONE   = 20

# ─── Smoothing / Click ────────────────────────────────────────────────────────
smoothing  = 0.5
last_click = 0
mouse_x    = mouse_y = 0
x1 = y1 = x2 = y2 = 0

# ─── Scroll ───────────────────────────────────────────────────────────────────
last_scroll_y    = None
SCROLL_SENS      = 5
scroll_mode_ctr  = 0
SCROLL_THRESHOLD = 3

# ─── Pause (pinky‑up gesture) ─────────────────────────────────────────────────
tracking_paused      = False
pause_countdown_start = None
PAUSE_COUNTDOWN      = 2
pinky_ctr            = 0
PINKY_THRESHOLD      = 6
pinky_drop_ctr       = 0
PINKY_DROP_THRESHOLD = 6
last_pinky_trigger   = 0

# ─── Task View (three fingers) ────────────────────────────────────────────────
task_view_ctr       = 0
TASK_VIEW_THRESHOLD = 4
last_task_view      = 0

# ─── Close (middle finger) ────────────────────────────────────────────────────
middle_ctr            = 0
MIDDLE_THRESHOLD      = 6
middle_drop_ctr       = 0
MIDDLE_DROP_THRESHOLD = 6
middle_countdown_start = None
MIDDLE_COUNTDOWN      = 2
last_middle_trigger   = 0

# ─── Design Palette ───────────────────────────────────────────────────────────
C_BG        = (15,  15,  20)      # near-black background panel
C_ACCENT    = (0,   220, 160)     # mint green – active / good
C_WARN      = (255, 180,  0)      # amber – neutral info
C_DANGER    = (220,  60,  60)     # red – danger / close
C_PURPLE    = (170,  80, 220)     # purple – scroll mode
C_CYAN      = (0,   210, 255)     # cyan – task view
C_TEXT      = (230, 230, 235)     # off-white text
C_SUBTEXT   = (130, 130, 150)     # muted subtext
C_ZONE      = (255, 165,   0)     # orange zone border
C_DOT_MOVE  = (0,   220, 160)     # moving dot
C_DOT_IDLE  = (0,   165, 255)     # idle dead-zone dot
C_DOT_PAUSE = (220,  60,  60)     # paused dot

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_PLAIN = cv2.FONT_HERSHEY_SIMPLEX

# ─── MediaPipe Setup ──────────────────────────────────────────────────────────
mp_hands       = mp.solutions.hands
mp_draw        = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

capture_hands = mp_hands.Hands(
    max_num_hands         = 1,
    model_complexity      = 0,
    min_detection_confidence = 0.7,
    min_tracking_confidence  = 0.7,
)

screen_width, screen_height = pyautogui.size()
camera = cv2.VideoCapture(0)

# ═══════════════════════════════════════════════════════════════════════════════
# GESTURE DETECTORS
# ═══════════════════════════════════════════════════════════════════════════════

def _thumb_curled(lm):
    d = ((lm[4].x - lm[5].x)**2 + (lm[4].y - lm[5].y)**2) ** 0.5
    return d < 0.10

def only_pinky_up(lm):
    return (
        lm[20].y < lm[18].y          # pinky up
        and lm[8].y  > lm[6].y       # index down
        and lm[12].y > lm[10].y      # middle down
        and lm[16].y > lm[14].y      # ring down
        and _thumb_curled(lm)
    )

def two_fingers_up(lm):
    return (
        lm[8].y  < lm[6].y           # index up
        and lm[12].y < lm[10].y      # middle up
        and lm[16].y > lm[14].y      # ring down
        and lm[20].y > lm[18].y      # pinky down
    )

def three_fingers_up(lm):
    return (
        lm[8].y  < lm[6].y           # index up
        and lm[12].y < lm[10].y      # middle up
        and lm[16].y < lm[14].y      # ring up
        and lm[20].y > lm[18].y      # pinky down
        and _thumb_curled(lm)
    )

def only_middle_up(lm):
    return (
        lm[12].y < lm[10].y          # middle up
        and lm[8].y  > lm[6].y       # index down
        and lm[16].y > lm[14].y      # ring down
        and lm[20].y > lm[18].y      # pinky down
    )

# ═══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=10, alpha=0.55, thickness=-1):
    """Semi-transparent rounded rectangle."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def draw_pill(img, x, y, label, color, text_color=None, alpha=0.7):
    """Small pill-shaped badge."""
    tc = text_color or C_BG
    (tw, th), _ = cv2.getTextSize(label, FONT_PLAIN, 0.48, 1)
    pad_x, pad_y = 10, 5
    draw_rounded_rect(img, x, y - th - pad_y, x + tw + pad_x*2, y + pad_y,
                      color, radius=8, alpha=alpha)
    cv2.putText(img, label, (x + pad_x, y), FONT_PLAIN, 0.48, tc, 1, cv2.LINE_AA)

def put_text(img, text, pos, scale=0.6, color=C_TEXT, thickness=1):
    cv2.putText(img, text, pos, FONT, scale, color, thickness, cv2.LINE_AA)

def draw_status_panel(img, h, w, dist, is_scrolling, task_view, paused):
    """Left-side HUD panel."""
    panel_w = 200
    panel_h = 175
    px, py  = 10, 10
    draw_rounded_rect(img, px, py, px + panel_w, py + panel_h,
                      C_BG, radius=12, alpha=0.65)

    # Title
    put_text(img, "HAND CURSOR", (px + 12, py + 26), scale=0.55,
             color=C_ACCENT, thickness=1)
    # Divider line
    cv2.line(img, (px + 10, py + 33), (px + panel_w - 10, py + 33),
             (60, 60, 70), 1)

    # Status rows
    rows = [
        ("MODE",   "PAUSED"  if paused     else
                   "SCROLL"  if is_scrolling else
                   "TASK VW" if task_view   else "TRACK",
         C_DANGER if paused else
         C_PURPLE if is_scrolling else
         C_CYAN   if task_view   else C_ACCENT),
        ("DIST",   str(dist), C_WARN),
        ("SCREEN", f"{int(mouse_x)}x{int(mouse_y)}", C_SUBTEXT),
    ]
    for i, (label, value, col) in enumerate(rows):
        ry = py + 55 + i * 36
        put_text(img, label, (px + 14, ry), scale=0.42, color=C_SUBTEXT)
        put_text(img, value, (px + 75, ry), scale=0.52, color=col, thickness=1)

    # Bottom hint
    put_text(img, "ESC to exit", (px + 14, py + panel_h - 10),
             scale=0.38, color=(80, 80, 100))

def draw_gesture_legend(img, h, w):
    """Bottom-right gesture reference card."""
    gestures = [
        ("\u2600  Index  = Move",    C_ACCENT),
        ("\u25EF  2 fingers = Scroll", C_PURPLE),
        ("\u25B3  3 fingers = TaskVw", C_CYAN),
        ("\u2606  Pinky  = Pause",   C_WARN),
        ("\u00D7  Middle = Close",   C_DANGER),
    ]
    card_w  = 205
    line_h  = 22
    card_h  = len(gestures) * line_h + 20
    cx = w - card_w - 10
    cy = h - card_h - 10
    draw_rounded_rect(img, cx, cy, cx + card_w, cy + card_h,
                      C_BG, radius=12, alpha=0.60)
    for i, (txt, col) in enumerate(gestures):
        put_text(img, txt, (cx + 12, cy + 18 + i * line_h),
                 scale=0.40, color=col)

def draw_countdown_bar(img, label, elapsed, total, color, w, h):
    """Centered countdown with a progress bar."""
    progress = min(elapsed / total, 1.0)
    bar_w, bar_h = 320, 10
    bx = (w - bar_w) // 2
    by = h // 2 + 24

    # Dark backdrop
    draw_rounded_rect(img, bx - 20, by - 55, bx + bar_w + 20, by + bar_h + 20,
                      C_BG, radius=14, alpha=0.75)

    # Label
    remaining = int(total - elapsed) + 1
    put_text(img, f"{label}  IN  {remaining}...",
             (bx, by - 14), scale=0.90, color=color, thickness=2)

    # Track
    cv2.rectangle(img, (bx, by), (bx + bar_w, by + bar_h), (50, 50, 60), -1)
    # Fill
    cv2.rectangle(img, (bx, by), (bx + int(bar_w * progress), by + bar_h), color, -1)

def draw_zone_border(img, h, w):
    zx1 = int(ZONE_LEFT   * w)
    zx2 = int(ZONE_RIGHT  * w)
    zy1 = int(ZONE_TOP    * h)
    zy2 = int(ZONE_BOTTOM * h)
    # Dashed-ish effect: draw in segments
    seg = 12
    gap = 7
    for x in range(zx1, zx2, seg + gap):
        cv2.line(img, (x, zy1), (min(x+seg, zx2), zy1), C_ZONE, 1)
        cv2.line(img, (x, zy2), (min(x+seg, zx2), zy2), C_ZONE, 1)
    for y in range(zy1, zy2, seg + gap):
        cv2.line(img, (zx1, y), (zx1, min(y+seg, zy2)), C_ZONE, 1)
        cv2.line(img, (zx2, y), (zx2, min(y+seg, zy2)), C_ZONE, 1)
    # Corners
    corner = 16
    cv2.line(img, (zx1, zy1), (zx1+corner, zy1), C_ZONE, 2)
    cv2.line(img, (zx1, zy1), (zx1, zy1+corner), C_ZONE, 2)
    cv2.line(img, (zx2, zy1), (zx2-corner, zy1), C_ZONE, 2)
    cv2.line(img, (zx2, zy1), (zx2, zy1+corner), C_ZONE, 2)
    cv2.line(img, (zx1, zy2), (zx1+corner, zy2), C_ZONE, 2)
    cv2.line(img, (zx1, zy2), (zx1, zy2-corner), C_ZONE, 2)
    cv2.line(img, (zx2, zy2), (zx2-corner, zy2), C_ZONE, 2)
    cv2.line(img, (zx2, zy2), (zx2, zy2-corner), C_ZONE, 2)

def draw_cursor_dot(img, x, y, paused, scrolling):
    """Animated ring + dot for the fingertip."""
    if paused:
        col = C_DOT_PAUSE
    elif scrolling:
        col = C_PURPLE
    else:
        col = C_DOT_MOVE
    cv2.circle(img, (x, y), 14, col, 1, cv2.LINE_AA)   # outer ring
    cv2.circle(img, (x, y),  5, col, -1, cv2.LINE_AA)  # filled dot

# ═══════════════════════════════════════════════════════════════════════════════
# HAND PROCESSING THREAD
# ═══════════════════════════════════════════════════════════════════════════════

def process_hands():
    global latest_landmarks
    while True:
        with frame_lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = capture_hands.process(rgb)
        with landmark_lock:
            latest_landmarks = result.multi_hand_landmarks

threading.Thread(target=process_hands, daemon=True).start()

# ─── Custom landmark drawing style ────────────────────────────────────────────
LANDMARK_SPEC = mp_draw.DrawingSpec(color=(0, 200, 120), thickness=2, circle_radius=2)
CONNECT_SPEC  = mp_draw.DrawingSpec(color=(60, 60, 80),  thickness=1)

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

while True:
    ret, image = camera.read()
    if not ret:
        continue

    image = cv2.flip(image, 1)
    ih, iw = image.shape[:2]

    with frame_lock:
        latest_frame = image.copy()
    with landmark_lock:
        all_hands = latest_landmarks

    # ── Declare per-frame gesture states ──────────────────────────────────────
    is_scrolling = False
    task_view    = False

    if all_hands:
        for hand in all_hands:
            # Draw skeleton with custom style
            mp_draw.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS,
                                   LANDMARK_SPEC, CONNECT_SPEC)
            lm = hand.landmark

            draw_zone_border(image, ih, iw)

            # ── PINKY → PAUSE ─────────────────────────────────────────────────
            if only_pinky_up(lm):
                pinky_ctr      = min(pinky_ctr + 1, PINKY_THRESHOLD)
                pinky_drop_ctr = 0
            else:
                pinky_drop_ctr = min(pinky_drop_ctr + 1, PINKY_DROP_THRESHOLD)
                if pinky_drop_ctr >= PINKY_DROP_THRESHOLD:
                    pinky_ctr = max(pinky_ctr - 1, 0)
                    if pinky_ctr == 0:
                        pause_countdown_start = None

            if pinky_ctr >= PINKY_THRESHOLD and time.time() - last_pinky_trigger > 2.0:
                if pause_countdown_start is None:
                    pause_countdown_start = time.time()
                elapsed   = time.time() - pause_countdown_start
                remaining = PAUSE_COUNTDOWN - elapsed
                if remaining > 0:
                    draw_countdown_bar(image,
                                       "RESUMING" if tracking_paused else "PAUSING",
                                       elapsed, PAUSE_COUNTDOWN, C_WARN, iw, ih)
                else:
                    tracking_paused       = not tracking_paused
                    last_pinky_trigger    = time.time()
                    pause_countdown_start = None
                    pinky_ctr             = 0
                    pinky_drop_ctr        = 0

            # ── MIDDLE → CLOSE ────────────────────────────────────────────────
            if only_middle_up(lm):
                middle_ctr      = min(middle_ctr + 1, MIDDLE_THRESHOLD)
                middle_drop_ctr = 0
            else:
                middle_drop_ctr = min(middle_drop_ctr + 1, MIDDLE_DROP_THRESHOLD)
                if middle_drop_ctr >= MIDDLE_DROP_THRESHOLD:
                    middle_ctr = max(middle_ctr - 1, 0)
                    if middle_ctr == 0:
                        middle_countdown_start = None
                        last_middle_trigger    = 0
                        middle_drop_ctr        = 0

            if middle_ctr >= MIDDLE_THRESHOLD and time.time() - last_middle_trigger > 2.0:
                if middle_countdown_start is None:
                    middle_countdown_start = time.time()
                elapsed   = time.time() - middle_countdown_start
                remaining = MIDDLE_COUNTDOWN - elapsed
                if remaining > 0:
                    draw_countdown_bar(image, "CLOSING", elapsed,
                                       MIDDLE_COUNTDOWN, C_DANGER, iw, ih)
                else:
                    draw_status_panel(image, ih, iw, 0, False, False, True)
                    cv2.imshow("Hand Cursor", image)
                    cv2.waitKey(500)
                    camera.release()
                    cv2.destroyAllWindows()
                    exit()

            if not tracking_paused:
                # ── THREE FINGERS → TASK VIEW ──────────────────────────────────
                if three_fingers_up(lm):
                    task_view_ctr = min(task_view_ctr + 1, TASK_VIEW_THRESHOLD)
                else:
                    task_view_ctr = max(task_view_ctr - 1, 0)

                task_view = task_view_ctr >= TASK_VIEW_THRESHOLD
                if task_view and time.time() - last_task_view > 1.5:
                    pyautogui.hotkey('win', 'tab')
                    last_task_view = time.time()
                    task_view_ctr  = 0

                # ── TWO FINGERS → SCROLL ───────────────────────────────────────
                if two_fingers_up(lm):
                    scroll_mode_ctr = min(scroll_mode_ctr + 1, SCROLL_THRESHOLD)
                else:
                    scroll_mode_ctr = max(scroll_mode_ctr - 1, 0)

                is_scrolling = scroll_mode_ctr >= SCROLL_THRESHOLD

            # ── INDEX FINGERTIP (landmark 8) ───────────────────────────────────
            ix = int(lm[8].x * iw)
            iy = int(lm[8].y * ih)

            if tracking_paused:
                draw_cursor_dot(image, ix, iy, True, False)
            elif is_scrolling:
                draw_cursor_dot(image, ix, iy, False, True)
                if last_scroll_y is not None:
                    delta      = last_scroll_y - lm[8].y
                    scroll_amt = int(delta * screen_height * SCROLL_SENS)
                    if abs(scroll_amt) > 0:
                        pyautogui.scroll(scroll_amt)
                last_scroll_y = lm[8].y
            else:
                last_scroll_y = None
                cx = max(ZONE_LEFT,  min(ZONE_RIGHT,  lm[8].x))
                cy = max(ZONE_TOP,   min(ZONE_BOTTOM, lm[8].y))
                tx = (cx - ZONE_LEFT) / (ZONE_RIGHT  - ZONE_LEFT) * screen_width
                ty = (cy - ZONE_TOP)  / (ZONE_BOTTOM - ZONE_TOP)  * screen_height
                dx = tx - mouse_x
                dy = ty - mouse_y
                if (dx**2 + dy**2) ** 0.5 > DEAD_ZONE:
                    mouse_x += smoothing * dx
                    mouse_y += smoothing * dy
                    pyautogui.moveTo(mouse_x, mouse_y)
                    draw_cursor_dot(image, ix, iy, False, False)
                else:
                    cv2.circle(image, (ix, iy), 14, C_DOT_IDLE, 1, cv2.LINE_AA)
                    cv2.circle(image, (ix, iy),  4, C_DOT_IDLE, -1, cv2.LINE_AA)
                x1, y1 = ix, iy

            # ── THUMB TIP (landmark 4) ─────────────────────────────────────────
            tx4 = int(lm[4].x * iw)
            ty4 = int(lm[4].y * ih)
            cv2.circle(image, (tx4, ty4), 7, C_ACCENT, -1, cv2.LINE_AA)
            x2, y2 = tx4, ty4

            # ── MIDDLE TIP (landmark 12) ───────────────────────────────────────
            mx = int(lm[12].x * iw)
            my = int(lm[12].y * ih)
            cv2.circle(image, (mx, my), 5, (180, 80, 220), -1, cv2.LINE_AA)

        # ── CLICK LOGIC ───────────────────────────────────────────────────────
        dist = y2 - y1
        if not tracking_paused and dist < 22:
            if time.time() - last_click > 0.5:
                pyautogui.click()
                last_click = time.time()
                # Flash ring on click
                cv2.circle(image, (x1, y1), 22, C_ACCENT, 2, cv2.LINE_AA)

    # ── OVERLAY PANELS ────────────────────────────────────────────────────────
    dist_display = (y2 - y1) if all_hands else 0
    draw_status_panel(image, ih, iw, dist_display, is_scrolling, task_view, tracking_paused)
    draw_gesture_legend(image, ih, iw)

    # Paused full-border highlight
    if tracking_paused:
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (iw - 1, ih - 1), C_DANGER, 5)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)

    cv2.imshow("Hand Cursor", image)
    if cv2.waitKey(1) == 27:   # ESC
        break

camera.release()
cv2.destroyAllWindows()