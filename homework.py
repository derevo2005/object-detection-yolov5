import os
import time
import math
import datetime as dt
import numpy as np
from collections import defaultdict, deque

import cv2
import torch

YOLO_CLASSES_UK = {
    "person": "людина",
    "bicycle": "велосипед",
    "car": "автомобіль",
    "motorcycle": "мотоцикл",
    "airplane": "літак",
    "bus": "автобус",
    "train": "поїзд",
    "truck": "вантажівка",
    "boat": "човен",
    "traffic light": "світлофор",
    "fire hydrant": "пожежний гідрант",
    "stop sign": "знак СТОП",
    "parking meter": "паркомат",
    "bench": "лавка",
    "bird": "птах",
    "cat": "кіт",
    "dog": "собака",
    "horse": "кінь",
    "sheep": "вівця",
    "cow": "корова",
    "elephant": "слон",
    "bear": "ведмідь",
    "zebra": "зебра",
    "giraffe": "жираф",
    "backpack": "рюкзак",
    "umbrella": "парасолька",
    "handbag": "сумка",
    "tie": "краватка",
    "suitcase": "валіза",
    "frisbee": "фрізбі",
    "skis": "лижі",
    "snowboard": "сноуборд",
    "sports ball": "м'яч",
    "kite": "повітряний змій",
    "baseball bat": "бейсбольна біта",
    "baseball glove": "рукавиця",
    "skateboard": "скейтборд",
    "surfboard": "серфборд",
    "tennis racket": "тенісна ракетка",
    "bottle": "пляшка",
    "wine glass": "келих",
    "cup": "чашка",
    "fork": "виделка",
    "knife": "ніж",
    "spoon": "ложка",
    "bowl": "миска",
    "banana": "банан",
    "apple": "яблуко",
    "sandwich": "сендвіч",
    "orange": "апельсин",
    "broccoli": "броколі",
    "carrot": "морква",
    "hot dog": "хот-дог",
    "pizza": "піца",
    "donut": "пончик",
    "cake": "торт",
    "chair": "стілець",
    "couch": "диван",
    "potted plant": "вазон",
    "bed": "ліжко",
    "dining table": "стіл",
    "toilet": "туалет",
    "tv": "телевізор",
    "laptop": "ноутбук",
    "mouse": "миша",
    "remote": "пульт",
    "keyboard": "клавіатура",
    "cell phone": "телефон",
    "microwave": "мікрохвильовка",
    "oven": "духовка",
    "toaster": "тостер",
    "sink": "раковина",
    "refrigerator": "холодильник",
    "book": "книга",
    "clock": "годинник",
    "vase": "ваза",
    "scissors": "ножиці",
    "teddy bear": "плюшевий ведмідь",
    "hair drier": "фен",
    "toothbrush": "зубна щітка",
}

ALERT_SOUND = "alert.wav"
IMPORTANT_CLASSES = {"person", "car"}
_last_sound_time = 0.0
SOUND_COOLDOWN_SEC = 1.2

def try_play_sound():
    global _last_sound_time
    now = time.time()
    if now - _last_sound_time < SOUND_COOLDOWN_SEC:
        return
    if not os.path.exists(ALERT_SOUND):
        return
    try:
        from playsound import playsound
        playsound(ALERT_SOUND, block=False)
        _last_sound_time = now
    except Exception:
        pass


roi_enabled = False
roi_drawing = False
roi_x1 = roi_y1 = roi_x2 = roi_y2 = -1

def normalize_roi(x1, y1, x2, y2):
    xa, xb = sorted([x1, x2])
    ya, yb = sorted([y1, y2])
    return xa, ya, xb, yb

def point_in_roi(cx, cy, roi):
    x1, y1, x2, y2 = roi
    return x1 <= cx <= x2 and y1 <= cy <= y2

def on_mouse(event, x, y, flags, param):
    global roi_drawing, roi_x1, roi_y1, roi_x2, roi_y2, roi_enabled
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_drawing = True
        roi_x1, roi_y1 = x, y
        roi_x2, roi_y2 = x, y
        roi_enabled = True
    elif event == cv2.EVENT_MOUSEMOVE and roi_drawing:
        roi_x2, roi_y2 = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        roi_drawing = False
        roi_x2, roi_y2 = x, y


NEXT_ID = 1
TRACKS = {}
TRAIL_LEN = 30
MAX_MISS = 12
MATCH_DIST = 60

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def update_tracks(points):
    """points: список (cx, cy)"""
    global NEXT_ID, TRACKS
    assigned = set()

    for tid in list(TRACKS.keys()):
        best_i = -1
        best_d = 1e9

        for i, p in enumerate(points):
            if i in assigned:
                continue
            d = dist((TRACKS[tid]["cx"], TRACKS[tid]["cy"]), p)
            if d < best_d:
                best_d = d
                best_i = i

        if best_i != -1 and best_d <= MATCH_DIST:
            cx, cy = points[best_i]
            TRACKS[tid]["cx"], TRACKS[tid]["cy"] = cx, cy
            TRACKS[tid]["miss"] = 0
            TRACKS[tid]["trail"].append((cx, cy))
            assigned.add(best_i)
        else:
            TRACKS[tid]["miss"] += 1

    for i, (cx, cy) in enumerate(points):
        if i in assigned:
            continue
        TRACKS[NEXT_ID] = {"cx": cx, "cy": cy, "miss": 0, "trail": deque([(cx, cy)], maxlen=TRAIL_LEN)}
        NEXT_ID += 1

    for tid in list(TRACKS.keys()):
        if TRACKS[tid]["miss"] > MAX_MISS:
            del TRACKS[tid]


LOG_FILE = "detections.txt"
_last_log_time_by_class = defaultdict(lambda: 0.0)
LOG_COOLDOWN_SEC = 0.8

def log_detection(class_uk, conf):
    now = time.time()
    if now - _last_log_time_by_class[class_uk] < LOG_COOLDOWN_SEC:
        return
    _last_log_time_by_class[class_uk] = now

    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] Виявлено: {class_uk} ({conf*100:.1f}%)\n"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)


conf_th = 0.35
iou_th = 0.45

size_filter_enabled = False
min_area = 800
max_area = 200000



def main():
    global conf_th, iou_th, roi_enabled, size_filter_enabled, min_area, max_area

    print("Домашнє завдання: Розпізнавання об'єктів з веб-камери (YOLOv5)")
    print("Керування:")
    print("  q / ESC  - вихід")
    print("  s        - зберегти скріншот")
    print("  + / -    - збільшити / зменшити поріг впевненості")
    print("  r        - увімк / вимк ROI (зону можна намалювати мишкою)")
    print("  f        - увімк / вимк фільтр за розміром bbox")
    print("  [ / ]    - змінити min площу (крок 200)")
    print("  { / }    - змінити max площу (крок 2000)")
    print("  t        - увімк / вимк траєкторії (трекінг)")
    print("")

    model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    model.conf = conf_th
    model.iou = iou_th

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Помилка: камера не відкрилась. Перевірте доступ / індекс камери")
        return
    
    cv2.namedWindow("YOLOv5 Реальний час")
    cv2.setMouseCallback("YOLOv5 Реальний час", on_mouse)

    prev_time = time.time()
    fps = 0.0
    trajectories_enabled = True

    while True:
        ok, frame = cap.read()
        if not ok:
            break


        roi = None
        if roi_enabled and roi_x1 >= 0:
            x1, y1, x2, y2 = normalize_roi(roi_x1, roi_y1, roi_x2, roi_y2)
            roi = (x1, y1, x2, y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, "ROI", (x1, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
        model.conf = conf_th
        model.iou = iou_th
        results = model(frame)
        det = results.xyxy[0].cpu().numpy()

        object_counts = defaultdict(int)

        track_points = []

        for x1, y1, x2, y2, conf, cls in det:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            conf = float(conf)
            cls = int(cls)

            class_en = model.names[cls]
            class_uk = YOLO_CLASSES_UK.get(class_en, class_en)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if roi is not None:
                if not point_in_roi(cx, cy, roi):
                    continue

            area = max(0, (x2 - x1)) * max(0, (y2 - y1))
            if size_filter_enabled:
                if area < min_area or area > max_area:
                    continue

            object_counts[class_uk] += 1

            log_detection(class_uk, conf)

            if class_en in IMPORTANT_CLASSES:
                try_play_sound()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{class_uk} {conf*100:.1f}%",
                        (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if class_en == "person":
                track_points.append((cx, cy))

        if trajectories_enabled:
            update_tracks(track_points)
            for tid, data in TRACKS.items():
                trail = list(data["trail"])
                if len(trail) >= 2:
                    pts = np.array([[int(p[0]), int(p[1])] for p in trail], dtype=np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], False, (0, 0, 255), 2)
                cv2.putText(
                    frame,
                    f"ID {tid}",
                    (int(data["cx"]) + 6, int(data["cy"]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

        now = time.time()
        inst_fps = 1.0 / max(1e-6, (now - prev_time))
        fps = 0.9 * fps + 0.1 * inst_fps
        prev_time = now

        lines = []
        if object_counts:
            top = sorted(object_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            for name, cnt in top:
                lines.append(f"{name}: {cnt}")
        else:
            lines.append("Немає об'єктів")

        lines2 = [
            f"FPS: {fps:.1f}",
            f"Confidence: {conf_th:.2f}",
            f"ROI: {'ON' if roi_enabled else 'OFF'}",
            f"Size filter: {'ON' if size_filter_enabled else 'OFF'}",
        ]
        if size_filter_enabled:
            lines2.append(f"min площа: {min_area}")
            lines2.append(f"max площа: {max_area}")

        y0 = 25
        for i, t in enumerate(lines2):
            cv2.putText(frame, t, (10, y0 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        y1 = y0 + len(lines2) * 22 + 10
        for i, t in enumerate(lines):
            cv2.putText(frame, t, (10, y1 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

        cv2.imshow("YOLOv5 Реальний час", frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord('q')):
            break
        
        elif key == ord('s'):
            filename = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(filename, frame)
            print(f"Збережено: {filename}")

        elif key == ord('+') or key == ord('='):
            conf_th = min(0.95, conf_th + 0.05)

        elif key == ord('-') or key == ord('_'):
            conf_th = max(0.05, conf_th - 0.05)

        elif key == ord('r'):
            roi_enabled = not roi_enabled
            if not roi_enabled:
                pass
                
        elif key == ord('f'):
            size_filter_enabled = not size_filter_enabled

        elif key == ord('['):
            min_area = max(0, min_area - 200)

        elif key == ord(']'):
            min_area = min_area + 200

        elif key == ord('{'):
            max_area = max(1000, max_area - 2000)

        elif key == ord('}'):
            max_area = max_area + 2000

        elif key == ord('t'):
            trajectories_enabled = not trajectories_enabled

    cap.release()
    cv2.destroyAllWindows()
    print("Готово! Історія детекція у файлі detections.txt")

if __name__ == "__main__":
    main()


    