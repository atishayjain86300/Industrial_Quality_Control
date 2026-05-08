from ultralytics import YOLO
import cv2
import os
import csv
import time
import random
from datetime import datetime

# ==========================================
# LOAD YOLO MODEL
# ==========================================

model = YOLO('yolov8n.pt')

# ==========================================
# CREATE FOLDERS
# ==========================================

if not os.path.exists('defects'):
    os.makedirs('defects')

# ==========================================
# CREATE CSV LOG FILE
# ==========================================

if not os.path.exists('defect_log.csv'):

    with open('defect_log.csv', 'w', newline='') as f:

        writer = csv.writer(f)

        writer.writerow([
            'Time',
            'Defect Type',
            'Confidence'
        ])

# ==========================================
# OPEN CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

# ==========================================
# COUNTERS
# ==========================================

total_products = 0
defective_products = 0

# ==========================================
# COOLDOWN TIMER
# ==========================================

last_detection_time = 0
cooldown = 2

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO Detection
    results = model(frame)

    status = "WAITING"
    color = (255, 255, 0)

    current_time = time.time()

    # ==========================================
    # PROCESS DETECTIONS
    # ==========================================

    for r in results:

        boxes = r.boxes

        for box in boxes:

            conf = float(box.conf[0])

            cls = int(box.cls[0])

            label = model.names[cls]

            # Detect only bottles
            if label != 'bottle':
                continue

            # Bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Count only once every 2 seconds
            if current_time - last_detection_time > cooldown:

                total_products += 1

                # ==========================================
                # FAKE INDUSTRIAL AI LOGIC
                # ==========================================

                ai_result = random.choice([
                    "PASS",
                    "PASS",
                    "PASS",
                    "FAIL"
                ])

                # ==========================================
                # PASS PRODUCT
                # ==========================================

                if ai_result == "PASS":

                    status = "PASS"

                    color = (0, 255, 0)

                    defect_name = "proper_bottle"

                # ==========================================
                # FAIL PRODUCT
                # ==========================================

                else:

                    status = "FAIL"

                    color = (0, 0, 255)

                    defective_products += 1

                    defect_name = random.choice([
                        "missing_cap",
                        "scratch",
                        "leakage",
                        "wrong_label",
                        "broken_bottle"
                    ])

                    # Save defect image
                    filename = f"defects/defect_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"

                    cv2.imwrite(filename, frame)

                    # Save CSV log
                    with open('defect_log.csv', 'a', newline='') as f:

                        writer = csv.writer(f)

                        writer.writerow([
                            datetime.now(),
                            defect_name,
                            conf
                        ])

                # Update cooldown
                last_detection_time = current_time

            # ==========================================
            # DRAW BOUNDING BOX
            # ==========================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # ==========================================
            # SHOW LABEL
            # ==========================================

            text = f"{status} | {conf:.2f}"

            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    # ==========================================
    # SHOW STATUS
    # ==========================================

    cv2.putText(
        frame,
        f"Status: {status}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        3
    )

    # ==========================================
    # SHOW TOTAL PRODUCTS
    # ==========================================

    cv2.putText(
        frame,
        f"Total Products: {total_products}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ==========================================
    # SHOW DEFECTIVE PRODUCTS
    # ==========================================

    cv2.putText(
        frame,
        f"Defective Products: {defective_products}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    # ==========================================
    # SHOW CAMERA OUTPUT
    # ==========================================

    cv2.imshow(
        "Industrial Quality Control System",
        frame
    )

    # ==========================================
    # EXIT KEY
    # ==========================================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==========================================
# RELEASE CAMERA
# ==========================================

cap.release()

cv2.destroyAllWindows()