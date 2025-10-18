import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)

img_face_only = cv2.imread("image_face_only.jpg")    
img_hand_in_face = cv2.imread("image_no_face.jpeg")  
img_no_face = cv2.imread("image_hand_in_face.jpg")       

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Kamera tidak terdeteksi, coba ubah index 0/1/2")
    exit()

print("✅ Kamera aktif, tekan 'Q' untuk keluar")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_detection.process(rgb)
    hand_results = hands.process(rgb)

    face_detected = False
    face_box = None
    hand_detected = hand_results.multi_hand_landmarks is not None
    hand_inside_face = False

    if face_results.detections:
        face_detected = True
        for detection in face_results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x, y, w_box, h_box = int(bboxC.xmin * w), int(bboxC.ymin * h), int(bboxC.width * w), int(bboxC.height * h)
            face_box = (x, y, x + w_box, y + h_box)
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

    if hand_detected:
        for handLms in hand_results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            if face_box:
                (fx1, fy1, fx2, fy2) = face_box
                for lm in handLms.landmark:
                    hx, hy = int(lm.x * w), int(lm.y * h)
                    if fx1 < hx < fx2 and fy1 < hy < fy2:
                        hand_inside_face = True
                        cv2.circle(frame, (hx, hy), 6, (0, 255, 0), cv2.FILLED)

    if face_detected:
        if hand_inside_face:
            display_img = img_no_face.copy()
        elif hand_detected:
            display_img = img_hand_in_face.copy()
        else:
            display_img = img_face_only.copy()
    else:
        display_img = img_no_face.copy()

    cam_height = 480
    cam_width = int(cam_height * (w / h))
    frame_resized = cv2.resize(frame, (cam_width, cam_height))

    display_resized = cv2.resize(display_img, (cam_width, cam_height))

    combined = np.hstack((frame_resized, display_resized))

    cv2.imshow("Face & Hand Gesture Detection", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
