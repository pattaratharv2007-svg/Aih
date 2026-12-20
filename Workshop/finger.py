import cv2
import mediapipe as mp
import socket
import numpy as np

# PICO HOTSPOT - NO CONFIG NEEDED
PICO_IP = "192.168.4.1"  
PICO_PORT = 12345

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8)
mp_draw = mp.solutions.drawing_utils

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

print("Connect PC to 'PicoFingerLED' WiFi first!")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(rgb)
    finger_count = 0
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            h, w, c = frame.shape
            lm_list = [[lm.x*w, lm.y*h] for lm in hand_landmarks.landmark]
            
            # Thumb
            if lm_list[4][0] < lm_list[3][0]:
                finger_count += 1
            # Fingers
            for id in [8,12,16,20]:
                if lm_list[id][1] < lm_list[id-2][1]:
                    finger_count += 1
    
    # Send finger count
    try:
        sock.sendto(str(min(finger_count,5)).encode(), (PICO_IP, PICO_PORT))
        cv2.putText(frame, f'✅ {finger_count}', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        print(f"Fingers: {finger_count}")
    except:
        cv2.putText(frame, '❌ Pico Offline', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    
    cv2.imshow('Finger Control', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
sock.close()
