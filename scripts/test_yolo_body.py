import time
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")  
cap = cv2.VideoCapture(0)

frames, t0 = 0, None
while True:
    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer la cámara")
        break

    res = model(frame, verbose=False)[0]
    vista = res.plot()

    if t0 is None:        
        t0 = time.time()
    else:
        frames += 1
        fps = frames / (time.time() - t0)
        cv2.putText(vista, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("prueba YOLO cuerpo", vista)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()