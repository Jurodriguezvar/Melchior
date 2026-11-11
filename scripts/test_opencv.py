import cv2

cap = cv2.VideoCapture(0)
print("Cámara abierta:", cap.isOpened())
while True:
    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer un frame")
        break
    cv2.imshow("prueba", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()