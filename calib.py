import cv2
BASE = '/content'
cap = cv2.VideoCapture(f'{BASE}/porch.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 60)
ok, f = cap.read(); cap.release()
h, w = f.shape[:2]; print('Frame (h, w):', h, w)
for x in range(0, w, 100):
    cv2.line(f, (x,0), (x,h), (255,255,255), 1); cv2.putText(f, str(x), (x+2,12), 0, 0.4, (0,255,255), 1)
for y in range(0, h, 100):
    cv2.line(f, (0,y), (w,y), (255,255,255), 1); cv2.putText(f, str(y), (2,y-2), 0, 0.4, (0,255,255), 1)
cv2.imwrite('/content/calib.jpg', f)