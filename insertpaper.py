
import cv2, numpy as np
def _on_mouse(event, x, y, flags, param):
    global _calib_pts
    if event == cv2.EVENT_LBUTTONDOWN and len(_calib_pts) < 4:
        _calib_pts.append((x, y))
        print(f"[Calib] Point {len(_calib_pts)}: ({x}, {y})")

def calibrate_Papar(cap):
    global _calib_pts
    _calib_pts = []
    win = "please insert your maze under camera"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_mouse)
    print("set your maze")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        disp = frame.copy()
        
        cv2.imshow(win, disp)
        key = cv2.waitKey(1) & 0xFF
        if key == 13:
           break
             
    cv2.destroyWindow(win)
    return key


def getkey():
    while True:
        k = cv2.waitKey(1) & 0xFF
        if ord('a') <= k <= ord('z') or k in [13, 27]:
            break