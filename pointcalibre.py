import cv2
import numpy as np
WARP_SIZE = 400

_calib_pts = []
def _on_mouse(event, x, y, flags, param):
    global _calib_pts
    if event == cv2.EVENT_LBUTTONDOWN and len(_calib_pts) < 4:
        _calib_pts.append((x, y))
        print(f"[Calib] Point {len(_calib_pts)}: ({x}, {y})")

def capture_board(cap):
    global _calib_pts
    _calib_pts = []
    win = "the Board  is ready to Calib"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_mouse)
    print("[Calib] Click 4 corners TL, TR, BR, BL then press Enter.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        disp = frame.copy()
        for i, p in enumerate(_calib_pts):
            cv2.circle(disp, p, 6, (0, 255, 255), -1)
            cv2.putText(disp, str(i + 1), (p[0] + 5, p[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            _calib_pts = []
        elif key == ord('q'):
            cv2.waitKey(100)
  
            cv2.destroyWindow(win)
            return None
        elif key in (13, 10) and len(_calib_pts) == 4:
            src = np.array(_calib_pts, dtype=np.float32)
            dst = np.array([[0, 0], [WARP_SIZE, 0],
                            [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            np.save("calibration_matrix.npy", M)
            print("[Calib] Saved calibration to calibration_matrix.npy")
            cv2.destroyAllWindows()
            cv2.waitKey(100)
   
            return M