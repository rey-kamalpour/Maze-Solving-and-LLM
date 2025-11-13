import os
import json
import numpy as np
import cv2

def detect_aruco_markers(cap, needed_ids=(0,1,2,3)):
    try:
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        use_new = True
    except:
        aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters_create()
        use_new = False

    centers = {}
    print("🎯 Detecting 4 ArUco markers (IDs 0,1,2,3)... Press ESC to continue.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        # 🌀 Flip 180° before processing
        frame = cv2.rotate(frame, cv2.ROTATE_180)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if use_new:
            corners, ids, _ = detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

        if ids is not None:
            ids = ids.flatten()
            for i, marker_id in enumerate(ids):
                if marker_id in needed_ids:
                    c = corners[i][0]
                    center = c.mean(axis=0)
                    centers[marker_id] = center
                    cv2.polylines(frame, [c.astype(int)], True, (0,255,0), 2)
                    cv2.putText(frame, f"ID {marker_id}",
                                tuple(c[0].astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("ArUco Detection", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break

    cv2.destroyWindow("ArUco Detection")
    if len(centers) < 4:
        print(f"⚠️ Only {len(centers)} markers detected. Make sure all 4 are visible.")
    else:
        print("✅ All 4 markers detected.")
    return centers
