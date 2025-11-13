####
"""
Dobot Maze Solver is coding by reyhaneh kamalpour.asu student,2025
-------------------------------------------------------------د
"""
#device = None
import json
import cv2, numpy as np, heapq, time, csv, serial.tools.list_ports,os
from pydobot import Dobot
from astar import astaralgorithm
from astar import smooth_path
from astar import compress_straight_segments
from Aiagent777new import process_maze_reasoning_with_llm
from pointcalibre import capture_board
from insertpaper import calibrate_Papar
from collections import deque
from Find_Start import detect_Start
#from starttocalibration import startcalib2
SAVE_FILE = "calibration.json"
from colorama import Fore, Style

WARP_X =639
WARP_Y =479
Z_Move = -20
#============================ Dobot Setup ============================

try:
    from pydobot import Dobot
except Exception:
    Dobot = None 
DOBOT_PORT = "/dev/ttyACM0"  
BOARD_Z   = -47                
PATH_Z    = BOARD_Z + 15        
TRAVEL_Z  = BOARD_Z + 40       
TOOL_R    = 0                   
HOME      = (240, 0, 150, TOOL_R) 
SPEED_XY  = 100
SPEED_Z   = 100
cameraid=2
# =================== public description ===================
WARP_SIZE = 400
KERNEL_SIZE = 1
DILATE_ITER = 1
SMOOTH_WINDOW = 5
#SAFE_MARGIN_PX = 10
#REPULSION_STRENGTH = 10
#CENTER_WEIGHT = 7

#set maze on the table
ORIGIN_XY = (200.0, -100.0)
CELL_SIZE_MM = 37.5
BOARD_Z = -47
PATH_Z = BOARD_Z + 20

# =================== Utility Functions ===================
def find_token_center(img, color):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if color == "green":
        lower, upper = np.array([35,50,50]), np.array([85,255,255])
        mask = cv2.inRange(hsv, lower, upper)
    else:
        lower1, upper1 = np.array([0, 70, 40]),  np.array([15, 255, 255])
        lower2, upper2 = np.array([160, 70, 40]), np.array([180, 255, 255])

        mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1),
                              cv2.inRange(hsv, lower2, upper2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((5,5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        M = cv2.moments(c)
        area = cv2.contourArea(c)
        if M["m00"] != 0 and area > 0:
            cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
            r = int(max(8, np.sqrt(area/np.pi)))
            return (cx, cy), mask, r
    return None, mask, None

def erase_markers_from_map(binary, centers_radii, margin=6):
    cleaned = binary.copy()
    for (cx, cy, r) in centers_radii:
        if cx and cy and r:
            R = int(r + margin)
            cv2.circle(cleaned, (cx, cy), R, (0, 0, 0), -1)
    return cleaned
#--------------------old
#----------------new
def changetorobotcordinate(x_img, y_img,H):
        p = np.array([[[x_img, y_img]]], dtype=float)
        p_r = cv2.perspectiveTransform(p, H)[0][0]
        return p_r[0], p_r[1]

    #print("\n👆 Click on the image to move the robot. Press ESC to quit.")
    #mouse_xy = (0,0)
  # =================== Calibration ==================
def load_calibration():
    try:
        M = np.load("calibration_matrix.npy")
        print("[Calib] Loaded existing calibration.")
        return M
    except Exception:
        print("[Calib] No saved file found.")
        return None
#---------------------------------------------------
def startcalib2(cap):
    #global device
        # --- Calibration / Load existing homography ---
    if os.path.exists(SAVE_FILE):
        print(f"📁 Calibration is Done: {SAVE_FILE}")
        with open(SAVE_FILE, "r") as f:
            data = json.load(f)
        H = np.array(data["homography"], dtype=float)
        print("✅ Calibration is loaded .")
    else:
        from detectaruco import detect_aruco_markers
        centers = detect_aruco_markers(cap)
        if len(centers) < 4:
            print("⚠️ Not all 4 markers detected. Exiting.")
            return

        aruco_real = {}
        for marker_id in [0,1,2,3]:
            input(f"\n👉 Move the robot suction to  ArUco ID={marker_id} aso Enter!!!!!!")
        
            #device = pydobot.Dobot(port="/dev/ttyACM0")  # Linux
            time.sleep(0.5)
            #pose = device.get_pose()
            _ = device.pose()
            pose = device.pose()
            #pose = device.pose()
            print(f"Pose: {pose}")
            x, y, z, r, j1, j2, j3, j4 = pose
            print(f"Position: x={x}, y={y}, z={z}, r={r}")
            print(f"Joint angles: j1={j1}, j2={j2}, j3={j3}, j4={j4}")
            print(pose)
            aruco_real[marker_id] = np.array([x, y], dtype=float)
            print(f"📍 Real coordinates for marker {marker_id}: {aruco_real[marker_id].tolist()}")

        device.move_to(*HOME)

        img_pts = np.array([centers[i] for i in sorted(centers.keys())], dtype=float)
        real_pts = np.array([aruco_real[i] for i in sorted(aruco_real.keys())], dtype=float)
        H, mask = cv2.findHomography(img_pts, real_pts, cv2.RANSAC, 2.0)
        print(f"✅ Homography is biult({int(mask.sum())}/{len(mask)} inliers).")

        data = {
            "homography": H.tolist(),
            "aruco_img_pts": img_pts.tolist(),
            "aruco_real_pts": real_pts.tolist()
        }
        with open(SAVE_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"💾 Calibration data saved to {SAVE_FILE}.")
    return H   
#-----------------------------------------------------
def Delet_space(binary, gates, gate_radius=300):
   
    img = (binary > 127).astype(np.uint8) * 255
    h, w = img.shape
    visited = np.zeros((h, w), np.uint8)

    protect_mask = np.zeros_like(img)
    for (gy, gx) in gates:
        cv2.circle(protect_mask, (int(gx), int(gy)), gate_radius, 255, -1)

    q = deque()

    # از پیکسل‌های سیاه در مرز شروع کن
    for x in range(w):
        if img[0, x] == 0: q.append((0, x))
        if img[h-1, x] == 0: q.append((h-1, x))
    for y in range(h):
        if img[y, 0] == 0: q.append((y, 0))
        if img[y, w-1] == 0: q.append((y, w-1))

    # BFS برای پر کردن بیرون
    while q:
        y, x = q.popleft()
        if y < 0 or y >= h or x < 0 or x >= w:
            continue
        if visited[y, x]:
            continue
        if img[y, x] == 255:
            continue
        if protect_mask[y, x] == 255:   # اگر نزدیک Gate بود، پر نکن
            continue

        visited[y, x] = 1
        img[y, x] = 255  # بیرون → سفید

        q.append((y-1, x))
        q.append((y+1, x))
        q.append((y, x-1))
        q.append((y, x+1))

    return img
# =================== Solve Maze ===================
def run_maze_solver(run_robot):
    global device
    start_color = input(" Which color would you like for START? (green/red): ").strip().lower()
    
    end_color = "red" if start_color == "green" else "green"

    if run_robot and Dobot is not None:
         device = Dobot(port=DOBOT_PORT)
         device.speed(SPEED_XY, SPEED_Z)
         device.move_to(*HOME)
    
    device.move_to(*HOME)
    cap = cv2.VideoCapture(cameraid)
    time.sleep(2)
#---------------new
    H=startcalib2(cap)
    
    calibrate_Papar(cap)
   
    ret, img = cap.read()

    if not ret:
        print("❌ Camera not available.")
        return

    
    warped = cv2.rotate(img, cv2.ROTATE_180)

    #cv2.imshow("new wraped",warped)
    #cv2.imwrite("warped_maze.jpg", warped)  # save maze to warped_maze.jpg
    
    Result1, Form1 = detect_Start(warped)
    
    red_center = None
    green_center = None
    r_Red = None
    r_Green = None
    
    for (x, y, r, color) in Result1:
     if color == "red":
        red_center = (x, y)
        r_Red=r
     else :
        green_center = (x, y)
        r_Green=r

    if start_color=="red" :
       start= red_center 
       r_start=r_Red
       end =green_center 
       r_end =r_Green
    else :
       start= green_center 
       r_start=r_Green
       end =red_center 
       r_end = r_Red
   # cv2.circle(warped, (int(start[0]), int(start[1])), int(r_start), (255,255,255), 3)     
   # cv2.imshow("Circles test", warped)
   # cv2.waitKey(0)
   # cv2.destroyAllWindows()
   
    for c in Result1:
        print(c)

    #cv2.circle(vis, (int(cx), int(cy)), int(r), (255,255,255), 3)     
    cv2.imshow("Circles (shape-only, anti-square)", Form1)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
   # start, _, r_start = find_token_center(warped, start_color)
   # print(start)
   # end, _, r_end = find_token_center(warped, end_color)
    #print(end)
    #if not start or not end:
     #   print("❌ Could not detect both Start And End.")
     #   return

     
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 4)
    
    print(end)    
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.dilate(binary, kernel, iterations=DILATE_ITER)
    erase = erase_markers_from_map(binary, [(start[0], start[1], r_start),
                                                 (end[0], end[1], r_end)], margin=8)
    sy, sx, ey, ex = start[1], start[0], end[1], end[0]
    gates = [(sy, sx), (ey, ex)]
    erase=Delet_space(erase, gates , 200)


    cv2.imshow("Binary Maze Cleaned", erase)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    maze = (erase // 255).astype(np.uint8)
    
   
    if maze[sy, sx] == 0 or maze[ey, ex] == 0:
        maze = 1 - maze
    maze[0, :] = maze[-1, :] = 0
    maze[:, 0] = maze[:, -1] = 0
    maze = cv2.erode(maze, np.ones((3,3), np.uint8), iterations=1)
    

        

    path, dist = astaralgorithm(maze, (sy, sx), (ey, ex))

    if not path:
        print("❌ Unfortunatly we can't find any path.")
        return

    path = smooth_path(path, window=SMOOTH_WINDOW)
    path_comp = compress_straight_segments(path)

    #dobot_path = [convert_pixel_to_robot(x, y) for (y, x) in path_comp]
    dobot_path = []
    for (y, x) in path_comp:
        point = changetorobotcordinate(x, y,H)
        dobot_path.append(point)

    #dobot_path=changetorobotcordinate(x_img, y_img,H)  
    with open("dobot_path_safe.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["X_mm", "Y_mm", "Z_mm"])
        writer.writerows(dobot_path)
    print("✅ Saved safe path to dobot_path_safe.csv")

    
    solved = warped.copy()
    for (y, x) in path:
        cv2.circle(solved, (x, y), 1, (255, 0, 0), -1)
   
    # describe AI for used alghorithm
    print(Fore.CYAN + "\n🤖 Welcome to the Maze Assistant!\n" + Style.RESET_ALL)
    print(Fore.YELLOW + "🤔 What do you want me to do?\n" + Style.RESET_ALL)
    user_request = input(Fore.WHITE + "You: " + Style.RESET_ALL)

    if "analyze" in user_request.lower() or "analyse" in user_request.lower():
        # فرمان تحلیلی برای LLM
        command_text = (
            "You are an intelligent agent assisting in robotic maze navigation. "
            "You are given a sequence of path coordinates representing the maze solution. "
            "Your task is to analyze and describe this path clearly and logically. "
            "Explain the following:\n"
            "- Where the robot starts and ends.\n"
            "- How many turns or direction changes exist in the path.\n"
            "- Whether the path is safe (not too close to walls) and efficient.\n"
            "- Why this path is likely chosen by the A* algorithm (e.g., minimal cost, smoothness).\n"
            "Finally, give a short summary in one paragraph suitable for a robotics report. "
            "Avoid code or equations — use analytical and descriptive language."
        )

    process_maze_reasoning_with_llm(path,command_text)

   
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("Unfortunatlly the robot dosent exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    try:
               
         for i, (x, y) in enumerate(dobot_path):
            device.move_to(x, y, Z_Move, r=0)
            py, px = path_comp[i]
         
            cv2.imshow("Live Path Follow", solved)
            cv2.waitKey(1)

            if cv2.waitKey(1) == 27:
                break
            time.sleep(0.05)

         device.close()
         print("✅ Path executed safely!")
    except Exception as e:
        print(f"⚠️ Error executing path: {e}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cap.release()
# =================== Run ===================
if __name__ == "__main__":
   run_maze_solver(run_robot=True)
   cv2.waitKey(0)             
   cv2.destroyAllWindows()    
        