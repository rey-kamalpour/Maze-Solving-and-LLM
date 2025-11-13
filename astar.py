import cv2, numpy as np, heapq, time, csv, serial.tools.list_ports
CENTER_WEIGHT = 7
SAFE_MARGIN_PX = 10
REPULSION_STRENGTH = 10

def astaralgorithm(maze, start, end):
      
    h, w = maze.shape
    moves = [(-1,0),(1,0),(0,-1),(0,1)]
    dist = cv2.distanceTransform((maze*255).astype(np.uint8), cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (9,9), 0)
    dist_norm = cv2.normalize(dist, None, 0.0, 1.0, cv2.NORM_MINMAX)

    wall_cost = np.exp(-CENTER_WEIGHT * dist_norm)  
    open_set = [(0, start)]
    came_from = {}
    g = {start: 0}
    f = {start: np.linalg.norm(np.array(start) - np.array(end))}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, dist

        for dx, dy in moves:
            nx, ny = current[0]+dx, current[1]+dy
            if 0 <= nx < h and 0 <= ny < w and maze[nx, ny] == 1:
                
                if dist[nx, ny] == 0:
                  continue

            
                penalty = 1.0 + 6 * wall_cost[nx, ny]
                if dist[nx, ny] < SAFE_MARGIN_PX:
                    penalty += (SAFE_MARGIN_PX - dist[nx, ny]) * 2

                
                if current in came_from:
                    px, py = came_from[current]
                    if (dx, dy) != (current[0]-px, current[1]-py):
                        penalty += 1.0

                new_g = g[current] + penalty
                if (nx, ny) not in g or new_g < g[(nx, ny)]:
                    g[(nx, ny)] = new_g
                    f_val = new_g + np.linalg.norm(np.array([nx,ny]) - np.array(end))
                    heapq.heappush(open_set, (f_val, (nx, ny)))
                    came_from[(nx, ny)] = current
    return None, dist
def smooth_path(path, window=5):
    if len(path) < window:
        return path
    smoothed = []
    for i in range(len(path)):
        y_vals = [path[j][0] for j in range(max(0,i-window), min(len(path),i+window))]
        x_vals = [path[j][1] for j in range(max(0,i-window), min(len(path),i+window))]
        smoothed.append((int(np.mean(y_vals)), int(np.mean(x_vals))))
    return smoothed

def compress_straight_segments(path_px):
        
    if not path_px or len(path_px) < 3:
        return path_px[:]

    keep = [path_px[0]]
    
    dy_prev = path_px[1][0] - path_px[0][0]
    dx_prev = path_px[1][1] - path_px[0][1]
    dir_prev = (np.sign(dy_prev), np.sign(dx_prev))

    for i in range(1, len(path_px) - 1):
        dy = path_px[i+1][0] - path_px[i][0]
        dx = path_px[i+1][1] - path_px[i][1]
        dir_now = (np.sign(dy), np.sign(dx))

      
        if dir_now != dir_prev:
            keep.append(path_px[i])
            dir_prev = dir_now

    keep.append(path_px[-1])
    return keep