import cv2, numpy as np, heapq, time, csv, serial.tools.list_ports,os

def fillblanks(binary, gates, gate_radius=300):
   
    img = (binary > 127).astype(np.uint8) * 255
    h, w = img.shape
    visited = np.zeros((h, w), np.uint8)

    # ساخت ماسک محافظ برای Gateها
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