import cv2, numpy as np, heapq, time, csv, serial.tools.list_ports,os,math

def radial_roundness(cnt, center):
    """ نسبت std/mean فاصلهٔ نقاط کانتور تا مرکز دایره """
    cx, cy = center
    pts = cnt.reshape(-1, 2)
    d = np.sqrt((pts[:,0]-cx)**2 + (pts[:,1]-cy)**2)
    if d.size < 10: 
        return 1.0
    return float(np.std(d) / (np.mean(d) + 1e-6))

def detect_Start(img, min_r=14, max_r=60):
    """
    فقط دایره‌های واقعی را برمی‌گرداند؛
    خروجی: [(x, y, r, color)]
    """
    vis = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # لبه‌ها + بستن شکاف‌ها
    edges = cv2.Canny(blur, 60, 140)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), 1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), iterations=1)

    # کانتورها با سلسله‌مراتب
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    results = []
    for i, cnt in enumerate(contours):
        # فقط کانتورهای بدون بچه (hierarchy[0][i][2] == -1)
        if hierarchy[0][i][2] != -1:
            continue

        area = cv2.contourArea(cnt)
        if area < 120:
            continue

        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        r = float(r)
        if r < min_r or r > max_r:
            continue

        # چندضلعی‌بودن؛ مربع‌ها معمولاً ~4 رأس دارند
        eps = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) <= 3:      # مثلث/شکل تیز
            continue
        if len(approx) == 4:      # مربع/مستطیل → رد
            continue

        # گردی (circularity)
        per = cv2.arcLength(cnt, True)
        circularity = 4 * math.pi * (area / (per*per + 1e-6))
        if circularity < 0.78:
            continue

        # سنجهٔ دایره‌بودن شعاعی (خیلی کلیدی برای حذف مربع)
        rr = radial_roundness(cnt, (cx, cy))
        if rr > 0.12:  # هرچه کوچک‌تر → دایره‌تر (0.05~0.12 مناسب)
            continue

        # --- فقط حالا رنگ را برچسب می‌زنیم ---
        mask = np.zeros_like(gray)
        cv2.circle(mask, (int(cx), int(cy)), int(r), 255, -1)
        b, g, rv = cv2.mean(img, mask=mask)[:3]
        v = (b+g+rv)/3.0
        if rv > g + 35 and rv > b + 35:
            color = "red";   col = (0,0,255)
        elif g > rv + 35 and g > b + 35:
            color = "green"; col = (0,255,0)
        elif v < 65:
            color = "black"; col = (0,0,0)
        else:
            color = "unknown"; col = (255,255,0)

        # رسم خروجی
        cv2.circle(vis, (int(cx), int(cy)), int(r), col, 3)
        cv2.circle(vis, (int(cx), int(cy)), 2, (255,255,255), -1)
        cv2.putText(vis, color, (int(cx)-22, int(cy)-int(r)-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        results.append((int(cx), int(cy), int(r), color))

    return results, vis