#!/usr/bin/env python3
"""
Teknofest SIHA — Kamikaze QR Tespit Demo v2
Gerçekçi askeri HUD tasarımı + gerçek QR görüntüleri

Tuşlar: 1-5 senaryo, SPACE dalış, Q çıkış
"""
import cv2
import numpy as np
import time, math, sys, os, glob
from pyzbar.pyzbar import decode as pyzbar_decode, ZBarSymbol

from goruntu_isleme.scanner import scan_qr_with_contours

# ═══ Proje kök dizini (monorepo uyumlu) ════════════════════
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ═══ QR Kaynakları (gerçek) ════════════════════════════════
REAL_QR_DIR = os.path.join(PROJECT_ROOT, "data_raw", "real_qr")
TEST_QR_PATH = os.path.join(PROJECT_ROOT, "data_raw", "qr_sources", "test_qr.png")

def load_real_qrs():
    qrs = []
    for p in sorted(glob.glob(os.path.join(REAL_QR_DIR, "*.png"))):
        img = cv2.imread(p)
        if img is not None:
            qrs.append((img, os.path.basename(p)))
    tq = cv2.imread(TEST_QR_PATH)
    if tq is not None:
        qrs.insert(0, (tq, "test_qr.png"))
    return qrs

# ═══ Perspektif & Efekt ═══════════════════════════════════
def dive_warp(img, angle):
    h, w = img.shape[:2]
    a = np.radians(angle)
    s = np.cos(a)*0.3+0.1; ox=int(w*s/2); oy=int(h*0.1)
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([[ox,oy],[w-ox,oy],[w-ox//2,h-oy//2],[ox//2,h-oy//2]])
    M = cv2.getPerspectiveTransform(src,dst)
    return cv2.warpPerspective(img,M,(w,h),borderValue=(0,0,0)), dst

def motion_blur(img, k=7):
    kernel = np.zeros((k,k)); kernel[k//2,:]=1.0/k
    return cv2.filter2D(img,-1,kernel)

def add_noise(img, std=10):
    n = np.random.normal(0,std,img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16)+n,0,255).astype(np.uint8)

# ═══ QR Decode ════════════════════════════════════════════
def try_decode(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
    for proc in [gray,
                 cv2.createCLAHE(2.0,(8,8)).apply(gray),
                 cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,11,2)]:
        decoded = pyzbar_decode(proc, symbols=[ZBarSymbol.QRCODE])
        if decoded:
            return decoded[0].data.decode("utf-8"), np.array([[p.x,p.y] for p in decoded[0].polygon], np.float32)
    # contour fallback
    r = scan_qr_with_contours(img)
    if r:
        return r['text'], r['corners']
    return None, None

# ═══ GERÇEKÇI HUD ═════════════════════════════════════════
class MilitaryHUD:
    def __init__(self, w=1280, h=720):
        self.w, self.h = w, h
        self.t0 = time.time()
        # HUD renkleri — gerçek askeri yeşil
        self.GREEN = (0, 220, 80)
        self.DARK_GREEN = (0, 120, 40)
        self.RED = (60, 60, 255)
        self.AMBER = (0, 180, 255)
        self.WHITE = (200, 200, 200)
        self.DIM = (80, 80, 80)

    def _overlay(self, frame, overlay, alpha=0.6):
        return cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)

    def _draw_pitch_ladder(self, vis, pitch=0, roll=0):
        """Gerçek uçuş HUD pitch merdiveni."""
        cx, cy = self.w//2, self.h//2
        for deg in range(-20, 25, 5):
            if deg == 0: continue
            y_off = cy - int(deg * 4) + int(pitch * 4)
            half = 60 if deg % 10 == 0 else 30
            lw = 1
            cv2.line(vis, (cx-half, y_off), (cx-10, y_off), self.GREEN, lw)
            cv2.line(vis, (cx+10, y_off), (cx+half, y_off), self.GREEN, lw)
            if deg % 10 == 0:
                cv2.putText(vis, f"{deg}", (cx-half-30, y_off+4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.GREEN, 1)

    def _draw_heading_tape(self, vis, heading=45):
        """Üst heading bant."""
        y = 65
        cx = self.w // 2
        # Bant arka planı
        overlay = vis.copy()
        cv2.rectangle(overlay, (cx-200, y-12), (cx+200, y+14), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.5, vis, 0.5, 0, vis)
        
        for d in range(-40, 45, 5):
            h_val = (heading + d) % 360
            x = cx + d * 8
            if cx-200 < x < cx+200:
                if h_val % 10 == 0:
                    cv2.line(vis, (x, y-8), (x, y+2), self.GREEN, 1)
                    dirs = {0:"N", 45:"NE", 90:"E", 135:"SE", 180:"S", 225:"SW", 270:"W", 315:"NW"}
                    lbl = dirs.get(h_val, str(h_val))
                    cv2.putText(vis, lbl, (x-8, y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.GREEN, 1)
                else:
                    cv2.line(vis, (x, y-4), (x, y+2), self.DARK_GREEN, 1)
        # Merkez üçgen
        cv2.drawMarker(vis, (cx, y-10), self.GREEN, cv2.MARKER_TRIANGLE_DOWN, 8, 1)

    def _draw_alt_speed(self, vis, alt=80, spd=17.5):
        """Sağ-sol dikey bantlar (irtifa/hız)."""
        cy = self.h // 2
        # Hız (sol)
        x_spd = 80
        overlay = vis.copy()
        cv2.rectangle(overlay, (x_spd-25, cy-80), (x_spd+25, cy+80), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        cv2.rectangle(vis, (x_spd-25, cy-80), (x_spd+25, cy+80), self.DARK_GREEN, 1)
        cv2.putText(vis, f"{spd:.1f}", (x_spd-22, cy+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.GREEN, 1)
        cv2.putText(vis, "m/s", (x_spd-12, cy+20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.DIM, 1)
        for i in range(-3, 4):
            yy = cy + i*20
            cv2.line(vis, (x_spd+25, yy), (x_spd+30, yy), self.DARK_GREEN, 1)
        
        # İrtifa (sağ)
        x_alt = self.w - 80
        overlay = vis.copy()
        cv2.rectangle(overlay, (x_alt-25, cy-80), (x_alt+25, cy+80), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        cv2.rectangle(vis, (x_alt-25, cy-80), (x_alt+25, cy+80), self.DARK_GREEN, 1)
        cv2.putText(vis, f"{alt:.0f}", (x_alt-18, cy+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.GREEN, 1)
        cv2.putText(vis, "m", (x_alt-6, cy+20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.DIM, 1)
        for i in range(-3, 4):
            yy = cy + i*20
            cv2.line(vis, (x_alt-30, yy), (x_alt-25, yy), self.DARK_GREEN, 1)

    def _draw_crosshair(self, vis):
        """Merkez nişangah."""
        cx, cy = self.w//2, self.h//2
        # Waterfall nişangah
        cv2.line(vis, (cx-40, cy), (cx-12, cy), self.GREEN, 1)
        cv2.line(vis, (cx+12, cy), (cx+40, cy), self.GREEN, 1)
        cv2.line(vis, (cx, cy-40), (cx, cy-12), self.GREEN, 1)
        cv2.line(vis, (cx, cy+12), (cx, cy+40), self.GREEN, 1)
        cv2.circle(vis, (cx, cy), 4, self.GREEN, 1)

    def _draw_lock_box(self, vis, corners, qr_text):
        """Kilitlenme dörtgeni — şartname: kırmızı #FF0000."""
        if corners is None:
            return
        pts = corners.reshape(-1,1,2).astype(np.int32)
        # Kalın kırmızı dörtgen
        cv2.polylines(vis, [pts], True, (0,0,255), 3)
        # Köşe markerları
        for i in range(4):
            pt = tuple(corners[i].astype(int))
            cv2.drawMarker(vis, pt, (0,0,255), cv2.MARKER_CROSS, 10, 1)
        # Merkez
        qcx, qcy = int(corners[:,0].mean()), int(corners[:,1].mean())
        cv2.circle(vis, (qcx, qcy), 6, (0,255,0), -1)
        cv2.circle(vis, (qcx, qcy), 6, (0,0,255), 2)
        # Bağlantı çizgisi (nişangah → hedef)
        cx, cy = self.w//2, self.h//2
        cv2.line(vis, (cx,cy), (qcx,qcy), self.AMBER, 1, cv2.LINE_AA)
        # Alan oranı
        area = cv2.contourArea(pts)
        ratio = area / (self.h * self.w) * 100
        cv2.putText(vis, f"{ratio:.1f}%", (qcx+10, qcy-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

    def _draw_status_bar(self, vis, qr_text, elapsed_ms, mode, qr_file):
        """Alt durum çubuğu."""
        h = self.h
        # Yarı-saydam arka plan
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, h-35), (self.w, h), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.6, vis, 0.4, 0, vis)
        
        if qr_text:
            cv2.putText(vis, "TGT LOCK", (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
            cv2.putText(vis, f"DATA: {qr_text}", (120, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.GREEN, 1)
        else:
            cv2.putText(vis, "SEARCHING...", (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.AMBER, 1)
        
        cv2.putText(vis, f"{elapsed_ms:.0f}ms", (self.w-80, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.GREEN, 1)
        cv2.putText(vis, f"SRC: {qr_file}", (self.w-350, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, self.DIM, 1)

    def _draw_top_bar(self, vis, mode):
        """Üst bilgi çubuğu."""
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, 52), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.5, vis, 0.5, 0, vis)
        
        cv2.putText(vis, "KAMIKAZE", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.AMBER, 1)
        cv2.putText(vis, f"MOD: {mode}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.GREEN, 1)
        
        ts = time.strftime("%H:%M:%S")
        et = time.time() - self.t0
        cv2.putText(vis, ts, (self.w-90, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.GREEN, 1)
        cv2.putText(vis, f"T+{et:.0f}s", (self.w-90, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, self.DIM, 1)
        # Kayıt simgesi
        if int(time.time()*2) % 2 == 0:
            cv2.circle(vis, (self.w-110, 14), 5, (0,0,255), -1)
            cv2.putText(vis, "REC", (self.w-105, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,0,200), 1)

    def render(self, frame, qr_text, elapsed_ms, corners, mode, alt, spd, hdg, qr_file):
        vis = frame.copy()
        self._draw_pitch_ladder(vis, pitch=0)
        self._draw_heading_tape(vis, heading=hdg)
        self._draw_alt_speed(vis, alt=alt, spd=spd)
        self._draw_crosshair(vis)
        self._draw_lock_box(vis, corners, qr_text)
        self._draw_top_bar(vis, mode)
        self._draw_status_bar(vis, qr_text, elapsed_ms, mode, qr_file)
        return vis

# ═══ SAHNE OLUŞTURUCU ═════════════════════════════════════
def make_scene(qr_img, W=1280, H=720, angle=0, blur_on=False, noisy=False, qr_size=350):
    # Gerçekçi arazi arka planı
    scene = np.zeros((H, W, 3), dtype=np.uint8)
    # Yeşil-kahve gradient arazi
    for y in range(H):
        r = int(60 + 20*math.sin(y*0.02))
        g = int(85 + 25*math.sin(y*0.015 + 1))
        b = int(50 + 15*math.sin(y*0.01 + 2))
        scene[y, :] = (b, g, r)
    # Doku
    tex = np.random.randint(0, 15, (H, W, 3), dtype=np.uint8)
    scene = cv2.add(scene, tex)
    
    q = cv2.resize(qr_img, (qr_size, qr_size))
    corners = None
    if angle > 0:
        q, corners = dive_warp(q, angle)
    
    yy, xx = H//2 - qr_size//2, W//2 - qr_size//2
    gray = cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)
    mask = (gray > 8).astype(np.uint8) * 255
    roi = scene[yy:yy+qr_size, xx:xx+qr_size]
    fg = cv2.bitwise_and(q, q, mask=mask)
    bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask))
    scene[yy:yy+qr_size, xx:xx+qr_size] = cv2.add(fg, bg)
    
    if blur_on: scene = motion_blur(scene, 5)
    if noisy: scene = add_noise(scene, 8)
    
    if corners is not None:
        corners = corners + np.array([xx, yy])
    return scene

# ═══ MAIN ═════════════════════════════════════════════════
def main():
    print("="*50)
    print("  KAMIKAZE QR TESPİT v2 — GERÇEKÇİ HUD")
    print("="*50)
    print("  1: Temiz QR  |  2: 45° Dalış")
    print("  3: Blur+Noise |  4: Sonraki QR")
    print("  5: Yüksek İrtifa |  SPACE: Dalış Anim.")
    print("  Q/ESC: Çıkış")
    print("="*50)
    
    real_qrs = load_real_qrs()
    if not real_qrs:
        print("HATA: QR görseli bulunamadı!")
        return
    print(f"  {len(real_qrs)} gerçek QR yüklendi")
    
    hud = MilitaryHUD()
    qr_idx = 0
    mode = 1
    mode_names = {1:"INTIKAL", 2:"DALIS 45°", 3:"BLUR+NOISE", 4:"INTIKAL", 5:"YUKSEK IRTIFA"}
    dive_anim = False; dive_angle = 0
    alt, spd, hdg = 100.0, 17.5, 45
    
    cv2.namedWindow("Kamikaze QR Tespit v2", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Kamikaze QR Tespit v2", 1280, 720)
    
    while True:
        qr_img, qr_file = real_qrs[qr_idx % len(real_qrs)]
        
        if dive_anim:
            dive_angle = min(dive_angle + 0.8, 55)
            qr_sz = max(120, int(350 - dive_angle*3.5))
            alt = max(30, 100 - dive_angle*1.2)
            spd = 17.5 + dive_angle*0.3
            frame = make_scene(qr_img, angle=dive_angle, qr_size=qr_sz)
            mname = f"DALIS {dive_angle:.0f}°"
            if dive_angle >= 55: dive_anim = False
        elif mode == 1:
            frame = make_scene(qr_img); mname = mode_names[1]; alt=100; spd=17.5
        elif mode == 2:
            frame = make_scene(qr_img, angle=45); mname = mode_names[2]; alt=55; spd=25
        elif mode == 3:
            frame = make_scene(qr_img, blur_on=True, noisy=True); mname = mode_names[3]
        elif mode == 5:
            frame = make_scene(qr_img, qr_size=90); mname = mode_names[5]; alt=100
        else:
            frame = make_scene(qr_img); mname = mode_names.get(mode,"INTIKAL")
        
        t0 = time.time()
        text, corners = try_decode(frame)
        elapsed = (time.time()-t0)*1000
        
        # Heading yavaşça dön
        hdg = (hdg + 0.2) % 360
        
        vis = hud.render(frame, text, elapsed, corners, mname, alt, spd, int(hdg), qr_file)
        cv2.imshow("Kamikaze QR Tespit v2", vis)
        
        key = cv2.waitKey(40) & 0xFF
        if key in (ord('q'), 27): break
        elif key == ord('1'): mode=1; dive_anim=False
        elif key == ord('2'): mode=2; dive_anim=False
        elif key == ord('3'): mode=3; dive_anim=False
        elif key == ord('4'):
            qr_idx = (qr_idx+1) % len(real_qrs); mode=4; dive_anim=False
            print(f"  QR: {real_qrs[qr_idx%len(real_qrs)][1]}")
        elif key == ord('5'): mode=5; dive_anim=False
        elif key == ord(' '): dive_anim=True; dive_angle=0
        elif key == ord('r'): mode=1; dive_anim=False; qr_idx=0
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
