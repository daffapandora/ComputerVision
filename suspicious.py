import cv2, numpy as np, time, os, subprocess, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from ultralytics import YOLO

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'ultralytics'], check=True)
from google.colab import drive; drive.mount('/content/drive')

BASE = '/content'
VIDEO_IN  = f'{BASE}/porch.mp4'
VIDEO_RAW = '/content/raw.mp4'
VIDEO_OUT = f'{BASE}/output/result_pro.mp4'
os.makedirs(f'{BASE}/output/alerts', exist_ok=True)
ROI = np.array([[200,300],[900,300],[900,700],[200,700]], np.int32)  # EDIT dari calib.jpg
MAX_FRAMES = None

LOITER_SEC, CROUCH_SEC, REACH_SEC, NEAR_VEH_SEC = 6, 1.5, 1.0, 4
FAST_PX_SEC, PACE_TURNS, LOOK_TURNS, MIN_SIGNALS = 350, 3, 3, 2
EMPTY_SEC, CHANGE_THRESH, CONF = 1.5, 0.06, 0.4
TITLE = 'Suspicious Activity Detection | YOLO11-Pose + ByteTrack'

GPU = torch.cuda.is_available(); DEV = 0 if GPU else 'cpu'
pose_model = YOLO('yolo11m-pose.pt' if GPU else 'yolo11s-pose.pt')
obj_model  = YOLO('yolo11m.pt' if GPU else 'yolo11s.pt')
print('Device:', torch.cuda.get_device_name(0) if GPU else 'CPU', flush=True)

cap = cv2.VideoCapture(VIDEO_IN)
assert cap.isOpened(), f'Tidak bisa membuka {VIDEO_IN}'
fps = cap.get(cv2.CAP_PROP_FPS) or 25
W, H = int(cap.get(3)), int(cap.get(4))
print(f'Frame {W}x{H}, {fps:.0f} fps', flush=True)
assert ROI[:,0].max() <= W and ROI[:,1].max() <= H, 'ROI di luar frame, edit ROI dulu'
out = cv2.VideoWriter(VIDEO_RAW, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
dt = 1 / fps

zone_mask = np.zeros((H, W), np.uint8); cv2.fillPoly(zone_mask, [ROI], 255)
rx, ry, rw, rh = cv2.boundingRect(ROI)
roi_mask = zone_mask[ry:ry+rh, rx:rx+rw]
SKEL = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

def roi_gray(fr):
    g = cv2.cvtColor(fr[ry:ry+rh, rx:rx+rw], cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (7,7), 0)
def in_roi(pt):
    return cv2.pointPolygonTest(ROI, (float(pt[0]), float(pt[1])), False) >= 0
def near_box(pt, b, pad=0.25):
    x1,y1,x2,y2 = b; w, h = x2-x1, y2-y1
    return (x1-pad*w <= pt[0] <= x2+pad*w) and (y1-pad*h <= pt[1] <= y2+pad*h)
def crouching(kp, kc):
    if min(kc[i] for i in [5,6,11,12,13,14]) < 0.4: return False
    sh, hip, kn = kp[[5,6]].mean(0), kp[[11,12]].mean(0), kp[[13,14]].mean(0)
    return abs(kn[1]-hip[1]) < 0.6 * (abs(hip[1]-sh[1]) + 1e-6)
def reaching(kp, kc):
    if min(kc[i] for i in [9,10,11,12]) < 0.4: return False
    hip_y, sh_y = kp[[11,12]][:,1].mean(), kp[[5,6]][:,1].mean()
    return kp[[9,10]][:,1].max() > hip_y + 0.3 * (abs(hip_y-sh_y) + 1e-6)
def head_side(kp, kc):
    if min(kc[i] for i in [0,5,6]) < 0.5: return 0
    mid = kp[[5,6]][:,0].mean(); sw = abs(kp[5][0]-kp[6][0]) + 1e-6
    v = (kp[0][0]-mid) / sw
    return 0 if abs(v) < 0.15 else (1 if v > 0 else -1)
def reversals(seq):
    v = [s for s in seq if s != 0]
    return sum(1 for a, b in zip(v, v[1:]) if a != b)

class P:
    def __init__(s):
        s.t_zone = s.t_crouch = s.t_reach = s.t_veh = 0.0
        s.xs = deque(maxlen=int(fps*5)); s.head = deque(maxlen=int(fps*4))
        s.speed = deque(maxlen=int(fps)); s.last = None
        s.seen_body = False; s.last_alert = -999.0
state = defaultdict(P)

def panel(img, x, y, w, h, a=0.55):
    ov = img.copy(); cv2.rectangle(ov, (x,y), (x+w,y+h), (20,20,20), -1)
    cv2.addWeighted(ov, a, img, 1-a, 0, img)
def txt(img, s, org, sc=0.6, col=(255,255,255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)

vehicles = []; ref = None; empty_t = 0.0; last_actor = None
frame_i = n_alert = 0; banner = ('', -999.0); events = []; timeline = []
t0 = time.time()

while True:
    ok, frame = cap.read()
    if not ok: break
    frame_i += 1
    if MAX_FRAMES and frame_i > MAX_FRAMES: break
    now = frame_i / fps

    if frame_i % 15 == 1:
        o = obj_model.predict(frame, classes=[1,3], conf=0.3, device=DEV, half=GPU, verbose=False)[0]
        vehicles = [b for b in o.boxes.xyxy.cpu().numpy()]

    r = pose_model.track(frame, persist=True, tracker='bytetrack.yaml', classes=[0],
                         conf=CONF, device=DEV, half=GPU, verbose=False)[0]
    ov = frame.copy(); cv2.fillPoly(ov, [ROI], (255,200,0)); cv2.addWeighted(ov, 0.12, frame, 0.88, 0, frame)
    cv2.polylines(frame, [ROI], True, (255,200,0), 2)
    for vb in vehicles:
        cv2.rectangle(frame, tuple(vb[:2].astype(int)), tuple(vb[2:].astype(int)), (255,0,255), 2)
        txt(frame, 'vehicle', (int(vb[0]), int(vb[1])-6), 0.5, (255,0,255), 1)
    person_in_roi = False; n_person = 0; n_sus = 0

    if r.boxes.id is not None:
        for tid, b, kp, kc in zip(r.boxes.id.int().cpu().tolist(), r.boxes.xyxy.cpu().numpy(),
                                  r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()):
            n_person += 1
            s = state[tid]
            x1,y1,x2,y2 = b.astype(int); foot = ((x1+x2)//2, y2)
            if s.last is not None:
                s.speed.append(np.hypot(foot[0]-s.last[0], foot[1]-s.last[1]) / dt)
            s.last = foot; s.xs.append(foot[0]); s.head.append(head_side(kp, kc))
            spd = np.mean(s.speed) if s.speed else 0

            inside = in_roi(foot)
            near_v = any(near_box(foot, vb) for vb in vehicles)
            in_zone = inside or near_v
            crouch, reach = crouching(kp, kc), reaching(kp, kc)
            if in_zone:
                s.t_zone += dt
                s.t_crouch = s.t_crouch + dt if crouch else 0
                s.t_reach  = s.t_reach  + dt if reach else 0
            else:
                s.t_zone = s.t_crouch = s.t_reach = 0
            s.t_veh = s.t_veh + dt if near_v else 0
            if inside: person_in_roi = True; last_actor = tid

            xs = np.array(s.xs)
            pace = reversals(np.sign(np.diff(xs[::3]))) if len(xs) > 10 else 0
            flags = []
            if s.t_zone  >= LOITER_SEC:   flags.append('LOITER')
            if in_zone and pace >= PACE_TURNS: flags.append('PACE')
            if in_zone and reversals(s.head) >= LOOK_TURNS: flags.append('LOOK')
            if s.t_crouch >= CROUCH_SEC:  flags.append('CROUCH')
            if s.t_reach  >= REACH_SEC:   flags.append('REACH')
            if s.t_veh    >= NEAR_VEH_SEC:flags.append('NEAR_VEH')
            if s.seen_body and spd >= FAST_PX_SEC: flags.append('FLEE')
            if 'CROUCH' in flags or 'REACH' in flags or 'NEAR_VEH' in flags:
                s.seen_body = True

            sus = len(flags) >= MIN_SIGNALS; n_sus += sus
            col = (0,0,255) if sus else ((0,165,255) if flags else (0,255,0))
            cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2 if not sus else 3)
            label = f'ID{tid} ' + ','.join(flags) if flags else f'ID{tid}'
            (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1,max(y1-th-10,0)), (x1+tw+6,max(y1-2,th+8)), col, -1)
            txt(frame, label, (x1+3, max(y1-6,th+4)), 0.5, (255,255,255), 1)
            for a, c in SKEL:
                if kc[a] > 0.5 and kc[c] > 0.5:
                    cv2.line(frame, tuple(kp[a].astype(int)), tuple(kp[c].astype(int)), col, 2, cv2.LINE_AA)
            for (x,y), c in zip(kp, kc):
                if c > 0.5: cv2.circle(frame, (int(x),int(y)), 3, col, -1)

            if sus and now - s.last_alert > 10:
                s.last_alert = now; n_alert += 1
                banner = ('SUSPICIOUS - POSSIBLE THEFT ATTEMPT', now)
                events.append((now, f'id{tid}: ' + ','.join(flags)))
                cv2.imwrite(f'{BASE}/output/alerts/suspicious_{n_alert}_id{tid}_{now:.1f}s.jpg', frame)
                print(f'[SUSPICIOUS] t={now:.1f}s id={tid} signals={flags}', flush=True)

    g = roi_gray(frame)
    if person_in_roi:
        empty_t = 0.0
    else:
        empty_t += dt
        if ref is None:
            ref = g.copy()
        elif abs(empty_t - EMPTY_SEC) < dt / 2:
            changed = ((cv2.absdiff(g, ref) > 35) & (roi_mask > 0)).sum() / max(1, (roi_mask > 0).sum())
            if changed > CHANGE_THRESH and last_actor is not None and state[last_actor].seen_body:
                n_alert += 1; banner = ('THEFT: ITEM REMOVED', now)
                events.append((now, f'item removed (id{last_actor}, {changed:.0%})'))
                cv2.imwrite(f'{BASE}/output/alerts/THEFT_{n_alert}_id{last_actor}_{now:.1f}s.jpg', frame)
                print(f'[THEFT] t={now:.1f}s id={last_actor} changed={changed:.1%}', flush=True)
            ref = g.copy()

    status, scol = ('ALERT', (0,0,255)) if now - banner[1] < 3 else ('MONITORING', (0,200,0))
    panel(frame, 15, 15, 300, 100)
    txt(frame, 'SECURITY ANALYTICS', (28,40), 0.65, (0,255,255), 2)
    txt(frame, f'Persons: {n_person}   Suspicious: {n_sus}', (28,66), 0.6)
    txt(frame, f'Alerts: {n_alert}', (28,90), 0.6)
    cv2.circle(frame, (290,36), 8, scol, -1)
    if now - banner[1] < 3:
        bw = W - 40
        panel(frame, 20, H-110, bw, 50, 0.7)
        txt(frame, banner[0], (35, H-76), 0.9, (0,0,255), 3)
    panel(frame, 0, H-38, W, 38, 0.65)
    txt(frame, f'{TITLE}   |   t = {now:5.1f}s   |   {status}', (15,H-13), 0.55, scol)
    timeline.append((now, n_person, n_sus))
    out.write(frame)
    if frame_i % 50 == 0:
        el = time.time()-t0
        print(f'{frame_i}/{MAX_FRAMES or int(cap.get(7))} | {frame_i/el:.1f} fps', flush=True)

cap.release(); out.release()
print(f'Selesai: {frame_i} frame, {time.time()-t0:.0f}s | Alerts: {n_alert}', flush=True)
subprocess.run(['ffmpeg','-y','-loglevel','error','-i',VIDEO_RAW,'-c:v','libx264','-preset','slow',
                '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',VIDEO_OUT], check=True)

t = np.array(timeline)
if len(t):
    fig, ax = plt.subplots(figsize=(10,3.5))
    ax.plot(t[:,0], t[:,1], label='Persons'); ax.plot(t[:,0], t[:,2], label='Suspicious', color='red')
    for ev_t, _ in events: ax.axvline(ev_t, color='red', alpha=.3, ls='--')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Count'); ax.legend(); ax.grid(alpha=.3)
    ax.set_title('Activity Timeline'); plt.tight_layout()
    plt.savefig(f'{BASE}/output/timeline.png', dpi=200)
print('Tersimpan di', BASE + '/output', flush=True)