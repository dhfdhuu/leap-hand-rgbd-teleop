"""Windows viewer: mirrored camera and a projection of actual URDF joint frames."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TITLE = 'LEAP | dex-retargeting'
MODES = {'dexpilot': (646, 12, 764, 49), 'vector': (767, 12, 872, 49), 'reset': (960, 568, 1100, 607)}
MINT, INK, MUTED, AMBER = '#59e0b3', '#f1f5f6', '#abb9c4', '#ffbc69'
COLORS = ('#57dda9', '#69bfff', '#fcba67', '#ef8c9e')
FONTS = {s: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', s) for s in (14, 16, 18, 21)}
CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12), (9, 13, 14, 15, 16),
          (13, 17, 18, 19, 20), (17, 0))


def camera_view(frame, xy, fusion=None):
    h, w = frame.shape[:2]
    scale = min(640/w, 480/h)
    size = round(w*scale), round(h*scale)
    image = cv2.resize(cv2.flip(frame, 1), size)
    if xy is not None:
        pts = np.rint(xy * size).astype(np.int32)
        for chain, color in zip(CHAINS, (COLORS[3], *COLORS[:3], MUTED, MUTED)):
            bgr = tuple(bytes.fromhex(color[1:])[::-1])
            cv2.polylines(image, [pts[list(chain)]], False, bgr, 2, cv2.LINE_AA)
        for i,pt in enumerate(pts):
            color = (255,255,255) if fusion is None else ((179,224,89) if fusion.used[i] else (105,188,255))
            cv2.circle(image, pt, 4, color, -1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def projection(joints, thumb_left):
    sign = -1 if thumb_left else 1
    front = joints @ np.array([[-.12*sign, .16],[sign, 0.],[0.,-1.]])
    profile = joints @ np.array([[1., 0.],[.10, -.12],[0.,-1.]])
    def fit(points, left, right):
        lo, hi = points.min((0,1)), points.max((0,1))
        scale = min(.94, (right-left)/max(hi[0]-lo[0],1), 231/max(hi[1]-lo[1],1))
        shift = np.clip([(left+right)/2,356], [left,126]-lo*scale, [right,357]-hi*scale)
        return np.rint(shift+points*scale).astype(int)
    return fit(front,659,902), fit(profile,934,1101)


def draw(frame, xy, session, motors, status, fps, ms, fault=False, *, rgbd=False, fusion=None, stop_reason=''):
    live = motors is not None
    active = live and motors.active
    image = Image.new('RGB', (1120, 628), '#14191e')
    view = camera_view(frame, xy, fusion)
    image.paste(view, ((640-view.width)//2, 62+(480-view.height)//2))
    brush = ImageDraw.Draw(image)
    def text(x, y, msg, color=INK, size=16, anchor='lm'):
        brush.text((x,y), msg, font=FONTS[size], fill=color, anchor=anchor)
    text(20, 29, 'LEAP  /  RGB-D' if rgbd else 'LEAP  /  Dex', INK, 21)
    text(190, 30, f'{fps:.0f} FPS     IK {ms:.1f} ms', MUTED)
    port = motors.port.getPortName() if live else '仅预览'
    if rgbd:
        used = int(fusion.used.sum()) if fusion is not None else 0
        distance = f'{fusion.palm_m*100:.0f} cm' if fusion is not None and fusion.palm_m else '--'
        text(383,30,f'{port}   深度 {used}/21   {distance}',MINT if session.q is not None else AMBER,14)
    else:
        text(445, 30, port if live else '仅预览 · 不连接舵机', MUTED)
    for key, label in [('dexpilot','DexPilot'),('vector','Vector'),('reset','重新标定  C')]:
        x,y,r,b = MODES[key]
        selected = key == session.solver.mode
        brush.rounded_rectangle((x,y,r,b), radius=5, fill='#224c40' if selected else '#283037')
        text((x+r)//2,(y+b)//2,label, MINT if selected else (MUTED if active else INK),16,'mm')
    aligning = live and motors.aligning
    badge = '已拦截' if fault else '对齐中' if aligning else '遥操作中' if active else '待机' if live else '模拟预览'
    text(1099,30,badge, AMBER if active or fault else MINT,18,'rm')
    brush.rectangle((640,62,1119,541),fill='#1b2329')
    text(662,86,'LEAP 右手  /  对齐目标' if aligning else 'LEAP 右手  /  模型目标',MUTED,14)
    q = motors.align_target if aligning else session.q
    if q is not None:
        xyz = session.solver.centerlines(q)
        gap = np.linalg.norm(xyz[0,-1]-xyz[3,-1])
        text(1097,86,f'拇食间距  {gap:.0f} mm',MINT,14,'rm')
        thumb_left = xy is not None and xy[5,0] < xy[17,0]
        front, profile = projection(xyz, thumb_left)
        roots = [tuple(f[0]) for f in front]
        brush.polygon([roots[0],roots[1],roots[2],(roots[2][0],roots[3][1]),roots[3]], fill='#354149')
        brush.line((917,113,917,365),fill='#354149')
        text(784,371,'正面',MUTED,14,'mm')
        text(1015,371,'侧面 · 向右屈指',MUTED,14,'mm')
        for view in (front,profile):
            for i in (2,1,0,3):
                color = COLORS[i]
                path = [tuple(point) for point in view[i]]
                brush.line(path,fill=color,width=4,joint='curve')
                for x,y in path:
                    brush.ellipse((x-4,y-4,x+4,y+4),fill='#172128',outline=color,width=2)
                x,y = path[-1]
                brush.ellipse((x-6,y-6,x+6,y+6),fill=color)
    else:
        text(880,233,'等待一只手完整入镜',MUTED,18,'mm')
    brush.line((660,385,1099,385),fill='#3d4a50')
    text(664,403,'关节角 °',MUTED,14)
    text(1098,403,'实测（非目标）' if live else '求解值（非实测）',MUTED,14,'rm')
    angles = motors.measured if live else q
    for i, name in enumerate(('食指','中指','无名指','拇指')):
        y = 432 + 28*i
        text(665,y,name,COLORS[i])
        for j in range(4):
            idx = 4*i+j
            text(744+90*j,y,f'{idx:02}',MUTED,14)
            value = '--' if angles is None else f'{angles[idx]:+.0f}'
            text(818+90*j,y,value,INK,16,'rm')
    text(20,572,status,AMBER if fault or active else MINT,18)
    keys = '空格  停止并卸力     Esc  退出' if active else 'D  DexPilot     V  Vector     C  换手或重置     Esc  退出'
    if stop_reason and not active and not fault:
        text(20,604,'上次停机：' + stop_reason,AMBER,14)
    else:
        text(20,604,keys + ('     H  彩色 / 深度图' if rgbd else ''),MUTED,14)
    return cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
