"""LEAP Hand camera teleoperation on Windows. Default: preview only."""
import argparse
from contextlib import ExitStack
import ctypes
import logging
import threading
import time

from solver import ROOT, Solver, aperture
from tracking import Camera, Session, detect, landmarker
from motors import Interlock, Motors
from panel import MODES, TITLE, draw
import cv2

WIN = ctypes.windll.user32
WIN.GetForegroundWindow.restype = ctypes.c_void_p
WIN.FindWindowW.restype = ctypes.c_void_p
WIN.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
HOTKEYS = {'d': 'dexpilot', 'v': 'vector', 'c': 'reset'}


class Switch:
    def __init__(self):
        self.down = True
        self.ticket = None

    def update(self, focused, down, now):
        if not focused:
            self.ticket = None
            self.down = True
            return
        if down and not self.down:
            self.ticket = now if self.ticket is None else None
        self.down = down

    def watch(self, hwnd, done):
        try:
            while not done.wait(.005):
                self.update(WIN.GetForegroundWindow() == hwnd,
                            bool(WIN.GetAsyncKeyState(32) & 0x8000), time.monotonic())
        finally:
            self.ticket = None


class Control:
    def __init__(self, motors, switch):
        self.motors, self.switch = motors, switch
        self.armed_ticket = None
        self.checked_at = None
        self.fault = ''
        self.stop_reason = ''
        self.reason_until = 0.

    def cancel(self, reason=''):
        self.switch.ticket = self.armed_ticket = None
        self.motors.stop()
        if reason:
            self.stop_reason = reason
            self.reason_until = time.monotonic() + 5.

    def recent_stop(self, now):
        return self.stop_reason if not self.motors.active and now < self.reason_until else ''

    def check(self, now):
        if self.checked_at is not None and now-self.checked_at < .35:
            return
        self.checked_at = now
        self.motors.standby(full=bool(self.fault) or self.motors.measured is None)
        if self.fault:
            self.switch.ticket = None
            self.fault = ''

    def tick(self, session, fresh, now, interruption=''):
        m = self.motors
        ticket = self.switch.ticket
        def allowed():
            return (ticket is not None and ticket == self.switch.ticket and fresh()
                    and session.valid and session.q is not None)
        try:
            if m.active:
                if ticket != self.armed_ticket or not allowed():
                    self.cancel(interruption)
                else:
                    m.move(session.q, allowed, ready=session.ready)
            else:
                self.check(now)
                if ticket is not None:
                    if (not self.fault and session.ready and allowed()
                            and 0 <= time.monotonic()-ticket < .15):
                        m.start(session.q, allowed)
                        self.armed_ticket = ticket
                        self.stop_reason = ''
                    else:
                        self.switch.ticket = None
        except Interlock as exc:
            self.cancel(str(exc))
            if self.fault != str(exc):
                logging.warning('Motor interlock: %s', exc)
            self.fault = str(exc)
            self.checked_at = now


def run(args):
    if args.scan:
        with Motors(args.port, Solver(args.mode).limits) as m:
            s = m.read(full=True)
            for i in range(16):
                print(f"ID {i:02d}  {(s['pos'][i]-2048)*360/4096:+7.2f} deg  {s['voltage'][i]:.1f} V  "
                      f"{s['temp'][i]} C  torque={s['torque'][i]}  fault={s['fault'][i]}")
            m.standby(full=True)
            print('16 XL330-M288-T: standby OK')
        return
    run_camera(args.mode, args.live, args.port, args.camera)


def run_camera(mode, live, port, camera_number=0, *, rgbd=False):
    solvers = {key: Solver(key) for key in ('dexpilot', 'vector')}
    session = Session(solvers[mode])
    title = 'LEAP | RealSense RGB-D Control' if rgbd else TITLE
    # RealSense stamps use perf_counter, DirectShow uses monotonic. Do not mix epochs.
    frame_clock = time.perf_counter if rgbd else time.monotonic
    depth_view = False
    with ExitStack() as stack:
        net = stack.enter_context(landmarker())
        if rgbd:
            from rgbd import DepthCamera, depth_image, detect_fused
            camera = stack.enter_context(DepthCamera())
        else:
            camera = Camera(camera_number)
            stack.callback(camera.close)
        stack.callback(cv2.destroyAllWindows)
        m = stack.enter_context(Motors(port, session.solver.limits, live=True)) if live else None
        switch = Switch()
        control = Control(m, switch) if m else None
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        hwnd = WIN.FindWindowW(None, title)
        if not hwnd:
            raise RuntimeError('无法确定预览窗口焦点')
        if m:
            threading.Thread(target=switch.watch, args=(hwnd,camera.done), daemon=True).start()
        pending = None
        def mouse(event, x, y, flags, data):
            nonlocal pending
            if event == cv2.EVENT_LBUTTONUP:
                for name, (l,t,r,b) in MODES.items():
                    if l <= x <= r and t <= y <= b:
                        pending = name
        cv2.setMouseCallback(title, mouse)
        stamp, fps, last_loop = 0, 0, time.monotonic()
        launched = frame_clock()
        def fresh():
            return (WIN.GetForegroundWindow() == hwnd and not camera.done.is_set()
                    and 0 <= frame_clock()-stamp < .15)
        while True:
            key = cv2.waitKey(2) & 255
            if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if rgbd and key in (ord('h'), ord('H')):
                depth_view = not depth_view
            if m and m.active and (not fresh() or switch.ticket != control.armed_ticket):
                reason = ''
                if WIN.GetForegroundWindow() != hwnd:
                    reason = '控制窗口失焦'
                elif not fresh():
                    reason = '画面超时'
                control.cancel(reason)
            command = HOTKEYS.get(chr(key).lower(), pending)
            pending = None
            if command and not (m and m.active):
                switch.ticket = None
                if command == 'reset':
                    session.reset()
                elif command != session.solver.mode:
                    session.switch_solver(solvers[command])
            latest = camera.latest
            now = time.monotonic()
            if camera.done.is_set() or frame_clock() - (stamp or launched) > 4:
                raise RuntimeError('摄像头无响应，请检查设备和占用情况。') from getattr(camera,'error',None)
            if latest is None or latest[0] == stamp:
                continue
            stamp, frame = latest
            fps = .85*fps + .15/max(now-last_loop, .001)
            last_loop = now
            fusion = None
            if rgbd:
                pair = frame
                p, side, xy, issue, fusion = detect_fused(net, pair)
                frame = depth_image(pair) if depth_view else pair.bgr
            else:
                p, side, xy, issue = detect(net, frame, stamp)
            if frame_clock() - stamp > .12:
                p, issue = None, '画面延迟过高'
            before = session.valid
            start = time.perf_counter()
            gaps = aperture(xy * frame.shape[1::-1]) if xy is not None else None
            state = session.update(p, side, stamp, gaps)
            elapsed = (time.perf_counter()-start)*1000
            if not session.valid or not before:
                switch.ticket = None
            if m and m.active and not session.valid:
                logging.warning('Tracking interrupted; reference retained: %s', issue or state)
            if control:
                control.tick(session, fresh, now, interruption=(issue or state) if not session.valid else '')
            if control and control.fault:
                state = '已拦截：' + control.fault
            elif m and m.aligning:
                state = m.alignment_status(session.ready)
            elif m and m.active:
                state = '对齐完成，正在遥操作。再按一次空格停止并卸力。'
            elif session.ready:
                state = '确认周围空旷后按空格，机械手将主动对齐。到位后自动跟随。' if m else '标定完成，移动手指查看模型。当前未连接硬件。'
            elif session.valid:
                state = '已标定 · 待机  ·  ' + state if m else '预览中，显示求解器目标，不会驱动电机。'
            else:
                state = ('原标定保留  ·  ' if session.reference is not None else '自动标定  ·  ') + (issue or state)
            panel = draw(frame, xy, session, m, state, fps, elapsed, bool(control and control.fault),
                         rgbd=rgbd, fusion=fusion, stop_reason=control.recent_stop(now) if control else '')
            cv2.imshow(title,panel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--live',action='store_true')
    options.add_argument('--scan',action='store_true')
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--port',default='COM13')
    parser.add_argument('--mode',choices=['dexpilot','vector'],default='dexpilot')
    logging.basicConfig(filename=ROOT/'leap_dex.log',encoding='utf-8',level=logging.WARNING,
                        format='%(asctime)s %(levelname)s %(message)s')
    try:
        run(parser.parse_args())
    except Exception as exc:
        logging.exception('LEAP stopped')
        print(f'运行停止：{exc}')
        raise
