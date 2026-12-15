"""Camera-only tracking and re-acquisition. Never grants permission to move motors."""
from collections import deque
from threading import Event, Thread
import time

import cv2
import mediapipe as mp
import numpy as np

from solver import ROOT, wrist_frame


class Camera:
    def __init__(self, number):
        self.device = cv2.VideoCapture(number, cv2.CAP_DSHOW)
        if not self.device.isOpened():
            raise RuntimeError(f'无法打开摄像头 {number}，请关闭其他取流程序。')
        self.latest = None
        self.done = Event()
        self.thread = Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self):
        try:
            while not self.done.is_set():
                ok, image = self.device.read()
                if not ok:
                    break
                self.latest = (time.monotonic(), image)
        finally:
            self.done.set()
            self.device.release()

    def close(self):
        self.done.set()
        self.thread.join(timeout=1)


def landmarker():
    v = mp.tasks.vision
    options = v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / 'hand_landmarker.task')),
        running_mode=v.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.65, min_hand_presence_confidence=.65,
        min_tracking_confidence=.60)
    return v.HandLandmarker.create_from_options(options)


def observe(net, frame, stamp):
    """Keep original camera pixels until aligned depth has been sampled."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(stamp*1000))
    count = len(result.hand_world_landmarks)
    if count != 1:
        return None, None, None, '仅保留一只手' if count else '未检测到手'
    which = result.handedness[0][0]
    xy = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])
    xyz = np.array([(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]])
    if which.score < .75 or not np.isfinite(xyz).all() or not ((xy > .005) & (xy < .995)).all():
        return None, None, None, '请露出手腕和所有指尖'
    return xyz, which.category_name, xy, ''


def detect(net, frame, stamp):
    xyz, side, xy, issue = observe(net, frame, stamp)
    if xyz is None:
        return None, None, None, issue
    try:
        local = wrist_frame(xyz, side)
    except ValueError:
        return None, None, None, '掌面方向不稳定'
    xy[:, 0] = 1 - xy[:, 0]
    return local, side, xy, ''


def open_pose(p):
    # Wrist-to-tip chord divided by the joint path is independent of camera distance.
    chains = p[5:17].reshape(3, 4, 3)
    length = np.linalg.norm(chains[:, 0], axis=1) + np.linalg.norm(np.diff(chains, axis=1), axis=2).sum(axis=1)
    reach = np.linalg.norm(chains[:, -1], axis=1) / np.maximum(length, 1e-6)
    return bool((reach > .84).all() and np.linalg.norm(p[8]-p[4]) > .045)


class Session:
    """A calibration survives detection loss; motion authorization never does."""
    INITIAL = 12
    RECOVER = 6
    MAX_MISSES = 2

    def __init__(self, solver):
        self.solver = solver
        self.window = deque(maxlen=self.INITIAL + self.MAX_MISSES)
        self.open_points = deque(maxlen=3)
        self.side = None
        self.reference = None
        self.stamp = None
        self.pause()

    def pause(self, *, keep_samples=False):
        self.valid = False
        self.ready = False
        self.open_points.clear()
        if keep_samples:
            self.window.append(None)
        else:
            self.window.clear()
            self.previous_side = None
        self.q = None
        self.solver.clear()

    def switch_solver(self, solver):
        # The reference is in the operator wrist frame, independent of the IK mode.
        self.solver = solver
        self.pause()

    def reset(self):
        self.side = self.reference = None
        self.pause()

    def update(self, p, side, stamp, gaps=None):
        stale = self.stamp is not None and (stamp <= self.stamp or stamp-self.stamp > .16)
        self.stamp = stamp
        if p is None or stale or (self.side is not None and self.side != side):
            # Never reuse a command or authorization across a missing frame.
            self.pause(keep_samples=not stale)
            if p is not None and self.side and side != self.side:
                return '请换回原手，或按 C 换手'
            return '画面间隔过长' if stale else '跟踪暂停'
        if self.previous_side != side:
            self.pause()
            self.previous_side = side
        opened = open_pose(p)
        if opened:
            self.open_points.append(p.copy())
        else:
            self.open_points.clear()
        # Median only on consecutive open poses. Never smooth through a dropout or a curl.
        filtered = np.median(self.open_points,axis=0) if len(self.open_points) == 3 else p
        try:
            self.q = self.solver.solve(filtered, gaps)
        except (RuntimeError, ValueError, FloatingPointError):
            self.pause()
            return '求解无效，已暂停'
        self.ready = False
        self.window.append((p[[4, 8, 12, 16]], self.q) if opened else None)
        if not opened:
            return '请伸直三指，分开拇指和食指'
        recent = list(self.window)
        run = 0
        for sample in reversed(recent):
            if sample is None:
                break
            run += 1
        samples = [v for v in recent if v is not None][-self.INITIAL:]
        if self.reference is None and len(samples) < self.INITIAL:
            return f'采集张手样本  {len(samples)}/{self.INITIAL}'
        if run < self.RECOVER:
            return f'确认当前手型  {run}/{self.RECOVER}'
        if self.reference is not None:
            samples = samples[-self.RECOVER:]
        xyz = np.stack([v[0] for v in samples])
        qs = np.stack([v[1] for v in samples[-self.RECOVER:]])
        median = np.median(xyz, axis=0)
        spread = np.median(np.abs(xyz - median), axis=0)
        if spread.max() >= .009 or np.linalg.norm(xyz[-1]-median, axis=1).max() >= .03:
            return '指尖位置波动，请保持稳定'
        jitter = np.std(qs,axis=0)
        if jitter.max() >= 6:
            return f'关节解尚未稳定  ·  ID {jitter.argmax()}'
        if self.reference is None:
            self.reference = median
            self.side = side
        if np.max(np.linalg.norm(median-self.reference, axis=1)) >= .035:
            return '请恢复原张手姿势，换人或换手时按 C'
        self.valid = self.ready = True
        return '张手就绪'
