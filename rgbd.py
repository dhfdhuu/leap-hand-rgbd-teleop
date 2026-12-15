"""D435 capture and robust world-landmark correction, in meters."""
from dataclasses import dataclass
import time
from threading import Event, Thread

import cv2
import numpy as np
import pyrealsense2 as rs

PALM = np.array([0,5,9,13,17])
PARENTS = np.array([0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19])
MAX_SKEW_MS = 20.


@dataclass
class Pair:
    bgr: np.ndarray
    z16: np.ndarray
    intrinsics: object
    scale: float
    skew: float
    stamp: float
    color_id: int
    depth_id: int


class RealSense:
    def __enter__(self):
        devices = list(rs.context().query_devices())
        if len(devices) != 1:
            raise RuntimeError(f'请只连接一台 RealSense，当前检测到 {len(devices)} 台')
        d = devices[0]
        self.info = {key: d.get_info(getattr(rs.camera_info,key))
                     for key in ('name','firmware_version','usb_type_descriptor')}
        config = rs.config()
        config.enable_device(d.get_info(rs.camera_info.serial_number))
        config.enable_stream(rs.stream.depth,848,480,rs.format.z16,30)
        config.enable_stream(rs.stream.color,640,480,rs.format.bgr8,30)
        self.align = rs.align(rs.stream.color)
        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        try:
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            for _ in range(45):
                self.pipeline.wait_for_frames(4000)
        except BaseException:
            self.pipeline.stop()
            raise
        return self

    def __exit__(self, *_):
        self.pipeline.stop()

    def read(self):
        raw = self.pipeline.wait_for_frames(2500)
        stamp = time.perf_counter()
        frames = self.align.process(raw)
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError('缺少 RGB 或深度帧')
        skew = abs(color.get_timestamp() - depth.get_timestamp())
        if color.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain():
            skew = float('inf')
        intr = color.profile.as_video_stream_profile().intrinsics
        return Pair(np.asanyarray(color.get_data()).copy(), np.asanyarray(depth.get_data()).copy(),
                    intr, self.scale, skew, stamp, color.get_frame_number(), depth.get_frame_number())


class DepthCamera:
    """Take only fresh pairs; never block the control loop on wait_for_frames()."""
    def __init__(self):
        self.latest = None
        self.error = None
        self.done = Event()

    def __enter__(self):
        self.source = RealSense()
        self.source.__enter__()
        self.thread = Thread(target=self._capture, daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.source.__exit__()
            raise
        return self

    def _capture(self):
        previous = None
        try:
            while not self.done.is_set():
                pair = self.source.read()
                ids = pair.color_id, pair.depth_id
                if previous is not None and (ids[0] <= previous[0] or ids[1] <= previous[1]):
                    continue  # Repeated frames cannot refresh the motion deadline.
                previous = ids
                self.latest = pair.stamp, pair
        except Exception as exc:
            self.error = exc
        finally:
            self.done.set()

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=3)
        self.source.__exit__()


def depth_image(pair):
    depth = pair.z16 * pair.scale
    frame = cv2.applyColorMap(np.clip((1.05-depth)*300,0,255).astype('uint8'),cv2.COLORMAP_TURBO)
    frame[(depth<.23)|(depth>1.05)] = 0
    return frame


@dataclass
class Fusion:
    xyz: np.ndarray
    used: np.ndarray
    reason: str
    palm_m: float | None = None
    surface_gap_mm: float | None = None

    def control_issue(self):
        # The A/B lab accepts sparse corrections. Motion requires depth on every digit.
        if not self.used.any():
            return self.reason
        if self.used.sum() < 12 or self.used[PALM].sum() < 3:
            return '掌部或全手有效深度不足'
        for i, name in enumerate(('拇指','食指','中指','无名指')):
            if self.used[1+4*i:5+4*i].sum() < 2:
                return f'{name}有效深度不足'
        return ''


def detect_fused(net, pair):
    from solver import wrist_frame
    from tracking import observe

    xyz, side, xy, issue = observe(net, pair.bgr, pair.stamp)
    if xyz is None:
        return None, None, None, issue, None
    fusion = fuse(pair, xy, xyz)
    issue = fusion.control_issue()
    mirrored = xy * [-1,1] + [1,0]
    if issue:
        return None, None, mirrored, issue, fusion
    try:
        local = wrist_frame(fusion.xyz, side)
    except ValueError:
        return None, None, mirrored, '掌面方向不稳定', fusion
    return local, side, mirrored, '', fusion


def fuse(pair, xy, xyz):
    """Anchor depth to the palm, gate local patches, bound the correction per bone."""
    def fallback(reason):
        return Fusion(xyz.copy(), np.zeros(21, dtype=bool), reason)
    if not np.isfinite(pair.skew) or pair.skew > MAX_SKEW_MS:
        return fallback('时间差过大')
    h, w = pair.z16.shape
    if (h,w) != pair.bgr.shape[:2] or (w,h) != (pair.intrinsics.width,pair.intrinsics.height):
        raise ValueError('Depth must be aligned to the RGB intrinsics')
    if xy.shape != (21,2) or xyz.shape != (21,3) or not np.isfinite(xyz).all() or not ((xy>0)&(xy<1)).all():
        return fallback('关键点无效')
    pixels = xy * [w,h]
    uv = np.rint(pixels).astype(int)
    # A 7x7 aligned patch, ignoring holes, saturated depth and the far background.
    dx,dy = np.meshgrid(np.arange(-3,4),np.arange(-3,4))
    u = uv[:,0,None] + dx.ravel()
    v = uv[:,1,None] + dy.ravel()
    z = pair.z16[v.clip(0,h-1),u.clip(0,w-1)] * pair.scale
    ok = (u>=0)&(u<w)&(v>=0)&(v<h)&(z>=.23)&(z<=1.05)
    def median(values, mask):
        n = mask.sum(axis=1)
        ordered = np.sort(np.where(mask, values, np.inf), axis=1)
        return ordered[np.arange(21), n//2]
    coarse = median(z,ok)
    palm = PALM[ok[PALM].sum(axis=1) >= 15]
    if len(palm) < 3:
        return fallback('掌部有效深度不足')
    # MediaPipe is hand-centered. Remove the unknown translation, not each point's Z.
    offsets = coarse[palm] - xyz[palm,2]
    inliers = abs(offsets-np.median(offsets)) < .035
    if inliers.sum() < 3:
        return fallback('掌部深度不一致')
    ref = palm[inliers]
    z0 = np.median(offsets[inliers])
    predicted = xyz[:,2] + z0
    mask = ok & (abs(z - predicted[:,None]) < .055)
    depth = median(z,mask)
    mask &= abs(z-depth[:,None]) < .012
    depth = median(z,mask)
    good = mask.sum(axis=1) >= 12
    if good[ref].sum() < 3 or good.sum() < 8:
        return fallback('有效点不足')
    depth = np.where(good,depth,predicted)
    world = np.array([rs.rs2_deproject_pixel_to_point(pair.intrinsics, uv.tolist(), float(d))
                      for uv,d in zip(pixels,depth)])
    translation = np.median((world-xyz)[ref[good[ref]]],axis=0)
    residual = world - translation - xyz
    good &= np.linalg.norm(residual,axis=1) < .058
    if good[PALM].sum() < 3 or good.sum() < 8:
        return fallback('三维重投影不一致')
    confidence = np.clip(mask.sum(axis=1)/30.,0,1) * good
    # Depth observes skin, not joint centers. Keep the RGB prior and cap displacement.
    adjustment = residual * [0.25,0.25,0.55] * confidence[:,None]
    adjustment *= np.minimum(1, .012 / np.maximum(np.linalg.norm(adjustment, axis=1),1e-8))[:,None]
    lengths = np.linalg.norm(xyz[1:]-xyz[PARENTS],axis=1)
    for _ in range(5):
        corrected = xyz + adjustment
        measured = np.linalg.norm(corrected[1:]-corrected[PARENTS],axis=1)
        if np.all(abs(measured-lengths) <= np.maximum(.002, lengths*.20)):
            break
        adjustment *= .5
    else:
        return fallback('骨段长度异常')
    gap = float(np.linalg.norm(world[4]-world[8])*1000) if good[4] and good[8] else None
    return Fusion(corrected,good,'融合',float(np.median(depth[ref[good[ref]]])),gap)
