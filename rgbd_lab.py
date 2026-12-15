"""Default: RGB vs RGB-D comparison. Only --live opens the LEAP motor controller."""
import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from panel import AMBER, FONTS, INK, MINT, MUTED, draw
from rgbd import RealSense, depth_image, fuse
from solver import ROOT, Solver, aperture, wrist_frame
from tracking import Session, landmarker, observe

TITLE = 'LEAP | RealSense RGB-D Lab'


class Protocol:
    """Compare paired static holds. Cue times are labels, not gesture recognition."""
    TASKS = (('open','五指自然张开'), ('hook','三指勾起'), ('pinch','拇指与食指轻触'), ('open_again','再次张开'))

    def __init__(self, start):
        self.start = start
        self.rows = {key:[] for key,_ in self.TASKS}
        self.total = Counter()
        self.done = False

    def step(self, stamp, rgb, fused, fusion, sessions):
        age = stamp-self.start
        i = int(age//6)
        if i >= len(self.TASKS):
            self.done = True
            return '对照结束，已保存分动作统计'
        key, cue = self.TASKS[i]
        phase = age % 6
        if phase >= 2:
            self.total[key] += 1
            if (fusion is not None and fusion.used[4] and fusion.used[8] and rgb is not None
                    and fused is not None and all(s.q is not None for s in sessions)):
                self.rows[key].append((stamp,gap(rgb),gap(fused),fusion.surface_gap_mm,
                                       sessions[0].q.copy(),sessions[1].q.copy()))
        return f'{i+1}/4   {cue}   ·   ' + ('准备' if phase<2 else '保持不动') + f'  {6-phase:.1f}s   ·   配对 {len(self.rows[key])} 帧'

    def save(self, path):
        report = {'completed':self.done,'stages':{}}
        for key,rows in self.rows.items():
            stage = {'frames':self.total[key], 'paired':len(rows)}
            report['stages'][key] = stage
            if len(rows)<15:
                stage['insufficient'] = True
                continue
            ts,raw,fused,surface,raw_q,fused_q = map(np.asarray,zip(*rows))
            adjacent = np.diff(ts) <= .10
            stage['surface_gap_mm'] = describe(surface)
            stage['adjacent_pairs'] = int(adjacent.sum())
            for name,x,q in [('rgb',raw,raw_q),('rgbd',fused,fused_q)]:
                stage[name] = dict(gap_mm=describe(x),
                    gap_mad_mm=round(float(np.median(abs(x-np.median(x)))),3),
                    gap_frame_change_mm=describe(abs(np.diff(x))[adjacent].tolist()),
                    joint_frame_change_deg=describe(abs(np.diff(q,axis=0)).mean(axis=1)[adjacent].tolist()))
        path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print('Comparison saved:',path.name, {k:len(v) for k,v in self.rows.items()})


def gap(p):
    return float(np.linalg.norm(p[4]-p[8])*1000) if p is not None else None


def describe(values):
    if len(values) == 0:
        return None
    return dict(n=len(values), median=round(float(np.median(values)),3),
                p95=round(float(np.percentile(values,95)),3))


class Stats:
    def __init__(self, camera, mode):
        self.info = dict(camera.info, depth_unit_m=camera.scale, mode=mode,
                         depth='848x480 Z16', color='640x480 BGR8', requested_fps=30)
        self.count = Counter()
        self.values = {}
        self.first = self.last = None
        self.frame_ids = (None,None)

    def add(self, key, value):
        if value is not None and np.isfinite(value):
            self.values.setdefault(key, []).append(value)

    def record(self, pair, fusion, rgb, fused, angles, elapsed, issue):
        if self.first is None:
            self.first = pair.stamp
        self.last = pair.stamp
        self.count['pairs'] += 1
        self.count['repeated_depth'] += int(self.frame_ids[1] == pair.depth_id)
        self.frame_ids = pair.color_id, pair.depth_id
        self.add('skew_ms', pair.skew)
        self.add('processing_ms',elapsed)
        self.add('valid_depth_pct',100*np.mean((pair.z16!=0)&(pair.z16!=65535)))
        if fusion is None:
            self.count[issue or 'no_hand'] += 1
            return
        self.count['single_hand'] += 1
        if not fusion.used.any():
            self.count[fusion.reason] += 1
            return
        self.count['fused'] += 1
        self.add('points_used',int(fusion.used.sum()))
        self.add('palm_mm',fusion.palm_m*1000)
        self.add('surface_gap_mm',fusion.surface_gap_mm)
        if rgb is not None and fused is not None and angles is not None:
            self.count['paired_ik'] += 1
            self.add('human_rgb_gap_mm',gap(rgb))
            self.add('human_fused_gap_mm',gap(fused))
            self.add('abs_gap_change_mm',abs(gap(rgb)-gap(fused)))
            self.add('mean_abs_joint_change_deg',np.mean(abs(angles)))

    @property
    def fps(self):
        return (self.count['pairs']-1)/max(.001, self.last-self.first) if self.last else 0

    def save(self, path):
        report = dict(camera=self.info, counts=dict(self.count), fps=round(self.fps,2),
                      samples={k:describe(v) for k,v in self.values.items()})
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(path.name, self.count, 'fps',round(self.fps,2))


def render(pair, xy, rgb, fused, sessions, fusion, stats, issue, ms, view, depth_view, cue=''):
    def distance(value):
        return '--' if value is None else f'{value:.0f} mm'
    used = fusion is not None and fusion.used.any()
    label = 'RGB-D 融合' if used else 'RGB 回退'
    if xy is None:
        state = (issue or '等待手部入镜') + '  ·  正对 RealSense，掌心距镜头约 40–65 cm'
    else:
        state = (label if view else 'RGB 基线') + '  ·  ' + (issue or ('深度有效，按 G 开始分动作对照' if used else fusion.reason))
    if cue:
        state = cue + ('  ·  ' + issue if issue else '')
    frame = depth_image(pair) if depth_view else pair.bgr
    display_xy = None if xy is None else xy * [-1,1] + [1,0]
    base = draw(frame,display_xy,sessions[view],None,state,stats.fps,ms)
    image = Image.new('RGB',(1120,706),'#151b20')
    image.paste(Image.fromarray(cv2.cvtColor(base,cv2.COLOR_BGR2RGB)))
    pen = ImageDraw.Draw(image)
    def text(x,y,v,color=INK):
        pen.text((x,y),v,font=FONTS[16],fill=color,anchor='lm')
    pen.rectangle((0,0,1120,61), fill='#14191e')
    text(16,30,stats.info['name']+'   /   '+('深度' if depth_view else '彩色'),MINT)
    text(280,30,f'{stats.fps:.1f} FPS    帧差 {pair.skew:.1f} ms',MUTED)
    text(563,30,'DexPilot' if stats.info['mode']=='dexpilot' else 'Vector')
    text(690,30,label if view else 'RGB 基线', MINT if used and view else AMBER)
    text(932,30,'实验预览 · 无电机',MUTED)
    if xy is not None and fusion is not None:
        for (x,y), valid in zip(display_xy*[640,480],fusion.used):
            x, y = int(x), int(y)+62
            pen.ellipse((x-4,y-4,x+4,y+4),fill=MINT if valid else AMBER,outline='#11171b')
    pen.rectangle((0,589,1119,705),fill='#1b2329')
    pen.rectangle((958,547,1119,588),fill='#14191e')
    pen.line((0,589,1119,589),fill='#3b484d')
    fields = [('深度采信',f'{fusion.used.sum() if used else 0}/21'),
              ('掌部距离',distance(fusion.palm_m*1000 if used else None)),
              ('拇食距 · RGB',distance(gap(rgb))),('拇食距 · 融合',distance(gap(fused) if used else None)),
              ('指尖表面测距',distance(fusion.surface_gap_mm if used else None)),
              ('累计融合帧',str(stats.count['fused']))]
    for i,(key,value) in enumerate(fields):
        text(17+184*i,610,key,MUTED)
        text(17+184*i,638,value,MINT if value!='--' else AMBER)
    text(17,680,'G  分动作实验      Tab  对照 RGB / 融合      H  深度图      S  保存统计      C  重置参考      Esc  退出',MUTED)
    text(877,680,'绿点：融合   橙点：回退',MUTED)
    return cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)


def run(args):
    sessions = [Session(Solver(args.mode)) for _ in range(2)]
    view, depth_view = 1, False
    protocol = None
    ready = 0
    pending = args.guided
    requested_at = None
    cue = ''
    report = args.output.with_name(args.output.stem+'_stages.json')
    with landmarker() as net, RealSense() as camera:
        stats = Stats(camera,args.mode)
        print('Started',stats.info)
        if not args.headless:
            cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
        try:
            while True:
                pair = camera.read()
                if pair.color_id == stats.frame_ids[0]:
                    stats.count['repeated_color'] += 1
                    continue
                xyz,side,xy,issue = observe(net,pair.bgr,pair.stamp)
                raw = corrected = fusion = gaps = None
                if xyz is not None:
                    fusion = fuse(pair,xy,xyz)
                    gaps = aperture(xy * pair.bgr.shape[1::-1])
                    try:
                        raw = wrist_frame(xyz,side)
                        corrected = wrist_frame(fusion.xyz,side)
                    except ValueError:
                        raw = corrected = None
                        issue = '掌面方向不稳定'
                for session, points in zip(sessions,(raw,corrected)):
                    session.update(points,side,pair.stamp,gaps)
                angles = None if any(s.q is None for s in sessions) else sessions[1].q - sessions[0].q
                ms = (time.perf_counter()-pair.stamp)*1000
                stats.record(pair,fusion,raw,corrected,angles,ms,issue)
                if pending:
                    if requested_at is None:
                        requested_at = pair.stamp
                    ready = ready+1 if fusion is not None and fusion.used[4] and fusion.used[8] else 0
                    cue = f'准备中  ·  请把手张开放在镜头前，露出手腕和指尖   {ready}/8'
                    if ready >= 8:
                        protocol = Protocol(pair.stamp)
                        pending = False
                    elif args.guided and pair.stamp-requested_at > 25:
                        print('No stable hand depth. Guided trial not started.')
                        break
                if protocol is not None and not protocol.done:
                    cue = protocol.step(pair.stamp,raw,corrected,fusion,sessions)
                    if protocol.done:
                        protocol.save(report)
                        if args.guided:
                            break
                elif protocol and pair.stamp - protocol.start > 27:
                    cue = ''
                if not args.headless:
                    panel = render(pair,xy,raw,corrected,sessions,fusion,stats,issue,ms,view,depth_view,cue)
                    cv2.imshow(TITLE,panel)
                    key = cv2.waitKey(1)&255
                    if key in (27,ord('q')) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                        break
                    if key == 9:
                        view = 1-view
                    if key in (ord('h'),ord('H')):
                        depth_view = not depth_view
                    if key in (ord('g'),ord('G')) and (protocol is None or protocol.done):
                        pending = True
                        ready = 0
                        protocol = requested_at = None
                    if key in (ord('c'),ord('C')) and (protocol is None or protocol.done):
                        for session in sessions:
                            session.reset()
                    if key in (ord('s'),ord('S')):
                        stats.save(args.output)
                if stats.count['pairs'] % 90 == 0:
                    stats.save(args.output)
                if args.frames and stats.count['pairs'] >= args.frames:
                    break
        finally:
            cv2.destroyAllWindows()
            if protocol and not protocol.done:
                protocol.save(report.with_name(report.stem+'_partial.json'))
            if stats.count['pairs']:
                stats.save(args.output)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    control = parser.add_mutually_exclusive_group()
    control.add_argument('--live',action='store_true',help='RealSense fused control with physical LEAP Hand')
    control.add_argument('--control-preview',action='store_true',help='Same RGB-D gates as live; no motors')
    parser.add_argument('--port',default='COM13')
    parser.add_argument('--mode',choices=('vector','dexpilot'),default='dexpilot')
    parser.add_argument('--frames',type=int,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--guided',action='store_true',help='Run the 24 second paired protocol and exit')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args(argv)
    if args.live or args.control_preview:
        if args.headless or args.guided or args.frames or args.output is not None:
            parser.error('Control requires an interactive window, without experiment options')
        return args
    args.output = args.output or ROOT/'rgbd_session.json'
    if args.headless and args.frames <= 0:
        parser.error('--headless requires --frames N')
    if args.guided and args.headless:
        parser.error('--guided requires visible cues')
    return args


if __name__ == '__main__':
    args = parse_args()
    if args.live or args.control_preview:
        from app import run_camera
        logging.basicConfig(filename=ROOT/'leap_dex.log',encoding='utf-8',level=logging.WARNING,
                            format='%(asctime)s %(levelname)s RGB-D %(message)s')
        try:
            run_camera(args.mode, args.live, args.port, rgbd=True)
        except Exception:
            logging.exception('RGB-D stopped')
            raise
    else:
        run(args)
