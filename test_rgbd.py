import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from contextlib import nullcontext, redirect_stderr
from io import StringIO
from threading import Event

import numpy as np
import pyrealsense2 as rs

from rgbd import DepthCamera, Pair, detect_fused, fuse
from rgbd_lab import Protocol, describe, parse_args
from solver import wrist_frame
from test_dex import Fake
import app


class RGBDTests(TestCase):
    def setUp(self):
        intr = rs.intrinsics()
        intr.width, intr.height = 640, 480
        intr.fx, intr.fy, intr.ppx, intr.ppy = 600,600,320,240
        intr.model = rs.distortion.none
        intr.coeffs = [0.]*5
        self.pair = Pair(np.zeros((480,640,3),np.uint8), np.zeros((480,640),np.uint16),
                         intr,.001,9,1,1,1)
        uv = np.array([[300,320]] + [[210+i*36,240-j*32] for i in range(5) for j in range(4)])
        self.xy = uv/[640,480]
        self.p = np.column_stack(((uv-[320,240])*.5/600, np.zeros(21)))
        for x,y in uv:
            self.pair.z16[y-3:y+4,x-3:x+4] = 500

    def test_meter_projection_and_surface_gap(self):
        r = fuse(self.pair,self.xy,self.p)
        self.assertTrue(r.used.all())
        self.assertAlmostEqual(r.palm_m,.5)
        self.assertAlmostEqual(r.surface_gap_mm,30.,places=4)
        np.testing.assert_allclose(r.xyz,self.p,atol=1e-7)

    def test_different_pixels_and_rejected_background(self):
        self.pair.z16[141:148,207:214] = 900
        r = fuse(self.pair,self.xy,self.p)
        self.assertFalse(r.used[4])
        self.assertTrue(r.used[8])
        self.assertIsNone(r.surface_gap_mm)
        np.testing.assert_array_equal(r.xyz[4],self.p[4])

    def test_valid_correction_is_bounded(self):
        self.pair.z16[141:148,207:214] = 510
        r = fuse(self.pair,self.xy,self.p)
        self.assertTrue(r.used[4])
        self.assertGreater(r.xyz[4,2],0)
        self.assertLessEqual(np.max(np.linalg.norm(r.xyz-self.p,axis=1)),.012)

    def test_invalid_depth_and_skew(self):
        for skew,z in [(9,0),(9,65535),(35,500),(float('inf'),500)]:
            self.pair.skew = skew
            self.pair.z16.fill(z)
            result = fuse(self.pair,self.xy,self.p)
            np.testing.assert_array_equal(result.xyz,self.p)
            self.assertFalse(result.used.any())

    def test_report(self):
        self.assertIsNone(describe(np.array([])))
        trial = Protocol(0)
        r = fuse(self.pair,self.xy,self.p)
        seq = [SimpleNamespace(q=np.zeros(16))]*2
        for t in np.arange(2.,4.,.04):
            trial.step(t,self.p,r.xyz,r,seq)
        trial.step(24.,None,None,None,seq)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'results.json'
            trial.save(path)
            out = json.loads(path.read_text())
            self.assertTrue(out['completed'])
            self.assertEqual(out['stages']['open']['paired'],50)
            self.assertTrue(out['stages']['hook']['insufficient'])
            self.assertEqual(out['stages']['open']['rgbd']['gap_frame_change_mm']['median'],0.)

    def test_lab_stays_read_only(self):
        self.assertFalse(parse_args([]).live)
        self.assertFalse(parse_args(['--control-preview']).live)
        self.assertTrue(parse_args(['--live']).live)
        for flags in (['--headless','--frames','30'],['--guided'],['--frames','30'],['--control-preview']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(['--live',*flags])

    def test_fused_coordinates_not_raw_or_mirrored(self):
        self.pair.z16[141:148,207:214] = 510
        with patch('tracking.observe',return_value=(self.p,'Right',self.xy,'')):
            local,side,xy,issue,fusion = detect_fused(None,self.pair)
        self.assertEqual(issue,'')
        np.testing.assert_allclose(xy[:,0],1-self.xy[:,0])
        np.testing.assert_allclose(local,wrist_frame(fusion.xyz,side))
        self.assertGreater(np.linalg.norm(local[4]-wrist_frame(self.p,side)[4]),.001)

    def test_digit_missing_stops_control_not_lab(self):
        self.pair.z16[:,200:220] = 0
        self.assertTrue(fuse(self.pair,self.xy,self.p).used.any())
        with patch('tracking.observe',return_value=(self.p,'Right',self.xy,'')):
            local,side,xy,issue,fusion = detect_fused(None,self.pair)
        self.assertIn('拇指',issue)
        self.assertIsNone(local)

    def test_repeated_frame_does_not_refresh_deadline(self):
        cam = DepthCamera()
        pairs = iter([
            self.pair,SimpleNamespace(color_id=2,depth_id=1,stamp=8),
            SimpleNamespace(color_id=1,depth_id=2,stamp=9)])
        cam.source = SimpleNamespace(read=lambda:next(pairs))
        cam._capture()
        self.assertEqual(cam.latest[0],self.pair.stamp)
        self.assertTrue(cam.done.is_set())

    def test_rgbd_alignment_follow_and_tracking_loss(self):
        for loss in (16,35):
            with self.subTest(drop_at=loss):
                self.simulate(loss)

    def simulate(self, loss):
        # Exercise the real app loop, paired depth sampling, controller and motor
        # readback. A synthetic solver isolates input timing from IK convergence.
        bus = Fake()
        switch = app.Switch()
        cam = SimpleNamespace(done=Event(),latest=None)
        solver = SimpleNamespace(limits=np.tile([-90.,90.],(16,1)),clear=lambda:None,
                                 solve=lambda p,gaps:np.full(16,6. if len(states)<30 else 35.))
        clock = [10.]
        states = []
        self.pair.z16.fill(500)
        world = self.p.copy()
        # The fixture has straight fingers and a thumb that is separated in the image.
        world[1:5,0] -= .025
        xy = self.xy.copy()
        xy[1:5,0] -= .025*1200/640
        def wait(_):
            n = len(states)
            if n == loss+16:
                return 27
            clock[0] += .03
            self.pair.stamp = clock[0]
            self.pair.skew = 40 if n == loss else 9
            cam.latest = (clock[0],self.pair)
            bus.s['pos'][:] = bus.s['goal']
            switch.update(True,n == 13,clock[0])
            return -1
        def panel(*args,**kwargs):
            states.append((bus.active,bus.aligning,bus.s['torque'].any(),bus.s['goal'][0]))
        with (patch.object(app,'cv2') as cv,patch.object(app,'WIN') as win,
              patch.object(app,'Solver',return_value=solver),patch.object(app,'Switch',return_value=switch),
              patch.object(switch,'watch'),patch.object(app,'landmarker',return_value=nullcontext(None)),
              patch('rgbd.DepthCamera',return_value=nullcontext(cam)),patch.object(app,'draw',side_effect=panel),
              patch.object(app,'Motors',return_value=nullcontext(bus)),patch('tracking.observe',return_value=(world,'Right',xy,'')),
              patch('time.monotonic',side_effect=lambda:clock[0]),patch('time.perf_counter',side_effect=lambda:clock[0])):
            cv.waitKey.side_effect = wait
            cv.getWindowProperty.return_value = 1
            win.FindWindowW.return_value = win.GetForegroundWindow.return_value = 42
            app.run_camera('dexpilot',True,'mock',rgbd=True)
        self.assertEqual(states[13][:3],(True,True,True))
        self.assertAlmostEqual((states[14][3]-2048)*360/4096,.9,delta=.05)
        if loss == 35:
            self.assertEqual(states[29][:3],(True,False,True))
            self.assertAlmostEqual((states[30][3]-2048)*360/4096,8.7,delta=.05)
        for active,aligning,torque,_ in states[loss:]:
            self.assertFalse(active or aligning or torque)
        self.assertIsNone(switch.ticket)
