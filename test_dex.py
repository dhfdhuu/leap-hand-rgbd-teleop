"""Headless regression tests. No camera, serial port, or physical movement."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from app import Control, Switch
from motors import Interlock, Motors, ReleaseFailed, counts
from replay import recordings
from solver import Solver, aperture, wrist_frame
from panel import projection
from tracking import Session


class Fake(Motors):
    def __init__(self):
        super().__init__('mock', np.tile([-90., 90.], (16, 1)), live=True)
        self.writes = []
        self.s = {k:np.full(16,v) for k,v in dict(pos=2048,goal=2048,limit=1750,torque=0,watchdog=0,
                                                 voltage=5.2,current=0,temp=24,fault=0).items()}

    def read(self, full=False):
        return self.s

    def _write(self, addr, width, data):
        self.writes.append(addr)
        self.s[{64:'torque',98:'watchdog',102:'limit',116:'goal'}[addr]][:] = data


class Integration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Solver('dexpilot')
        cls.raw = next(x[0] for name, who, x in recordings() if name == 'OpenHand')

    def test_rotation_translation_mirror(self):
        p = self.raw
        r = np.array([[0.,1,0],[-1.,0,0],[0,0,1]])
        expected = wrist_frame(p, 'Right')
        np.testing.assert_allclose(wrist_frame(p @ r + .25,'Right'), expected, atol=1e-7)
        np.testing.assert_allclose(wrist_frame(p * [-1,1,1],'Left'), expected, atol=1e-7)
        with self.assertRaises(ValueError):
            wrist_frame(np.zeros((21,3)),'Right')

    def test_official_solvers(self):
        for engine, vectors in [(Solver('vector'),4), (self.model,10)]:
            self.assertEqual(engine.seq.optimizer.retargeting_type.lower(),engine.mode)
            self.assertEqual(len(engine.origin),vectors)
            self.assertEqual(sorted(engine.from_id),list(range(16)))
            q = engine.solve(wrist_frame(self.raw,'Right'))
            self.assertTrue(np.isfinite(q).all())
            self.assertEqual(q.shape,(16,))
            self.assertTrue(((q>=engine.limits[:,0]) & (q<=engine.limits[:,1])).all())

    def test_motor_order(self):
        initial = self.model.skeleton(np.zeros(16))[:,-1]
        for i, q in enumerate(np.eye(16)*12):
            change = np.linalg.norm(self.model.skeleton(q)[:,-1] - initial,axis=1)
            self.assertGreater(change[i//4],1e-6)
            self.assertLess(np.delete(change,i//4).max(),1e-7)

    def test_visible_gap_prevents_and_releases_false_pinch(self):
        model = self.model
        model.clear()
        p = wrist_frame(self.raw, 'Right')
        p[4] = p[8] + [.0297, 0, 0]
        screen = np.zeros((21, 2))
        screen[9] = [0, 240]
        screen[[8,12,16]] = [[-49,91],[-118,111],[-180,114]]
        separated = aperture(screen)
        model.solve(p, separated)
        self.assertFalse(model.seq.optimizer.projected[0])
        model.solve(p, np.array([.08,.8,.9]))
        self.assertTrue(model.seq.optimizer.projected[0])
        model.solve(p, separated)
        self.assertFalse(model.seq.optimizer.projected[0])

    def test_curled_fingers_toward_camera(self):
        # Unmirrored camera, thumb on the right, wrist below the MCPs. A hook
        # extends toward the lens (negative Z) then down toward the palm.
        p = np.zeros((21,3))
        for base, x in [(5,.024),(9,0.),(13,-.022),(17,-.041)]:
            p[base:base+4,0] = x
            p[base:base+4,1] = [-.09,-.125,-.129,-.114]
            p[base:base+4,2] = [0.,-.005,-.027,-.052]
        p[4] = [.084,-.054,-.025]
        hook = wrist_frame(p, 'Right')
        self.assertTrue((hook[[8,12,16],0] > 0).all())
        for engine in (self.model, Solver('vector')):
            engine.clear()
            q = engine.solve(hook)
            self.assertTrue((q[[2,6,10]] > 45).all(), q)
            self.assertTrue((q[[3,7,11]] > 10).all(), q)
            xyz = engine.centerlines(q)
            np.testing.assert_allclose(xyz[:,-1], engine.skeleton(q)[:,-1])
            front, profile = projection(xyz, True)
            self.assertLess(front[3,0,0], front[2,0,0])
            self.assertTrue((profile[:3,-1,0] > profile[:3,0,0]).all())

    def test_open_fist_and_index_are_distinct(self):
        for engine in (self.model, Solver('vector')):
            angles = {}
            for gesture, person, frames in recordings():
                if person != 'Jules' or gesture not in ('IndexUp', 'OpenHand', 'CloseFist'):
                    continue
                engine.clear()
                qs = [engine.solve(wrist_frame(p*[-1,1,1], 'Right')) for p in frames[:12]]
                angles[gesture] = np.median(qs[4:],axis=0)[[2,6,10]]
            self.assertTrue((angles['CloseFist'] - angles['OpenHand'] > 35).all(), angles)
            self.assertLess(angles['IndexUp'][0], 30)
            self.assertTrue((angles['IndexUp'][1:] > 45).all(), angles)

    def test_recovery_requires_open_hand(self):
        t = Session(self.model)
        p = wrist_frame(self.raw,'Right')
        for i in range(25):
            t.update(p,'Right',i/30)
        self.assertTrue(t.ready)
        keep = t.reference.copy()
        t.update(None,None,.84)
        self.assertFalse(t.valid)
        self.assertIsNone(t.q)
        for i in range(15):
            t.update(p,'Left',1+i/30)
        self.assertFalse(t.valid)
        for i in range(25):
            t.update(p,'Right',1.5+i/30)
        self.assertTrue(t.ready)
        np.testing.assert_array_equal(keep,t.reference)
        t.update(p,'Right',4)
        self.assertFalse(t.valid)

    def test_calibration_gaps_and_switch_preserve_reference(self):
        p = wrist_frame(self.raw, 'Right')
        t = Session(self.model)
        for i in range(14):
            missing = i in (3,7)
            t.update(None if missing else p, None if missing else 'Right',i/30)
            if i < 13:
                self.assertIsNone(t.reference)
        self.assertTrue(t.ready)
        ref = t.reference.copy()
        t.switch_solver(Solver('vector'))
        self.assertFalse(t.valid)
        self.assertIsNone(t.q)
        for i in range(6):
            t.update(p,'Right',(14+i)/30)
            if i < 5:
                self.assertFalse(t.ready)
        self.assertTrue(t.ready)
        np.testing.assert_array_equal(t.reference,ref)
        t.reset()
        self.assertIsNone(t.reference)
        self.assertIsNone(t.side)

    def test_regular_dropouts_allow_recovery_but_never_old_commands(self):
        for name, who, frames in recordings():
            if name != 'OpenHand':
                continue
            with self.subTest(person=who):
                t = Session(self.model)
                p = wrist_frame(frames[0]*[-1,1,1], 'Right')
                gaps = aperture(frames[0,:,:2])
                for i in range(30):
                    t.update(p,'Right',i/30,gaps)
                self.assertTrue(t.ready)
                ref = t.reference.copy()
                for i in range(30,90):
                    age = (i-30)%9
                    t.update(p if age else None, 'Right' if age else None,i/30,gaps)
                    if not age:
                        self.assertIsNone(t.q)
                    self.assertEqual(t.ready, age>=6)
                    self.assertEqual(t.valid, age>=6)
                np.testing.assert_array_equal(t.reference,ref)

    def test_recovery_rejects_bent_hand_and_wrong_side(self):
        t = Session(self.model)
        p = wrist_frame(self.raw,'Right')
        for i in range(14):
            t.update(p,'Right',i/30)
        self.assertTrue(t.ready)
        ref = t.reference.copy()
        t.update(None,None,2.)
        bent = p.copy()
        bent[8] = bent[5]
        for i in range(12):
            t.update(bent,'Right',2.03+i/30)
            self.assertFalse(t.valid)
        for i in range(10):
            t.update(p,'Left',2.44+i/30)
            self.assertFalse(t.valid)
        np.testing.assert_array_equal(t.reference,ref)

    def test_open_pose_rejects_isolated_tip_spike_as_command(self):
        t = Session(self.model)
        p = wrist_frame(self.raw,'Right')
        spike = p.copy()
        spike[4,1] += .045
        with patch.object(self.model,'solve',return_value=np.zeros(16)) as solve:
            for i in range(14):
                t.update(p,'Right',i/30)
            t.update(spike,'Right',14/30)
            np.testing.assert_allclose(solve.call_args.args[0],p)
            self.assertFalse(t.ready)
            self.assertTrue(t.valid)


class Safety(TestCase):
    def setUp(self):
        self.bus = Fake()
        self.switch = Switch()
        self.control = Control(self.bus,self.switch)
        self.session = SimpleNamespace(valid=True,ready=True,q=np.zeros(16))

    def frame(self, down, now, focused=True):
        with patch('time.monotonic',return_value=now):
            self.switch.update(focused,down,now)
            self.control.tick(self.session,lambda:focused,now)

    def start(self):
        self.frame(False,1)
        self.frame(True,1.03)
        self.assertTrue(self.bus.active)
        self.assertTrue(self.bus.aligning)

    def settle(self, first=1.06, n=10):
        for i in range(n):
            self.bus.s['pos'][:] = self.bus.s['goal']
            self.frame(False,first+.03*i)
        self.assertTrue(self.bus.active)
        self.assertFalse(self.bus.aligning)

    def test_space_and_speed(self):
        self.start()
        self.settle()
        self.session.q[:] = np.tile([70.,-70.],8)
        self.frame(False,1.36)
        np.testing.assert_allclose(self.bus.last, np.tile([2.7,-2.7],8), atol=1e-6)
        self.assertTrue(self.bus.active)
        self.frame(True,1.39)
        self.assertFalse(self.bus.active)
        self.assertFalse(self.bus.s['torque'].any())
        self.assertFalse(self.bus.s['watchdog'].any())

    def test_absolute_alignment_then_follow_no_offset(self):
        initial = np.linspace(-25.,25.,16)
        self.bus.s['pos'][:] = counts(initial)
        self.session.q[:] = -initial
        self.start()
        np.testing.assert_array_equal(self.bus.s['goal'],counts(initial))
        self.frame(False,1.06)
        np.testing.assert_allclose(abs(self.bus.last-self.bus.measured),.9,atol=1e-6)
        self.assertIn('最大误差',self.bus.alignment_status(True))
        self.settle(1.09,72)
        np.testing.assert_array_equal(self.bus.s['goal'],counts(-initial))
        self.session.ready = False
        self.session.q[:] = 0
        self.settle(3.25,14)
        np.testing.assert_array_equal(self.bus.s['goal'],counts(np.zeros(16)))

    def test_one_axis_not_arrived_prevents_handoff(self):
        self.session.q[12] = 6
        self.start()
        for i in range(20):
            self.frame(False,1.06+i*.03)
        self.assertEqual(self.bus.s['goal'][12],counts(6.))
        self.assertTrue(self.bus.aligning)
        self.assertIn('15/16',self.bus.alignment_status(True))
        self.bus.s['pos'][:] = self.bus.s['goal']
        self.frame(False,1.66)
        self.frame(False,1.76)
        self.assertTrue(self.bus.aligning)
        self.assertIn('等待稳定',self.bus.alignment_status(True))
        self.bus.s['pos'][12] = 2048
        self.frame(False,1.82)
        self.assertIsNone(self.bus.settled_since)
        self.settle(1.85)

    def test_moving_operator_cannot_bypass_alignment(self):
        self.start()
        self.session.ready = False
        self.session.q[2] = 6
        for i in range(12):
            self.frame(False,1.06+i*.03)
        self.assertTrue(self.bus.aligning)
        self.assertEqual(self.bus.s['goal'][2],2048)
        self.assertIn('对齐暂停',self.bus.alignment_status(False))
        self.session.q[2] = 14
        with self.assertLogs(level='WARNING'):
            self.frame(False,1.45)
        self.assertIn('移动过大',self.control.fault)
        self.assertFalse(self.bus.s['torque'].any())
        self.assertFalse(self.bus.aligning)

    def test_stable_ik_can_converge_but_not_walk_away(self):
        self.start()
        for i in range(12):
            self.session.q[2] = .75*(i+1)
            self.bus.s['pos'][:] = self.bus.s['goal']
            self.frame(False,1.06+.03*i)
            if i == 4:
                self.assertEqual(self.bus.s['goal'][2],counts(3.75))
        self.assertFalse(self.bus.aligning)
        self.assertTrue(self.bus.active)

    def test_goal_readback_must_agree(self):
        self.start()
        for i in range(20):
            self.bus.s['goal'][0] = counts(8.)
            self.frame(False,1.06+i*.03)
        self.assertTrue(self.bus.aligning)
        self.assertIsNone(self.bus.settled_since)

    def test_recorded_open_hands_complete_alignment(self):
        for mode in ('vector','dexpilot'):
            engine = Solver(mode)
            for name,who,frames in recordings():
                if name != 'OpenHand':
                    continue
                with self.subTest(mode=mode,person=who):
                    self.bus = Fake()
                    self.bus.low,self.bus.high = engine.limits.T
                    self.bus.s['pos'][:] = counts(np.array([-8,9,0,21,2,1,17,25,7,11,-2,15,3,-8,31,33.]))
                    self.switch = Switch()
                    self.control = Control(self.bus,self.switch)
                    self.session = Session(engine)
                    for i,frame in enumerate(frames):
                        p = wrist_frame(frame*[-1,1,1],'Right')
                        gaps = aperture(frame[:,:2])
                        stamp = 1+i/30
                        self.session.update(p,'Right',stamp,gaps)
                        self.frame(self.session.ready,stamp)
                        if self.bus.aligning:
                            break
                    self.assertTrue(self.bus.aligning)
                    # Repeat the operator pose while the real solver filter settles.
                    for j in range(1,301):
                        self.bus.s['pos'][:] = self.bus.s['goal']
                        self.session.update(p,'Right',stamp+j/30,gaps)
                        self.frame(False,stamp+j/30)
                        if not self.bus.aligning:
                            break
                    self.assertTrue(self.bus.active,self.control.fault)
                    self.assertFalse(self.bus.aligning)
                    self.assertLessEqual(abs(self.bus.measured-self.bus.target(self.session.q)).max(),3.)
                    self.control.cancel()

    def test_timeout_blocks_and_releases_all(self):
        self.start()
        self.session.ready = False
        with self.assertLogs(level='WARNING'):
            for i in range(103):
                self.frame(False,1.13+i*.1)
        self.assertIn('超时',self.control.fault)
        self.assertFalse(self.bus.active)
        self.assertFalse(self.bus.s['torque'].any())
        self.assertFalse(self.bus.s['watchdog'].any())

    def test_cancel_alignment_then_restart_uses_new_target(self):
        self.session.q[:] = 20
        self.start()
        self.frame(False,1.06)
        self.frame(True,1.09)
        self.assertFalse(self.bus.active)
        self.assertFalse(self.bus.aligning)
        self.assertFalse(self.bus.s['torque'].any())
        self.session.q[:] = -12
        self.frame(False,1.12)
        self.frame(True,1.15)
        self.assertTrue(self.bus.aligning)
        np.testing.assert_array_equal(self.bus.align_target,self.session.q)

    def test_no_automatic_resume(self):
        self.start()
        self.session.valid = False
        self.frame(False,1.06)
        self.assertFalse(self.bus.active)
        self.session.valid = True
        self.frame(False,1.09)
        self.assertFalse(self.bus.active)
        self.frame(True,1.12)
        self.assertTrue(self.bus.active)
        self.frame(True,1.15,False)
        self.frame(True,1.18)
        self.assertFalse(self.bus.active)

    def test_standby_block(self):
        self.bus.s['pos'][7] = 4000
        self.frame(False,1)
        self.frame(True,1.05)
        self.assertIn('ID 7',self.control.fault)
        self.assertFalse(self.bus.writes)
        self.bus.s['pos'][7] = 2048
        self.frame(True,1.7)
        self.assertFalse(self.bus.writes)
        self.assertFalse(self.control.fault)
        self.assertIn('ID 7',self.control.recent_stop(1.7))
        self.assertFalse(self.control.recent_stop(6.1))

    def test_dropout_reason_clears_on_deliberate_restart(self):
        self.start()
        self.session.valid = False
        self.control.tick(self.session,lambda:True,1.06,interruption='拇指有效深度不足')
        self.assertFalse(self.bus.active)
        self.assertEqual(self.control.recent_stop(1.07),'拇指有效深度不足')
        self.session.valid = True
        self.frame(False,1.09)
        self.frame(True,1.12)
        self.assertTrue(self.bus.aligning)
        self.assertEqual(self.control.stop_reason,'')

    def test_current_and_tracking_protection(self):
        self.start()
        self.bus.s['current'][2] = 230
        self.frame(False,1.06)
        self.assertFalse(self.bus.active)
        self.assertFalse(self.bus.s['torque'].any())
        self.assertTrue(self.control.fault)

    def test_release_needs_feedback(self):
        self.start()
        with patch.object(self.bus,'read',side_effect=Interlock('timeout')), self.assertLogs(level='ERROR'):
            with self.assertRaises(ReleaseFailed):
                self.bus.stop()
        self.assertTrue(self.bus.owned)

    def test_read_only_cannot_arm(self):
        self.bus.live = False
        with self.assertRaises(Interlock):
            self.bus.start(np.zeros(16),lambda:True)
        self.assertFalse(self.bus.writes)


if __name__ == '__main__':
    main()
