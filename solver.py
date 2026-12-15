"""LEAP right-hand targeting via the pinned dexsuite source tree, not fitted gestures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import torch
from dex_retargeting.constants import (
    HandType, OPERATOR2MANO_RIGHT, RetargetingType, RobotName, get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig

ROOT = Path(__file__).resolve().parent
DIGITS = ('index', 'middle', 'ring', 'thumb')
LINKS = [('mcp_joint' + s, 'pip' + s, 'dip' + s, 'fingertip' + s, f + '_tip_head')
         for s, f in zip(('', '_2', '_3'), DIGITS)]
LINKS.append(('thumb_temp_base', 'thumb_pip', 'thumb_dip', 'thumb_fingertip', 'thumb_tip_head'))
LONG_TIPS = np.array([8, 12, 16])


def aperture(xy):
    """Projected tip separation in units of palm length; xy must have equal axis scales."""
    palm = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]))
    if not np.isfinite(palm) or palm < 1e-6:
        return np.full(3, np.inf)
    return np.linalg.norm(xy[LONG_TIPS]-xy[4], axis=1) / palm


def wrist_frame(points, label):
    # This hand_landmarker.task labels the unflipped camera stream. Normalize the
    # input to the right-hand URDF before computing the dexsuite wrist basis.
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all() or label not in ('Left', 'Right'):
        raise ValueError('Invalid hand landmarks')
    p = p - p[0]
    if label == 'Left':
        p[:, 0] *= -1
    axis = -p[9]
    length = np.linalg.norm(axis)
    if not .025 < length < .19:
        raise ValueError('Invalid palm length')
    axis /= length
    lateral = p[5] - axis * (p[5] @ axis)
    width = np.linalg.norm(lateral)
    if width < .005:
        raise ValueError('Invalid palm plane')
    lateral /= width
    normal = np.cross(lateral, axis)
    return p @ np.column_stack((axis, normal, lateral)) @ OPERATOR2MANO_RIGHT


def finger_geometry(local):
    """Use the whole digit, not only the ambiguous wrist-to-tip vector."""
    chain = local[5:17].reshape(3, 4, 3)
    bones = np.diff(chain, axis=1)
    lengths = np.linalg.norm(bones, axis=2)
    if not np.isfinite(chain).all() or (lengths < .003).any():
        raise ValueError('Invalid phalanges')
    directions = bones / lengths[:, :, None]
    dots = (directions[:, 1:] * directions[:, :-1]).sum(axis=2)
    bends = np.rad2deg(np.arccos(np.clip(dots, -1, 1)))
    proximal = directions[:, 0]
    mcp = np.rad2deg(np.arctan2(np.abs(proximal[:, 0]), proximal[:, 2]))
    path = np.linalg.norm(chain[:, 0], axis=1) + lengths.sum(axis=1)
    reach = np.linalg.norm(chain[:, -1], axis=1) / path
    # Suppress false distal bends from noisy depth on nearly straight fingers.
    confidence = np.clip((.97-reach) / .15, 0., 1.)
    flex = np.column_stack((mcp,bends)) * confidence[:, None]
    side = -np.rad2deg(np.arctan2(proximal[:, 1], np.maximum(proximal[:, 2], .35)))
    side = np.clip(side, -22., 22.) * np.clip(proximal[:, 2], .15, 1.)
    return np.column_stack((side, flex)), directions


class Solver:
    def __init__(self, mode):
        torch.set_num_threads(1)
        path = get_default_config_path(RobotName.leap, RetargetingType[mode], HandType.right)
        # Keep every coordinate frame, omit unused OBJ references for a meshless FK viewer.
        tree = ET.parse(ROOT / 'right.urdf')
        for link in tree.findall('link'):
            for node in link.findall('visual') + link.findall('collision'):
                link.remove(node)
        with TemporaryDirectory() as folder:
            robot_path = Path(folder) / 'right.urdf'
            tree.write(robot_path, encoding='utf-8', xml_declaration=True)
            config = RetargetingConfig.load_from_file(path, override={'urdf_path': str(robot_path)})
            self.seq = config.build()
        self.mode = mode
        self.robot = self.seq.optimizer.robot
        self.from_id = np.array([int(name) for name in self.seq.joint_names])
        if sorted(self.from_id) != list(range(16)):
            raise RuntimeError('LEAP requires unique numerical joints 0..15')
        self.to_id = np.argsort(self.from_id)
        self.limits = np.rad2deg(self.robot.joint_limits[self.to_id])
        self.origin, self.task = self.seq.optimizer.target_link_human_indices
        if mode == 'dexpilot':
            self.contact_threshold = self.seq.optimizer.project_dist
            if list(self.origin[:3]) != list(LONG_TIPS) or not (self.task[:3] == 4).all():
                raise ValueError('Unexpected DexPilot tip pair order')
        self.links = [[self.robot.get_link_index(n) for n in chain] for chain in LINKS]
        rest = self.skeleton(np.zeros(16))[:3]
        self.rest_tip = rest[:, -1] / 1000
        self.lengths = np.diff(rest[:, [0,2,3,4], 2], axis=1) / 1000
        self.target_ids = self.from_id[self.seq.optimizer.idx_pin2target]
        self.seq.optimizer.opt.set_maxeval(48)
        self.seq.optimizer.opt.set_maxtime(.05)

    def clear(self):
        self.seq.reset()
        if self.seq.filter is not None:
            self.seq.filter.reset()
        if self.mode == 'dexpilot':
            self.seq.optimizer.projected.fill(False)

    def solve(self, local, gaps=None):
        shape, directions = finger_geometry(local)
        # A fingertip has three coordinates but each LEAP digit has four joints.
        # Give the native optimizer a feasible anatomical branch for every long finger.
        bounds = self.limits.copy()
        center = np.clip(shape.ravel(), bounds[:12,0], bounds[:12,1])
        slack = np.tile([9., 16., 15., 18.], 3)
        bounds[:12,0] = np.maximum(np.tile([-32., -4., 0., 0.],3), center-slack)
        bounds[:12,1] = np.minimum(bounds[:12,1], center+slack)
        target_limits = np.deg2rad(bounds[self.target_ids])
        self.seq.optimizer.set_joint_limit(target_limits, epsilon=0.)
        self.seq.last_qpos = np.clip(self.seq.last_qpos, *target_limits.T)

        # Rebase each MCP on its robot joint and account for different bone lengths.
        # Preserve the measured thumb-to-finger vectors for DexPilot contact detection.
        corrected = local.copy()
        offset = ((directions - [0.,0.,1.]) * self.lengths[:,:,None]).sum(axis=1)
        offset[:,0] = abs(offset[:,0])
        corrected[LONG_TIPS] = (self.rest_tip + offset) / self.seq.optimizer.scaling
        corrected[4,0] = abs(corrected[4,0])
        ref = corrected[self.task] - corrected[self.origin]
        pairs = self.origin != 0
        ref[pairs] = local[self.task[pairs]] - local[self.origin[pairs]]
        if self.mode == 'dexpilot':
            # Upstream latches each fingertip when 3-D depth alone suggests contact.
            # Require an independent image observation, with hysteresis for release.
            opt = self.seq.optimizer
            gaps = np.full(3, np.inf) if gaps is None else np.asarray(gaps)
            opt.project_dist = np.where(gaps < .18, self.contact_threshold, 0.)
            opt.projected[:3] &= gaps < .26
        q = self.seq.retarget(ref)
        result = self.seq.optimizer.opt.last_optimize_result()
        if result < 1 or not np.isfinite(q).all():
            raise ValueError(f'Invalid IK result {result}')
        return np.clip(np.rad2deg(q[self.to_id]), self.limits[:, 0], self.limits[:, 1])

    def skeleton(self, degrees):
        self.robot.compute_forward_kinematics(np.deg2rad(degrees[self.from_id]))
        return np.array([[self.robot.get_link_pose(i)[:3, 3].copy() for i in chain]
                         for chain in self.links]) * 1000

    def centerlines(self, degrees):
        # Show the phalanges, not the zigzag between servo mounting faces. The
        # last point must remain the URDF tip used for the gap measurement.
        xyz = self.skeleton(degrees)
        joints = xyz[:, [0, 2, 3, 4]].copy()
        for digit, links in enumerate(self.links):
            for j, index in enumerate((0, 2, 3)):
                axis = self.robot.get_link_pose(links[index])[:3, 2]
                if digit < 3:
                    joints[digit,j] += 15.0 * axis
                elif index != 0:
                    joints[digit,j] -= 15.0 * axis
        return joints
