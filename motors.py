"""XL330-M288-T transport. No EEPROM writes; only the explicit live path can arm."""
import logging
import time

import dynamixel_sdk as sdk
import numpy as np

IDS = tuple(range(16))
CURRENT_MA = 160
RATE_DPS = 90.
ALIGN_DPS = 30.
ALIGN_TOLERANCE = 3.
ALIGN_SETTLE_S = .20
ALIGN_TIMEOUT_S = 10.
ALIGN_DRIFT_DEG = 12.
WATCHDOG = 15


class Interlock(RuntimeError):
    pass


class ReleaseFailed(RuntimeError):
    pass


def require(ok, reason):
    if not np.all(ok):
        raise Interlock(reason)


def counts(q):
    return np.rint(q * (4096 / 360) + 2048).astype(int)


class Motors:
    def __init__(self, port, limits, live=False):
        self.port = sdk.PortHandler(port)
        self.protocol = sdk.PacketHandler(2.0)
        self.low, self.high = limits.T
        self.live = live
        self.active = self.owned = False
        self.last = self.measured = None
        self.align_anchor = self.align_target = None
        self.settled_since = None

    @property
    def aligning(self):
        return self.align_target is not None

    def target(self, q):
        require(q.shape == (16,) and np.isfinite(q).all(), '关节解无效')
        require((q >= self.low) & (q <= self.high), '关节解超出模型范围')
        return np.clip(q, self.low + .6, self.high - .6)

    def __enter__(self):
        require(self.port.setBaudRate(4000000), '串口打开失败')
        try:
            for _ in range(3):
                devices, code = self.protocol.broadcastPing(self.port)
                if code == 0 and set(devices) == set(IDS):
                    break
            require(code == 0 and set(devices) == set(IDS) and all(v[0] == 1200 for v in devices.values()),
                    f'需要 ID 0 至 15 的 XL330-M288-T，实际检测结果：{devices}')
            return self
        except BaseException:
            self.port.closePort()
            raise

    def __exit__(self, *_):
        try:
            self.stop()
        finally:
            self.port.closePort()

    def read(self, full=False):
        start = 0 if full else 64
        size = 147 - start
        for _ in range(2):
            packet = sdk.GroupSyncRead(self.port, self.protocol, start, size)
            for i in IDS:
                packet.addParam(i)
            if packet.txRxPacket() == 0 and all(len(packet.data_dict[i]) == size for i in IDS):
                break
        else:
            raise Interlock('未收到完整的 16 轴回包')
        def field(address, width=1, signed=False):
            offset = address-start
            return np.array([int.from_bytes(packet.data_dict[i][offset:offset+width], 'little', signed=signed)
                             for i in IDS])
        if full:
            require((field(0, 2) == 1200) & (field(7) == IDS) & (field(10) == 0) & (field(11) == 5)
                    & (field(12) == 255) & (field(20, 4, True) == 0) & (field(38, 2) >= CURRENT_MA),
                    '舵机型号、模式、ID 或偏置不符')
        return dict(torque=field(64), fault=field(70), watchdog=field(98), limit=field(102, 2, True),
                    goal=field(116, 4, True), current=field(126, 2, True), pos=field(132, 4, True),
                    voltage=field(144, 2) / 10, temp=field(146))

    def _write(self, address, width, data):
        require(self.live and self.owned, '未授权的写入')
        require((address, width) in {(64, 1), (98, 1), (102, 2), (116, 4)}, '不允许的寄存器')
        packet = sdk.GroupSyncWrite(self.port, self.protocol, address, width)
        for i, v in enumerate(np.broadcast_to(data, (16,))):
            require(packet.addParam(i, list(int(v).to_bytes(width, 'little'))), '指令组包失败')
        require(packet.txPacket() == 0, f'寄存器 {address} 写入失败')

    def validate(self, s):
        self.measured = (s['pos'] - 2048) * (360 / 4096)
        require(s['fault'] == 0, '舵机硬件报警')
        require((s['voltage'] >= 4.6) & (s['voltage'] <= 5.5), '请检查供电电压')
        require(s['temp'] < 50, '舵机温度过高')
        for i in np.flatnonzero((self.measured < self.low) | (self.measured > self.high)):
            raise Interlock(f'ID {i} 实测 {self.measured[i]:.2f}° 超出 {self.low[i]:.2f}° 至 {self.high[i]:.2f}°')
        return self.measured.copy()

    def standby(self, full=False):
        s = self.read(full)
        require((s['torque'] == 0) & (s['watchdog'] == 0), '检测到已有扭矩或看门狗，请先检查设备')
        return self.validate(s)

    def start(self, q, allowed):
        require(self.live and not self.owned, '未处于可接管状态')
        target = self.target(q)
        initial = self.standby(full=True)
        require(allowed(), '已取消启动')
        self.owned = True
        try:
            self._write(102, 2, CURRENT_MA)
            self._write(116, 4, counts(initial))
            self._write(98, 1, WATCHDOG)
            s = self.read()
            self.last = self.validate(s)
            require((s['torque'] == 0) & (s['limit'] == CURRENT_MA) & (s['watchdog'] == WATCHDOG)
                    & (abs(s['goal'] - s['pos']) <= 2) & (abs(self.last - initial) < 1), '接管位置或电流未确认')
            require(allowed(), '启动已取消或画面过期')
            self._write(64, 1, 1)
            self.active = True
            self.align_anchor = self.align_target = target
            self.settled_since = None
            self.align_started = self.last_at = time.monotonic()
            self._feedback()
            require(allowed(), '画面过期，已停止')
        except BaseException:
            self.stop()
            raise

    def _feedback(self):
        s = self.read()
        actual = self.validate(s)
        require((s['torque'] == 1) & (s['watchdog'] == WATCHDOG) & (s['limit'] == CURRENT_MA),
                '使能、电流设定或看门狗异常')
        for i in np.flatnonzero(abs(s['current']) >= CURRENT_MA + 60):
            raise Interlock(f"ID {i} 电流过大：{s['current'][i]} mA，请检查负载")
        for i in np.flatnonzero(abs(self.last - actual) >= 12):
            raise Interlock(f'ID {i} 跟踪误差 {abs(self.last[i] - actual[i]):.1f}°，请检查是否受阻')
        return s['goal']

    def alignment_status(self, ready):
        error = abs(self.align_target - self.measured)
        i = int(np.argmax(error))
        reached = np.count_nonzero(error <= ALIGN_TOLERANCE)
        phase = '保持张手' if ready else '对齐暂停，请恢复张手'
        if self.settled_since is not None:
            phase = '已到位，等待稳定'
        return f'对齐 {reached}/16  ·  最大误差 ID {i}：{error[i]:.1f}°  ·  {phase}，空格停止'

    def move(self, q, allowed, *, ready):
        require(self.active and allowed(), '运动已停止')
        target = self.target(q)
        goal = self._feedback()
        now = time.monotonic()
        dt = now - self.last_at
        require(0 <= dt < .18 and allowed(), '跟踪超时或手动停止')
        rate = RATE_DPS
        if self.aligning:
            # Let the filtered IK converge, but bound drift against the original open pose.
            require(now - self.align_started < ALIGN_TIMEOUT_S, '对齐超时，请检查姿态和各指活动空间')
            drift = abs(target-self.align_anchor)
            i = int(drift.argmax())
            require(drift[i] <= ALIGN_DRIFT_DEG, f'对齐目标移动过大：ID {i} 变化 {drift[i]:.1f}°，请稳定张手')
            if ready:
                self.align_target = target
            confirmed = (ready and np.all(abs(goal-counts(self.last)) <= 2)
                         and np.all(abs(self.last-target) <= ALIGN_TOLERANCE)
                         and np.all(abs(self.measured-target) <= ALIGN_TOLERANCE))
            if not confirmed:
                self.settled_since = None
            elif self.settled_since is None:
                self.settled_since = now
            elif now - self.settled_since >= ALIGN_SETTLE_S:
                self.align_anchor = self.align_target = self.settled_since = None
                self.last_at = now
                return
            target = self.align_target if ready else self.last
            rate = ALIGN_DPS
        step = rate * min(.06, dt)
        command = self.last + np.clip(target - self.last, -step, step)
        require(allowed(), '运动已停止')
        self._write(116, 4, counts(command))
        self.last = command
        self.last_at = now

    def stop(self):
        self.active = False
        self.align_anchor = self.align_target = self.settled_since = None
        if not self.owned:
            return
        for _ in range(3):
            try:
                self._write(64, 1, 0)
                if not self.read()['torque'].any():
                    self._write(98, 1, 0)
                    s = self.read()
                    if not (s['torque'].any() or s['watchdog'].any()):
                        self.owned = False
                        self.last = None
                        return
            except Exception:
                logging.exception('Torque release attempt failed')
        raise ReleaseFailed('无法确认扭矩关闭，请立即切断舵机电源！')
