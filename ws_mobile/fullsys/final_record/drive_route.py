#!/usr/bin/env python3
"""
drive_route.py -- scripted driver for the final-test routes (route list v1.1), used instead of teleop.

It behaves like teleop_twist_keyboard: it publishes geometry_msgs/Twist on /cmd_vel ONCE per command change
(like one key press), never a continuous stream, because the logger records every /cmd_vel message and the
IMU check treats each one as a command event.
    'i' = +v   ',' = -v   'k' = 0   'j' / 'l' = +/-1.0 rad/s on the spot
    normal v = 0.5 m/s, fast v = 0.5 * 1.1^3 = 0.666 m/s (teleop default + 'w' pressed 3 times)
It reads /ground_truth_pose only to decide WHEN to stop, turn, or make a small steering correction
(at most every 0.5 s, never in the first 0.8 s after a start or the last 0.6 m before a stop, so the
straight starts/stops used by the IMU check stay clean). All waits are in SIMULATION time.

  python3 drive_route.py R02 --ros-args -p use_sim_time:=true   # drive (Gazebo + logger must be running)
  python3 drive_route.py R02 --dry-run                           # print the plan and timing, no ROS needed
  python3 drive_route.py R02 --info                              # spawn + note (used by record_route.sh)
  python3 drive_route.py C1 ...   recording check (guide 3b) in terrain_world.sdf, spawn x 0 y 0 yaw 0

Exit codes: 0 route completed, 2 aborted (robot stuck / timeout / wrong heading), 130 Ctrl+C, 3 not ready (no
Gazebo, no ground truth or no logger listening on /cmd_vel).
"""
import math
import shlex
import sys
import threading
import time

V_NORMAL = 0.5
V_FAST = 0.5 * 1.1 ** 3
W_TURN = 1.0
AXLE = 0.3            # drive axle is 0.3 m behind the model origin (robot.xacro), so spins move the origin
MIN_TOTAL = 70.0      # driver time (s, sim) is padded with still time to at least this (fs_check needs 60-120 s)
MAX_TOTAL = 112.0     # warn above this
# line holding while driving straight
LOOKAHEAD, K_HEAD, W_CORR_MAX, W_STEP = 1.5, 1.5, 0.3, 0.05
CORR_AFTER_START, CORR_STOP_BEFORE, CORR_PERIOD = 0.8, 0.6, 0.5
TURN_LEAD = math.radians(2.0)

HEAD = {'E': 0.0, 'N': 90.0, 'W': 180.0, 'S': -90.0}
SPAWN = {'T0': (0.0, 0.0, 0.0), 'S1': (2.5, 2.0, 0.0), 'S2': (18.2, 13.1, 3.1416), 'S3': (3.0, 6.0, 1.5708), 'S4': (8.0, 5.5, 0.0)}

# ------------------------------------------------------------------ routes (laptop B: R02 R03 R06 R07 R10 R12 R14 R15)
# ('wait', s)                          stand still s seconds
# ('warmup',)                          3 s still, then i 1.5 s / k / 3 s / , 1.5 s / k / 3 s / i 1.5 s / k / 3 s
# ('speed', 'fast' | 'normal')
# ('go', axis, target, line, stop)     drive forward until the axis coordinate reaches target, holding the
#                                      line (the other coordinate); stop=False keeps rolling into the next step
# ('turn', 'E'|'N'|'W'|'S', 'L'|'R')   turn on the spot to that heading, left (j) or right (l)
# ('spin', deg, 'L'|'R')               turn on the spot by deg
# ('timed', +1|-1, s)                  forward (+1) or reverse (-1) for s seconds, then stop (warm-up, uphill attempt)
# ('back', m)                          reverse m metres, stop
# ('back_to', axis, target)            reverse until the axis coordinate reaches target, stop
# ('push', s)                          drive forward into a wall until stuck, keep pressing s seconds, stop
# ('final', s)                         stand still at least s seconds (padded so the route lasts MIN_TOTAL)
ROUTES = {
    # Recording check (guide 3b), terrain_world.sdf lane 0, role check. Rebuilt from the VM's C1 recording
    # 20261017_164819 (teleop): still 7.8 s, stops at x 4.4 and 8.8, end x 15.34, 180 deg right spin, back to x 0.
    'C1': dict(spawn='T0', world='terrain', note='laptop recording check, C1 route [laptop B]', steps=[
        ('wait', 7.8),
        ('go', 'x', 4.4, 0.0, True), ('wait', 3.5),
        ('go', 'x', 8.8, 0.0, True), ('wait', 4.5),
        ('go', 'x', 15.34, 0.0, True), ('wait', 2.3), ('spin', 180, 'R'), ('wait', 2.4),
        ('go', 'x', 0.0, 0.0, True), ('final', 6.5)]),
    'R02': dict(spawn='S1', note='R02 South corridor, fast, spin on ice, back [laptop B]', steps=[
        ('warmup',), ('speed', 'fast'),
        ('go', 'x', 14.5, 2.0, True), ('wait', 3), ('spin', 180, 'L'),
        ('go', 'x', 5.0, 2.0, True), ('final', 6)]),
    'R03': dict(spawn='S1', note='R03 Corner and sand, spin on sand [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 6.0, 2.0, True), ('wait', 3),
        ('go', 'x', 19.5, 2.0, True), ('wait', 3), ('turn', 'N', 'L'),
        ('go', 'y', 6.5, 19.5, True), ('wait', 3), ('spin', 360, 'L'),
        ('go', 'y', 9.5, 19.5, True), ('wait', 3), ('final', 5)]),
    'R06': dict(spawn='S2', note='R06 Two hills fast, uphill attempt on the band [laptop B]', steps=[
        ('warmup',), ('speed', 'fast'),
        ('go', 'x', 4.5, 13.1, True), ('wait', 3), ('speed', 'normal'), ('turn', 'E', 'L'),
        ('timed', +1, 5.0),                       # up hill 2: slips back on the band; i held ~5 s, then k
        ('back_to', 'x', 3.0), ('turn', 'S', 'R'),
        ('go', 'y', 8.0, 3.0, True), ('final', 6)]),
    'R07': dict(spawn='S3', note='R07 West room and medium-ice L [laptop B]', steps=[
        ('warmup',),
        ('go', 'y', 9.5, 3.0, True), ('wait', 3),
        ('go', 'y', 11.4, 3.0, True), ('wait', 3), ('turn', 'W', 'L'),
        ('go', 'x', 1.1, 11.4, False), ('turn', 'N', 'R'),
        ('go', 'y', 12.7, 1.1, True), ('wait', 3), ('spin', 180, 'L'),
        ('go', 'y', 11.4, 1.1, False), ('turn', 'E', 'L'),
        ('go', 'x', 3.0, 11.4, False), ('turn', 'S', 'R'),
        ('go', 'y', 5.0, 3.0, True), ('wait', 3), ('final', 5)]),
    'R10': dict(spawn='S4', note='R10 Central rooms: room W, spin on the spot [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 9.5, 5.5, False), ('turn', 'N', 'L'),
        ('go', 'y', 7.6, 9.5, True), ('wait', 3), ('spin', 180, 'L'),
        ('go', 'y', 5.3, 9.5, False), ('turn', 'E', 'L'),
        ('go', 'x', 13.7, 5.3, True), ('spin', 180, 'L'), ('wait', 3),
        ('go', 'x', 10.75, 5.3, True), ('final', 5)]),
    'R12': dict(spawn='S2', note='R12 Long still periods, north (ZUPT on slopes) [laptop B]', steps=[
        ('wait', 10), ('warmup',),
        ('go', 'x', 14.0, 13.1, True), ('wait', 6),
        ('go', 'x', 8.0, 13.1, True), ('wait', 6),
        ('go', 'x', 6.5, 13.1, True), ('wait', 6),     # on the slide band: the robot slides downhill
        ('go', 'x', 4.0, 13.1, True), ('final', 10)]),
    'R14': dict(spawn='S2', note='R14 Stuck on sand and on the corner patch [laptop B]', steps=[
        ('warmup',), ('turn', 'S', 'L'),
        ('go', 'y', 7.0, 18.2, False), ('turn', 'E', 'L'),
        ('go', 'x', 20.6, 7.0, False),                    # hold y = 7: the flat wall, not a pilaster, is hit
        ('push', 5.0), ('back', 0.5), ('turn', 'S', 'R'),
        ('go', 'y', 2.0, 21.0, True), ('wait', 3),
        ('push', 5.0), ('back', 1.0), ('final', 5)]),
    'R15': dict(spawn='S2', note='R15 Half loop: hills, medium ice, west room [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 14.0, 13.1, True), ('wait', 3),
        ('go', 'x', 3.0, 13.1, False), ('turn', 'S', 'L'),      # band crossed without stopping
        ('go', 'y', 8.0, 3.0, True), ('wait', 3),
        ('go', 'y', 5.5, 3.0, True), ('wait', 3),
        ('go', 'y', 2.5, 3.0, False), ('turn', 'E', 'L'),
        ('go', 'x', 4.0, 2.5, True), ('final', 5)]),
    # ---- route list v1.1, routes assigned to laptop A, recorded on laptop B in the same key-press style ----
    'R01': dict(spawn='S1', note='R01 South corridor, normal speed [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 6.0, 2.0, True), ('wait', 3),
        ('go', 'x', 14.5, 2.0, True), ('wait', 3),                 # stop ON the low-ice block
        ('go', 'x', 19.5, 2.0, False), ('turn', 'N', 'L'), ('wait', 3),   # turn left on the corner patch, stop 3 s
        ('go', 'y', 6.0, 19.5, True), ('wait', 3), ('final', 5)]),
    'R04': dict(spawn='S2', note='R04 Sand and corner, reverse direction [laptop B]', steps=[
        ('warmup',), ('turn', 'S', 'L'),
        ('go', 'y', 7.0, 18.2, True), ('wait', 3),                 # stop on sand
        ('go', 'y', 2.0, 18.2, True), ('wait', 3), ('turn', 'W', 'R'),   # stop on corner patch, turn right
        ('go', 'x', 14.5, 2.0, True), ('wait', 3),                 # stop ON the low-ice block
        ('go', 'x', 7.0, 2.0, True), ('wait', 3), ('final', 5)]),
    'R05': dict(spawn='S2', note='R05 Two hills, stop on the slide band [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 14.0, 13.1, True), ('wait', 3),                # hill 1 mu 0.4 top
        ('go', 'x', 8.0, 13.1, True), ('wait', 3),                 # hill 2 top
        ('go', 'x', 6.5, 13.1, True), ('wait', 5),                 # STOP ON THE BAND, slides downhill
        ('go', 'x', 4.0, 13.1, True), ('wait', 3),
        ('go', 'x', 3.0, 13.1, False), ('turn', 'S', 'L'),
        ('go', 'y', 11.4, 3.0, True), ('wait', 3),                 # stop ON the medium-ice L
        ('go', 'y', 8.0, 3.0, True), ('wait', 3), ('final', 5)]),
    'R08': dict(spawn='S1', note='R08 West room slalom, 360 spin on medium ice [laptop B]', steps=[
        ('warmup',), ('turn', 'N', 'L'),
        ('go', 'y', 6.0, 3.0, True), ('wait', 3),
        ('go', 'y', 7.6, 3.3, False),                              # slalom: slightly right past the table
        ('go', 'y', 9.6, 2.7, False),                              # then slightly left past the cylinder
        ('go', 'y', 11.4, 3.0, True),                              # onto the medium-ice L
        ('spin', 360, 'L'), ('wait', 6), ('turn', 'S', 'L'),
        ('go', 'y', 2.6, 3.0, True), ('wait', 3), ('final', 5)]),
    'R09': dict(spawn='S1', note='R09 Central rooms: ice spot and wall push [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 11.05, 2.0, False), ('turn', 'N', 'L'),       # 11.05: the left turn pivots the centre to x 10.75
        ('go', 'y', 5.5, 10.75, True), ('wait', 3), ('turn', 'E', 'R'),   # through the door
        ('go', 'x', 13.7, 5.5, True), ('wait', 3),                 # stop ON the mu 0.05 spot
        ('push', 5.0),                                             # room-E east wall
        ('back', 1.0), ('spin', 180, 'L'),
        ('go', 'x', 11.5, 5.5, True), ('final', 5)]),
    'R11': dict(spawn='S1', note='R11 Long still periods, south (ZUPT) [laptop B]', steps=[
        ('wait', 10), ('warmup',),
        ('go', 'x', 7.0, 2.0, True), ('wait', 6),                  # before the bumps
        ('go', 'x', 12.9, 2.0, True), ('wait', 6),                 # before the ice
        ('go', 'x', 14.5, 2.0, True), ('wait', 6),                 # on the ice
        ('go', 'x', 19.5, 2.0, True), ('wait', 6), ('final', 10)]),   # on the corner patch
    'R13': dict(spawn='S1', note='R13 Stuck against walls, south corridor [laptop B]', steps=[
        ('warmup',),
        ('go', 'x', 6.0, 2.0, False), ('turn', 'S', 'R'),
        ('push', 5.0),                                             # south wall
        ('back', 1.0), ('turn', 'E', 'L'),
        ('go', 'x', 13.0, 1.5, False), ('turn', 'N', 'L'),         # across the bumps
        ('push', 5.0),                                             # central-block wall
        ('back', 0.8), ('turn', 'E', 'R'),
        ('go', 'x', 15.5, 2.7, True), ('final', 5)]),
    'R16': dict(spawn='S1', note='R16 Half loop: south and east, fast [laptop B]', steps=[
        ('warmup',), ('speed', 'fast'),
        ('go', 'x', 14.5, 2.0, False), ('spin', 360, 'L'),         # spin on the low ice without stopping first
        ('go', 'x', 19.8, 2.0, False), ('turn', 'N', 'L'),         # 19.8: the left turn pivots the centre to x 19.5
        ('go', 'y', 7.0, 19.5, True), ('wait', 3),                 # stop on sand
        ('go', 'y', 11.0, 19.5, False), ('turn', 'W', 'L'),
        ('go', 'x', 17.6, 11.0, True), ('final', 5)]),             # just before hill 1
}


class Abort(Exception):
    pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------ robot interfaces
class RosIO:
    """Gazebo through ROS 2: /ground_truth_pose in, /cmd_vel out, sim clock."""

    def __init__(self, ros_args):
        import rclpy
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from geometry_msgs.msg import PoseStamped, Twist
        self.rclpy, self.Twist = rclpy, Twist
        rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)   # Ctrl+C -> KeyboardInterrupt
        self.node = Node('route_driver')
        self.node.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.pub = self.node.create_publisher(Twist, '/cmd_vel', 10)
        self._pose = None
        self.node.create_subscription(PoseStamped, '/ground_truth_pose', self._cb, qos_profile_sensor_data)
        from rclpy.executors import SingleThreadedExecutor
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self._th = threading.Thread(target=self.ex.spin, daemon=True)
        self._th.start()

    def _cb(self, m):
        q = m.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self._pose = (m.pose.position.x, m.pose.position.y, yaw)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        return self._pose

    def send(self, v, w):
        m = self.Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub.publish(m)

    def tick(self):
        time.sleep(0.002)

    def wait_ready(self, timeout=90.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            subs = self.pub.get_subscription_count()
            if self.now() > 0 and self._pose is not None and subs >= 2:
                return
            time.sleep(0.1)
        print(f'NOT READY: sim clock {self.now():.1f} s, ground truth {"yes" if self._pose else "NO"}, '
              f'/cmd_vel subscribers {self.pub.get_subscription_count()} (need 2: Gazebo bridge + logger)',
              flush=True)
        self.close()
        sys.exit(3)

    def close(self):
        try:
            self.send(0.0, 0.0)
            time.sleep(0.2)
            self.ex.shutdown(timeout_sec=2.0)      # stop the spin thread before shutdown (no core dump on exit)
            self._th.join(timeout=2.0)
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:
            pass


class KinSim:
    """Dry run: kinematic differential drive (spins about the axle 0.3 m behind the origin), walls stop it."""

    def __init__(self, spawn, walls=True):
        self.t, (self.x, self.y, self.yaw) = 0.0, spawn
        self.walls = walls
        self.v = self.w = 0.0

    def now(self):
        return self.t

    def pose(self):
        return (self.x, self.y, self.yaw)

    def send(self, v, w):
        self.v, self.w = v, w

    def tick(self, dt=0.01):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.x + (self.v * c - self.w * AXLE * s) * dt
        ny = self.y + (self.v * s + self.w * AXLE * c) * dt
        fx, fy = nx + 0.5 * c, ny + 0.5 * s                      # front of the body
        if not self.walls or (0.0 < fx < 22.0 and 0.0 < fy < 14.0):
            self.x, self.y = nx, ny
        self.yaw = wrap(self.yaw + self.w * dt)
        self.t += dt

    def wait_ready(self):
        pass

    def close(self):
        pass


# ------------------------------------------------------------------ driver
class Driver:
    def __init__(self, io, verbose=True):
        self.io, self.verbose = io, verbose
        self.v_set = V_NORMAL
        self.cur = None            # last published (v, w)
        self.t_cmd = -1e9
        self.n_cmd = 0
        self.t0 = None
        self.notes = []

    # helpers
    def t(self):
        return self.io.now() - self.t0

    def log(self, msg):
        if self.verbose:
            x, y, yaw = self.io.pose()
            print(f'  t={self.t():6.1f}  ({x:6.2f}, {y:6.2f}, {math.degrees(yaw):7.1f} deg)  {msg}', flush=True)

    def cmd(self, v, w):
        v, w = round(v, 4), round(w, 4)
        if self.cur == (v, w):
            return
        self.io.send(v, w)
        self.cur, self.t_cmd = (v, w), self.io.now()
        self.n_cmd += 1
        self.log(f'cmd v={v:+.3f} w={w:+.2f}')

    def sleep(self, s):
        end = self.io.now() + s
        while self.io.now() < end:
            self.io.tick()

    # primitives
    def wait(self, s):
        self.cmd(0.0, 0.0)
        self.sleep(s)

    def warmup(self):
        self.log('warm-up')
        self.wait(3)
        for sgn in (+1, -1, +1):
            self.timed(sgn, 1.5)
            self.wait(3)

    def timed(self, sgn, s):
        self.cmd(sgn * self.v_set, 0.0)
        self.sleep(s)
        self.cmd(0.0, 0.0)

    def go(self, axis, target, line, stop):
        x, y, yaw = self.io.pose()
        pos = x if axis == 'x' else y
        sgn = 1.0 if target > pos else -1.0
        dx, dy = (sgn, 0.0) if axis == 'x' else (0.0, sgn)
        h_line = math.atan2(dy, dx)
        if abs(wrap(yaw - h_line)) > math.radians(60):
            raise Abort(f'go {axis}->{target}: robot faces {math.degrees(yaw):.0f} deg, travel needs '
                        f'{math.degrees(h_line):.0f} deg')
        dist = abs(target - pos)
        timeout = dist / self.v_set * 2.0 + 8.0
        t_start = self.io.now()
        hist = [(t_start, x, y)]
        w = 0.0
        self.cmd(self.v_set, 0.0)
        while True:
            self.io.tick()
            x, y, yaw = self.io.pose()
            now = self.io.now()
            rem = sgn * (target - (x if axis == 'x' else y))
            if rem <= 0:
                break
            if now - t_start > timeout:
                raise Abort(f'go {axis}->{target}: timeout after {now - t_start:.0f} s ({rem:.2f} m left)')
            hist.append((now, x, y))
            while hist and now - hist[0][0] > 2.5:
                old = hist.pop(0)
                if math.hypot(x - old[1], y - old[2]) < 0.05 and now - t_start > 3.0:
                    raise Abort(f'go {axis}->{target}: robot stuck at ({x:.2f}, {y:.2f}), {rem:.2f} m left')
            if line is None:
                continue
            if rem <= CORR_STOP_BEFORE:
                if w != 0.0:
                    w = 0.0
                    self.cmd(self.v_set, 0.0)
                continue
            if now - t_start < CORR_AFTER_START or now - self.t_cmd < CORR_PERIOD:
                continue
            e = (y - line) * dx if axis == 'x' else (x - line) * (-dy)     # + = left of the line
            want = h_line - math.atan2(e, LOOKAHEAD)
            raw = K_HEAD * wrap(want - yaw)
            wn = 0.0 if abs(raw) < 0.08 else round(max(-W_CORR_MAX, min(W_CORR_MAX, raw)) / W_STEP) * W_STEP
            if abs(wn - w) >= 0.1 or (wn == 0.0 and w != 0.0):
                w = wn
                self.cmd(self.v_set, w)
        if stop:
            self.cmd(0.0, 0.0)

    def spin(self, deg, d):
        sgn = 1.0 if d == 'L' else -1.0
        goal = math.radians(deg)
        _, _, prev = self.io.pose()
        done, t_start = 0.0, self.io.now()
        timeout = goal / W_TURN * 3.0 + 5.0
        self.cmd(0.0, sgn * W_TURN)
        while done < goal - TURN_LEAD:
            self.io.tick()
            _, _, yaw = self.io.pose()
            done += sgn * wrap(yaw - prev)
            prev = yaw
            if self.io.now() - t_start > timeout:
                raise Abort(f'spin {deg} {d}: timeout, turned {math.degrees(done):.0f} deg')
        self.cmd(0.0, 0.0)

    def turn(self, head, d):
        _, _, yaw = self.io.pose()
        tgt = math.radians(HEAD[head])
        delta = (tgt - yaw) % (2 * math.pi) if d == 'L' else (yaw - tgt) % (2 * math.pi)
        if delta > math.radians(300):          # already there (within 60 deg past it)
            delta = 0.0
        if delta > math.radians(3):
            self.spin(math.degrees(delta), d)

    def back(self, m):
        x0, y0, _ = self.io.pose()
        t_start = self.io.now()
        self.cmd(-self.v_set, 0.0)
        while True:
            self.io.tick()
            x, y, _ = self.io.pose()
            if math.hypot(x - x0, y - y0) >= m:
                break
            if self.io.now() - t_start > m / self.v_set * 3 + 5:
                raise Abort(f'back {m} m: timeout')
        self.cmd(0.0, 0.0)

    def back_to(self, axis, target):
        x, y, _ = self.io.pose()
        sgn = 1.0 if target > (x if axis == 'x' else y) else -1.0
        t_start = self.io.now()
        self.cmd(-self.v_set, 0.0)
        while True:
            self.io.tick()
            x, y, _ = self.io.pose()
            if sgn * (target - (x if axis == 'x' else y)) <= 0:
                break
            if self.io.now() - t_start > 25:
                raise Abort(f'back_to {axis}->{target}: timeout')
        self.cmd(0.0, 0.0)

    def push(self, hold):
        t_start = self.io.now()
        hist = []
        self.cmd(self.v_set, 0.0)
        while True:                              # drive until stuck (moved < 2 cm in 0.4 s)
            self.io.tick()
            x, y, _ = self.io.pose()
            now = self.io.now()
            hist.append((now, x, y))
            while hist and now - hist[0][0] > 0.4:
                old = hist.pop(0)
                if now - t_start > 1.0 and math.hypot(x - old[1], y - old[2]) < 0.02:
                    self.log(f'against the wall, pressing {hold:.0f} s')
                    self.sleep(hold)
                    self.cmd(0.0, 0.0)
                    return
            if now - t_start > 20:
                raise Abort('push: no wall reached in 20 s')

    def final(self, s):
        self.wait(max(s, MIN_TOTAL - self.t()))

    # run
    def run(self, steps):
        self.io.wait_ready()
        self.t0 = self.io.now()
        for st in steps:
            k, args = st[0], st[1:]
            if k == 'speed':
                self.v_set = V_FAST if args[0] == 'fast' else V_NORMAL
                self.log(f'speed {args[0]} ({self.v_set:.3f} m/s)')
            else:
                self.log(' '.join(str(a) for a in st))
                getattr(self, k)(*args)
        total = self.t()
        if total > MAX_TOTAL:
            self.notes.append(f'route took {total:.0f} s (> {MAX_TOTAL:.0f})')
        return total


def main():
    argv = sys.argv[1:]
    ros_args = []
    if '--ros-args' in argv:
        i = argv.index('--ros-args')
        argv, ros_args = argv[:i], argv[i:]
    if not argv or argv[0] not in ROUTES:
        sys.exit(f'usage: drive_route.py {{{"|".join(ROUTES)}}} [--dry-run | --info] [--ros-args ...]')
    rid, r = argv[0], ROUTES[argv[0]]
    sx, sy, syaw = SPAWN[r['spawn']]
    if '--info' in argv:
        print(f'X={sx} Y={sy} YAW={syaw} SPAWN={r["spawn"]} WORLD={r.get("world", "test")} '
              f'NOTE={shlex.quote(r["note"])}')
        return
    dry = '--dry-run' in argv
    io = KinSim((sx, sy, syaw), walls=r.get('world', 'test') == 'test') if dry else RosIO(['drive_route'] + ros_args)
    drv = Driver(io)
    print(f'{rid}: {r["note"]}  spawn {r["spawn"]} ({sx}, {sy}, yaw {syaw})  '
          f'{"DRY RUN (kinematic, no physics)" if dry else "driving"}', flush=True)
    code = 0
    try:
        total = drv.run(r['steps'])
        print(f'{rid}: DONE  {total:.1f} s sim, {drv.n_cmd} cmd_vel messages'
              + (f'  WARNING: {"; ".join(drv.notes)}' if drv.notes else ''), flush=True)
    except Abort as e:
        drv.cmd(0.0, 0.0)
        print(f'{rid}: ABORTED  {e}', flush=True)
        code = 2
    except KeyboardInterrupt:
        try:
            drv.cmd(0.0, 0.0)
        except Exception:
            pass
        print(f'{rid}: interrupted', flush=True)
        code = 130
    finally:
        io.close()
    sys.exit(code)


if __name__ == '__main__':
    main()
