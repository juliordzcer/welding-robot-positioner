"""Weld bead, heat tint, seam path, arc light and sparks drawn in Gazebo.

The bead is attached to the visual of the workpiece link (marker `parent`), so
it turns with the positioner by itself: the finished pieces of bead are sent
once and only the piece near the torch is sent again at each update. A thin
chalk line shows the part of the seam still to weld. The arc is a glowing
sphere with a flickering point light and a few sparks. By default it follows
the helical seam of the paper; the industrial applications give their own
seams as segments (time, point, normal in frame k).
"""
import time

import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.light_pb2 import Light
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

from . import planner as pl

PARENT = 'welding_cell::positioner_link_2'   # rendering name of the workpiece link
SIDES = 8
R_BEAD = 0.008
R_TINT = 1.7 * R_BEAD        # half-width of the heat tint band
R_PATH = 0.0018
HOT_TIME = 1.5               # last seconds of bead drawn hot (glowing)
PIECE = 15                   # points of bead per finished marker (3 s)
GRACE = 8.0                  # seconds between a marker service appearing and its use
CHUNK = 900                  # vertices per marker message
N_SPARKS = 28
R_SPARK = 0.0015
BEAD_COL = ((0.55, 0.53, 0.50, 1), None)                         # fresh weld metal
TINT_COL = ((0.66, 0.55, 0.38, 1), None)                         # straw/brown oxide
TINT_OUT_COL = ((0.50, 0.53, 0.66, 1), None)                     # blue oxide farther out
HOT_COL = ((1.0, 0.45, 0.1, 1), (1.0, 0.4, 0.05, 1))
PATH_COL = ((0.92, 0.92, 0.86, 1), None)
SPARK_COL = ((1.0, 0.8, 0.35, 1), (1.0, 0.75, 0.25, 1))
ID_PATH, ID_GLOW, ID_SPARK, ID_LIVE, ID_PIECE = 100, 200, 300, 400, 1000
PIECE_IDS = 16               # marker ids kept for each finished piece


def _color(c, msg, emissive=None):
    msg.ambient.r, msg.ambient.g, msg.ambient.b, msg.ambient.a = c
    msg.diffuse.r, msg.diffuse.g, msg.diffuse.b, msg.diffuse.a = c
    if emissive:
        msg.emissive.r, msg.emissive.g, msg.emissive.b, msg.emissive.a = emissive


def _frames(points, normals):
    """Tangent, outward normal and binormal at each point."""
    t = np.gradient(points, axis=0) if len(points) > 1 else np.zeros_like(points)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = normals - t * np.sum(normals * t, axis=1, keepdims=True)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return t, n, np.cross(t, n)


def _tube(points, normals, rb, rn, lift, sides=SIDES):
    """Triangle list of an elliptic tube: half-axes rb (binormal) and rn (normal), centre lifted along n."""
    if len(points) < 2:
        return np.zeros((0, 3))
    _, n, b = _frames(points, normals)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    c = points + n * lift
    rings = (c[:, None, :] + rb * np.cos(ang)[None, :, None] * b[:, None, :]
             + rn * np.sin(ang)[None, :, None] * n[:, None, :])          # (N, sides, 3)
    k1 = np.roll(np.arange(sides), -1)
    a, bb, cc, d = rings[:-1], rings[:-1][:, k1], rings[1:], rings[1:][:, k1]
    return np.stack([a, cc, bb, bb, cc, d], axis=2).reshape(-1, 3)


def _bead(points, normals):
    """Bead plus the heat tint band around it (list of (triangles, colour))."""
    return [(_tube(points, normals, R_BEAD, 0.55 * R_BEAD, 0.25 * R_BEAD), BEAD_COL),
            (_tube(points, normals, R_TINT, 0.12 * R_BEAD, 0.0005, 6), TINT_COL),
            (_tube(points, normals, 1.3 * R_TINT, 0.08 * R_BEAD, 0.0002, 6), TINT_OUT_COL)]


class Bead:
    def __init__(self, segments=None, parent=PARENT):
        """segments: list of (times, points, normals) of each seam in frame k; None = paper seam."""
        self.node = Node()
        # /marker is served by the Gazebo window, /sensors/marker by the camera sensors
        self.services = ['/marker', '/sensors/marker']
        self.draw_path = segments is not None      # the pipe of the paper has its chalk line already
        if segments is None:
            ts = np.arange(0.0, pl.T_TASK + 1e-9, 0.2)
            pk = np.array([pl.torch_on_workpiece(t)[:3, 3] for t in ts])
            nk = pk * np.array([1, 1, 0])                # radial direction on the pipe
            nk /= np.linalg.norm(nk, axis=1, keepdims=True)
            segments = [(ts, pk, nk)]
        # points in the frame of the workpiece link (m2) = frame k shifted by ZK
        Tk = pl.T_M2_K
        self.segments = [(np.asarray(ts), np.asarray(pk) @ Tk[:3, :3].T + Tk[:3, 3], np.asarray(nk) @ Tk[:3, :3].T)
                         for ts, pk, nk in segments]
        self.parent = parent
        self.rng = np.random.default_rng(0)
        self.active, self.checked = [], -1e9
        self.world, self.lights = None, 0
        self.refreshed = time.monotonic()
        self.seen = {}                             # marker service -> time it appeared
        self.reset()

    # ---------- transport ----------
    def _discover(self):
        now = time.monotonic()
        if now - self.checked > 2.0:              # look for the marker services every 2 s
            available = set(self.node.service_list())
            for s in self.services:
                if s not in available:
                    self.seen.pop(s, None)
                else:
                    self.seen.setdefault(s, now)
            # a new window needs some seconds to build the cell; markers attached to a link
            # it does not have yet are refused, so wait before using it
            new = [s for s in self.services if s in self.seen and now - self.seen[s] > GRACE]
            # a window or sensor appeared, or 10 s passed: send everything again (a window
            # still loading its models drops the markers attached to them)
            if set(new) - set(self.active) or now - self.refreshed > 10.0:
                self.reset()
                self.refreshed = now
            self.active = new
            worlds = [s for s in available if s.endswith('/light_config')]
            self.world = worlds[0][:-len('/light_config')] if worlds else None
            self.checked = now

    def _send(self, m):
        for srv in self.active:
            # one-way service: no reply comes, so do not wait for one
            self.node.request(srv, m, Marker, Empty, 1)

    def _marker(self, mid, mtype, color, emissive=None, attached=True):
        m = Marker()
        m.ns = 'weld'
        m.id = mid
        m.action = Marker.ADD_MODIFY
        m.type = mtype
        if attached:
            m.parent = self.parent
        _color(color, m.material, emissive)
        m.material.double_sided = True
        m.scale.x = m.scale.y = m.scale.z = 1.0
        m.pose.orientation.w = 1.0
        return m

    def _mesh(self, mid, tris, col, attached=True):
        """Sends a triangle list as markers mid, mid+1, ...; returns the next free id."""
        for k in range(0, max(len(tris), 1), CHUNK):
            m = self._marker(mid, Marker.TRIANGLE_LIST, *col, attached=attached)
            part = tris[k:k + CHUNK]
            if len(part) == 0:                     # empty: remove the marker
                m.action = Marker.DELETE_MARKER
            for v in part:
                q = m.point.add()
                q.x, q.y, q.z = v
            self._send(m)
            mid += 1
        return mid

    def _delete(self, mid):
        m = Marker()
        m.ns, m.id, m.action = 'weld', mid, Marker.DELETE_MARKER
        self._send(m)

    # ---------- state ----------
    def reset(self):
        self.sent_pieces = set()                   # (seam, piece) already drawn
        self.path_done = False
        self.live_ids = []

    def clear(self):
        m = Marker()
        m.ns = 'weld'
        m.action = Marker.DELETE_ALL
        self._send(m)
        self.reset()

    # ---------- arc light ----------
    def _light(self, k, pos, on):
        if self.world is None:
            return
        name = f'weld_arc_{k}'
        if k >= self.lights:                       # create it the first time
            sdf = (f'<sdf version="1.9"><light type="point" name="{name}"><cast_shadows>false</cast_shadows><visualize>false</visualize>'
                   '<diffuse>1 0.85 0.6 1</diffuse><specular>0.6 0.5 0.4 1</specular>'
                   '<attenuation><range>4</range><constant>0.2</constant><linear>0.5</linear>'
                   '<quadratic>0.8</quadratic></attenuation><intensity>0</intensity></light></sdf>')
            f = EntityFactory()
            f.sdf = sdf
            self.node.request(self.world + '/create', f, EntityFactory, Boolean, 1)
            self.lights = k + 1
        m = Light()
        m.name = name
        m.type = Light.POINT
        m.cast_shadows = False
        m.pose.position.x, m.pose.position.y, m.pose.position.z = pos
        m.diffuse.r, m.diffuse.g, m.diffuse.b, m.diffuse.a = 1.0, 0.85, 0.6, 1.0
        m.specular.r, m.specular.g, m.specular.b, m.specular.a = 0.6, 0.5, 0.4, 1.0
        m.range = 4.0
        m.attenuation_constant, m.attenuation_linear, m.attenuation_quadratic = 0.2, 0.5, 0.8
        m.intensity = float(self.rng.uniform(0.6, 1.2)) if on else 0.0
        self.node.request(self.world + '/light_config', m, Light, Boolean, 1)
        if on:
            q = Pose()
            q.name = name
            q.position.x, q.position.y, q.position.z = pos
            q.orientation.w = 1.0
            self.node.request(self.world + '/set_pose', q, Pose, Boolean, 1)

    # ---------- update ----------
    def update(self, tau, phi1, phi2):
        """tau: task time [s]; phi1, phi2: positioner angles now [rad]."""
        self._discover()
        if not self.active:
            return
        T = pl.T_E_M0 @ pl.positioner(phi1, phi2)  # world <- workpiece link
        R, p = T[:3, :3], T[:3, 3]
        if not self.path_done and self.draw_path:                     # seams still to weld (under the bead later)
            tris = np.vstack([_tube(pk, nk, R_PATH, R_PATH, R_PATH, 4) for _, pk, nk in self.segments])
            self._mesh(ID_PATH, tris, PATH_COL)
            self.path_done = True
        live, tips, mid = [], [], ID_PIECE
        for s, (ts, pk, nk) in enumerate(self.segments):
            n_pieces = int(np.ceil((len(ts) - 1) / PIECE))
            if tau <= ts[0]:
                mid += PIECE_IDS * n_pieces
                continue
            n = int(np.searchsorted(ts, tau, side='right'))
            P, N = pk[:n], nk[:n]
            if tau < ts[-1] and tau - ts[n - 1] > 1e-3:     # exact point under the torch
                w = (tau - ts[n - 1]) / (ts[n] - ts[n - 1])
                P = np.vstack([P, (1 - w) * pk[n - 1] + w * pk[n]])
                N = np.vstack([N, (1 - w) * nk[n - 1] + w * nk[n]])
            arc = tau < ts[-1]
            step = (ts[-1] - ts[0]) / max(len(ts) - 1, 1)
            cold = max(0, len(P) - 1 - int(HOT_TIME / step)) if arc else len(P) - 1
            done = cold // PIECE                   # finished pieces: drawn once, never again
            for i in range(n_pieces):
                if i < done and (s, i) not in self.sent_pieces:
                    a, b = i * PIECE, (i + 1) * PIECE + 1
                    m = mid + PIECE_IDS * i
                    for tris, col in _bead(P[a:b], N[a:b]):
                        m = self._mesh(m, tris, col)
                    self.sent_pieces.add((s, i))
            mid += PIECE_IDS * n_pieces
            a = done * PIECE
            if a < cold:
                live += _bead(P[a:cold + 1], N[a:cold + 1])
            if arc:
                live.append((_tube(P[cold:], N[cold:], R_BEAD, 0.6 * R_BEAD, 0.25 * R_BEAD), HOT_COL))
                tips.append((P[-1] + N[-1] * 0.004) @ R.T + p)
        ids = []
        lid = ID_LIVE
        for tris, col in live:                     # piece of bead near the torch, sent again each time
            start = lid
            lid = self._mesh(lid, tris, col)
            ids += list(range(start, lid))
        for i in set(self.live_ids) - set(ids):
            self._delete(i)
        self.live_ids = ids
        self._arc(tips)

    def _arc(self, tips):
        for k in range(4):                         # arc glow at the torch tips (world frame)
            if k < len(tips):
                m = self._marker(ID_GLOW + k, Marker.SPHERE, (1.0, 0.95, 0.8, 0.95), (1.0, 0.95, 0.75, 1),
                                 attached=False)
                m.pose.position.x, m.pose.position.y, m.pose.position.z = tips[k]
                s = self.rng.uniform(0.014, 0.026)
                m.scale.x = m.scale.y = m.scale.z = s
                self._send(m)
                self._sparks(k, tips[k])
            else:
                self._delete(ID_GLOW + k)
                self._delete(ID_SPARK + k)
            if k < 2:
                self._light(k, tips[k] if k < len(tips) else (0, 0, -5), k < len(tips))

    def _sparks(self, k, tip):
        """Bright streaks flying from the arc (thin triangular prisms), new ones at every update."""
        d = self.rng.normal(size=(N_SPARKS, 3))
        d[:, 2] = np.abs(d[:, 2]) + 0.4                 # mostly upwards
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        r0 = self.rng.uniform(0.01, 0.16, (N_SPARKS, 1))
        ln = self.rng.uniform(0.02, 0.06, (N_SPARKS, 1))
        a = tip + d * r0
        b = a + d * ln - np.array([0, 0, 0.8]) * (r0 + ln) ** 2    # a little gravity
        u = b - a
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        e1 = np.cross(u, [0.31, 0.52, 0.79])
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(u, e1)
        ang = 2 * np.pi * np.arange(3) / 3
        off = R_SPARK * (np.cos(ang)[None, :, None] * e1[:, None] + np.sin(ang)[None, :, None] * e2[:, None])
        ra, rb = a[:, None] + off, b[:, None] + 0.4 * off              # tapered streak
        j = [1, 2, 0]
        tris = np.stack([ra, rb, ra[:, j], ra[:, j], rb, rb[:, j]], axis=2).reshape(-1, 3)
        m = self._marker(ID_SPARK + k, Marker.TRIANGLE_LIST, *SPARK_COL, attached=False)
        for v in tris:
            q = m.point.add()
            q.x, q.y, q.z = v
        self._send(m)
