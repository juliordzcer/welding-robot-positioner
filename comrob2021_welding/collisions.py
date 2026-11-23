#!/usr/bin/env python3
"""Checks a trajectory file for collisions with the visual geometry of its URDF.

Each link is turned into a cloud of surface points (meshes, boxes, cylinders and
spheres) and the smallest distances between groups of links are computed:
robot 1 / robot 2, and each robot arm / positioner and workpiece.

    python3 scripts/check_collisions.py urdf/welding_cell_industrial_twin.urdf \
        config/industrial/trajectory_twin.csv
"""
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def origin(el):
    T = np.eye(4)
    o = el.find('origin') if el is not None else None
    if o is not None:
        T[:3, :3] = rpy(*map(float, o.get('rpy', '0 0 0').split()))
        T[:3, 3] = list(map(float, o.get('xyz', '0 0 0').split()))
    return T


def axis_rot(a, q):
    a = np.asarray(a) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    return T


def stl_points(path, step=0.012):
    with open(path, 'rb') as f:
        data = f.read()
    n = struct.unpack('<I', data[80:84])[0]
    tri = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    V = tri['v'].reshape(-1, 3, 3).astype(float)
    pts = [V.reshape(-1, 3), V.mean(1)]
    big = np.linalg.norm(V[:, 1] - V[:, 0], axis=1) + np.linalg.norm(V[:, 2] - V[:, 0], axis=1) > 2 * step
    for u, v in np.random.default_rng(0).random((6, 2)):
        if u + v > 1:
            u, v = 1 - u, 1 - v
        pts.append(V[big, 0] + u * (V[big, 1] - V[big, 0]) + v * (V[big, 2] - V[big, 0]))
    return np.vstack(pts)


def shape_points(g, step=0.012):
    if g.tag == 'box':
        sx, sy, sz = map(float, g.get('size').split())
        P = []
        for ax in range(3):
            dims = [sx, sy, sz]
            grid = [np.linspace(-d / 2, d / 2, max(2, int(d / step) + 1)) for d in dims]
            for side in (-1, 1):
                grid_a = list(grid)
                grid_a[ax] = np.array([side * dims[ax] / 2])
                P.append(np.stack(np.meshgrid(*grid_a, indexing='ij'), -1).reshape(-1, 3))
        return np.vstack(P)
    if g.tag == 'cylinder':
        r, L = float(g.get('radius')), float(g.get('length'))
        a = np.linspace(0, 2 * np.pi, max(8, int(2 * np.pi * r / step)), endpoint=False)
        z = np.linspace(-L / 2, L / 2, max(2, int(L / step) + 1))
        side = np.stack([np.repeat(r * np.cos(a)[None], len(z), 0), np.repeat(r * np.sin(a)[None], len(z), 0),
                         np.repeat(z[:, None], len(a), 1)], -1).reshape(-1, 3)
        rr = np.linspace(0, r, max(2, int(r / step) + 1))
        disc = np.stack([np.outer(rr, np.cos(a)), np.outer(rr, np.sin(a))], -1).reshape(-1, 2)
        caps = [np.c_[disc, np.full(len(disc), s * L / 2)] for s in (-1, 1)]
        return np.vstack([side] + caps)
    if g.tag == 'sphere':
        r = float(g.get('radius'))
        u = np.random.default_rng(0).normal(size=(200, 3))
        return r * u / np.linalg.norm(u, axis=1, keepdims=True)
    return np.zeros((0, 3))


def load(urdf):
    root = ET.parse(urdf).getroot()
    clouds = {}
    for link in root.findall('link'):
        P = []
        for v in link.findall('visual'):
            g = v.find('geometry')[0]
            if g.tag == 'mesh':
                fn = g.get('filename').replace('package://comrob2021_welding', PKG)
                pts = stl_points(fn)
            else:
                pts = shape_points(g)
            T = origin(v)
            P.append(pts @ T[:3, :3].T + T[:3, 3])
        if P:
            clouds[link.get('name')] = np.vstack(P)
    joints = []
    for j in root.findall('joint'):
        ax = j.find('axis')
        joints.append(dict(name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
                           child=j.find('child').get('link'), T=origin(j),
                           axis=list(map(float, ax.get('xyz').split())) if ax is not None else [0, 0, 1]))
    return clouds, joints


def poses(joints, q):
    T = {'world': np.eye(4)}
    pending = list(joints)
    while pending:
        rest = []
        for j in pending:
            if j['parent'] not in T:
                rest.append(j)
                continue
            M = T[j['parent']] @ j['T']
            if j['type'] != 'fixed':
                M = M @ axis_rot(j['axis'], q.get(j['name'], 0.0))
            T[j['child']] = M
        pending = rest
    return T


def groups(clouds):
    arm = ['link_1', 'link_2', 'link_3', 'link_4', 'link_5', 'link_6', 'torch']
    g = {'robot1': [n for n in arm if n in clouds],
         'robot2': ['r2_' + n for n in arm if 'r2_' + n in clouds],
         'cell': [n for n in clouds if n.startswith('positioner')]}
    # arm links only (no torch, which touches the part while welding)
    g['arm1'] = [n for n in g['robot1'] if n != 'torch']
    g['arm2'] = [n for n in g['robot2'] if n != 'r2_torch']
    return g


def main():
    urdf, csv = sys.argv[1], sys.argv[2]
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    clouds, joints = load(urdf)
    G = groups(clouds)
    with open(csv) as f:
        head = f.readline().strip().split(',')
    data = np.loadtxt(csv, delimiter=',', skiprows=1)
    pairs = [('robot1', 'robot2'), ('arm1', 'cell'), ('arm2', 'cell')]
    pairs = [p for p in pairs if G[p[0]] and G[p[1]]]
    worst = {p: (np.inf, None) for p in pairs}
    hits = {p: [] for p in pairs}
    for row in data[::every]:
        q = {'positioner_joint_1': row[head.index('phi1')], 'positioner_joint_2': row[head.index('phi2')]}
        q.update({c: row[i] for i, c in enumerate(head) if 'joint_' in c})
        T = poses(joints, q)
        world = {n: clouds[n] @ T[n][:3, :3].T + T[n][:3, 3] for n in clouds if n in T}
        for a, b in pairs:
            A = np.vstack([world[n] for n in G[a]])
            B = np.vstack([world[n] for n in G[b]])
            d = cKDTree(B).query(A, k=1, distance_upper_bound=1.0)[0].min()
            if d < worst[(a, b)][0]:
                worst[(a, b)] = (d, row[0])
            if d < 0.02:
                hits[(a, b)].append(row[0])
    bad = False
    for p in pairs:
        d, t = worst[p]
        h = hits[p]
        print(f'{p[0]:>7} / {p[1]:<7} min {1000 * d:6.1f} mm at t = {t:.2f} s;'
              f' below 20 mm: {len(h)} samples' + (f' ({h[0]:.1f} to {h[-1]:.1f} s)' if h else ''))
        bad |= bool(h)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
