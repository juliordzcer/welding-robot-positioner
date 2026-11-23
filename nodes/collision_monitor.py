#!/usr/bin/env python3
"""Reports the contacts that Gazebo detects between the robots, the torches and the positioner.

Contacts before the task starts are ignored: the joints start at 0 in Gazebo and the
controllers sweep them to the first sample of the trajectory."""
import json

import rclpy
from rclpy.node import Node
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String


def short(name):
    # welding_cell::r2_link_6::r2_link_6_fixed_joint_lump__r2_torch_collision_3 -> r2_torch
    link, col = name.split('::')[1:3]
    return col.split('_fixed_joint_lump__')[1].rsplit('_collision', 1)[0] if '_lump__' in col else link


class CollisionMonitor(Node):
    def __init__(self):
        super().__init__('collision_monitor')
        self.last = {}                     # pair -> sim time of its last contact
        self.status = {'state': 'waiting', 't': 0.0}
        self.create_subscription(String, '/welding/status', self.on_status, 10)
        self.create_subscription(Contacts, '/welding/contacts', self.cb, 50)

    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def cb(self, msg):
        if self.status['state'] == 'waiting':
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        for c in msg.contacts:
            pair = tuple(sorted((short(c.collision1.name), short(c.collision2.name))))
            if t - self.last.get(pair, -1e9) > 1.0:        # new contact (not seen in the last second)
                self.get_logger().error(f'COLLISION at task time {self.status["t"]:.2f} s: {pair[0]} <-> {pair[1]}')
            self.last[pair] = t


def main():
    rclpy.init()
    node = CollisionMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    if node.last:
        node.get_logger().error(f'{len(node.last)} colliding pair(s): ' + ', '.join(' <-> '.join(p) for p in node.last))


if __name__ == '__main__':
    main()
