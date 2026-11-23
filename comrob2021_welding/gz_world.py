"""World file with the welding cell already inside it.

Gazebo's Contact system does not create the contact sensors of a model spawned
with ros_gz_sim create, so the launch files put the model into the world file.
"""
import os
import subprocess
import tempfile


def embed(world, urdf):
    sdf = subprocess.run(['gz', 'sdf', '-p', urdf], check=True, capture_output=True, text=True).stdout
    model = sdf[sdf.index('<model'):sdf.rindex('</model>') + len('</model>')]
    with open(world) as f:
        w = f.read()
    k = w.rindex('</world>')
    fd, path = tempfile.mkstemp(prefix='welding_cell_', suffix='.sdf')
    with os.fdopen(fd, 'w') as f:
        f.write(w[:k] + model + '\n' + w[k:])
    return path
