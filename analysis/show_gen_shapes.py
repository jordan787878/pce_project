import pyvista as pv
import numpy as np
import trimesh as trm
from tqdm import tqdm
from PIL import Image
import imageio_ffmpeg

import subprocess
import json
from pathlib import Path
import random

from src.shape_model import body_mesh
from src.mesh_load import load_file



duration, fps, zoom = 8, 50, 1.4

folder = Path('data/project/meshes/generated')
n, seed = 25, 23

anim_path = f'analysis/animations/gen_mesh_{n}_samples_seed_{n}.gif'

# Find all .jpg files (change to "*.csv", "*.txt", etc.)
files = [f for f in folder.glob('*.ply') if f.is_file()]

random.seed(seed)
random_files = random.sample(files, k=min(n, len(files)))

f = random_files[2]
loaded = trm.load(f, process=False)
mesh = trm.Trimesh(vertices=loaded.vertices, faces=loaded.faces, process=False)


max_elev = 60

model = pv.wrap(mesh)
# real = real.compute_implicit_distance(model)
# real['distance'] = real['implicit_distance']
# clim = [real['distance'].min(), real['distance'].max()]

# mesh panels top, thin panel at bottom for cross figure colorbar
# pl = pv.Plotter(shape=(2, 2), row_weights=[6, 1], groups=[(1, np.s_[:])],
#                 border=False, off_screen=True)
pl = pv.Plotter(off_screen=True)
pl.add_mesh(model, color='lightgray', smooth_shading=True)


pl.reset_camera()
pl.camera.zoom(zoom)

n_frames = int(duration * fps)
pl.enable_anti_aliasing('ssaa')
cam = pl.camera
focal = np.array(cam.focal_point)
pos0 = np.array(cam.position)
r = np.linalg.norm(pos0 - focal)

d0 = (pos0 - focal) / r
up = np.array(cam.up)
up = up - np.dot(up, d0) * d0
up /= np.linalg.norm(up)
side = np.cross(up, d0)
el_max = np.radians(max_elev)

# NOTE also add the trajectory?

frames = []
for i in tqdm(range(n_frames), desc='Rendering gif', unit='frame'):
    t = i / n_frames
    az = 4 * np.pi * t
    el = el_max * np.sin(2 * np.pi * t)
    d = np.cos(el) * (np.cos(az) * d0 + np.sin(az) * side) + np.sin(el) * up
    cam.position = focal + r * d
    cam.focal_point = focal
    cam.up = up
    pl.render()                                   # redraw with the new camera
    frames.append(pl.screenshot(return_img=True))
pl.close()

h, w, _ = frames[0].shape
cmd = [
    imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
    '-filter_complex',
    'split[a][b];'
    '[a]palettegen=stats_mode=full[p];'
    '[b][p]paletteuse=dither=bayer:bayer_scale=3',
    '-loop', '0', anim_path,
]
subprocess.run(cmd, input=b''.join(np.ascontiguousarray(f).tobytes() for f in frames),
                check=True)


