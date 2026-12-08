import pyvista as pv
import numpy as np
import trimesh as trm
from tqdm import tqdm
from PIL import Image
import imageio_ffmpeg
import matplotlib
from matplotlib import font_manager

import subprocess
import json
from pathlib import Path

from src.shape_model import body_mesh
from src.mesh_load import load_file

# plotting function
def compare(real, params, anim: str = None, duration: float = 8, fps: int = 50, zoom = 1.4, km: bool = False, arro: bool = False):
    max_elev = 60
    if km:
        # only vesta in km
        title = 'Fit Error [km]'
    else:
        title = 'Fit Error [m]'

    model = pv.wrap(params)
    real = real.compute_implicit_distance(model)
    if arro:
        real['distance'] = real['implicit_distance']/1e3
    else:
        real['distance'] = real['implicit_distance']
    # clim = [real['distance'].min(), real['distance'].max()]
    m = np.abs(real['distance']).max()
    clim = [-m, m] 

    # mesh panels top, thin panel at bottom for cross figure colorbar
    pl = pv.Plotter(shape=(2, 2), row_weights=[6, 1], groups=[(1, np.s_[:])],
                    border=False, off_screen=anim is not None,
                    window_size=(1200, 650))

    pl.subplot(0, 0)
    # actor = pl.add_mesh(real, scalars='distance
    actor = pl.add_mesh(real, scalars='distance', cmap='roma_r', smooth_shading=True,
                            clim=clim, show_scalar_bar=False, ambient=0.3, diffuse=0.6, specular=0.0)

    # guh = pv.to_trimesh(real, triangulate=True)
    # distances = np.linalg.norm(guh.vertices - guh.center_mass, axis=1)
    # max_radius = distances.max()
    # sphere = trm.creation.icosphere(subdivisions=3, radius=max_radius)
    # sphere.apply_translation(guh.center_mass)
    # pl.add_mesh(pv.wrap(sphere), opacity = 0.5, color = 'blue')

    pl.subplot(0, 1)
    pl.add_mesh(model, color='lightgray', smooth_shading=True)

    pl.subplot(1, 0)
    cm = str(Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / 'cmr10.ttf')
    bar = pl.add_scalar_bar(mapper=actor.mapper, title=title, vertical=False,
                            position_x=0.1, position_y=0.25, width=0.8, height=0.5,
                            n_labels=5, fmt='%.2f')
    for tp in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
        tp.SetFontFamily(4)        # VTK_FONT_FILE
        tp.SetFontFile(cm)

    pl.link_views(views=[0, 1])
    pl.subplot(0, 0)
    pl.reset_camera()
    pl.camera.zoom(zoom)
    pl.subplot(0, 0)

    if anim is not None:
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
            '-loop', '0', anim,
        ]
        subprocess.run(cmd, input=b''.join(np.ascontiguousarray(f).tobytes() for f in frames),
                       check=True)
        return None

    return pl

def load_fit(real_path, real_scale, fit_path, fit_scale):
    # load real
    real_tri = load_file(real_path, real_scale)
    real_tri = real_tri.simplify_quadric_decimation(percent = 0.9)

    # apply mesh rotations depending on body
    name = Path(real_path).stem
    match name:
        case 'arrokoth':
            pass
        case 'bennu':
            pass
        case 'itokawa':
            real_tri.apply_transform(trm.transformations.rotation_matrix(np.pi, [0, 1, 0]))
        case 'chury':
            real_tri.apply_transform(trm.transformations.rotation_matrix(-np.pi/2, [0, 1, 0]))
            real_tri.apply_transform(trm.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            real_tri.apply_transform(trm.transformations.rotation_matrix(np.pi/2, [1, 1, 0]))
            real_tri.apply_transform(trm.transformations.rotation_matrix(-np.pi/2, [0, 1, 0]))
            real_tri.apply_transform(trm.transformations.rotation_matrix(-np.pi/2, [0, 0, 1]))
        case 'vesta':
            pass

    # center mesh
    # real_mesh = pv.wrap(real_tri.apply_translation(-real_tri.center_mass))
    real_mesh = pv.wrap(real_tri)

    # build parameterized mesh from config file
    with open(fit_path, 'r', encoding = 'utf-8') as f:
        fit = json.load(f)

    b_A = fit['y1']
    c_A = fit['y2'] * b_A
    a_B = fit['y3']
    b_B = fit['y4'] * a_B
    c_B = fit['y5'] * b_B

    fit_mesh = body_mesh(b_A=b_A, c_A=c_A, a_B=a_B, b_B=b_B, c_B=c_B,
                         theta=np.radians(fit['y6']),
                         phi=np.radians(fit['y7'] + 180.0),   # +180 to match the real mesh's frame
                         s=fit['y8'], k=fit['y10'],
                         tau=np.radians(fit['y9']), eps1=fit['y11'])
    fit_mesh.apply_scale(fit_scale)

    return real_mesh, fit_mesh

# region Bodies
## Vesta
vesta_real, vesta_params = load_fit('data/project/meshes/real/vesta.obj', 1,
                                    'data/project/meshes/real/vesta_params_fit.json',
                                    286.3)
# vesta_comp = compare(vesta_real, vesta_params,
#                       anim = 'results/parameter_fits/vesta_fit_orbit.gif',
#                       km = True)

vesta_comp = compare(vesta_real, vesta_params)
vesta_comp.show()
vesta_comp.screenshot('results/parameter_fits/vesta_fit_compare.png')

## Bennu
# bennu_real, bennu_params = load_fit('data/project/meshes/real/bennu.obj', 1e3,
#                                     'data/project/meshes/real/bennu_params_fit.json', 
#                                     564.73/2) # half largest axis

# bennu_comp = compare(bennu_real, bennu_params, 
#                      anim = 'results/parameter_fits/bennu_fit_orbit.gif')

# bennu_comp = compare(bennu_real, bennu_params)
# bennu_comp.show()
# bennu_comp.screenshot('results/parameter_fits/bennu_fit_compare.png')

## Itokawa
# itok_real, itok_params = load_fit('data/project/meshes/real/itokawa.obj', 1e3,
#                                   'data/project/meshes/real/itokawa_params_fit.json',
#                                   233.7409)

# itok_comp = compare(itok_real, itok_params, 
#                      anim = 'results/parameter_fits/itok_fit_orbit.gif',
#                      zoom = 1.2)

# itok_comp = compare(itok_real, itok_params)
# itok_comp.show()
# itok_comp.screenshot('results/parameter_fits/itokawa_fit_compare.png')

## 67P
# chury_real, chury_params = load_fit('data/project/meshes/real/chury.obj', 1e3,
#                                     'data/project/meshes/real/chury_params_fit.json',
#                                     2050)
# chury_comp = compare(chury_real, chury_params,
#                      anim = 'results/parameter_fits/chury_fit_orbit.gif',
#                      zoom = 1.15)

# chury_comp = compare(chury_real, chury_params)
# chury_comp.show()
# chury_comp.screenshot('results/parameter_fits/chury_fit_compare.png')

## Arrokoth
# arro_real, arro_params = load_fit('data/project/meshes/real/arrokoth.obj', 1e3,
#                                   'data/project/meshes/real/arrokoth_params_fit.json',
#                                   20600 / 2)

# arro_comp = compare(arro_real, arro_params,
#                     anim = 'results/parameter_fits/arro_fit_orbit.gif',
#                     zoom = 1.0, arro = True, km = True)
# arro_comp = compare(arro_real, arro_params)
# arro_comp.camera.zoom(0.9)
# arro_comp.show()
# arro_comp.screenshot('results/parameter_fits/arro_fit_compare.png')
# arro_comp.show()














