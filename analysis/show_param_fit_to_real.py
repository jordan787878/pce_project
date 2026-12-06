import pyvista as pv
import numpy as np
import trimesh as trm
from tqdm import tqdm
from PIL import Image
import imageio_ffmpeg

import subprocess
import json

from src.shape_model import body_mesh
from src.mesh_load import load_file

# plotting function
def compare(real, params, anim: str = None, duration: float = 8, fps: int = 50, zoom = 1.4):
    max_elev = 60

    model = pv.wrap(params)
    real = real.compute_implicit_distance(model)
    real['distance'] = real['implicit_distance']
    clim = [real['distance'].min(), real['distance'].max()]

    # mesh panels top, thin panel at bottom for cross figure colorbar
    pl = pv.Plotter(shape=(2, 2), row_weights=[6, 1], groups=[(1, np.s_[:])],
                    border=False, off_screen=anim is not None,
                    window_size=(1200, 650))

    pl.subplot(0, 0)
    # actor = pl.add_mesh(real, scalars='distance
    actor = pl.add_mesh(real, scalars='distance', cmap='managua_r', smooth_shading=True,
                            clim=clim, show_scalar_bar=False)

    guh = pv.to_trimesh(real, triangulate=True)
    distances = np.linalg.norm(guh.vertices - guh.center_mass, axis=1)
    max_radius = distances.max()
    sphere = trm.creation.icosphere(subdivisions=3, radius=max_radius)
    sphere.apply_translation(guh.center_mass)
    pl.add_mesh(pv.wrap(sphere), opacity = 0.5, color = 'blue')

    pl.subplot(0, 1)
    pl.add_mesh(model, color='lightgray', smooth_shading=True)

    pl.subplot(1, 0)
    pl.add_scalar_bar(mapper=actor.mapper, title='distance from fit [m]', vertical=False,
                      position_x=0.1, position_y=0.25, width=0.8, height=0.5,
                      n_labels=5, fmt='%.3f')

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
    real_mesh = pv.wrap(load_file(real_path, real_scale))
    with open(fit_path, 'r', encoding = 'utf-8') as f:
        fit = json.load(f)

    fit_mesh = body_mesh(b_A = fit['y1'], c_A = fit['y2'], a_B = fit['y3'], 
                         b_B = fit['y4'], c_B = fit['y5'], theta = fit['y6'], 
                         phi = fit['y7'], s = fit['y8'], k = fit['y9'], 
                         tau = fit['y10'], eps1 = fit['y11'])
    fit_mesh.apply_scale(fit_scale)

    return real_mesh, fit_mesh

# region Bodies
## Vesta
vesta_real   = pv.wrap(load_file('data/project/meshes/real/vesta.obj', 1))
vesta_params = body_mesh(b_A = 278.6 / 286.3, c_A = 223.2 / 286.3,
                         a_B = 0.5, b_B = 0.5, c_B = 0.5,
                         theta = 0.0, phi = 0.0, s = 0.0, k = 0.0, 
                         tau = 0.0, eps1 = 1.0)
vesta_params.apply_scale(286.3)   # vesta semimajor axis km

## Bennu
bennu_real, bennu_params = load_fit('data/project/meshes/real/bennu.obj', 1e3,
                                    'data/project/meshes/real/bennu_params_fit.json', 
                                    564.73/2) # half largest axis

## Itokawa
itok_real   = pv.wrap(load_file('data/project/meshes/real/itokawa.obj', 1e3))
itok_params = body_mesh(b_A = 0.6013, c_A = 0.4641,
                        a_B = 0.5309, b_B = 0.4438, c_B = 0.3136,
                        theta = -0.054, phi = 0.1279,
                        s = 0.8054, k = 0.3573,
                        tau = 0.8327, eps1 = 1.0)
itok_params.apply_scale(233.7409)                       # lobe A semi-major axis, m
itok_params.apply_translation(-itok_params.center_mass) # center on center of mass
itok_params.apply_transform(trm.transformations.rotation_matrix(-0.1143, [0, 0, 1]))

# itok_comp = compare(itok_real, itok_params)
# itok_comp.show()

## 67P
# chury_real    = pv.wrap(load_file('data/project/meshes/real/cg_mspcd_shap2_001m_cart.obj', 1e3))
# chury_params  = body_mesh(b_A = 1.63 / 4.10, c_A = 3.52 / 4.10,                   # big lobe: thin axis along y
#                         a_B = 2.50 / 4.10, b_B = 1.64 / 4.10, c_B = 2.14 / 4.10, # small lobe: thin axis along y
#                         theta = 0.0, phi = np.radians(75),                   # stacked along y, slightly toward +x
#                         s = 0.9, k = 0.4,                                        # neck between the flat faces
#                         tau = 0.0, eps1 = 1.0)
# chury_params.apply_scale(4100 / 2)   # big-lobe semi-major axis m

## Arrokoth
arro_tri = load_file('data/project/meshes/real/arrokoth.obj', 1e3)
arro_tri.apply_translation(-arro_tri.center_mass)
arro_real = pv.wrap(arro_tri)

arro_params = body_mesh(b_A = 19.9 / 20.6, c_A = 9.4 / 20.6,
                        a_B = 15.4 / 20.6, b_B = 13.8 / 20.6, c_B = 9.8 / 20.6,
                        theta = 0.0, phi = np.pi,
                        s = 0.95, k = 0.15,
                        tau = 0.0, eps1 = 1.0,
                        scale = 20600 / 2)    # Wenu semi-major axis [m]

arro_comp = compare(arro_real, arro_params)
arro_comp.show()

# endregion

# region Plotting
# vesta_comp = compare(vesta_real, vesta_params, 
#                      anim = 'results/parameter_fits/vesta_fit_orbit.gif')
# vesta_comp = compare(vesta_real, vesta_params)
# vesta_comp.show()
# vesta_comp.save_graphic('results/parameter_fits/vesta_fit.pdf')

# bennu_comp = compare(bennu_real, benn_params, 
#                      anim = 'results/parameter_fits/bennu_fit_orbit.gif')
# bennu_comp = compare(bennu_real, bennu_params)
# bennu_comp.show()

# itok_comp = compare(itok_real, itok_params, 
#                      anim = 'results/parameter_fits/itok_fit_orbit.gif',
#                      zoom = 1.2)


# chury_comp = compare(chury_real, chury_params,
#                      anim = 'results/parameter_fits/chury_fit_orbit.gif')
# chury_comp = compare(chury_real, chury_params)
# chury_comp.show()

# arro_comp = compare(arro_real, arro_params,
#                     anim = 'results/parameter_fits/arro_fit_orbit.gif',
#                     zoom = 1.35)










