from setuptools import setup, Extension
import numpy as np
from Cython.Build import cythonize

extensions = [
    Extension(
        'datamap2d',
        ['ccad_2d/datamap2d.pyx'],
        include_dirs=[np.get_include()],
        extra_compile_args=['-O3'],
    )
]

setup(
    name='crowdnav',
    version='0.0.1',
    packages=[
        'crowd_nav',
        'crowd_nav.configs',
        'crowd_sim',
        'crowd_sim.envs',
        'crowd_sim.policy',
        'crowd_sim.utils',
        'crowd_sim.env_manager',
        'crowd_sim.env_manager.base_managers',
        'drl_utils',
        'drl_utils.demon_utils',
        'drl_utils.env_utils',
        'drl_utils.algorithms',
        'model_weight',
        'ccad_2d',
    ],
    # py_modules=['ccad_2d/map2d', 'ccad_2d/pose2d', 'ccad_2d/circular_index', 'ccad_2d/map2d_ros_tools'],
    ext_modules=cythonize(extensions, 
                          annotate=True,
                          compiler_directives={'language_level': '3'}),
    install_requires=[
        'gitpython',
        'pandas==2.0.3',
        'gym==0.23.1',
        'matplotlib',
        'numpy==1.23.4',
        'scipy',
        'gymnasium==0.29.0',
        'torch==2.2.2',
        'stable-baselines3==2.1.0',
        'sb3-contrib==2.1.0',
        'imitation==1.0.0',
        'torchvision==0.17.2',
        #'pyglet==1.5.11',
        'pygame==2.5.2',
        'seaborn==0.8.1',
        'tqdm==4.65.0',
        'tensorboardX==2.1',
        'protobuf==3.20',
        'numba==0.58.1',
        'omegaconf==2.3.0',
        'hydra-core==1.2.0',
        'pyastar2d',
        'shapely',
        'pillow==8.4.0'
    ],
    extras_require={
        'test': [
            'pylint',
            'pytest',
        ],
    },
    include_dirs=[np.get_include()]
)
