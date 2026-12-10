from glob import glob

from setuptools import find_packages
from setuptools import setup

package_name = 'motion_planning'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.*')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/config/calib', glob('config/calib/*.calib')),
        ('share/' + package_name + '/config', glob('config/*.toml')),
        ('share/' + package_name + '/jpegs', glob('jpegs/*')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Phillip',
    maintainer_email='phillipcrumm2027@u.northwestern.edu',
    description='MotionPlanner wrapper around move_group',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pick_node = motion_planning.pick_node:main',
            'stitch_node = motion_planning.stitch_node:main',
            'gui = motion_planning.gui:main',
            'platform_node = motion_planning.platform_node:main',
            'pattern_node = motion_planning.pattern_node:main',
            'cam_calib_node = motion_planning.cam_calib_node:main',
            'edge_extraction = motion_planning.edge_extraction:main',
        ],
    },
    extras_require={
        'test': ['pytest'],
    },
)
