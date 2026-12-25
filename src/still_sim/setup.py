from glob import glob
from setuptools import find_packages, setup

package_name = 'still_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
        ('share/' + package_name + '/maps', glob('maps/*')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akszayan',
    maintainer_email='akszayan@todo.todo',
    description='Configurable Gazebo Sim 8 worlds and deterministic obstacle controller for STILL.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'obstacle_controller = still_sim.obstacle_controller:main',
        ],
    },
)
