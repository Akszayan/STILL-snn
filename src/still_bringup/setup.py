from glob import glob
from setuptools import find_packages, setup

package_name = 'still_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akszayan',
    maintainer_email='akszayan@todo.todo',
    description='Unified Python launch files for STILL simulation and Nav2 MPPI experiments.',
    license='Apache-2.0',
)
