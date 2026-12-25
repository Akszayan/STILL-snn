from setuptools import find_packages, setup

package_name = 'still_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akszayan',
    maintainer_email='akszayan@todo.todo',
    description='Shared LiDAR/odom feature extraction and delayed self-supervised risk labeling.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'feature_node = still_perception.feature_node:main',
        ],
    },
)
