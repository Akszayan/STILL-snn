from setuptools import find_packages, setup

package_name = 'still_predictor_bridge'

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
    description='Thin rclpy bridge publishing Nav2 risk costmap and speed limit from ML worker.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'risk_bridge = still_predictor_bridge.risk_bridge:main',
        ],
    },
)
