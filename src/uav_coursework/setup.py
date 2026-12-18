from glob import glob
from setuptools import find_packages, setup

package_name = 'uav_coursework'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Vladyslav Levonovyy',
    maintainer_email='TODO',
    description='Autonomous UAV coursework system, variant 35',
    license='TODO',
    entry_points={
        'console_scripts': [
            'readiness_node = uav_coursework.nodes.readiness_node:main',
            'mission_node = uav_coursework.nodes.mission_node:main',
        ],
    },
)
