from setuptools import find_packages, setup

package_name = 'inspector_sensors'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fayis',
    maintainer_email='fayiszain@gmail.com',
    description='Simulated sensor telemetry, colorizers, and health monitoring.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'thermal_colorizer = inspector_sensors.thermal_colorizer:main',
            'depth_colorizer = inspector_sensors.depth_colorizer:main',
            'range_node = inspector_sensors.range_node:main',
            'radiation_node = inspector_sensors.radiation_node:main',
            'comms_node = inspector_sensors.comms_node:main',
            'temp_probe_node = inspector_sensors.temp_probe_node:main',
            'health_monitor = inspector_sensors.health_monitor:main',
            'battery_node = inspector_sensors.battery_node:main',
        ],
    },
)
