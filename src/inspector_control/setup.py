from setuptools import find_packages, setup

package_name = 'inspector_control'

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
    description='6-DOF PID, safety_gate priority mux, and world-frame wrench bridge.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pid_controller = inspector_control.pid_node:main',
            'pid_node = inspector_control.pid_node:main',
            'safety_gate = inspector_control.safety_gate:main',
            'wrench_bridge_node = inspector_control.wrench_bridge_node:main',
            'wrench_fallback = inspector_control.wrench_fallback:main',
            'odom_tf_broadcaster = inspector_control.odom_tf_broadcaster:main',
        ],
    },
)
