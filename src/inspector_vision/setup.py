from setuptools import find_packages, setup

package_name = 'inspector_vision'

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
    description='Time-synced OpenCV + YOLO defect detection and 3D tf2 projection.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'detector_node = inspector_vision.detector_node:main',
        ],
    },
)
