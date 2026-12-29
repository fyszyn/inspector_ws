import os
from pathlib import Path

from setuptools import find_packages, setup

package_name = 'inspector_description'
package_root = Path(__file__).resolve().parent
os.chdir(package_root)
share_directory = Path('share') / package_name
data_files = [
    ('share/ament_index/resource_index/packages',
        ['resource/' + package_name]),
    (str(share_directory), ['package.xml']),
]
for asset_directory in ('models', 'urdf', 'rviz'):
    for asset_path in (package_root / asset_directory).rglob('*'):
        if asset_path.is_file():
            relative_path = asset_path.relative_to(package_root)
            data_files.append(
                (str(share_directory / relative_path.parent), [str(relative_path)])
            )

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fayis',
    maintainer_email='fayiszain@gmail.com',
    description='Robot model and visualization assets for Space Inspector.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        ],
    },
)
