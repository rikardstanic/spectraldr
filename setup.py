from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="spectraldr",
    version="0.0.1",
    description="Spectral dimensionality reduction methods",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Rikard Stanić",
    license="GPL-2.0-or-later",
    license_files=("LICENSE",),

    package_dir={"": "src"},

    packages=find_packages(where="src"),

    include_package_data=True,

    package_data={
        "spectraldr.mvulib": ["*.ctf"],
        },

    python_requires=">=3.9, <=3.11",

    install_requires=[
            "numpy>=1.20",
            "scipy>=1.6",
            "scikit-learn>=1.6"
        ],
    
    )
