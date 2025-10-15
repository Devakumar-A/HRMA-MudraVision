from setuptools import setup, find_packages

setup(
    name="hmra",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "opencv-python",
        "mediapipe",
        "numpy",
        "scikit-learn",
        "tensorflow"
    ],
)
