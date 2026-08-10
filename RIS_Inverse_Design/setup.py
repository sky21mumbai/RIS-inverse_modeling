from setuptools import setup, find_packages

setup(
    name="ris_inverse_design",
    version="0.1.0",
    description="A Fast Inverse Design Method for Reconfigurable Intelligent Metasurface Based on Generative Model",
    author="AI Research Engineer",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.2.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "tensorboard>=2.12.0",
        "h5py>=3.8.0",
        "seaborn>=0.12.0",
    ],
)
