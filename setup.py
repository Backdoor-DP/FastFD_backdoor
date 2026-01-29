"""Setup script for FastFD."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="fastfd",
    version="1.0.0",
    author="Ding Peng",
    author_email="dingpeng9921@163.com",
    description="Fast Feature Deviation-based Backdoor Detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/backdoor-DP/FastFD_backdoor",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    keywords="backdoor detection, deep learning, security, pytorch",
)
