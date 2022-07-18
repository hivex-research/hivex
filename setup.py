from setuptools import setup

setup(
    name="hivex",
    version="1.0",
    license="Apache 2.0",
    license_files=["LICENSE"],
    url="https://github.com/philippds/HiveX",
    download_url="https://github.com/philippds/HiveX",
    author="Philipp D Siedler",
    author_email="p.d.siedler@gmail.com",
    description=(
        "Real-World Multi-Agent Reinforcement Learning problems, potentially yielding a high positive impact on society when solved."
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    keywords="multi-agent reinforcement-learning python machine-learning",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS :: MacOS X",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    packages=["hivex"],
    package_data={
        "hivex": [],
    },
    python_requires=">=3.10",
    install_requires=[
        "black",
        "typer",
        "mlagents_envs==0.28.0",
        "mlagents==0.28.0",
        "protobuf==3.20.0",
        "tqdm",
        "gym==0.21",
    ],
    extras_require={
        "stable-baselines3": "stable-baselines3==1.5.0",
        "rllib": "ray",
        "pettingzoo": "pettingzoo==1.18.1",
        "dm-env": "dm-env"
    },
)
