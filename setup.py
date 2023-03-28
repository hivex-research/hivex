from importlib import util
from pathlib import Path
from setuptools import setup, find_packages


reqs_dir = Path("./requirements")

requirements_base = (reqs_dir / "base.txt").read_text().splitlines()
requirements_stable_baselines3 = (
    (reqs_dir / "stable_baselines3.txt").read_text().splitlines()
)
requirements_pettingzoo = (reqs_dir / "pettingzoo.txt").read_text().splitlines()
requirements_dm_env = (reqs_dir / "dm_env.txt").read_text().splitlines()
requirements_dev = (reqs_dir / "dev.txt").read_text().splitlines()
requirements_rllib = (reqs_dir / "rllib.txt").read_text().splitlines()
requirements_full = (reqs_dir / "full.txt").read_text().splitlines()

print(len(requirements_base))
print(len(requirements_stable_baselines3))
print(len(requirements_pettingzoo))
print(len(requirements_dm_env))
print(len(requirements_rllib))
print(len(requirements_full))

def check_requirements_list(req_list):
    for req in req_list:
        if isinstance(req, str) == False:
            print(f"we have a problem with req: {req}")

check_requirements_list(requirements_base)
check_requirements_list(requirements_stable_baselines3)
check_requirements_list(requirements_pettingzoo)
check_requirements_list(requirements_dm_env)
check_requirements_list(requirements_rllib)
check_requirements_list(requirements_full)

def get_version():
    spec = util.spec_from_file_location("_metadata", "hivex/_metadata.py")
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.__version__


setup(
    name="hivex",
    version=get_version(),
    license="Apache 2.0",
    license_files=["LICENSE"],
    url="https://github.com/philippds/hivex",
    download_url="https://github.com/philippds/hivex",
    author="Philipp D Siedler",
    author_email="p.d.siedler@gmail.com",
    description=(
        "Real-World Multi-Agent Reinforcement Learning problems, "
        + "potentially yielding a high positive impact on society when solved."
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="multi-agent reinforcement-learning python machine-learning",
    packages=find_packages(exclude=["examples"]),
    python_requires=">=3.8",
    install_requires=requirements_base,
    extras_require={
        "stable_baselines3": requirements_stable_baselines3,
        "pettingzoo": requirements_pettingzoo,
        "dm_env": requirements_dm_env,
        "rllib": requirements_rllib,
        "dev": requirements_dev,
        "full": requirements_full,
    }
)
