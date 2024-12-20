from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#") and not line.startswith("-")
    ]

setup(
    name="audiobench-multi",
    version="0.2.0",
    author="Sichen Ye",
    description="A unified benchmark suite for evaluating speech and audio language models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/seycheles/audiobench-multi",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[r for r in requirements if "pytest" not in r and "whisper" not in r],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"],
        "whisper": ["openai-whisper>=20231117"],
    },
    entry_points={
        "console_scripts": [
            "audiobench=scripts.run_eval:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
