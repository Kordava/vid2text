"""Declare the Vid2Text package and its command-line entry point."""

from pathlib import Path

from setuptools import find_packages, setup

project_dir = Path(__file__).resolve().parent
requirements = [
    line.strip()
    for line in (project_dir / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

setup(
    name="vid2text",
    version="0.1.0",
    author="Vid2Text Team",
    description="Transcribe local videos into plain text and SRT subtitles with Whisper.",
    long_description=(project_dir / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=("tests", "tests.*")),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={"console_scripts": ["vid2text=vid2text.cli:app"]},
)
