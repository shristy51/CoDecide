"""Build the cd_extractor C extension against the vendored, patched FFmpeg.

Run through ffmpeg/build.sh, which builds FFmpeg first.
"""
import os

import numpy as np
from setuptools import Extension, setup

HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG_ROOT = os.path.abspath(os.environ.get("FFMPEG_ROOT", os.path.join(HERE, "FFmpeg")))

lib_dirs = [os.path.join(FFMPEG_ROOT, d) for d in
            ("libavcodec", "libavformat", "libavutil", "libswscale", "libswresample")]

cdcap = Extension(
    "cd_extractor.cdcap",
    sources=["cd_extractor/cd_cap.cpp", "cd_extractor/py_cd_cap.cpp"],
    include_dirs=[FFMPEG_ROOT, np.get_include()],
    library_dirs=lib_dirs,
    libraries=["avcodec", "avformat", "avutil", "swscale"],
    extra_compile_args=["-std=c++11", "-O2"],
    extra_link_args=["-fPIC", "-Wl,-Bsymbolic"] + [f"-Wl,-rpath,{d}" for d in lib_dirs],
)

setup(
    name="cd-extractor",
    version="1.0.0",
    description="H.264 compressed-domain feature extractor and selective decoder (CoDecide)",
    packages=["cd_extractor"],
    ext_modules=[cdcap],
    python_requires=">=3.9",
    install_requires=["numpy"],
)
