"""Build Android arm64 library and isolated worker with an installed NDK."""
import argparse
import os
from pathlib import Path
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ndk', type=Path, required=True, help='NDK root')
    ap.add_argument('--ort', type=Path, required=True, help='AAR directory containing headers and jni')
    ap.add_argument('--bundle', type=Path, required=True)
    args = ap.parse_args()
    bin_dirs = list((args.ndk/'toolchains'/'llvm'/'prebuilt').glob('*/bin'))
    if len(bin_dirs) != 1:
        ap.error('Expected a single LLVM toolchain for this host')
    suffix = '.exe' if os.name == 'nt' else ''
    compiler = bin_dirs[0]/('clang++' + suffix)
    strip = bin_dirs[0]/('llvm-strip' + suffix)
    args.bundle.mkdir(parents=True, exist_ok=True)
    lib = args.ort/'jni'/'arm64-v8a'
    source = Path(__file__).resolve().parent/'native'
    for tag in ['lens', 'worker']:
        dest = args.bundle/('libgfm'+tag+'.so')
        options = ['--target=aarch64-linux-android29', '-O3', '-march=armv8.2-a+fp16',
                   '-ffp-contract=fast', '-std=c++17', '-static-libstdc++',
                   '-Wl,-z,max-page-size=16384', '-Wl,--gc-sections',
                   '-fvisibility=hidden', '-ffunction-sections',
                   '-I', args.ort/'headers', source/(tag+'.cpp'), '-o', dest]
        if tag == 'lens':
            options += ['-shared', '-fPIC']
        else:
            # Keep the worker's API level and independent link settings in sync
            # with the isolated, on-device benchmark binary.
            options = ['--target=aarch64-linux-android30', '-march=armv8.2-a+fp16',
                       '-O3', '-std=c++17', '-static-libstdc++', '-Wl,-z,max-page-size=16384',
                       '-fPIE', '-pie', '-I', args.ort/'headers', source/'worker.cpp',
                       '-L'+str(lib), '-lonnxruntime', '-llog', '-ldl', '-s', '-o', dest]
        subprocess.run([compiler, *options], check=True)
        if tag == 'lens':
            subprocess.run([strip, dest], check=True)
        print(dest)


if __name__ == '__main__':
    main()
