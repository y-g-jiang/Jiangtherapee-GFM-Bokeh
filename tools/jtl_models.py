"""Provision the five model files the linear-input JTL adapter uses."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile


PACKAGE = 'Jiangtherapee-to-Leica-1.3.4-Windows-x64-Portable.zip'
URL = 'https://github.com/y-g-jiang/Jiangtherapee-To-Leica/releases/download/v1.3.4/' + PACKAGE
SHA = '1471b60b151358862a59f74e3c570e5f25485e99371271880cb6a94b52a8eaef'
PREFIX = 'JTL-1.3.4/_internal/assets/vivid/'


def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda:src.read(1<<20),b''):
            sha.update(block)
    return sha.hexdigest()


def prepare(folder,archive=None):
    manifest=json.loads((folder/'model.json').read_bytes())
    files={name:manifest['models'][name] for name in ('paired.bin','tile.onnx')}
    files.update(manifest['metering'])
    files.update(manifest['edge_sampling'])
    if set(files)!={'paired.bin','tile.onnx','atlas.onnx','landscape_control.onnx','portrait_control.onnx'}:
        raise ValueError('Unexpected JTL model manifest')
    needed=[name for name,sha in files.items()
            if not (folder/name).is_file() or digest(folder/name)!=sha]
    if not needed:
        print('JTL 1.3.4 models verified')
        return
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage=Path(tmp)
        if archive is None:
            print('Downloading JTL 1.3.4 model archive',flush=True)
            archive=stage/PACKAGE
            with urlopen(URL,timeout=90) as src,archive.open('wb') as dst:
                shutil.copyfileobj(src,dst,1<<20)
        if digest(archive)!=SHA:
            raise ValueError('JTL portable archive digest mismatch')
        with zipfile.ZipFile(archive) as z:
            for name in needed:
                with z.open(PREFIX+name) as src,(stage/name).open('wb') as dst:
                    shutil.copyfileobj(src,dst,1<<20)
                if digest(stage/name)!=files[name]:
                    raise ValueError('JTL model digest mismatch: '+name)
        for name in needed:
            (stage/name).replace(folder/name)
    print('JTL 1.3.4 models installed and verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    prepare(args.folder,args.archive)
