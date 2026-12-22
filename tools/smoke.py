"""Dependency and pinned data smoke check. Does not run SHARP inference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bokeh.config import HOME, DEFAULT_LENS
sys.path.insert(0, str(HOME/'ml-sharp'/'src'))
import torch
from bokeh.app import Editor
from bokeh.optics import catalog, trace
from sharp.models import create_predictor, PredictorParams


def main():
    items = catalog()
    if len(items) != 1009 or DEFAULT_LENS not in items:
        raise ValueError('Unexpected Lens Bench catalog')
    p = trace(samples=128)
    if not all(len(f['cloud']) > 0 for f in p['fields']):
        raise ValueError('Missing optical field')
    print('Lens Bench', len(items), 'prescriptions. Torch', torch.__version__,
          'CUDA available' if torch.cuda.is_available() else 'CPU')


if __name__ == '__main__':
    main()
