from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv("BOKEH_HOME", ROOT / ".runtime")).resolve()
LENSES = Path(os.getenv("BOKEH_LENSES", HOME / "lens-bench")).resolve()
WEIGHTS = Path(os.getenv("BOKEH_SHARP_WEIGHTS", HOME / "sharp.pt"))
SHARP_SHA = "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d"
DEFAULT_LENS = "leica-apo-summicron-m-35mm-f2-asph"
ADC = Path(os.getenv("BOKEH_ADC", r"C:\Program Files\Adobe\Adobe DNG Converter\Adobe DNG Converter.exe"))
NODE = os.getenv("BOKEH_NODE", "node")
JTL = Path(os.getenv("BOKEH_JTL", HOME / "jtl")).resolve()
JTL_DEPS = os.getenv("BOKEH_JTL_DEPS")
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
