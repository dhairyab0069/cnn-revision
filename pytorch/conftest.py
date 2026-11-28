import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                  # data.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "numpy_cnn"))    # cnn.py
sys.path.insert(0, str(Path(__file__).resolve().parent))       # and model.py
