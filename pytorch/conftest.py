import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the tests import cnn.py and data.py
sys.path.insert(0, str(Path(__file__).resolve().parent))       # and model.py
