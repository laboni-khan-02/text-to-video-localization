"""Locate this copied repository and read its single configuration file."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from t2v.runtime import settings


def parser(description, split=False):
    result = argparse.ArgumentParser(description=description)
    result.add_argument('--config', default=str(ROOT / 'config.json'))
    if split:
        result.add_argument('--split', choices=('train', 'validation', 'test'), default='validation')
    return result
