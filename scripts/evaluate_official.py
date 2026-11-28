"""Score exported predictions with pinned official QVHighlights metric code."""

import hashlib
import importlib
import json
from pathlib import Path
import sys

from _common import parser, settings
from t2v.data import load_annotations
from t2v.prepare import COMMIT, download
from t2v.runtime import load_rows

HASHES = {'eval.py': '679e43d8f83ca08a682dbe2e4e3f4629ddc2e6911981bcd0c0e54cf1c0cfabca',
          'utils.py': '7cb2f9733ffb3fe22d0b4044ef7ba82679b85972a3e7e0ac88b3eee44904d637'}


if __name__ == '__main__':
    cli = parser(__doc__, split=True)
    cli.add_argument('--predictions', help='Exported predictions JSONL; default is the selected run output')
    args = cli.parse_args()
    config = settings(args.config)
    vendor = Path(config.annotation_root).parent / 'official' / COMMIT
    for name, expected in HASHES.items():
        path = vendor / 'standalone_eval' / name
        if not path.exists():
            download(f'https://raw.githubusercontent.com/jayleicn/moment_detr/{COMMIT}/standalone_eval/{name}', path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Official evaluator hash mismatch: {path}')
    sys.path.insert(0, str(vendor))
    official = importlib.import_module('standalone_eval.eval')
    default = Path(config.output_dir).parent / 'evaluation' / Path(config.checkpoint).parent.name / f'{args.split}.predictions.jsonl'
    predictions = Path(args.predictions) if args.predictions else default
    rows, submitted = load_rows(config, args.split), load_annotations(predictions)
    if len(submitted) != len(rows) or {r['qid'] for r in submitted} != {r['qid'] for r in rows}:
        raise ValueError('Predictions must cover every query exactly once.')
    result = official.eval_submission(submitted, rows, verbose=False)
    predictions.with_suffix('.official.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['brief'], indent=2))
