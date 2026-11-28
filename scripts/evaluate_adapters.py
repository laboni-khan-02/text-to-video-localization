"""Evaluate frozen CLIP and trained adapters."""

from _common import parser, settings
from t2v.alignment import evaluate_adapter


if __name__ == '__main__':
    args = parser(__doc__, split=True).parse_args()
    evaluate_adapter(settings(args.config), args.split)
