"""Evaluate Phase 2 neighbor and candidate recall."""

from _common import parser, settings
from t2v.retrieval import evaluate_retrieval


if __name__ == '__main__':
    args = parser(__doc__, split=True).parse_args()
    evaluate_retrieval(settings(args.config), args.split)
