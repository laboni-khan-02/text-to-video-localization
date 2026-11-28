"""Generate Phase 2 candidates without ground-truth windows."""

from _common import parser, settings
from t2v.retrieval import prepare_candidates


if __name__ == '__main__':
    args = parser(__doc__, split=True).parse_args()
    prepare_candidates(settings(args.config), args.split)
