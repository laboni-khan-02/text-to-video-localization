"""Index every available visual row in a split."""

from _common import parser, settings
from t2v.retrieval import build_index


if __name__ == '__main__':
    args = parser(__doc__, split=True).parse_args()
    build_index(settings(args.config), args.split)
