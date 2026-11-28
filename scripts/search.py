"""Run adapter, buckets, candidate generation and localization for a cached query."""

from _common import parser, settings
from t2v.workflow import search


if __name__ == '__main__':
    cli = parser(__doc__, split=True)
    cli.add_argument('--qid', type=int, help='Cached query ID; default is the first split query')
    cli.add_argument('--checkpoint', help='Optional replacement localizer checkpoint')
    args = cli.parse_args()
    search(settings(args.config), args.split, args.qid, args.checkpoint)
