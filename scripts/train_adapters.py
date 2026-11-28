"""Train Phase 1 contrastive adapters."""

from _common import parser, settings
from t2v.alignment import train


if __name__ == '__main__':
    args = parser(__doc__, split=False).parse_args()
    train(settings(args.config))
