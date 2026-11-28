"""Train the final Phase 3 temporal boundary model."""

from _common import parser, settings
from t2v.train import train


if __name__ == '__main__':
    args = parser(__doc__, split=False).parse_args()
    train(settings(args.config))
