"""Evaluate final temporal mAP and recall on a full split."""

from _common import parser, settings
from t2v.workflow import evaluate


if __name__ == '__main__':
    cli = parser(__doc__, split=True)
    cli.add_argument('--checkpoint', help='Optional replacement localizer checkpoint')
    args = cli.parse_args()
    evaluate(settings(args.config), args.split, args.checkpoint)
