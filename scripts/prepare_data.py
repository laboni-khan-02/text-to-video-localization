"""Download/extract released features, or copy the existing prepared data."""

from _common import parser, settings
from t2v.prepare import prepare_data


if __name__ == '__main__':
    cli = parser(__doc__)
    cli.add_argument('--splits', nargs='+', choices=('train', 'validation', 'test'), default=['train', 'validation'])
    sources = cli.add_mutually_exclusive_group()
    sources.add_argument('--archive', help='Local released QVHighlight feature ZIP')
    sources.add_argument('--feature-source', help='Existing feature directory containing clip/ and clip_text/')
    cli.add_argument('--annotation-source', help='Copy existing official annotations instead of downloading')
    args = cli.parse_args()
    prepare_data(settings(args.config), args.splits, args.archive, args.feature_source, args.annotation_source)
