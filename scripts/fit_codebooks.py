"""Fit the two codebooks on training videos only."""

from _common import parser, settings
from t2v.retrieval import fit_codebooks


if __name__ == '__main__':
    args = parser(__doc__, split=False).parse_args()
    fit_codebooks(settings(args.config))
