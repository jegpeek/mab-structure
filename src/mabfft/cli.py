"""Command-line entry point for the expensive step.

    python -m mabfft fit [--procs 5] [--set KEY=VALUE ...]     the 46 windows' fits and jackknifes (about an hour on 5 procs)

KEY=VALUE changes one entry of the settings dict (mabfft.config.DEFAULTS), e.g. --set epochs=[0,1,2,3,4] for
epochs 1-5. The fits are cached in mabfft.config.out_dir(settings); a rerun skips what is done.
"""
import argparse
import ast

import mabfft.config
import mabfft.fitting


def settings(sets):
    """The settings dict with the --set changes applied.

    sets : list of 'KEY=VALUE' strings (VALUE a Python literal, or else a string)
    """
    s = dict(mabfft.config.DEFAULTS)
    for item in sets or []:
        key, value = item.split('=', 1)
        if key not in s:
            raise KeyError('unknown setting %r' % key)
        try:
            s[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            s[key] = value
    return s


def main(argv=None):
    """Parse the command line and run the step.

    argv : argument list (default sys.argv[1:])
    """
    parser = argparse.ArgumentParser(prog='python -m mabfft')
    sub = parser.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('fit')
    a.add_argument('--procs', type=int, default=mabfft.config.N_WORKERS)
    a.add_argument('--set', nargs='*')
    args = parser.parse_args(argv)
    if args.cmd == 'fit':
        s = settings(args.set)
        records = mabfft.fitting.fit_windows(s, procs=args.procs)
        print('%d windows fitted; cached in %s' % (len(records), mabfft.config.out_dir(s)))


if __name__ == '__main__':
    main()
