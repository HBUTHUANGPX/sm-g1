"""Public entry point for ManagerBased G1 train.

Temporary script compatibility; installed package entry points replace this in PR2.
"""
import os
import sys

if __name__ == "__main__":
    if not sys.flags.safe_path:
        os.execv(sys.executable, [sys.executable, "-P", "-c", 'from supermimic.cli.train import main; main()', *sys.argv[1:]])
    from supermimic.cli.train import main
    main()
