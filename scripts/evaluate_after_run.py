"""Public entry point for queued post-run G1 evaluation.

Temporary script compatibility; installed package entry points replace this in PR2.
"""
import os
import sys

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-P", "-c", 'from supermimic.cli.evaluate_after_run import main; main()', *sys.argv[1:]])
