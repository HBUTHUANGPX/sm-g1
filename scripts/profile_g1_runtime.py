"""Public bounded training/evaluation performance audit.

Temporary script compatibility; installed package entry points replace this in PR2.
"""
import os
import sys

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-P", "-c", 'from supermimic.cli.profile_runtime import main; main()', *sys.argv[1:]])
