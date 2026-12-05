"""Public entry point for a complete ManagerBased G1 evaluation job.

Temporary script compatibility; installed package entry points replace this in PR2.
"""
import os
import sys

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-P", "-c", 'from supermimic.cli.evaluation_job import main; main()', *sys.argv[1:]])
