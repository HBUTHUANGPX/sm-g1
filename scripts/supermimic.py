"""Robot-neutral ManagerBased prepare/check/train/resume/evaluate entry.

Temporary script compatibility; installed package entry points replace this in PR2.
"""
import os
import sys

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-P", "-c", "import sys; mode = len(sys.argv) > 1 and sys.argv[1] == 'evaluation-job'; sys.argv.pop(1) if mode else None; from supermimic.cli import evaluation_job, train; (evaluation_job.main if mode else train.main)()", *sys.argv[1:]])
