"""Robot-neutral ManagerBased prepare/check/train/resume/evaluate entry."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic_baseline/source/mimic_baseline"))
from mimic_baseline.tasks.supermimic.cli.train import main
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "evaluation-job":
        sys.argv.pop(1)
        from mimic_baseline.tasks.supermimic.cli.evaluation_job import main
    main()
