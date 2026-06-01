from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.run_eval import main

if __name__ == "__main__":
    main()