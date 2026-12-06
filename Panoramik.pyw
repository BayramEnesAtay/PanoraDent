import sys
from pathlib import Path


project = Path(__file__).resolve().parent
sys.path[1:1] = [str(project / ".qt-runtime"), str(project / ".model-runtime")]

from app_desktop import main


if __name__ == "__main__":
    sys.exit(main())
