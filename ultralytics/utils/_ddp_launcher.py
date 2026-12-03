# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""将 torchrun 收到的主动停止信号转换为常规退出码。"""

import signal
import sys
from pathlib import Path

from torch.distributed.elastic.multiprocessing.api import SignalException
from torch.distributed.run import main

if __name__ == "__main__":
    cancel_file = Path(sys.argv[-1]).with_suffix(".cancel")
    try:
        main()
    except SignalException as error:
        if error.sigval not in (signal.SIGINT, signal.SIGTERM) or not cancel_file.exists():
            raise
        raise SystemExit(130) from None
