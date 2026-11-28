# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""用标准库独立监测测速 rank，即使 NPU 调用阻塞在 C++ 中也能处理超时。"""

import os
import select
import signal
import sys
import time


def watch(parent, rank, timeout):
    """进度管道关闭即退出，超过期限只终止创建本监测进程的训练 worker。"""
    phase = "启动测速"
    deadline = time.monotonic() + timeout
    while os.getppid() == parent:
        ready, _, _ = select.select([0], [], [], max(0, deadline - time.monotonic()))
        if ready:
            data = os.read(0, 65536)
            if not data or b"\0" in data:
                return
            phases = data.decode(errors="replace").splitlines()
            if phases and phases[-1]:
                phase = phases[-1]
            deadline = time.monotonic() + timeout
        else:
            if os.getppid() == parent:
                print(
                    f"昇腾格式测速超时：rank {rank} 在「{phase}」连续 {timeout:g} 秒没有进展，"
                    "终止该训练 worker，由分布式启动器回收同组进程。",
                    file=sys.stderr,
                    flush=True,
                )
                os.kill(parent, signal.SIGKILL)
            return


if __name__ == "__main__":
    watch(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
