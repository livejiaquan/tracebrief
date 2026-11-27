import sys

from . import device_guard
from .server import main

if __name__ == "__main__":
    sys.exit(device_guard.run(main))  # a process that opened the UGen300 ends inside run() (device_guard)
