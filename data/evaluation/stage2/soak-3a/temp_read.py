"""Print the UGen300 chip temperature sensors as one JSON line."""
import json
import time
from hailo_platform import Device

info = Device.scan()[0]
with Device(info) as dev:
    t = dev.control.get_chip_temperature()
    fields = {k: getattr(t, k) for k in dir(t) if not k.startswith("_") and not callable(getattr(t, k))}
print(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}))
