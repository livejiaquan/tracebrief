"""Run the repo's run_phases.py with the Zenbook's power condition recorded instead of the desktop's."""
import importlib.util, sys
path = r"tracebrief\repo\data\evaluation\stage2\device\run_phases.py"
spec = importlib.util.spec_from_file_location("run_phases", path)
mod = importlib.util.module_from_spec(spec)
sys.modules["run_phases"] = mod
spec.loader.exec_module(mod)
mod.CONDITIONS = "UGen300 on Thunderbolt 4 USB-C of an ASUS Zenbook 14X (i7-1260P, AC power), no reduced-performance warning (3 A)"
mod.main()
