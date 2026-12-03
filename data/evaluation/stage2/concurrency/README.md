# Several models resident on one UGen300, driven at once (Stage II, 2026-11-17)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power (3 A); HailoRT 5.3.2 Python API; one process with one VDevice (ROUND_ROBIN scheduler, group SHARED, as TraceBrief opens it), every HailoRT object kept and the process ended with `os._exit`.** Models: detector o2s_max (batches of eight), Qwen2-VL-2B HEF (look-v2-fast verdicts on 8 fixed crops), Whisper-Small and, as a fourth model, Whisper-Base (four synthetic voice notes). Each model is driven by its own Python thread with **no** turn lock, unlike TraceBrief, which runs one model at a time in phases. The detector runs paced at the scan's 17 frames/s ("rate") or back to back ("max").

| File | What |
|---|---|
| `conc/conc_main.jsonl` | First run: the detector alone with nothing else loaded, then the VLM load; the Whisper-Small load then failed (`HAILO_COMMUNICATION_CLOSED`, a USB re-enumeration; the device stayed present, no replug). `.out`/`.err`, `hailort_conc_main_excerpt.log` |
| `conc/conc_base.jsonl` | Whisper-Base alone (accuracy) |
| `conc/conc_four.jsonl` | The retry: three models loaded, each alone with the others idle, every pairing at once, then Whisper-Base as a fourth model; one line per scenario, verdict, transcript and temperature reading |
| `conc/chain_1117.log`, `code/` | The chain and the lab script (`concurrency_lab.py`) |

## What it shows

`docs/FACTS.md` (`conc.*`) recomputes the numbers.

- **Resident is cheap.** Four models loaded into one VDevice. With the others idle the detector ran at 210.6 FPS alone, 181.6 with the VLM and Whisper-Small resident and 164.9 with four; paced at 17 frames/s it kept 17.1 FPS in all three.
- **Driven at once, they take turns.** While a GenAI call (VLM verdict or Whisper transcription) ran, the detector thread of the same process got 0.1–0.3 FPS and a batch waited about 31 s or more, with the process at about 1% of one CPU core: in HailoRT 5.3.2 a GenAI call blocks the detector thread (the GenAI binding holds the Python GIL while it reads), so it is not host compute. The VLM's verdict went from 2.0 s to 9.4 s while Whisper-Small transcribed.
- A second process cannot open the device over USB on this host, so real overlap is not available on 5.3.2; this supports TraceBrief's phase design.

One run per scenario. With this lab copy of the prompt every crop answered "Yes. Yes.", so identical verdict text across scenarios checks only that the output does not drift.
