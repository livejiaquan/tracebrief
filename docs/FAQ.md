# Frequently asked questions

### Who is TraceBrief for?

Warehouse supervisors and EHS leads reviewing exported CCTV. The workspace queues possible close calls, links observations to frames and helps the reviewer prepare a record for handover.

### How do I configure Overnight for a camera export?

Generate a working example with `python scripts/make_demo_site.py`. Copy its `site.json` or start with [the site template](../config/site.example.json). Set `watch` to the folder where exports arrive, `utc_offset` and `window` to the site schedule, and `cameras` and `rules` to match export names. Set `TRACEBRIEF_SITE` to that config before starting the server and open **Overnight**. The scan waits for files to settle. Choose `on-open` to defer drafting or `overnight` to draft during the scan.

### What does the visual check add?

The detector proposes pairs from boxes in the image, so shelving or parked equipment can trigger a candidate. The visual check reads the candidate crop and adds a provisional verdict and description. A reviewer can dismiss any candidate. The software records the reason and the evidence.

### Where does the sample footage come from?

The bundled clips and original evaluation runs come from a public synthetic warehouse dataset (S9). A public synthetic multi-camera dataset (S21) also contributed training and evaluation data. Later studies include real warehouse images and factory recordings, whose results are scoped separately in [FACTS.md](FACTS.md). There has been no customer pilot.

### Can a candidate establish a collision or a violation?

A candidate marks image proximity worth checking against the footage. Occlusion, camera angle and detector misses can change what appears in the list. Any estimate of floor distance depends on camera calibration. A supervisor decides what the footage supports.

### What does verification cover?

The verifier checks the record chain and compares available source video and evidence images with their recorded hashes. Keep the latest head hash separately and pass it with `--head` to detect replacement with a different chain. Verification checks record consistency. The reviewer validates the observations.

### Can I use voice notes without the device?

You can type a note on the CPU path. Transcription uses the optional Whisper HEF on the UGen300. Review the proposed transcript before saving, especially if the Chinese decoder returns replacement characters (`U+FFFD`). The published benchmark used synthetic speech with the language selected explicitly. [Voice protocol](../data/evaluation/stage2/voice-accuracy/PROTOCOL.md)
