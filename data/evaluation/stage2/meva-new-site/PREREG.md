# MEVA new-site negative test: protocol (written 2026-12-03 22:06, before any detector ran on these clips)

Question: at sites the detector has never seen and that contain no forklifts (MEVA: school, bus station, hospital, admin building; 12 fixed cameras, 5 minutes each, CC BY 4.0), how many false forklift detections and false close-call candidates does TraceBrief produce per camera-hour?

Footage: the 12 clips listed in ../MANIFEST.json, unchanged (G639 is portrait; it is processed as stored).
Models: detector v5 ONNX (the demo default, confidence 0.40) and, for comparison, detector v4-S ONNX (confidence 0.25), both on the host CPU through TraceBrief's own sampling and detection code at the frozen 1 frame per second. No retraining, no threshold change, no ignore zones.
Primary measures, per camera and over all 12 (60 camera-minutes):
- P1: forklift boxes at the model's frozen confidence, per camera-hour.
- P2: sampled frames with at least one forklift box, per camera-hour.
- P3: close-call candidates (TraceBrief's own person-forklift proximity grouping as used by the overnight scan, detection stage only) per camera-hour.
Ground truth: MEVA contains no forklift class and these sites have no forklifts, so every forklift box and every candidate counts as false. Every forklift box at the frozen confidence is shown on a contact sheet and looked at; any box that actually shows a forklift or similar industrial truck is reported separately and not counted as false.
Secondary (only if P3 over both models is at most 200 candidates): the visual check (Qwen2-VL-2B, CPU, the shipped look-v2-fast prompt) on each v5 candidate crop; report how many it marks as not showing a forklift.
Not measured: person recall (MEVA's boxes cover only people taking part in annotated activities, so missed people cannot be counted reliably).
Reporting: all numbers as measured, per camera, no clips dropped after this point. This is a negative test at non-warehouse sites; it says nothing about recall at a warehouse.
