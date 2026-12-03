"""Three models on one UGen300 VDevice (ROUND_ROBIN, group "SHARED", as TraceBrief opens it), in one process:
YOLOX o2s_max detector, Qwen2-VL-2B and Whisper-Small, each driven by its own thread with no turn lock between them.
Measures each alone, then every pairing and all three together; detector paced at the scan's real rate (17 frames/s,
batches of 8 as the server uses) and unpaced. Mode "base" runs Whisper-Base alone for the accuracy check; mode "four" repeats the three-model set with no device-handle
access before the loads, then adds Whisper-Base as a fourth resident model.
Nothing HailoRT is ever released; the process hard-exits.  Usage: python concurrency_lab.py OUT.jsonl [scenario_s] [main|base|four]"""
import sys, time, wave, threading, unicodedata, re
from labcommon import *  # noqa
from hailo_platform.genai import Speech2Text, Speech2TextTask, VLM
import cv2

out = open(sys.argv[1], "w", encoding="utf-8")
SCEN_S = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
RATE, BATCH = 17.0, 8
AUDIO = LAB / "audio"
HEFS = {"base": LAB / "hef" / "Whisper-Base.hef", "small": LAB / "hef" / "Whisper-Small.hef"}
KEEP = []  # every HailoRT object stays referenced until os._exit
perf = time.perf_counter


def _thread_fail(args):
    import os, traceback
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback); sys.stderr.flush(); sys.stdout.flush()
    os._exit(1)


threading.excepthook = _thread_fail


def load_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return a.astype("<f4"), w.getnframes() / 16000


CLIPS = {p.stem: load_wav(p) for p in sorted(AUDIO.glob("*.wav"))}
REFS = {n: (AUDIO / f"{n}.txt").read_text(encoding="utf-8-sig").strip() for n in CLIPS}
ITEMS = pick(4)  # 4 true pairs + 4 false candidates, fixed in run 2

# Detector input: the 8 crops of ITEMS, letterboxed like the scan (top-left BGR letterbox to 416).
DET_BATCH = []
for it in ITEMS:
    img = cv2.imread(str(CROPS / it["crop"]))
    DET_BATCH.append((hb.letterbox(img)[0], img.shape[1], img.shape[0]))

vd = vdevice(); KEEP.append(vd)
PHYS = []


def temp(tag):
    try:
        if not PHYS:
            PHYS.extend(vd.get_physical_devices()); KEEP.append(list(PHYS))
        t = PHYS[0].control.get_chip_temperature()
        log(out, step="temp", tag=tag, ts0_c=round(float(t.ts0_temperature), 1), ts1_c=round(float(t.ts1_temperature), 1))
    except Exception as exc:
        log(out, step="temp", tag=tag, error=f"{type(exc).__name__}: {exc}")


def pct(xs, q):
    return round(float(np.percentile(xs, q)) * 1000, 1) if xs else None


# ---- workers: each records its own results and its own thread CPU time ----
def det_worker(stop, mode, res):
    c0, t0, lat, n, period = time.thread_time(), perf(), [], 0, BATCH / RATE
    due, late = t0, 0
    try:
        while not stop.is_set():
            if mode == "rate":
                wait = due - perf()
                if wait > 0:
                    if stop.wait(wait):
                        break
                else:
                    late += 1
                due += period
            s = perf(); boxes = det.detect_batch(DET_BATCH); lat.append(perf() - s); n += BATCH
            res.setdefault("boxes", sum(len(b) for b in boxes))
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    wall = perf() - t0
    res.update(frames=n, wall_s=round(wall, 2), fps=round(n / wall, 1) if wall else None, batch_ms_p50=pct(lat, 50),
               batch_ms_p95=pct(lat, 95), batch_ms_max=pct(lat, 100), late_batches=late, cpu_s=round(time.thread_time() - c0, 2))


SYS = {"role": "system", "content": [{"type": "text", "text": hb.VLM_SYSTEM}]}
VLM_BASE = {}


def vlm_worker(stop, res):
    c0, t0, rows = time.thread_time(), perf(), []
    try:
        i = 0
        while not stop.is_set():
            it = ITEMS[i % len(ITEMS)]; i += 1
            f = VLM_FRAMES[it["item_id"]]
            r = stream(vlm, [SYS, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": look_fast.PROMPT}]}],
                       [f], look_fast.VERDICT_TOKENS, look_fast.VerdictEnd())
            rows.append((it["item_id"], r))
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    wall = perf() - t0
    ttft = [r["ttft_s"] for _, r in rows if r["ttft_s"] is not None]; secs = [r["s"] for _, r in rows]
    same = [VLM_BASE.get(k) == r["text"] for k, r in rows if k in VLM_BASE]
    res.update(verdicts=len(rows), wall_s=round(wall, 2), ttft_s_p50=round(float(np.median(ttft)), 3) if ttft else None,
               ttft_s_p95=round(float(np.percentile(ttft, 95)), 3) if ttft else None,
               s_per_verdict_p50=round(float(np.median(secs)), 3) if secs else None,
               s_per_verdict_p95=round(float(np.percentile(secs, 95)), 3) if secs else None,
               verdict_same_as_alone=f"{sum(same)}/{len(same)}" if same else None, cpu_s=round(time.thread_time() - c0, 2))
    res["_rows"] = rows


WSP_BASE = {}


def transcribe(s2t, name):
    audio, dur = CLIPS[name]
    t0 = perf()
    segs = s2t.generate_all_segments(audio_data=audio, task=Speech2TextTask.TRANSCRIBE,
                                     language="zh" if name.startswith("zh") else "en", timeout_ms=120000)
    return "".join(s.text for s in segs).strip(), perf() - t0, dur


def wsp_worker(stop, res, s2t):
    c0, t0, rows = time.thread_time(), perf(), []
    try:
        i, names = 0, list(CLIPS)
        while not stop.is_set():
            name = names[i % len(names)]; i += 1
            text, s, dur = transcribe(s2t, name)
            rows.append((name, text, s, dur))
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    wall = perf() - t0
    rtf = [s / d for _, _, s, d in rows]
    same = [WSP_BASE.get(n) == t for n, t, _, _ in rows if n in WSP_BASE]
    res.update(notes=len(rows), wall_s=round(wall, 2), rtf_p50=round(float(np.median(rtf)), 3) if rtf else None,
               rtf_max=round(max(rtf), 3) if rtf else None, rtf_pooled=round(sum(s for *_, s, _ in rows) / sum(d for *_, d in rows), 3) if rows else None,
               text_same_as_alone=f"{sum(same)}/{len(same)}" if same else None, cpu_s=round(time.thread_time() - c0, 2))
    res["_rows"] = rows


def scenario(name, det_mode=None, use_vlm=False, use_wsp=False, dur=SCEN_S):
    stop, threads, res = threading.Event(), [], {}
    if det_mode:
        res["det"] = {}; threads.append(threading.Thread(target=det_worker, args=(stop, det_mode, res["det"]), daemon=True))
    if use_vlm:
        res["vlm"] = {}; threads.append(threading.Thread(target=vlm_worker, args=(stop, res["vlm"]), daemon=True))
    if use_wsp:
        res["wsp"] = {}; threads.append(threading.Thread(target=wsp_worker, args=(stop, res["wsp"], s2t), daemon=True))
    c0, t0 = time.process_time(), perf()
    for t in threads:
        t.start()
    stop.wait(dur); stop.set()
    for t in threads:
        t.join(900)
    hung = [t.name for t in threads if t.is_alive()]
    wall = perf() - t0
    rows = {k: v.pop("_rows", None) for k, v in res.items()}
    log(out, step="scenario", name=name, det_mode=det_mode, wall_s=round(wall, 2), proc_cpu_s=round(time.process_time() - c0, 2),
        proc_cpu_pct_of_one_core=round(100 * (time.process_time() - c0) / wall, 1), hung=hung, **res)
    if rows.get("vlm"):
        for k, r in rows["vlm"]:
            log(out, step="verdict", scenario=name, item=k, **r)
    if rows.get("wsp"):
        for n, t, s, d in rows["wsp"]:
            log(out, step="transcript", scenario=name, clip=n, s=round(s, 3), audio_s=round(d, 2), rtf=round(s / d, 3), text=t)
    if hung or any("error" in v for v in res.values()):
        log(out, step="stop", reason="worker error or hung thread", hung=hung)
        finish(out, 2)
    return res, rows


# ---- accuracy: zh CER, en WER ----
NUM_EN = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUM_ZH = dict(zip("0123456789", "零一二三四五六七八九"))


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def toks_en(s, lenient):
    words = re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()
    if lenient:
        words = [NUM_EN[int(w)] if w.isdigit() and int(w) <= 20 else w for w in words]
        words = ["metre" if w == "meter" else w for w in words]
    return words


def chars_zh(s, lenient):
    cs = [c for c in s if not c.isspace() and not unicodedata.category(c).startswith(("P", "S"))]
    return [NUM_ZH.get(c, c) for c in cs] if lenient else cs


def score(model, texts):
    pooled = {"en": [0, 0, 0, 0], "zh": [0, 0, 0, 0]}
    for name, hyp in texts.items():
        lang, ref = ("zh" if name.startswith("zh") else "en"), REFS[name]
        f = chars_zh if lang == "zh" else toks_en
        r_s, h_s, r_l, h_l = f(ref, False), f(hyp, False), f(ref, True), f(hyp, True)
        e_s, e_l = edits(r_s, h_s), edits(r_l, h_l)
        p = pooled[lang]; p[0] += e_s; p[1] += len(r_s); p[2] += e_l; p[3] += len(r_l)
        log(out, step="accuracy", model=model, clip=name, metric="CER" if lang == "zh" else "WER", ref_units=len(r_s),
            strict=round(e_s / len(r_s), 4), lenient=round(e_l / len(r_l), 4), unreadable=hyp.count("�"), hyp=hyp, ref=ref)
    for lang, (es, ns, el, nl) in pooled.items():
        log(out, step="accuracy_pooled", model=model, lang=lang, metric="CER" if lang == "zh" else "WER",
            strict=round(es / ns, 4), lenient=round(el / nl, 4), units=ns)


# ---- run ----
MODE = sys.argv[3] if len(sys.argv) > 3 else "main"
log(out, step="start", mode=MODE, scenario_s=SCEN_S, rate_fps=RATE, batch=BATCH, items=[i["item_id"] for i in ITEMS], clips=list(CLIPS))
if MODE != "four":  # retry mode: no physical-device handle until all three models are loaded
    temp("start_empty_vdevice")

if MODE == "base":  # Whisper-Base alone, accuracy only
    t0 = perf(); s2t = Speech2Text(vd, str(HEFS["base"])); KEEP.append(s2t); log(out, step="load", model="whisper_base", s=round(perf() - t0, 2))
    texts = {}
    for name in CLIPS:
        text, s, dur = transcribe(s2t, name); texts[name] = text
        log(out, step="transcript", scenario="base_alone", clip=name, s=round(s, 3), audio_s=round(dur, 2), rtf=round(s / dur, 3), text=text)
    score("whisper_base", texts)
    temp("end"); log(out, step="done"); finish(out)

t0 = perf(); det = hb.HailoDetector(vd, Path(DET_HEF), 0.40, 0.45, batch_size=8); KEEP.append(det)
log(out, step="load", model="detector", s=round(perf() - t0, 2))
if MODE == "main":  # (mode "four" retries without these; they were measured in the first main run)
    scenario("det_rate_truly_alone", "rate", dur=30)
    scenario("det_max_truly_alone", "max", dur=30)
t0 = perf(); vlm = VLM(vd, VLM_HEF); KEEP.append(vlm); log(out, step="load", model="qwen2vl", s=round(perf() - t0, 2))
shape = tuple(int(v) for v in vlm.input_frame_shape())
VLM_FRAMES = {it["item_id"]: hb.vlm_frame(Image.open(CROPS / it["crop"]).convert("RGB"), shape) for it in ITEMS}
t0 = perf(); s2t = Speech2Text(vd, str(HEFS["small"])); KEEP.append(s2t); log(out, step="load", model="whisper_small", s=round(perf() - t0, 2))
temp("three_loaded")

# (a) each alone, the other two resident and idle
_, rows = scenario("vlm_alone", use_vlm=True)
for k, r in rows["vlm"]:
    VLM_BASE.setdefault(k, r["text"])
_, rows = scenario("wsp_alone", use_wsp=True)
for n, t, _, _ in rows["wsp"]:
    WSP_BASE.setdefault(n, t)
score("whisper_small", WSP_BASE)
scenario("det_rate_resident_idle", "rate", dur=30)
scenario("det_max_resident_idle", "max", dur=30)
temp("after_alone")

# (b) concurrency
for name, kw in [("det_rate+vlm", dict(det_mode="rate", use_vlm=True)), ("det_max+vlm", dict(det_mode="max", use_vlm=True)),
                 ("det_rate+wsp", dict(det_mode="rate", use_wsp=True)), ("det_max+wsp", dict(det_mode="max", use_wsp=True)),
                 ("vlm+wsp", dict(use_vlm=True, use_wsp=True)),
                 ("det_rate+vlm+wsp", dict(det_mode="rate", use_vlm=True, use_wsp=True)),
                 ("det_max+vlm+wsp", dict(det_mode="max", use_vlm=True, use_wsp=True))]:
    scenario(name, **kw)
if MODE == "four":  # Whisper-Base as a fourth resident model, after every three-model number is logged
    temp("after_concurrency")
    t0 = perf(); s2t_base = Speech2Text(vd, str(HEFS["base"])); KEEP.append(s2t_base); log(out, step="load", model="whisper_base", s=round(perf() - t0, 2))
    texts = {}
    for name in CLIPS:
        text, s, dur = transcribe(s2t_base, name); texts[name] = text
        log(out, step="transcript", scenario="base_four_resident", clip=name, s=round(s, 3), audio_s=round(dur, 2), rtf=round(s / dur, 3), text=text)
    score("whisper_base_four_resident", texts)
    scenario("det_rate_four_resident_idle", "rate", dur=30)
    scenario("det_max_four_resident_idle", "max", dur=30)
    scenario("vlm_four_resident", use_vlm=True, dur=30)
    s2t = s2t_base  # the Whisper thread now drives Base; Small stays resident
    scenario("det_rate+vlm+wsp_base_four_resident", det_mode="rate", use_vlm=True, use_wsp=True)
temp("end")
log(out, step="done")
finish(out)
