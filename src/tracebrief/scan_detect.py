"""Detection over the overnight scan's sampled frames, with evidence cut from the decoded frames.

analyze_file() returns compact_vision.analyze_video's record (video, model, settings, events,
timing, warnings) for one NVR file. Preprocessing, box decoding, the pair rule and grouping are the
frozen detector's (compact_vision.preprocess, decode and group_candidates, vision._pairs); only the
frames differ: they come from sampling.Sampler, timed by stream timestamps and decoded once. The
images a review shows (predicted boxes, the 960-pixel source frame, the visual-check crop) are
written from those decoded frames for the first, closest (peak) and last frame of each candidate,
the frames normalize_vision and look.key_pair use. Per-frame observations go to
observations.ndjson.gz instead of the JSON record (a night of them is hundreds of MB as indented JSON).
The images are encoded on EVIDENCE_WORKERS threads while decoding and detection go on (each is a
short ffmpeg run, which at a high candidate density used to stall the scan); a checkpoint and the
record wait until every image named so far is written. timing.evidence_s is that waiting.

A camera's ignore zones and ignore objects (ignore_zones.py, a site decision) are applied to each
frame's detections before the pair rule: a detection they drop never reaches _pairs, is kept in the
observation as "ignored" and counted in the record's "ignore" block.

A long file can be resumed: every checkpoint_s seconds of footage with no candidate open, the
candidates and observations so far and the position are saved (scan-state.json), and a restarted
run continues from there.

The recording's SHA-256 (the record's video.sha256) is computed while the file is scanned, not by a
second read afterwards: StreamedHash reads the file once, from the first byte to the last, in a thread
kept just ahead of the decoder's position, so the decoder's reads of those bytes come from the system's
file cache. A file whose size or modification time changed between the start and the end of the scan,
or that did not end at the size it had at the start, fails the scan ("changed while it was scanned").
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time

from . import compact_vision, ignore_zones, look, media, sampling, workers
from .vision import _pairs

STATE = "scan-state.json"
OBSERVATIONS = "observations.ndjson.gz"
CHECKPOINT_SECONDS = 60
EVIDENCE_WORKERS = 2  # encoder threads per file: each image is one ffmpeg (media.encode_frame) or cv2 write
WARNINGS = ['Synthetic-domain validation only; real warehouse generalization unverified.',
    'No detected candidates does not establish safety.', 'Sampling may miss short events.']


def check_settings(settings: dict) -> dict:
    """compact_vision.analyze_video's checks, before any model or video is opened."""
    cfg = {**compact_vision.DEFAULTS, **(settings or {})}
    if cfg.get('backend') != 'compact-onnx':
        raise ValueError('The overnight scan runs the compact detector (Fast search) only.')
    for field in ['sample_fps', 'confidence', 'gap_ratio', 'merge_gap_s', 'nms_iou']:
        cfg[field] = float(cfg[field])
        if not math.isfinite(cfg[field]):
            raise ValueError(f'Invalid {field}')
    if not 0 < cfg['sample_fps'] <= 30 or not 0 < cfg['confidence'] < 1 or cfg['gap_ratio'] < 0 or cfg['merge_gap_s'] < 0 or not 0 <= cfg['nms_iou'] <= 1:
        raise ValueError('Invalid sampling, confidence, NMS or gap settings')
    for field in ['input_size', 'min_samples', 'threads']:
        value = float(cfg[field])
        if not math.isfinite(value) or value != int(value) or value < 1:
            raise ValueError(f'Invalid {field}')
        cfg[field] = int(value)
    if cfg['input_size'] % 32:
        raise ValueError('input_size must be divisible by 32')
    return cfg


class OnnxDetector:
    """compact_vision.analyze_video's model: the frozen ONNX file and hash check, threads and CPU provider."""

    batch = 1

    def __init__(self, settings: dict):
        cfg = self.cfg = check_settings(settings)
        model_path = cfg.get('model_path') or os.environ.get('TRACEBRIEF_COMPACT_MODEL')
        if not model_path:
            raise FileNotFoundError('Set model_path or TRACEBRIEF_COMPACT_MODEL to the frozen local ONNX model')
        model_path = Path(model_path).expanduser()
        if not model_path.is_absolute():
            model_path = Path(__file__).resolve().parents[2] / model_path
        if not model_path.is_file():
            raise FileNotFoundError(f'Local ONNX model missing: {model_path}')
        tick = time.monotonic()
        digest = workers.sha256(model_path)
        if cfg.get('model_sha256') and digest != cfg['model_sha256']:
            raise ValueError('ONNX model SHA256 does not match frozen settings')
        import cv2
        import onnxruntime as ort
        threads = max(1, min(4, cfg['threads'])); cv2.setNumThreads(threads)
        options = ort.SessionOptions(); options.intra_op_num_threads = threads; options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
        self.load_s = time.monotonic() - tick
        if self.session.get_inputs()[0].shape != [1, 3, cfg['input_size'], cfg['input_size']]:
            raise ValueError('ONNX input shape does not match settings')
        self.input = self.session.get_inputs()[0].name
        self.inference_s = 0.0
        self.record = {'id': cfg['model_id'], 'revision': cfg['model_revision'], 'backend': 'YOLOX ONNXRuntime CPU', 'sha256': digest}

    def __call__(self, images: list) -> list[list[dict]]:
        cfg, results = self.cfg, []
        for image in images:
            tensor, ratio = compact_vision.preprocess(image, cfg['input_size'])
            tick = time.monotonic()
            raw = self.session.run(None, {self.input: tensor})[0]
            self.inference_s += time.monotonic() - tick
            results.append(compact_vision.decode(raw, cfg['input_size'], ratio, image.shape[1], image.shape[0],
                                                 cfg['confidence'], cfg['nms_iou']))
        return results


class DeviceDetector:
    """The resident UGen300 detector, fed both halves of its binding ring at a time (device_pipeline.analyze_video)."""

    def __init__(self, runtime, settings: dict):
        from . import device_pipeline
        self.runtime, self.cfg = runtime, device_pipeline.check_settings(runtime, settings)
        self.cfg['hef'] = runtime.models['detector']['file']
        self.batch = 2 * runtime.detector.group
        self.load_s = 0.0  # loaded with the runtime, once per process; see device.load_seconds
        self.inference_s = 0.0
        self.record = {'id': self.cfg['model_id'], 'revision': self.cfg['model_revision'],
                       'backend': f'YOLOX HEF on Hailo-10H (HailoRT {runtime.version})',
                       'sha256': runtime.models['detector']['sha256'], 'hef': runtime.models['detector']['file'],
                       'onnx_sha256': self.cfg.get('model_sha256')}

    def __call__(self, images: list) -> list[list[dict]]:
        from .device_pipeline import device_step
        from .hailo_backend import letterbox
        canvases = [(letterbox(image)[0], image.shape[1], image.shape[0]) for image in images]
        tick = time.monotonic()
        with device_step('detection'):
            results = self.runtime.detector.detect_batch(canvases)
        self.inference_s += time.monotonic() - tick
        return results


def draw(image, detections):
    """compact_vision.analyze_video's overlay, on a copy so the clean frame stays available."""
    import cv2
    canvas = image.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d['bbox_xyxy']); color = (245, 175, 45) if d['class_name'] == 'person' else (50, 190, 100)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"{d['class_name']} {d['confidence']:.2f}", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    return canvas


class Candidates:
    """compact_vision.group_candidates' grouping followed as frames arrive, keeping only the images a review uses.

    normalize_vision shows every frame of a candidate with up to three, else its first, peak (lowest
    gap ratio; the first of equals, as min() picks) and last; those frames stay in memory until no
    later frame can join the group, and then, when it has min_samples frames, their evidence images
    are written. Every candidate observation is kept for group_candidates.
    """

    def __init__(self, merge_gap_s: float, min_samples: int, write):
        self.merge_gap_s, self.min_samples, self.write = merge_gap_s, min_samples, write
        self.observations, self.open = [], None

    @staticmethod
    def gap(obs):
        return min(p['gap_person_height_ratio'] for p in obs['proximity_pairs'])

    def idle(self, time_s: float):
        """Close the open group once time_s is past its merge gap."""
        if self.open and time_s - self.open['last'][0]['time_s'] > self.merge_gap_s:
            group, self.open = self.open, None
            if group['count'] >= self.min_samples:
                shown = group['early'] if group['count'] <= 3 else [group['early'][0], group['peak'], group['last']]
                for obs, image in {id(obs): (obs, image) for obs, image in shown}.values():
                    self.write(obs, image, peak=obs is group['peak'][0])

    def add(self, obs, image):
        self.idle(obs['time_s'])
        frame = (obs, image)
        if self.open is None:
            self.open = {'count': 0, 'early': [], 'peak': frame, 'last': frame}
        elif self.gap(obs) < self.gap(self.open['peak'][0]):
            self.open['peak'] = frame
        if len(self.open['early']) < 3:
            self.open['early'].append(frame)
        self.open['last'] = frame
        self.open['count'] += 1
        self.observations.append(obs)


def chroma_aligned(region: list[int], info: dict) -> list[int]:
    """The region ffmpeg's crop filter actually cuts from a 4:2:0 video (x, y, width and height floored to even).

    media.crop_at crops the decoded 4:2:0 frame; the scan crops the bgr24 frame, where nothing is
    rounded, so the region is rounded here to give the same pixels and the same output size.
    """
    if not str(info.get('pix_fmt') or 'yuv420p').startswith(('yuv420', 'yuvj420', 'nv12', 'nv21', 'p010')):
        return list(region)
    return [value & ~1 for value in region]


def file_identity(path: Path) -> dict:
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


class StreamedHash:
    """SHA-256 of a file, read once in a thread that stays at most AHEAD bytes past the decoder's position.

    advance(fraction) moves the allowed position to that fraction of the file (the share of the stream
    duration decoded so far) plus AHEAD; result() lets the thread read the rest and returns the digest.
    Paced this way the hash and the decoder read the same bytes at about the same time, so a recording
    larger than the file cache is still read from disk once. Without a duration the read is not paced.
    """

    CHUNK = 1 << 20
    AHEAD = 64 << 20

    def __init__(self, path: Path, size: int, duration: float | None):
        self.path, self.size = Path(path), size
        self.duration = duration if duration and duration > 0 else None
        self.limit = self.AHEAD if self.duration else math.inf
        self.read, self.seconds, self.error, self.digest = 0, 0.0, None, None
        self.stopped = False
        self.changed = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True, name='tracebrief-file-hash')
        self.thread.start()

    def _run(self):
        tick, digest = time.monotonic(), hashlib.sha256()
        try:
            with self.path.open('rb') as handle:
                while True:
                    with self.changed:
                        while self.read >= self.limit and not self.stopped:
                            self.changed.wait()
                        if self.stopped:
                            return
                        allowed = self.limit - self.read
                    chunk = handle.read(self.CHUNK if allowed == math.inf else min(self.CHUNK, int(allowed)))
                    if not chunk:
                        break
                    digest.update(chunk)
                    self.read += len(chunk)
            self.digest = digest.hexdigest()
        except Exception as exc:  # raised again by result()
            self.error = exc
        finally:
            self.seconds = time.monotonic() - tick

    def _allow(self, limit: float):
        with self.changed:
            if limit > self.limit:
                self.limit = limit
                self.changed.notify()

    def advance(self, time_s: float):
        """The decoder has reached time_s seconds of the stream."""
        if self.duration:
            self._allow(int(time_s / self.duration * self.size) + self.AHEAD)  # whole bytes: read(0) would look like the end

    def result(self) -> str:
        """The digest of every byte of the file, once the thread has read to its end."""
        self._allow(math.inf)
        self.thread.join()
        if self.error is not None:
            raise self.error
        return self.digest

    def stop(self):
        """Stop reading (the scan failed); result() is not called afterwards."""
        with self.changed:
            self.stopped = True
            self.changed.notify()


def settings_digest(cfg: dict, decode_plan: dict, ignore: dict | None = None, *, model_sha256: str | None = None) -> str:
    """Key a checkpoint to the verified detector artifact, settings, sampling plan and ignore rules."""
    kept = {k: v for k, v in cfg.items() if k != 'output_dir'}
    kept['artifact_sha256'] = model_sha256
    kept['sampling'] = {k: decode_plan[k] for k in ('mode', 'sample_fps')}
    if ignore and ignore.get('zones'):
        kept['ignore'] = ignore_zones.digest(ignore['zones'])
    if ignore and ignore.get('objects'):  # without objects the digest is the one made before they existed
        kept['ignore_objects'] = ignore_zones.digest(ignore['objects'])
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()


def candidate_integrity(candidates: list) -> dict:
    encoded = json.dumps(candidates, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return {'count': len(candidates), 'sha256': hashlib.sha256(encoded).hexdigest()}


def verified_candidates(record: dict, field: str) -> bool:
    candidates = record.get(field)
    return isinstance(candidates, list) and record.get('candidate_integrity') == candidate_integrity(candidates)


def load_state(output_dir: Path, identity: dict, digest: str):
    """A previous run's checkpoint for this very file and these settings; otherwise start over."""
    state_path, observations = output_dir / STATE, output_dir / OBSERVATIONS
    try:
        state = json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        state = None
    if (isinstance(state, dict) and state.get('file') == identity and state.get('settings_sha256') == digest
            and verified_candidates(state, 'candidates') and observations.is_file()):
        with observations.open('r+b') as handle:
            handle.truncate(state['observations_bytes'])  # drop what was written after the checkpoint
        return state
    observations.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
    return None


def save_state(output_dir: Path, state: dict, lines: list[str]):
    """Append the observations since the last checkpoint (one gzip member), then record the position."""
    with (output_dir / OBSERVATIONS).open('ab') as raw:
        if lines:
            with gzip.GzipFile(fileobj=raw, mode='ab') as packed:
                packed.write(''.join(lines).encode('utf-8'))
        raw.flush(); os.fsync(raw.fileno())
        state['observations_bytes'] = raw.tell()
    lines.clear()
    tmp = output_dir / f'{STATE}.tmp'
    saved = {**state, 'candidate_integrity': candidate_integrity(state['candidates'])}
    tmp.write_text(json.dumps(saved, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, output_dir / STATE)


def analyze_file(path, settings: dict, decode_plan: dict, detector=None, ignore: dict | None = None, *, progress=None) -> dict:
    """compact_vision.analyze_video's record for one file, from the scan sampler.

    decode_plan: sampling.plan() plus "info" (sampling.probe), "hwaccel" and its "hwaccel_reason",
    and "threads" (decoder threads). detector: an OnnxDetector (default) or a DeviceDetector.
    ignore: {"camera", "zones", optional "objects"} from the site file (ignore_zones.check, check_objects), or None.
    progress: optional heartbeat after each completed batch.
    """
    started = time.monotonic()
    path = Path(path)
    detector = detector or OnnxDetector(settings)
    cfg, info = detector.cfg, decode_plan['info']
    if float(decode_plan['sample_fps']) != cfg['sample_fps']:
        raise ValueError('The sampling plan and the detector settings name different sampling rates')
    output_dir = Path(cfg.get('output_dir', '.')).resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    width, height = info['width'], info['height']
    identity = file_identity(path)
    digest = settings_digest(cfg, decode_plan, ignore, model_sha256=detector.record['sha256'])
    zones = list((ignore or {}).get('zones') or [])
    polygons = ignore_zones.scaled(zones, width, height)
    objects = list((ignore or {}).get('objects') or [])
    remembered = ignore_zones.scaled_objects(objects, width, height)
    state = load_state(output_dir, identity, digest) or {
        'file': identity, 'settings_sha256': digest, 'next_time': 0.0, 'sampled': 0, 'candidates': [],
        'last_time': None, 'max_gap_s': None, 'checkpoint_time': 0.0, 'observations_bytes': 0,
        'timing': {'decode_wait_s': 0.0, 'decode_cpu_s': 0.0, 'detector_s': 0.0, 'inference_s': 0.0, 'evidence_s': 0.0},
        'resumed_at': []}
    state.setdefault('ignored', ignore_zones.new_counts())
    resumed = state['next_time'] > 0
    if resumed:
        state['resumed_at'].append(state['next_time'])
    timing, lines, pending = state['timing'], [], []
    hwaccel, hw_reason = decode_plan.get('hwaccel'), decode_plan.get('hwaccel_reason')
    hasher = StreamedHash(path, identity['size'], info.get('duration'))
    hasher.advance(state['next_time'])

    encoder = ThreadPoolExecutor(max_workers=EVIDENCE_WORKERS, thread_name_prefix='tracebrief-evidence')
    encoding = []

    def encode(image, detections, overlay, source, crop):
        import cv2
        if not cv2.imwrite(str(overlay), draw(image, detections)):
            raise OSError(f'Cannot write evidence: {overlay}')
        media.encode_frame(image, source, 'scale=960:-2')
        if crop:
            media.encode_frame(image, crop[0], crop[1], quality=2)

    def write(obs, image, peak):
        """Name a candidate frame's evidence images now; encoder threads write them while decoding goes on."""
        index = obs['frame_index']
        overlay, source = output_dir / f'frame_{index:06d}.jpg', output_dir / f'source_{index:06d}.jpg'
        obs['image_path'] = str(overlay)
        # server.frame_image's evidence frame, and look.visual_check's crop, from these pixels
        obs['source_image'] = str(source)
        crop = None
        if peak:
            pair = min(obs['proximity_pairs'], key=lambda p: float(p.get('gap_px', 0)))
            region = look.crop_region([pair['person_bbox'], pair['forklift_bbox']], width, height)
            crop = (output_dir / f'look_{index:06d}.jpg', media.crop_filter(chroma_aligned(region, info)))
            obs['look_crop'] = {'path': str(crop[0]), 'region': region, 'time_s': obs['time_s']}
        encoding.append(encoder.submit(encode, image, obs['detections'], overlay, source, crop))

    def written():
        """Wait for the evidence images named so far (before a checkpoint records them, and before the record)."""
        tick = time.monotonic()
        for future in encoding:
            future.result()
        encoding.clear()
        timing['evidence_s'] += time.monotonic() - tick

    def checkpoint():
        written()
        save_state(output_dir, state, lines)

    groups = Candidates(cfg['merge_gap_s'], cfg['min_samples'], write)
    groups.observations = state['candidates']

    def handle(frames):
        tick, inference = time.monotonic(), detector.inference_s
        results = detector([frame['image'] for frame in frames])
        if progress:
            progress()
        timing['detector_s'] += time.monotonic() - tick
        timing['inference_s'] += detector.inference_s - inference
        for frame, det in zip(frames, results):
            det, dropped = ignore_zones.split(det, polygons, remembered)
            ignore_zones.count(state['ignored'], dropped)
            pairs = _pairs(det, cfg['gap_ratio'])
            obs = {'frame_index': state['sampled'], 'time_s': round(frame['time'], 3), 'pts': frame['pts'],
                   'detections': det, 'proximity_pairs': pairs}
            if dropped:
                obs['ignored'] = dropped
            lines.append(json.dumps(obs) + '\n')
            state['sampled'] += 1
            if state['last_time'] is not None:
                gap = frame['time'] - state['last_time']
                state['max_gap_s'] = round(max(gap, state['max_gap_s'] or 0), 4)
            state['last_time'] = frame['time']
            state['next_time'] = sampling.next_time(frame['time'], cfg['sample_fps'])
            hasher.advance(frame['time'])
            groups.idle(obs['time_s'])
            if pairs:
                groups.add(obs, frame['image'])
            if groups.open is None and frame['time'] - state['checkpoint_time'] >= cfg.get('checkpoint_s', CHECKPOINT_SECONDS):
                state['checkpoint_time'] = frame['time']
                checkpoint()

    try:
        while True:
            sampler = sampling.Sampler(path, info, decode_plan, state['next_time'], decode_plan.get('threads', 2), hwaccel)
            try:
                for frame in sampler:
                    pending.append(frame)
                    if len(pending) >= detector.batch:
                        handle(pending); pending = []
                if pending:
                    handle(pending); pending = []
                break
            except sampling.SamplingError as exc:
                if hwaccel is None:
                    raise
                # The hardware decoder failed part-way: finish this file in software from the next sampling time.
                print(f'TraceBrief scan: {hwaccel} decoding failed ({exc}); continuing {path.name} in software.', file=sys.stderr, flush=True)
                if pending:
                    handle(pending); pending = []
                sampling.forget_hwaccel(hwaccel)
                hw_reason = f'{hwaccel} failed part-way ({exc}); software decoding from {state["next_time"]:g} s'
                hwaccel = None
            finally:
                timing['decode_wait_s'] += sampler.stats['decode_wait_s']
                timing['decode_cpu_s'] += sampler.stats['decode_cpu_s'] or 0.0
                state['decode_error'] = sampler.stats.get('decode_error') or state.get('decode_error')
        groups.idle(math.inf)
        checkpoint()
        tick = time.monotonic()
        video_sha256 = hasher.result()  # the bytes the scan read, hashed alongside it; waits only for the rest of the file
        hash_s = time.monotonic() - tick
    finally:
        hasher.stop()  # after result() a no-op; otherwise the thread stops instead of waiting for the decoder
        hasher.thread.join(timeout=5)
        encoder.shutdown(wait=True)
    if file_identity(path) != identity or hasher.read != identity['size']:
        raise ValueError(f'{path.name} changed while it was scanned: its size or modification time is no longer the one '
                         'the scan started with. Its detection is not kept; it is scanned again when it is queued again.')
    duration = info.get('duration') or (state['last_time'] or 0) + 1 / cfg['sample_fps']
    candidates = groups.observations
    extras = {}
    for obs in candidates:
        obs.setdefault('image_path', '')  # images are kept only for the first, peak and last frame of a candidate
        # the decoded images, and the detections that give the candidate's detector confidence
        extras[obs['time_s']] = {k: obs[k] for k in ('source_image', 'look_crop', 'detections') if k in obs}
    events = compact_vision.group_candidates(candidates, duration, cfg['merge_gap_s'], cfg['min_samples'])
    for event in events:
        for evidence in event['evidence']:
            evidence.update(extras.get(evidence['time_s'], {}))
    interval = 1 / cfg['sample_fps']
    warnings = list(WARNINGS)
    tail_warning = None
    advertised = info.get('decode_duration', info.get('duration'))
    last = state['last_time']
    frame_period = 1 / info['fps'] if info.get('fps') else 0.0
    if last is not None and advertised and last + interval + frame_period + sampling.EPSILON < advertised:
        tail_warning = f'Last sampled frame at {last:.2f} s of the advertised {advertised:.2f} s.'
        warnings.append(tail_warning)
    if state.get('decode_error'):
        warnings.append('The decoder reported damaged data in this recording; some frames may be missing.')
    if state['max_gap_s'] and state['max_gap_s'] > 1.5 * interval:
        warnings.append(f"Sampled frames were up to {state['max_gap_s']:g} s apart (sampling interval {interval:g} s); "
                        'short events between them can be missed.')
    wall = time.monotonic() - started
    sampled = state['sampled']
    extra = {'ignore': ignore_zones.record(ignore.get('camera'), zones, state['ignored'], width, height, objects)} \
        if zones or objects else {}
    return {**extra, 'schema_version': '1.0',
            'video': {'path': str(path), 'sha256': video_sha256, 'duration_s': duration, 'fps': info.get('fps'),
                      'width': width, 'height': height, 'start_time': info.get('start_time'),
                      'variable_frame_rate': info.get('variable_rate', False)},
            'model': detector.record, 'settings': {k: v for k, v in cfg.items() if k != 'output_dir'},
            'observations_file': OBSERVATIONS, 'observations_count': sampled, 'events': events,
            'candidate_integrity': candidate_integrity(events),
            'sampling': {'mode': decode_plan['mode'], 'reason': decode_plan['reason'], 'hwaccel': hwaccel,
                         'decode_path': sampling.decode_path(decode_plan['mode'], hwaccel),
                         'hwaccel_reason': hw_reason, 'interval_s': interval, 'keyframe_gap_s': decode_plan.get('keyframe_gap_s'),
                         'max_sample_gap_s': state['max_gap_s'], 'decoder_threads': decode_plan.get('threads', 2),
                         'frame_index': 'sampled-frame number in this file; times are stream timestamps',
                         'resumed_at_s': state['resumed_at'], **({'tail_warning': tail_warning} if tail_warning else {})},
            'timing': {'wall_s': round(wall, 3), 'sampled_frames': sampled, 'model_load_s': round(detector.load_s, 6),
                       'wall_without_model_load_s': round(wall - detector.load_s, 6),
                       'inference_s': round(timing['inference_s'], 6),
                       'inference_ms_per_frame': round(timing['inference_s'] * 1000 / sampled, 3) if sampled else None,
                       'decode_wait_s': round(timing['decode_wait_s'], 3),
                       'decode_cpu_s': round(timing['decode_cpu_s'], 3) if hasattr(os, 'wait4') else None,
                       'detector_s': round(timing['detector_s'], 3), 'evidence_s': round(timing['evidence_s'], 3),
                       'hash_s': round(hash_s, 3), 'hash_read_s': round(hasher.seconds, 3), 'resumed': resumed},
            'warnings': warnings}
