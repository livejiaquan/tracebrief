"""Hardware-free recovery contracts through the real overnight device path and GET handlers."""
import gzip
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from conftest import make_video, needs_ffmpeg
from device_fault_injector import after_checkpoint, child_process, install_runtime, receive, truncate
from test_scan import Clock, handler, make_site
from test_scan_detect import LEVELS
from tracebrief import device_guard, scan, scan_detect, server

pytestmark = needs_ffmpeg
CANDIDATES = [(1.0, 7.0, 2.0), (9.0, 12.0, 10.0)]
HANDOFF = "Detected 2 candidates; the visual checks start once every queued recording has been scanned"
REQUEUE = "Detection configuration changed. Queued to scan again."
USB_LOST = "HAILO_LIBUSB_FAILURE: LIBUSB_ERROR_NO_DEVICE"
WATCHDOG_S = 2.0  # generous: a loaded runner can pause a worker for a second without tripping the watchdog
RESUMING = "TraceBrief restarted. Queued to resume the overnight scan."


@pytest.fixture
def lab(tmp_path, manifest, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    site = make_site(tmp_path, drafts="overnight", stable_seconds=0, decode="all", hwaccel="off", decode_threads=1)
    make_video(tmp_path / "nvr" / "CAM01_20261104_221500.mkv",
               [LEVELS.get(second, 40) for second in range(20)], fps=1, size=(320, 240))
    runtime = tmp_path / "runtime"
    clock = Clock()
    device_guard.reset()

    def start(*, devices=None):
        fake = install_runtime(monkeypatch, runtime, manifest, devices=devices)
        scanner = scan.Scanner(site, runtime, clock=clock, device_state=server.device_health)
        monkeypatch.setattr(server, "SCAN", {"scanner": scanner})
        return fake, scanner

    def restart(*, killed=False):
        # Model process-local state going away. On the hard-kill paths the old state lived in the child.
        device_guard.reset()
        scan.JUST_DETECTED.clear()
        fake, scanner = start()
        if killed:
            boot_server(scanner, monkeypatch)
            with pytest.raises(scan.ScannerBusy, match="already scanning site"):
                scanner.poll()
            clock.now += 3 * max(5, site["poll_seconds"])  # the killed owner's lease expires
        else:
            server.recover_interrupted()
        return fake, scanner

    try:
        yield start, restart, (site, runtime, manifest, clock.now)
    finally:
        device_guard.reset()
        scan.JUST_DETECTED.clear()


def boot_server(scanner, monkeypatch, *, serve=None, pool=None):
    """Use server.main's startup order without binding TCP or claiming work in the background."""
    def noop(*args, **kwargs):
        pass

    with monkeypatch.context() as patch:
        patch.setattr(sys, 'argv', ['tracebrief', '--site', scanner.site['file']])
        patch.setenv('PYTHONUTF8', '1')
        patch.setattr(server, 'SCAN', {'scanner': None})
        patch.setattr(server, 'ThreadingHTTPServer', lambda *_: SimpleNamespace(serve_forever=serve or noop, server_close=noop))
        patch.setattr(server, 'POOL', pool or SimpleNamespace(submit=noop, shutdown=noop))
        patch.setattr(server.workers, 'close_all', noop)
        patch.setattr(signal, 'signal', noop)
        patch.setattr(scan, 'Scanner', lambda *_args, **_kwargs: scanner)
        patch.setattr(scanner, 'start', noop)
        patch.setattr(scanner, 'stop', noop)
        server.main()
        assert server.SCAN['scanner'] is scanner


def assert_hard_kill(process):
    if os.name == 'posix':
        assert process.exitcode == -signal.SIGKILL
    else:
        assert process.exitcode != 0


def get(path, status=200):
    request = handler(path)
    request.do_GET()
    [(code, value)] = request.responses
    assert code == status, value
    return value


def job(job_id):
    return get(f"/api/jobs/{job_id}")


def folder(job_id):
    return server.job_path(job_id).parent


def checkpoint(job_id):
    return folder(job_id) / "vision" / scan_detect.STATE


def status():
    return get("/api/scan/status")


def trace(label, started, current_job, scanner_status):
    print(f"{label}: {time.monotonic() - started:.3f} s; job={current_job['status']}; "
          f"scanner={scanner_status['state']}; message={current_job['message']}; "
          f"paused={(scanner_status['paused'] or {}).get('reason')}", flush=True)


def run_fault_child(pipe, setup, fault):
    site, runtime, manifest, clock = setup
    with pytest.MonkeyPatch.context() as patch:
        fake = install_runtime(patch, runtime, manifest)
        if fault == 'hang':
            patch.setenv('TRACEBRIEF_SCAN_STALL_SECONDS', str(WATCHDOG_S))
        scanner = scan.Scanner(site, runtime, clock=Clock(clock), device_state=server.device_health)
        patch.setattr(server, 'SCAN', {'scanner': scanner})
        assert scanner.poll() == 0
        if fault == 'hang':
            pool = ThreadPoolExecutor(max_workers=1)
            scanner.submit = pool.submit
            blocked = threading.Event()
            loading, loaded = threading.Event(), threading.Event()
            make_vlm = fake.genai_module.VLM

            def slow_load(*args, **kwargs):
                loading.set()
                assert loaded.wait(10)
                return make_vlm(*args, **kwargs)

            # A real device_runtime load with the fake VLM constructor held past the watchdog interval.
            patch.setattr(fake.genai_module, 'VLM', slow_load)
            patch.setattr(server, 'warm_device', lambda: None)
            original_runtime = server.device_runtime

            def load_and_inject():
                device = original_runtime()
                device.detector.timeout_ms = 100

                def hang(submit, bindings, callback, state):
                    task = submit(bindings, callback)

                    def wait(timeout_ms):
                        pipe.send((scanner.current['job'], time.monotonic(), state['next_time'], timeout_ms))
                        blocked.wait()

                    task.wait = wait
                    return task

                after_checkpoint(device, scanner, hang, patch)
                detect_batch = device.detector.detect_batch

                def steady_batches(images):
                    # Several batches together exceed the deadline. Each completion moves it forward.
                    time.sleep(WATCHDOG_S / 4)
                    return detect_batch(images)

                patch.setattr(device.detector, 'detect_batch', steady_batches)
                return device

            patch.setattr(server, 'device_runtime', load_and_inject)

            def serve():
                threading.Thread(target=scanner.run_once, daemon=True).start()
                assert loading.wait(10)
                job_id = scanner.current['job']
                pipe.send(job_id)
                assert pipe.recv() == 'loading'
                pipe.send((job(job_id), status()))
                loaded.set()
                assert pipe.recv() == 'snapshot'
                deadline = time.monotonic() + WATCHDOG_S + 5
                while True:
                    stalled = status()
                    if (stalled['state'] == 'paused' and
                            (stalled['current'] or {}).get('message') == stalled['paused']['reason']):
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
                pipe.send((job(job_id), stalled, get('/api/health')))
                assert pipe.recv() == 'stop'
                device_guard.on_exit(lambda: pipe.send((fake.vdevices[0].released, fake.vlms[0].released)))

            boot_server(scanner, patch, serve=serve, pool=pool)
            raise AssertionError('the guarded shutdown returned instead of exiting')
        else:
            assert fault == 'handoff' and scanner.run_once()
            job_id = scanner.rows()[0]['job_id']
            assert device_guard.armed()
            pipe.send((job_id, job(job_id), status()))
        threading.Event().wait()  # the parent kills this process without running its cleanup


def finish(scanner, job_id):
    for _ in range(5):
        if not scanner.run_once():
            break
    else:
        pytest.fail("the scanner did not settle")
    [row] = scanner.rows()
    assert (row['state'], row['job_id']) == ('done', job_id), row
    assert row['attempts'] == 0
    scan_status = status()
    assert scan_status['state'] == 'idle' and scan_status['paused'] is None
    assert scan_status['queue']['done'] == 1 and not scan_status['failed']
    [job_dir] = (server.RUNTIME / 'jobs').iterdir()
    assert job_dir.name == job_id
    completed = job(job_id)
    assert completed['status'] == 'completed' and completed['phase'] == 'done' and completed['progress'] == 100
    assert completed.get('error') is None
    result = completed['result']
    assert result['backend'] == 'hailo' and list(completed['phases']) == ['detection', 'visual_check', 'draft']
    events = result['events']
    ids = [event['id'] for event in events]
    assert len(ids) == len(set(ids)) == row['candidates']
    assert completed['message'].startswith(f"Overnight scan complete: {len(events)} candidate")
    assert all(event['visual_check']['status'] == 'confirmed' and event['visual_check']['runtime'] == 'hailo'
               and event['generation_method'] == 'ugen300-qwen2-vl-draft' for event in events)
    morning = get('/api/scan/candidates?sort=time')
    assert [(item['job'], item['event']) for item in morning['candidates']] == [(job_id, event_id) for event_id in ids]
    verified = get(f'/api/jobs/{job_id}/verify?video=1')
    assert verified['ok'] and verified['video_checked'] and verified['events'] == len(events), verified
    assert verified['images_checked'] > 0 and verified['observations_checked'] == 2
    with gzip.open(folder(job_id) / 'vision' / scan_detect.OBSERVATIONS, 'rt', encoding='utf-8') as stream:
        observed = [json.loads(line) for line in stream]
    assert [(item['frame_index'], item['time_s']) for item in observed] == [(i, float(i)) for i in range(20)]
    return [(event['start'], event['end'], event['peak']) for event in events]


def lose_device(fake, scanner, monkeypatch, injection):
    assert scanner.poll() == 0  # discover the clip
    runtime = server.device_runtime()

    def lose(submit, bindings, callback, state):
        injection.update(at=time.monotonic(), next_time=state['next_time'])
        fake.job_error = fake.HailoRTStatusException(USB_LOST)
        return submit(bindings, callback)

    after_checkpoint(runtime, scanner, lose, monkeypatch)
    assert not scanner.run_once()
    [row] = scanner.rows()
    job_id = row['job_id']
    assert (row['state'], row['phase'], row['attempts']) == ('queued', 'detection', 0)
    current, stopped = job(job_id), status()
    expected = f"UGen300 detection failed: HailoRTStatusException: {USB_LOST}"
    assert (current['status'], current['message'], current['error']) == ('failed', expected, expected)
    assert stopped['state'] == 'paused' and stopped['paused']['reason'] == expected
    assert stopped['queue']['queued'] == 1 and not stopped['failed']
    assert not scanner.run_once()  # backoff prevents retrying the poisoned runtime
    assert device_guard.armed() and server.DEVICE['runtime'] is runtime
    assert len(fake.vdevices) == 1 and not fake.vdevices[0].released and not fake.vlms[0].released
    assert not runtime.detector.configured  # a failed completion cannot guarantee the batch drained
    assert not (folder(job_id) / 'vision-output.json').exists()
    assert get(f'/api/jobs/{job_id}/verify', status=409)['error'] == 'Analysis has not completed'
    return job_id, current, stopped


def test_device_loss_after_checkpoint_resumes_on_restart(lab, monkeypatch):
    start, restart, _ = lab
    fake, scanner = start()
    injected = {}
    job_id, current, stopped = lose_device(fake, scanner, monkeypatch, injected)
    trace('device loss', injected['at'], current, stopped)
    saved = server.load_json(checkpoint(job_id))
    assert saved['candidates'] and 6 < saved['next_time'] <= 10
    assert saved['next_time'] == injected['next_time']
    fresh, scanner = restart()
    assert status()['paused'] is None and status()['queue']['queued'] == 1
    assert finish(scanner, job_id) == CANDIDATES
    assert len(fresh.vdevices) == 1
    assert job(job_id)['result']['scan']['sampling']['resumed_at_s'] == [saved['next_time']]


def test_hung_detector_pauses_and_resumes_after_guarded_restart(lab):
    start, restart, args = lab
    start()
    with child_process(run_fault_child, args, 'hang') as (process, pipe):
        job_id = receive(pipe)
        time.sleep(WATCHDOG_S * 1.5)
        pipe.send('loading')
        current, loading = receive(pipe)
        assert (current['status'], current['message']) == ('running', 'Loading the UGen300 models')
        assert loading['paused'] is None
        hung_id, entered, next_time, timeout_ms = receive(pipe)
        assert hung_id == job_id and timeout_ms == 100 and timeout_ms < WATCHDOG_S * 1000
        pipe.send('snapshot')
        current, stalled, health = receive(pipe)
        trace('hang at product watchdog', entered, current, stalled)
        assert stalled['state'] == 'paused'
        reason = stalled['paused']['reason']
        assert 'no progress' in reason and 'Restart TraceBrief' in reason
        assert health['last_fault']['message'] == reason
        assert (current['status'], current['message'], current['error']) == ('failed', reason, reason)
        assert stalled['queue']['processing'] == 1 and stalled['current']['job'] == job_id
        assert stalled['current']['message'] == reason
        assert server.load_json(checkpoint(job_id))['next_time'] == next_time
        assert process.is_alive()
        pipe.send('stop')
        assert receive(pipe) == (False, False)
        process.join(5)
        assert process.exitcode == 1  # device_guard.finish reached even though the detector never returned
    _, resumed = restart(killed=True)
    after = job(job_id)
    assert (after['status'], after['message']) == ('queued', RESUMING)
    assert status()['paused'] is None and status()['queue']['processing'] == 1
    assert finish(resumed, job_id) == CANDIDATES
    assert job(job_id)['result']['scan']['sampling']['resumed_at_s'] == [next_time]


def test_sigkill_at_phase_handoff_resumes_without_false_failure(lab):
    start, restart, args = lab
    start()
    with child_process(run_fault_child, args, 'handoff') as (process, pipe):
        job_id, before, stopped = receive(pipe)
        assert (before['status'], before['phase'], before['message']) == ('queued', 'visual_check', HANDOFF)
        assert stopped['state'] == 'idle' and stopped['paused'] is None
        assert stopped['schedule']['phase'] == 'visual_check' and stopped['queue']['processing'] == 1
        original = server.load_json(folder(job_id) / 'scan-events.json')
        original_ids = [candidate['id'] for candidate in original['events']]
        assert len(original_ids) == 2 and process.is_alive()
        killed_at = time.monotonic()
    assert_hard_kill(process)
    fake, scanner = restart(killed=True)
    after, restarted = job(job_id), status()
    trace('SIGKILL to post-startup API', killed_at, after, restarted)
    assert restarted['paused'] is None and restarted['schedule']['phase'] == 'visual_check'
    assert restarted['queue']['processing'] == 1
    assert (after['status'], after['phase'], after['message']) == ('queued', 'visual_check', RESUMING)
    assert after['error'] is None
    assert finish(scanner, job_id) == CANDIDATES
    assert [event['id'] for event in job(job_id)['result']['events']] == original_ids
    assert not any(step[0] == 'detect' for step in fake.timeline)


def until_detection_handoff(start):
    _, scanner = start()
    scanner.poll()
    assert scanner.run_once()
    [row] = scanner.rows()
    assert row['phase'] == 'visual_check' and row['candidates'] == 2
    job_id = row['job_id']
    assert job(job_id)['message'] == HANDOFF
    return job_id


def test_truncated_vision_output_is_requeued_and_rebuilt(lab):
    start, restart, _ = lab
    job_id = until_detection_handoff(start)
    started = time.monotonic()
    truncate(folder(job_id) / 'vision-output.json')
    fake, scanner = restart()
    assert scanner.run_once()
    queued, requeued = job(job_id), status()
    trace('truncated vision-output.json', started, queued, requeued)
    assert (queued['status'], queued['phase'], queued['message'], queued['progress']) == ('queued', 'detection', REQUEUE, 0)
    assert requeued['state'] == 'idle' and requeued['paused'] is None and requeued['schedule']['phase'] == 'detection'
    assert requeued['queue']['processing'] == 1
    assert not (folder(job_id) / 'scan-events.json').exists()
    assert finish(scanner, job_id) == CANDIDATES
    assert job(job_id)['result']['scan']['sampling']['resumed_at_s'] == [20.0]
    assert not any(step[0] == 'detect' for step in fake.timeline)  # reused the valid terminal checkpoint


@pytest.mark.parametrize('corruption', ['truncated JSON', 'same count with changed candidate'])
def test_corrupt_checkpoint_restarts_detection_from_zero(lab, monkeypatch, corruption):
    start, restart, _ = lab
    fake, scanner = start()
    job_id, _, _ = lose_device(fake, scanner, monkeypatch, {})
    started = time.monotonic()
    path = checkpoint(job_id)
    if corruption == 'truncated JSON':
        truncate(path)
    else:
        saved = server.load_json(path)
        assert saved['candidates']
        saved['candidates'][0]['time_s'] += 0.25
        server.write_json(path, saved)
    fresh, scanner = restart()
    assert status()['queue']['queued'] == 1 and status()['paused'] is None
    assert scanner.run_once()
    current, recovered = job(job_id), status()
    trace(f'detection checkpoint with {corruption}', started, current, recovered)
    assert (current['status'], current['message']) == ('queued', HANDOFF)
    assert recovered['state'] == 'idle' and recovered['paused'] is None
    assert finish(scanner, job_id) == CANDIDATES
    assert job(job_id)['result']['scan']['sampling']['resumed_at_s'] == []
    assert sum(step[1] for step in fresh.timeline if step[0] == 'detect') == 20


def test_vision_cache_losing_a_candidate_does_not_seal_incomplete_record(lab):
    start, restart, _ = lab
    job_id = until_detection_handoff(start)
    output = folder(job_id) / 'vision-output.json'
    raw = server.load_json(output)
    raw['events'].pop()
    server.write_json(output, raw)  # valid JSON and unchanged cache key, but the second candidate is gone
    (folder(job_id) / 'scan-events.json').unlink()  # detection output must verify without a handoff
    started = time.monotonic()
    fake, scanner = restart()
    assert scanner.run_once()
    queued = job(job_id)
    assert (queued['status'], queued['phase'], queued['message']) == (
        'queued', 'detection', 'Saved detection failed its candidate integrity check. Queued to scan again.')
    trace('valid JSON with omitted candidate', started, queued, status())
    assert finish(scanner, job_id) == CANDIDATES
    assert sum(step[1] for step in fake.timeline if step[0] == 'detect') == 20


def test_missing_device_at_startup_pauses_then_resumes_on_restart(lab):
    start, restart, _ = lab
    fake, scanner = start(devices=())
    started = time.monotonic()
    server.warm_device()
    health = get('/api/health')
    assert health['state'] == 'failed' and not health['visual_check_available']
    reason = health['error']
    assert 'UGen300 not found: replug the USB-C cable.' in reason
    assert '3 tries over 2 s' in reason
    assert status()['paused'] is None  # warmup has not claimed a job yet
    print(f'missing device warmup: {time.monotonic() - started:.3f} s', flush=True)
    assert scanner.poll() == 0
    started = time.monotonic()
    assert not scanner.run_once()
    [row] = scanner.rows()
    job_id = row['job_id']
    current, paused = job(job_id), status()
    trace('missing device scanner attempt', started, current, paused)
    assert (current['status'], current['message'], current['error']) == ('failed', reason, reason)
    assert paused['state'] == 'paused' and paused['paused']['reason'] == reason
    assert paused['queue']['queued'] == 1 and row['attempts'] == 0 and not fake.vdevices and not fake.timeline
    assert not device_guard.armed() and not scanner.run_once()
    fresh, scanner = restart()
    assert finish(scanner, job_id) == CANDIDATES
    assert get('/api/health')['state'] == 'ready' and len(fresh.vdevices) == 1
    assert job(job_id)['result']['scan']['sampling']['resumed_at_s'] == []
