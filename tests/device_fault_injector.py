"""Test-only fault controls for the existing fake hailo_platform."""
from contextlib import contextmanager
import multiprocessing
import sys

from conftest import make_fake_hailo
from test_hailo_backend import FORKLIFT, PERSON, normalized
from tracebrief import device_guard, hailo_backend, scan_detect, server

CHILD_TIMEOUT_S = 30


def install_runtime(patch, runtime, manifest, *, devices=None):
    fake = make_fake_hailo() if devices is None else make_fake_hailo(devices=devices)
    pair = [[normalized(PERSON, .9)], [normalized(FORKLIFT, .8)]]
    fake.boxes = lambda frame: pair if frame[0, 0, 0] > 165 else [[], []]
    patch.setitem(sys.modules, 'hailo_platform', fake)
    patch.setitem(sys.modules, 'hailo_platform.genai', fake.genai_module)
    patch.setenv('TRACEBRIEF_DEVICE_GUARD', 'on')
    patch.setenv('TRACEBRIEF_BACKEND', 'hailo')
    patch.setenv('TRACEBRIEF_HAILO_MANIFEST', str(manifest))
    patch.setenv('TRACEBRIEF_HAILO_BATCH', '1')
    patch.setenv('TRACEBRIEF_HAILO_DETECTOR', 'detector')
    patch.setenv('TRACEBRIEF_DESCRIBE_FOLLOW_UP', '0')
    patch.setattr(device_guard, 'handle_signals', lambda: None)
    patch.setattr(server, 'RUNTIME', runtime)
    patch.setattr(server, 'DEVICE', {'runtime': None, 'error': None})
    patch.setattr(hailo_backend, 'SCAN_GAP_S', 1.0)
    patch.setattr(scan_detect, 'CHECKPOINT_SECONDS', 1)  # shorten the interval for the synthetic clip

    def forbid_cpu(*args, **kwargs):
        raise AssertionError('attempted CPU inference on the device path')

    for name in ('run_vision_process', 'visual_check', 'generate'):
        patch.setattr(server, name, forbid_cpu)
    return fake


def after_checkpoint(runtime, scanner, inject, patch):
    """Inject once at the next runtime submission after a candidate is durably checkpointed."""
    configured = runtime.detector.configured
    submit = configured.run_async
    fired = False

    def run_async(bindings, callback=None):
        nonlocal fired
        if not fired:
            path = server.job_path(scanner.current['job']).parent / 'vision' / scan_detect.STATE
            if path.is_file():
                state = server.load_json(path)
                if state['candidates']:
                    fired = True
                    return inject(submit, bindings, callback, state)
        return submit(bindings, callback)

    patch.setattr(configured, 'run_async', run_async)


def truncate(path):
    original = path.read_bytes()
    assert len(original) > 8
    path.write_bytes(original[:8])


@contextmanager
def child_process(target, *args):
    """Own a fresh interpreter and reap it with a hard kill even when an assertion fails."""
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=target, args=(child, *args))
    try:
        process.start()
        child.close()
        yield process, parent
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            if process.is_alive():
                process.kill()
            process.join(CHILD_TIMEOUT_S)
            if process.is_alive():
                raise AssertionError('lab child did not exit after kill')


def receive(pipe):
    assert pipe.poll(CHILD_TIMEOUT_S), 'lab child did not reach the fault point or answer the API probe'
    return pipe.recv()
