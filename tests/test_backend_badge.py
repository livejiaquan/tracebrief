"""Workspace behavior in web/app.js, including the backend badge and review controls."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
SCRIPT = (ROOT / "web" / "app.js").read_text(encoding="utf-8")


def run_script(scenario, *, script=SCRIPT.rsplit("\ninit();", 1)[0], setup=""):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    dom = """
const assert = require('node:assert/strict');
const elements = new Map();
function node() {
  return {
    children: [], listeners: {}, style: {}, dataset: {}, value: '', textContent: '', disabled: false,
    addEventListener(type, fn) { this.listeners[type] = fn; },
    replaceChildren(...children) {
      this.children = children;
      if (children[0] instanceof Option) this.value = children[0].value;
    },
    append(...children) { this.children.push(...children); },
    appendChild(child) { this.append(child); },
    setAttribute(name, value) { this[name] = value; },
    getAttribute(name) { return this[name] ?? null; },
    removeAttribute(name) { delete this[name]; },
    querySelectorAll() { return []; },
  };
}
function byId(id) {
  if (!elements.has(id)) elements.set(id, node());
  return elements.get(id);
}
function Option(text, value) { this.text = text; this.value = value; }
const document = { getElementById: byId, createElement: node, querySelectorAll: () => [] };
const window = node();
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
"""
    program = f"{dom}\n{setup}\n{script}\n(async () => {{\n{scenario}\n}})().then(() => process.stdout.write('ok')).catch(error => {{\n"
    program += "console.error(error); process.exitCode = 1;\n});"
    result = subprocess.run(["node"], input=program, capture_output=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "ok", "The scenario did not finish"


@pytest.mark.parametrize("switch_at", [None, "post", "poll", "delay"])
def test_form_translation_preserves_the_open_editor(switch_at):
    run_script("""
const reply = deferred();
const waiting = deferred();
const polling = deferred();
let continuePoll;
globalThis.setTimeout = (callback) => { continuePoll = callback; waiting.resolve(); };
api = path => {
  if (SWITCH_AT === 'poll' || SWITCH_AT === 'delay') {
    if (path.endsWith('/translations')) return Promise.resolve({translating: {status: 'queued'}});
    polling.resolve();
  }
  return reply.promise;
};
state.job = 'first';
state.result = {events: [{id: 'event-001', summary: 'Saved text', translation_state: 'missing'}]};
selectEvent('event-001');
const preparing = prepareForm();
if (SWITCH_AT === 'poll' || SWITCH_AT === 'delay') await waiting.promise;
if (SWITCH_AT === 'poll') {
  continuePoll();
  await polling.promise;
}
if (SWITCH_AT) state.job = 'second';
const selected = state.event;
$('summary').value = 'Unsaved correction';
markDirty();
if (SWITCH_AT === 'delay') continuePoll();
reply.resolve({translating: {status: 'completed'}, result: {
  events: [{id: selected.id, summary: 'Saved text', translation_state: 'current'}],
}});
await preparing;
assert.equal($('prepare-form').disabled, false);
assert.equal($('summary').value, 'Unsaved correction');
assert.equal(state.dirty, true);
assert.equal(state.event, selected);
assert.equal(selected.translation_state, SWITCH_AT ? 'missing' : 'current');
""", setup=f"const SWITCH_AT = {json.dumps(switch_at)};")


@pytest.mark.parametrize("pending_at", ["post", "poll", "error"])
def test_leaving_a_drafting_review_unlocks_the_editor(pending_at):
    run_script("""
const reply = deferred();
const polling = deferred();
const loading = deferred();
const newReview = deferred();
const newJob = {events: [{id: 'event-001', title: 'New review'}]};
state.job = 'first';
state.result = {events: [{id: 'event-001'}], drafts_pending: true};
selectEvent('event-001');
globalThis.setTimeout = (callback) => callback();
api = (path) => {
  if (path === '/api/jobs') return Promise.resolve({id: 'second'});
  if (path === '/api/jobs/second') {
    loading.resolve();
    return newReview.promise;
  }
  if (path === '/api/jobs/first/drafts') {
    if (PENDING_AT !== 'poll') return reply.promise;
    return Promise.resolve({result: {drafts_pending: true}, drafting: {status: 'queued'}});
  }
  polling.resolve();
  return reply.promise;
};
const draftingReview = draftOnOpen('first', 'event-001');
if (PENDING_AT === 'poll') await polling.promise;
assert.equal($('save').disabled, true);
if (PENDING_AT === 'post') {
  previewSource();
  assert.equal($('save').disabled, false);
}
$('search-profile').value = 'fast';
const starting = start({sample_id: 'second'});
await loading.promise;
if (PENDING_AT !== 'post') assert.equal($('save').disabled, true);
newReview.resolve({status: 'completed', result: newJob});
await starting;
const loadedNotice = $('notice').textContent;
if (PENDING_AT === 'error') reply.reject(new Error('Draft failed'));
else reply.resolve({result: {events: [{id: 'event-001', title: 'Old draft'}]}});
await draftingReview;
assert.equal($('save').disabled, false);
assert.equal($('approve').disabled, false);
assert.equal($('dismiss').disabled, false);
assert.equal(state.result, newJob);
assert.equal($('brief-title').value, 'New review');
assert.equal($('notice').textContent, loadedNotice);
""", setup=f"const PENDING_AT = {json.dumps(pending_at)};")


@pytest.mark.parametrize("completed", [False, True])
def test_analysis_keeps_save_and_export_on_the_displayed_recording_until_completion(completed):
    run_script("""
const polled = deferred();
const analysis = deferred();
const original = {id: 'event-001', title: 'First recording'};
const next = {id: 'event-001', title: 'Second recording'};
const patches = [];
state.job = 'first';
state.result = {events: [original]};
selectEvent(original.id);
$('search-profile').value = 'fast';
$('export-dialog').showModal = () => { $('export-dialog').open = true; };
$('export-dialog').close = () => { $('export-dialog').open = false; };
exportStatus = () => {};
api = async (path, options) => {
  if (path === '/api/jobs') return {id: 'second'};
  if (path === '/api/jobs/second') {
    polled.resolve();
    return analysis.promise;
  }
  const body = JSON.parse(options.body);
  patches.push([path, body.title]);
  return {event: {title: body.title, status: 'draft'}, result: {}};
};
const analyzing = start({sample_id: 'second'});
await polled.promise;
$('export').listeners.click();
assert.equal($('export-html').href, '/api/jobs/first/export?format=html');
$('export-dialog').close();
$('brief-title').value = 'Edited first recording';
await save();
analysis.resolve(COMPLETED
  ? {status: 'completed', result: {events: [next]}}
  : {status: 'failed', error: 'Decode failed'});
await analyzing;
assert.equal(state.event, COMPLETED ? next : original);
assert.equal(state.result.events[0], state.event);
$('export').listeners.click();
assert.equal($('export-html').href, `/api/jobs/${COMPLETED ? 'second' : 'first'}/export?format=html`);
await save();
assert.deepEqual(patches, [
  ['/api/jobs/first/events/event-001', 'Edited first recording'],
  COMPLETED
    ? ['/api/jobs/second/events/event-001', 'Second recording']
    : ['/api/jobs/first/events/event-001', 'Edited first recording'],
]);
""", setup=f"const COMPLETED = {json.dumps(completed)};")


def test_a_failed_upload_review_keeps_unsaved_edits_on_the_displayed_recording():
    run_script("""
globalThis.confirm = () => true;
state.job = 'first';
state.result = {events: [{id: 'event-001'}]};
selectEvent('event-001');
$('search-profile').value = 'fast';
$('file').files = [{name: 'another.mp4', type: 'video/mp4'}];
$('review-notes').value = 'Unsaved note';
markDirty();
api = async (path) => {
  if (path === '/api/uploads') return {id: 'upload'};
  if (path === '/api/jobs') return {id: 'second'};
  return {status: 'failed', error: 'Decode failed'};
};
await $('file').listeners.change();
assert.equal(state.dirty, true);
assert.equal($('review-notes').value, 'Unsaved note');
assert.equal(state.job, 'first');
""")


@pytest.mark.parametrize("work", ["typed note", "save", "transcription"])
def test_a_completed_analysis_leaves_the_open_review_and_offers_a_link(work):
    run_script("""
const analysis = deferred();
const patch = deferred();
const original = {id: 'event-001', supervisor_note: {text: 'Saved note'}};
state.job = 'first';
state.result = {events: [original]};
selectEvent(original.id);
state.pendingJob = 'second';
api = (path) => path === '/api/jobs/second' ? analysis.promise : patch.promise;
const analyzing = poll('second', state.request);
let saving;
if (WORK === 'typed note') {
  $('supervisor-note').value = 'Unsaved note';
  $('supervisor-note').listeners.input();
} else if (WORK === 'save') {
  saving = save('reviewed');
} else {
  voice.busy = true;
}
analysis.resolve({status: 'completed', result: {events: [{id: 'event-001'}]}});
await analyzing;
assert.equal(state.job, 'first');
assert.equal(state.event, original);
assert.equal($('supervisor-note').value, WORK === 'typed note' ? 'Unsaved note' : 'Saved note');
assert.equal($('completed-analysis').hidden, false);
assert.equal($('completed-analysis').href, '?review=second');
if (saving) {
  patch.resolve({event: {status: 'reviewed', supervisor_note: original.supervisor_note}, result: {}});
  await saving;
  assert.equal(state.event.status, 'reviewed');
}
""", setup=f"const WORK = {json.dumps(work)};")


@pytest.mark.parametrize("status", ["reviewed", "dismissed"])
def test_saving_text_keeps_the_decision_until_reopened(status):
    run_script("""
const candidate = {id: 'event-001', status: STATUS};
if (STATUS === 'dismissed') candidate.dismiss_reason = {code: 'duplicate'};
state.job = 'first';
state.result = {events: [candidate]};
selectEvent(candidate.id);
const edits = [];
api = async (path, options) => {
  const body = JSON.parse(options.body);
  edits.push(body);
  return {event: body.status === 'draft' ? {status: 'draft'} : {...candidate}, result: {}};
};
$('review-notes').value = 'Checked a second camera.';
await $('save').listeners.click();
assert.equal(edits[0].reviewer_notes, 'Checked a second camera.');
assert.equal('status' in edits[0], false);
assert.equal('dismiss_reason' in edits[0], false);
assert.equal(state.event.status, STATUS);
assert.equal($('reopen').hidden, false);
await $('reopen').listeners.click();
assert.equal(edits[1].status, 'draft');
assert.equal(state.event.status, 'draft');
assert.equal(state.event.dismiss_reason, undefined);
assert.equal($('dismiss-reason').value, '');
assert.equal($('reopen').hidden, true);
""", setup=f"const STATUS = {json.dumps(status)};")


@pytest.mark.parametrize("transcript", ["", " \t\n"])
def test_a_silent_recording_leaves_the_existing_note_alone(transcript):
    run_script("""
state.job = 'first';
state.result = {events: [{id: 'event-001', supervisor_note: {text: 'Keep this note'}}]};
selectEvent('event-001');
if (TRANSCRIPT.length) {
  voice.pending = {audio_sha256: 'previous-audio', language: 'en'};
  $('voice-state').textContent = 'Draft transcript';
  markDirty();
}
const before = currentNote();
const badge = $('voice-state').textContent;
const dirty = state.dirty;
api = async () => ({status: 'done', transcript: TRANSCRIPT, audio_sha256: 'silent-audio'});
await sendVoice('first', 'event-001', {type: 'audio/webm'}, 'note.webm');
assert.deepEqual(currentNote(), before);
assert.equal(state.dirty, dirty);
assert.equal($('voice-state').textContent, badge);
assert.equal($('voice-status').textContent, 'No speech was recognised. Record again or type the note.');
""", setup=f"const TRANSCRIPT = {json.dumps(transcript)};")


@pytest.mark.parametrize("form", [False, True])
def test_pdf_export_shows_the_print_error_and_links_to_matching_html(form):
    run_script("""
const link = $(FORM ? 'export-form-pdf' : 'export-pdf');
const pdf = FORM ? 'form-pdf&lang=en' : 'pdf';
const html = FORM ? 'form&lang=en' : 'html';
state.job = 'first';
state.result = {events: []};
state.formLang = 'en';
$('export-dialog').showModal = () => {};
exportStatus = () => {};
$('export').listeners.click();
const requests = [];
const exports = '/api/jobs/first/export?format=';
globalThis.fetch = async (url) => {
  requests.push(url);
  return {ok: false, status: 503, json: async () => ({error: 'Chromium could not print.'})};
};
let prevented = false;
const click = {preventDefault: () => { prevented = true; }};
link.setAttribute('aria-disabled', 'true');
await link.listeners.click?.(click);
assert.equal(prevented, true);
assert.deepEqual(requests, []);
link.setAttribute('aria-disabled', 'false');
await link.listeners.click(click);
assert.deepEqual(requests, [exports + pdf]);
assert.match($('pdf-status').textContent, /Chromium could not print/);
assert.equal($('pdf-status').children[0].href, exports + html);
""", setup=f"const FORM = {json.dumps(form)};")


def test_pdf_export_downloads_the_response_using_the_server_filename():
    run_script("""
const downloads = [];
const released = [];
const blob = new Blob(['%PDF-1.7'], {type: 'application/pdf'});
document.createElement = () => ({
  click() { downloads.push([this.href, this.download]); },
});
URL.createObjectURL = (data) => {
  assert.equal(data, blob);
  return 'blob:pdf';
};
URL.revokeObjectURL = (url) => released.push(url);
globalThis.setTimeout = (callback) => callback();
globalThis.fetch = async () => ({ok: true, blob: async () => blob,
  headers: new Headers({'Content-Disposition': 'attachment; filename="TraceBrief-first.pdf"'})});
const link = $('export-pdf');
link.href = '/api/jobs/first/export?format=pdf';
link.setAttribute('aria-disabled', 'false');
await link.listeners.click?.({preventDefault() {}});
assert.deepEqual(downloads, [['blob:pdf', 'TraceBrief-first.pdf']]);
assert.deepEqual(released, ['blob:pdf']);
""")


def test_every_morning_list_gap_has_a_visible_caveat():
    run_script("""
const candidate = {event: 'event-001', verdict: 'confirmed', distance_m: 0.7, closing_mps: 1.4, ttc_s: 0.5};
const other = {...candidate, event: 'event-002', distance_m: 0.9};
renderNightList([{...candidate, camera_name: 'Dock', best: candidate.event, candidate_count: 2,
  candidates: [candidate, other], verdicts: {confirmed: 2}}]);
const gapLines = node => [
  ...(node.className === 'ground-line' ? [node.textContent] : []),
  ...node.children.flatMap(gapLines),
];
const lines = gapLines($('night-list'));
assert.equal(lines.length, 3);
for (const [index, line] of lines.entries()) {
  assert.match(line, /Closest estimated gap in sampled frames/);
  assert.ok(line.includes(index === 2 ? '0.9 m' : '0.7 m'));
  assert.ok(line.includes('Image estimate · actual clearance may be smaller'));
  assert.ok(line.includes('Forklift speed toward person 1.4 m/s'));
  assert.doesNotMatch(line, /TTC|time to contact|0\\.5 s/i);
}
""")


def test_scan_status_shows_the_last_files_decode_warning():
    run_script("""
api = async () => ({
  enabled: true, state: 'idle', queue: {done: 1, failed: 0}, session: {}, site: {watch: 'recordings'},
  last: {file: 'clip.mkv', candidates: 0, stats: {sampling: {mode: 'keyframes',
    tail_warning: 'Last sampled frame at 3.00 s of the advertised 6.00 s.'}}},
});
await loadScanStatus();
const rows = $('scan-status').children.map((item) => item.textContent);
assert.ok(rows.some((row) => row.includes('clip.mkv') && row.includes('Last sampled frame at 3.00 s')));
""")


def test_scan_throughput_uses_the_elapsed_time():
    run_script("""
api = async () => ({
  enabled: true, state: 'idle', queue: {done: 2, failed: 0}, site: {watch: 'recordings'},
  session: {files: 2, footage_s: 120, processing_s: 120, realtime_factor: 1, elapsed_s: 60, elapsed_realtime_factor: 2},
});
await loadScanStatus();
const rows = $('scan-status').children.map((item) => item.textContent);
assert.ok(rows.includes('2 min 00 s of footage in 1 min 00 s elapsed (2× real time) this session'), rows.join(' | '));
""")


NIGHT = """
const candidate = {review_status: 'draft'};
const night = (done) => ({enabled: true, night: '2026-11-04', nights: ['2026-11-04'],
  site: {name: 'Warehouse', utc_offset: '+08:00'},
  summary: {cameras: 1, cameras_scanned: ['dock'], files_done: done, files_pending: 1 - done, counts: {total: done}},
  candidates: done ? [candidate] : [],
  events: done ? [{camera_name: 'Dock', verdict: 'confirmed', candidate_count: 1, candidates: [candidate]}] : [],
  grid: {rows: [], hours: []}});
"""


def test_the_first_overnight_load_does_not_miss_a_file_finishing_between_its_requests():
    run_script(NIGHT + """
globalThis.location = {search: ''};
let tick;
globalThis.setInterval = (callback) => { tick = callback; return 1; };
$('view-overnight').classList = {add() {}};
let done = 0;
api = async (path) => {
  if (path.startsWith('/api/scan/static')) return {suggestions: []};
  const answer = path === '/api/scan/status'
    ? {enabled: true, state: 'scanning', session: {}, site: {watch: 'nvr'},
       queue: {queued: 0, processing: 1 - done, waiting: 0, done, failed: 0, skipped: 0}}
    : night(done);
  done = 1;  // the night's last file finishes right after the page's first request
  return answer;
};
await initOvernight();
await tick();
for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setImmediate(resolve));
assert.equal($('night-count').textContent, 1);
""")


def test_a_night_still_scanning_with_no_candidates_says_none_found_so_far():
    run_script(NIGHT + """
renderNight(night(0));
assert.equal($('night-notice').textContent, 'None found so far: 1 recording of this night still to scan.');
renderNight({...night(0), summary: {...night(0).summary, files_done: 1, files_pending: 0}});
assert.match($('night-notice').textContent, /^No candidates were found this night/);
""")


@pytest.mark.parametrize("event", ["focus", "pageshow"])
def test_returning_to_the_morning_list_refreshes_the_selected_night(event):
    run_script("""
globalThis.location = {search: '?night=2026-11-03'};
globalThis.setInterval = () => 1;
$('view-overnight').classList = {add() {}};
$('filter-camera').value = 'dock';
$('filter-verdict').value = 'confirmed';
$('filter-sort').value = 'time';
const paths = [];
let reviewed = false;
api = async (path) => {
  if (path.startsWith('/api/scan/static')) return {suggestions: []};
  if (path === '/api/scan/status') return {enabled: false};
  paths.push(path);
  const candidate = {review_status: reviewed ? 'reviewed' : 'draft'};
  return {enabled: true, night: '2026-11-03', nights: ['2026-11-04', '2026-11-03'],
    site: {name: 'Warehouse', utc_offset: '+08:00'},
    summary: {cameras: 1, cameras_scanned: ['dock'], files_done: 1, counts: {total: 1}},
    candidates: [candidate],
    events: [{camera_name: 'Dock', verdict: 'confirmed', candidate_count: 1, candidates: [candidate]}],
    grid: {rows: [], hours: []},
  };
};
await initOvernight();
const label = () => $('night-list').children[0].children[0].children[2].children[2].children[1].textContent;
assert.equal(label(), '● Needs review');
reviewed = true;
await window.listeners[EVENT]?.({persisted: true});
assert.equal(label(), '✓ Reviewed');
assert.deepEqual(paths, Array(2).fill('/api/scan/candidates?night=2026-11-03&camera=dock&verdict=confirmed&sort=time'));
""", setup=f"const EVENT = {json.dumps(event)};")


@pytest.mark.parametrize("switch_to", ["candidate", "job"])
def test_microphone_permission_is_requested_once_for_the_original_candidate(switch_to):
    run_script("""
const permission = deferred();
let requests = 0, stopped = 0, recordings = 0;
Object.defineProperty(globalThis, 'navigator', {value: {mediaDevices: {
  getUserMedia() { requests++; return permission.promise; },
}}});
globalThis.MediaRecorder = class {
  addEventListener() {}
  start() { recordings++; }
};
globalThis.setInterval = () => 1;
byId('voice-record').classList = {add() {}};
state.job = 'first';
state.result = {events: [{id: 'event-001'}, {id: 'event-002'}]};
voice.available = true;
selectEvent('event-001');
const recording = toggleRecording();
const duplicate = toggleRecording();
if (SWITCH_TO === 'candidate') selectEvent('event-002');
else state.job = 'second';
permission.resolve({getTracks: () => [{stop() { stopped++; }}]});
await Promise.all([recording, duplicate]);
assert.equal(requests, 1);
assert.equal(stopped, 1);
assert.equal(recordings, 0);
assert.equal($('voice-record').disabled, false);
""", setup=f"const SWITCH_TO = {json.dumps(switch_to)};")


@pytest.mark.parametrize("target", ["draft", "reviewed", "dismissed"])
def test_pending_transcription_blocks_review_actions(target):
    run_script("""
state.job = 'first';
state.result = {events: [{id: 'event-001', status: 'draft'}]};
selectEvent('event-001');
$('dismiss-reason').value = 'duplicate';
const reply = deferred();
const patches = [];
api = (path, options) => {
  if (options.method === 'POST') return reply.promise;
  patches.push(JSON.parse(options.body));
  return Promise.resolve({event: {status: TARGET}, result: {}});
};
const transcription = sendVoice('first', 'event-001', {type: 'audio/webm'}, 'note.webm');
const locked = ['save', 'approve', 'dismiss'].map(id => $(id).disabled);
await save(TARGET);
reply.resolve({status: 'done', transcript: 'Spoken note', audio_sha256: 'hash'});
await transcription;
assert.deepEqual(locked, [true, true, true]);
assert.deepEqual(patches, []);
assert.equal($('supervisor-note').value, 'Spoken note');
assert.deepEqual(['save', 'approve', 'dismiss'].map(id => $(id).disabled), [false, false, false]);
await save(TARGET);
assert.equal(patches[0].supervisor_note.text, 'Spoken note');
assert.equal(patches[0].supervisor_note.audio_sha256, 'hash');
""", setup=f"const TARGET = {json.dumps(target)};")


@pytest.mark.parametrize("outcome", ["saved", "confirm"])
def test_a_late_save_leaves_the_new_candidate_editor_alone(outcome):
    run_script("""
const response = deferred();
const paths = [];
let confirmations = 0;
globalThis.confirm = () => { confirmations++; return true; };
state.job = 'first';
state.result = {events: [
  {id: 'event-001', title: 'First candidate'},
  {id: 'event-002', title: 'Second candidate', supervisor_note: {text: 'Second note'}},
]};
selectEvent('event-001');
api = (path, options) => {
  assert.equal(options.method, 'PATCH');
  paths.push(path);
  return paths.length === 1 ? response.promise : Promise.resolve({event: {status: 'reviewed'}, result: {}});
};
const saving = save('reviewed');
selectEvent('event-002', false);
$('summary').value = 'Unsaved second summary';
markDirty();
if (OUTCOME === 'saved') {
  response.resolve({event: {id: 'event-001', status: 'reviewed', supervisor_note: {text: 'First note'}},
    result: {record_chain: [{sha256: 'updated'}], record_head: 'updated', review_status: 'partially-reviewed'}});
} else {
  response.reject(Object.assign(new Error('Confirmation required'), {status: 409,
    body: {confirm: 'accept_unsupported', unsupported: ['First summary']}}));
}
await saving;
assert.equal(state.event.id, 'event-002');
assert.equal($('supervisor-note').value, 'Second note');
assert.equal($('summary').value, 'Unsaved second summary');
assert.equal(state.dirty, true);
assert.equal(confirmations, 0);
assert.deepEqual(paths, ['/api/jobs/first/events/event-001']);
if (OUTCOME === 'saved') {
  assert.equal(state.result.record_head, 'updated');
  assert.deepEqual(state.result.record_chain, [{sha256: 'updated'}]);
  assert.equal(state.result.review_status, 'partially-reviewed');
  assert.match($('queue-status').textContent, /^1 of 2/);
  selectEvent('event-001', false);
  assert.equal($('brief-status').textContent, '✓ Reviewed');
  assert.equal($('supervisor-note').value, 'First note');
}
""", setup=f"const OUTCOME = {json.dumps(outcome)};")


def test_pending_microphone_permission_blocks_saving():
    run_script("""
const permission = deferred();
Object.defineProperty(globalThis, 'navigator', {value: {mediaDevices: {
  getUserMedia: () => permission.promise,
}}});
globalThis.MediaRecorder = class {};
state.job = 'first';
state.result = {events: [{id: 'event-001'}]};
selectEvent('event-001');
const patches = [];
api = async (path) => { patches.push(path); return {event: {status: 'draft'}, result: {}}; };
const recording = toggleRecording();
assert.equal($('save').disabled, true);
await save();
permission.reject(new Error('Microphone denied'));
await recording;
assert.deepEqual(patches, []);
assert.equal($('save').disabled, false);
""")


def test_pending_save_blocks_voice_start_and_export():
    run_script("""
const response = deferred();
Object.defineProperty(globalThis, 'navigator', {value: {mediaDevices: {
  getUserMedia() { assert.fail('The microphone was requested during a save'); },
}}});
globalThis.MediaRecorder = class {};
state.job = 'first';
state.result = {events: [{id: 'event-001'}]};
voice.available = true;
selectEvent('event-001');
const methods = [];
api = (path, options) => {
  methods.push(options.method);
  return response.promise;
};
$('export-dialog').showModal = () => { assert.fail('Export opened during a save'); };
const saving = save();
assert.equal($('voice-record').disabled, true);
assert.equal($('voice-upload').disabled, true);
await toggleRecording();
const voiceUpload = sendVoice('first', 'event-001', {type: 'audio/webm'}, 'note.webm');
$('export').listeners.click();
assert.deepEqual(methods, ['PATCH']);
response.resolve({event: {status: 'draft'}, result: {}});
await Promise.all([saving, voiceUpload]);
assert.equal($('voice-record').disabled, false);
assert.equal($('export').disabled, false);
""")


def test_pending_transcription_blocks_export_before_the_transcript_arrives():
    run_script("""
const response = deferred();
state.job = 'first';
state.result = {events: [{id: 'event-001'}]};
selectEvent('event-001');
api = () => response.promise;
let opened = false;
$('export-dialog').showModal = () => { opened = true; };
const transcription = sendVoice('first', 'event-001', {type: 'audio/webm'}, 'note.webm');
$('export').listeners.click();
assert.equal(opened, false);
assert.equal($('export').disabled, true);
response.resolve({status: 'done', transcript: 'Spoken note', audio_sha256: 'hash'});
await transcription;
assert.equal($('export').disabled, false);
""")


def test_switching_candidates_during_drafting_keeps_new_observations_read_only():
    run_script("""
const response = deferred();
const first = {id: 'event-001'};
const second = {id: 'event-002', observations: [{id: 'event-002-obs-1', time: 2, text: 'Original'}]};
state.job = 'first';
state.result = {events: [first, second], drafts_pending: true};
selectEvent(first.id);
const methods = [];
api = (path, options) => {
  methods.push(options.method);
  if (options.method === 'POST') return response.promise;
  return Promise.resolve({event: {status: 'draft'}, result: {}});
};
const pending = draftOnOpen('first', first.id);
const observations = $('observations');
let disabledWhenAdded;
observations.append = row => {
  disabledWhenAdded = row.children[1].disabled;
  observations.children.push(row);
};
selectEvent(second.id);
await save();
assert.equal(disabledWhenAdded, true);
assert.deepEqual(methods, ['POST']);
response.resolve({result: {events: [first, second]}});
await pending;
assert.equal(state.event.id, second.id);
assert.equal(observations.children[0].children[1].disabled, false);
""")


def test_translation_refreshes_the_export_chain_head_without_rechecking_video():
    run_script("""
const oldHead = 'a'.repeat(64);
const newHead = 'b'.repeat(64);
const paths = [];
state.job = 'first';
state.result = {events: [{id: 'event-001', translation_state: 'missing'}],
  record_head: {entries: 1, sha256: oldHead}};
$('export-dialog').open = true;
api = async (path, options) => {
  paths.push(path);
  if (path === '/api/health') return {form_translation_available: true};
  if (path.endsWith('/verify?video=1')) return {ok: true, entries: 1, head: oldHead, video_checked: true};
  if (path.endsWith('/verify')) return {ok: true, entries: 2, head: newHead, video_checked: false};
  assert.equal(options.method, 'POST');
  return {translating: {status: 'completed'}, result: {
    events: [{id: 'event-001', translation_state: 'current'}],
    record_head: {entries: 2, sha256: newHead},
  }};
};
await exportStatus();
assert.match($('chain-status').textContent, /head a{16}/);
await prepareForm();
assert.match($('chain-status').textContent, /2 entries, head b{16}/);
assert.deepEqual(paths, ['/api/health', '/api/jobs/first/verify?video=1',
  '/api/jobs/first/translations', '/api/jobs/first/verify']);
""")


def test_the_header_has_no_fixed_backend_label():
    assert "HOST PROTOTYPE" not in PAGE
    assert 'id="backend-badge"' in PAGE
    assert "showBackend();" in SCRIPT.split("async function init() {", 1)[1].split("}", 1)[0]


def badge_function() -> str:
    match = re.search(r"^function backendBadge\(health\) \{.*?^\}", SCRIPT, re.S | re.M)
    assert match, "backendBadge(health) is missing from web/app.js"
    return match.group(0)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_fault_after_ready_shows_on_the_badge_until_a_job_completes():
    fault = {"backend": "hailo", "state": "ready", "hardware": "UGen300",
             "last_fault": {"at": "2026-12-02T10:00:00Z", "message": "The detector was shut down after a failed batch"}}
    done = {"backend": "hailo", "state": "ready", "hardware": "UGen300", "last_fault": None, "last_job_at": "2026-12-02T10:05:00Z"}
    program = f"{badge_function()}\nprocess.stdout.write(JSON.stringify([backendBadge({json.dumps(fault)}), backendBadge({json.dumps(done)})]));"
    first, second = json.loads(subprocess.run(["node", "-e", program], capture_output=True, encoding="utf-8", check=True).stdout)
    assert (first["text"], first["kind"]) == ("UGEN300 · FAULT", "fault")
    assert "failed batch" in first["title"]
    assert second["kind"] == "device" and "2026-12-02T10:05:00Z" in second["title"]


def test_health_poll_recovers_from_timeout_network_and_http_errors():
    run_script("""
const timers = new Map();
let id = 0;
globalThis.setTimeout = (callback, delay) => { timers.set(++id, {callback, delay}); return id; };
globalThis.clearTimeout = (timer) => timers.delete(timer);
function nextTimer() {
  assert.equal(timers.size, 1);
  const [key, timer] = timers.entries().next().value;
  timers.delete(key);
  return timer;
}
const badge = $('backend-badge');
globalThis.fetch = async (path, {signal}) => new Promise((resolve, reject) => {
  signal.addEventListener('abort', () => reject(signal.reason), {once: true});
});
const hung = showBackend();
const deadline = nextTimer();
assert.equal(deadline.delay, 4000);
deadline.callback();
await hung;
assert.equal(badge.textContent, 'SERVER NOT RESPONDING');
assert.match($('voice-availability').textContent, /unknown/i);
globalThis.fetch = async () => { throw new TypeError('offline'); };
await nextTimer().callback();
assert.equal(badge.textContent, 'SERVER NOT RESPONDING');
globalThis.fetch = async () => ({ok: false, status: 503, json: async () => ({error: 'Unavailable'})});
await nextTimer().callback();
assert.equal(badge.textContent, 'SERVER ERROR');
assert.match(badge.title, /503/);
globalThis.fetch = async () => ({ok: true, json: async () => ({backend: 'hailo', state: 'ready'})});
await nextTimer().callback();
assert.equal(badge.textContent, 'UGEN300 DEVICE');
assert.equal(nextTimer().delay, 15000);
""")


def test_health_carries_the_last_fault_and_clears_it_when_a_device_job_completes(monkeypatch):
    from tracebrief import server
    monkeypatch.setattr(server, "DEVICE", {"runtime": None, "error": None})
    clock = iter(range(4))
    monkeypatch.setattr(server.time, "monotonic", lambda: next(clock))
    old_job_started = server.time.monotonic()
    server.note_fault(RuntimeError("USB transfer failed"))
    fault = server.device_health()["last_fault"]
    assert fault["message"] == "USB transfer failed"
    server.device_job_done(old_job_started)
    health = server.device_health()
    assert health["last_fault"] == fault and health["last_job_at"]
    server.device_job_done(server.time.monotonic())
    health = server.device_health()
    assert health["last_fault"] is None and health["last_job_at"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("health, text, kind", [
    ({"backend": "cpu", "hardware": "host-cpu"}, "HOST CPU", "cpu"),
    ({"backend": "hailo", "state": "ready", "hardware": "ASUS UGen300 (Hailo-10H) · HailoRT 5.3.2"}, "UGEN300 DEVICE", "device"),
    ({"backend": "hailo", "state": "not-loaded", "hardware": "UGen300 not loaded"}, "UGEN300 · LOADING", "loading"),
    ({"backend": "hailo", "state": "failed", "error": "No UGen300 found"}, "UGEN300 · NOT READY", "fault"),
    (None, "BACKEND UNKNOWN", "unknown"),
])
def test_the_badge_follows_the_health_answer(health, text, kind):
    program = f"{badge_function()}\nprocess.stdout.write(JSON.stringify(backendBadge({json.dumps(health)})));"
    badge = json.loads(subprocess.run(["node", "-e", program], capture_output=True, encoding="utf-8", check=True).stdout)
    assert (badge["text"], badge["kind"]) == (text, kind)
    if kind == "device":
        assert badge["title"].startswith(health["hardware"])
    if kind == "fault":
        assert badge["title"] == health["error"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_search_profile_picker_renders_fast_v4_from_the_api():
    match = re.search(r"^async function loadProfiles\(\) \{.*?^\}", SCRIPT, re.S | re.M)
    assert match
    program = match.group(0) + """
const select = { replaceChildren(...options) { this.options = options; } };
const help = {};
const $ = (id) => id === 'search-profile' ? select : help;
const state = {};
const api = async () => ({
  default: 'fast-v4',
  profiles: [{ id: 'fast-v4', label: 'Fast search · detector v4' }],
});
function Option(label, value) { this.label = label; this.value = value; }
function busy() {}
function profileHelp() {}
loadProfiles().then(() => process.stdout.write(JSON.stringify(select)));
"""
    select = json.loads(subprocess.run(["node", "-e", program], capture_output=True, encoding="utf-8", check=True).stdout)
    assert select == {"value": "fast-v4", "options": [{"value": "fast-v4", "label": "Fast search · detector v4"}]}


def test_health_reports_the_backend_the_badge_reads(tmp_path, monkeypatch):
    from tracebrief import server
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "cpu")
    assert server.backend() == "cpu"
    monkeypatch.setattr(server, "DEVICE", {"runtime": None, "error": "No UGen300 found"})
    health = server.device_health()
    assert (health["backend"], health["state"], health["error"]) == ("hailo", "failed", "No UGen300 found")


def test_a_note_edited_while_saving_is_not_overwritten_by_the_reply():
    run_script("""
const reply = deferred();
state.job = 'job';
state.result = {events: [{id: 'event-001', title: 'First'}]};
selectEvent('event-001');
$('supervisor-note').value = 'First version';
$('supervisor-note').listeners.input();
api = () => reply.promise;
const saving = save();
$('supervisor-note').value = 'Newer version';
$('supervisor-note').listeners.input();
reply.resolve({event: {id: 'event-001', status: 'draft', supervisor_note: {text: 'First version'}}, result: {}});
await saving;
assert.equal($('supervisor-note').value, 'Newer version');
assert.equal(state.dirty, true);
assert.match($('save-status').textContent, /edited this again while saving/);
// An untouched form is still refreshed and marked clean.
const again = deferred();
api = () => again.promise;
const second = save();
again.resolve({event: {id: 'event-001', status: 'draft', supervisor_note: {text: 'Newer version'}}, result: {}});
await second;
assert.equal(state.dirty, false);
assert.equal($('save-status').textContent, 'Changes saved.');
""")


@pytest.mark.parametrize("change", ["edit", "reselect"])
def test_coverage_reply_is_discarded_when_the_editor_changes(change):
    run_script("""
const preview = deferred();
const savedCoverage = {total: 1, supported: 1, state: 'linked', sentences: [
  {text: 'Saved overview', supported: true, links: []},
]};
state.job = 'job';
state.result = {events: [
  {id: 'event-001', summary: 'Saved overview', evidence_coverage: savedCoverage}, {id: 'event-002'},
]};
selectEvent('event-001');
let sendPreview;
globalThis.setTimeout = callback => { sendPreview = callback; };
api = (path, options) => {
  assert.equal(JSON.parse(options.body).summary, 'First edit');
  return preview.promise;
};
$('summary').value = 'First edit';
$('summary').listeners.input();
const pending = sendPreview();
if (CHANGE === 'edit') {
  $('summary').value = 'Second edit';
  $('summary').listeners.input();
} else {
  selectEvent('event-002', false);
  selectEvent('event-001', false);
  $('review-notes').listeners.input(); // Back at the same revision number in a different selection.
}
preview.resolve({total: 1, supported: 0, state: 'unlinked', sentences: [
  {text: 'First edit', supported: false},
]});
await pending;
assert.equal($('coverage-list').children[0].children[0].textContent, 'Saved overview');
""", setup=f"const CHANGE = {json.dumps(change)};")


def test_a_dismissal_reason_changed_while_saving_remains_unsaved():
    run_script("""
const reply = deferred();
state.job = 'job';
state.result = {events: [{id: 'event-001', status: 'draft'}]};
selectEvent('event-001');
$('dismiss-reason').value = 'duplicate';
$('dismiss-reason').listeners.change();
const requests = [];
api = (path, options) => {
  const edit = JSON.parse(options.body);
  requests.push(edit);
  return requests.length === 1 ? reply.promise : Promise.resolve({
    event: {status: 'dismissed', dismiss_reason: {code: edit.dismiss_reason}}, result: {},
  });
};
const saving = $('dismiss').listeners.click();
$('dismiss-reason').value = 'camera-artefact';
$('dismiss-reason').listeners.change();
reply.resolve({event: {status: 'dismissed', dismiss_reason: {code: 'duplicate'}}, result: {}});
await saving;
assert.equal(state.event.dismiss_reason.code, 'duplicate');
assert.equal($('dismiss-reason').value, 'camera-artefact');
assert.equal(state.dirty, true);
assert.match($('save-status').textContent, /edited this again while saving/);
assert.match($('brief-status').textContent, /saved version/);
assert.match($('coverage-badge').textContent, /saved version/);
let exported = false;
$('export-dialog').showModal = () => { exported = true; };
$('save').focus = () => {};
$('export').listeners.click();
assert.equal(exported, false);
await $('save').listeners.click();
assert.equal(requests[1].dismiss_reason, 'camera-artefact');
assert.equal('status' in requests[1], false);
assert.equal(state.dirty, false);
""")


@pytest.mark.parametrize("edit_after_return", [False, True])
def test_switching_away_and_back_during_save_refreshes_stale_fields_before_review(edit_after_return):
    run_script("""
const reply = deferred();
state.job = 'job';
state.result = {events: [
  {id: 'event-001', title: 'Original title', summary: 'Original overview'},
  {id: 'event-002', title: 'Other candidate'},
]};
selectEvent('event-001');
$('brief-title').value = 'Corrected title';
$('brief-title').listeners.input();
const requests = [];
api = (path, options) => {
  const edit = JSON.parse(options.body);
  requests.push(edit);
  return requests.length === 1 ? reply.promise : {event: edit, result: {}};
};
const saving = $('save').listeners.click();
selectEvent('event-002', false);
selectEvent('event-001', false);
assert.equal($('brief-title').value, 'Original title');
if (EDIT_AFTER_RETURN) {
  $('review-notes').value = 'New reviewer note';
  $('review-notes').listeners.input();
}
reply.resolve({event: {status: 'draft', title: 'Corrected title', summary: 'Saved overview'}, result: {}});
await saving;
assert.equal($('brief-title').value, 'Corrected title');
assert.equal($('summary').value, 'Saved overview');
assert.equal(state.dirty, EDIT_AFTER_RETURN);
await $('approve').listeners.click();
assert.equal(requests[1].status, 'reviewed');
assert.equal(requests[1].title, 'Corrected title');
assert.equal(requests[1].summary, 'Saved overview');
assert.equal(requests[1].reviewer_notes, EDIT_AFTER_RETURN ? 'New reviewer note' : '');
""", setup=f"const EDIT_AFTER_RETURN = {json.dumps(edit_after_return)};")


def test_health_does_not_replace_transcription_feedback_or_disable_stop():
    run_script("""
state.job = 'job';
state.result = {events: [{id: 'event-001'}]};
selectEvent('event-001');
voiceHealth({voice_notes: {available: true}});
api = async () => ({status: 'done', transcript: '有�', unreadable_characters: 1, audio_sha256: 'hash'});
await sendVoice('job', 'event-001', {type: 'audio/webm'}, 'note.webm');
const warning = $('voice-status').textContent;
assert.match(warning, /could not be decoded/);
voiceHealth({voice_notes: {available: false, reason: 'Whisper HEF is missing.'}});
assert.equal($('voice-status').textContent, warning);
assert.match($('voice-status').className, /error/);
assert.equal($('voice-availability').textContent, 'Whisper HEF is missing.');
assert.equal($('voice-record').disabled, true);
voiceHealth({voice_notes: {available: true}});
assert.equal($('voice-status').textContent, warning);
assert.equal($('voice-availability').textContent, '');
let stopped = false;
voice.recorder = {stop() { stopped = true; }};
voiceHealth(null);
assert.match($('voice-availability').textContent, /unknown/i);
assert.equal($('voice-record').disabled, false);
assert.equal($('voice-upload').disabled, true);
await $('voice-record').listeners.click();
assert.equal(stopped, true);
""")


def test_leaving_a_candidate_clears_voice_feedback_and_ignores_its_queued_and_failed_replies():
    run_script("""
state.job = 'job';
state.result = {events: [{id: 'event-001', supervisor_note: {text: 'Saved note'}}, {id: 'event-002'}]};
selectEvent('event-001');
const queued = deferred();
const failed = deferred();
let calls = 0;
globalThis.setTimeout = (callback) => queueMicrotask(callback);
api = (path, options) => {
  calls++;
  if (!options) throw new Error('Old transcription was polled');
  return calls === 1 ? queued.promise : failed.promise;
};
const old = sendVoice('job', 'event-001', {type: 'audio/webm'}, 'note.webm');
selectEvent('event-002', false);
assert.equal($('voice-status').textContent, '');
queued.resolve({status: 'queued', name: 'old-note'});
await old;
assert.equal(calls, 1);
assert.equal($('voice-status').textContent, '');
assert.equal($('voice-state').hidden, true);
const newer = sendVoice('job', 'event-002', {type: 'audio/webm'}, 'note.webm');
selectEvent('event-001', false);
selectEvent('event-002', false);
failed.reject(new Error('Old transcription failed'));
await newer;
voiceHealth({voice_notes: {available: true}});
assert.equal($('voice-status').textContent, '');
assert.equal($('voice-state').hidden, true);
assert.equal($('voice-record').disabled, false);
$('voice-file').click = () => {};
$('voice-upload').listeners.click();
selectEvent('event-001', false);
$('voice-file').files = [{type: 'audio/webm', name: 'note.webm'}];
$('voice-file').listeners.change();
assert.equal(calls, 2);
""")


@pytest.mark.parametrize("stage", ["post", "poll"])
def test_switching_candidates_aborts_voice_and_releases_only_the_old_lock(stage):
    run_script("""
state.job = 'job';
state.result = {events: [{id: 'event-001'}, {id: 'event-002'}]};
selectEvent('event-001');
const stalled = deferred();
const started = deferred();
const next = deferred();
const response = data => ({ok: true, json: async () => data});
globalThis.setTimeout = callback => queueMicrotask(callback);
globalThis.fetch = (path, options) => {
  if (path.includes('event-002')) return next.promise;
  if (STAGE === 'poll' && options.method === 'POST')
    return Promise.resolve(response({status: 'queued', name: 'old-note'}));
  started.resolve(options.signal);
  return stalled.promise;
};
const old = sendVoice('job', 'event-001', {type: 'audio/webm'}, 'note.webm');
const signal = await started.promise;
const controls = ['approve', 'export', 'supervisor-note'];
const disabled = () => controls.map(id => $(id).disabled);
assert.deepEqual(disabled(), [true, true, true]);
selectEvent('event-002');
assert.deepEqual(disabled(), [false, false, false]);
assert.equal(signal.aborted, true);
const current = sendVoice('job', 'event-002', {type: 'audio/webm'}, 'note.webm');
stalled.reject(new DOMException('Aborted', 'AbortError'));
await old;
assert.deepEqual(disabled(), [true, true, true]);
next.resolve(response({status: 'done', transcript: 'New candidate note', audio_sha256: 'hash'}));
await current;
assert.deepEqual(disabled(), [false, false, false]);
assert.equal($('supervisor-note').value, 'New candidate note');
""", setup=f"const STAGE = {json.dumps(stage)};")


def test_review_page_shows_the_decoder_warning_for_the_recording():
    run_script("""
const warning = 'The decoder reported damaged data in this recording; some frames may be missing.';
state.job = 'job';
state.result = {events: [{id: 'event-001', title: 'First'}], warnings: ['Sampling may miss short events.', warning]};
selectEvent('event-001');
const texts = $('uncertainties').children.map((child) => child.textContent);
assert.ok(texts.includes(warning));
assert.ok(!texts.includes('Sampling may miss short events.'));
state.result = {events: [{id: 'event-001', title: 'First'}], warnings: []};
selectEvent('event-001', false);
assert.ok(!$('uncertainties').children.some((child) => /damaged/.test(child.textContent)));
""")
