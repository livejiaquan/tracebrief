'use strict';
const $ = (id) => document.getElementById(id);
const state = {
  job: null,
  pendingJob: null,
  result: null,
  event: null,
  busy: false,
  dirty: false,
  editorSelection: 0,
  editRevision: 0,
  request: 0,
  samples: [],
  sourceSelection: '',
  profiles: [],
  drafting: false,
  saving: false,
  night: null,
  scanDone: null,
  formLang: 'zh',
  pdfBrowser: null,
  formModel: false,
  translating: false,
  eventOrder: 'confidence',
};
const fieldEdits = new Map();
// The review list's order: the detector's own score for each candidate (server.detector_confidence).
const CONFIDENCE_TIP =
  "The detector's own score for this candidate's closest person–forklift pair, P(person) × P(forklift). " +
  'It only sets the order; every candidate stays in the list.';
const confidenceOf = (item) => {
  const score = item?.detector_confidence;
  const value = typeof score === 'object' && score !== null ? score.score : score;
  return Number.isFinite(value) ? value : null;
};
function orderedEvents() {
  const events = [...(state.result?.events || [])];
  if (state.eventOrder !== 'confidence') return events;
  // Highest first; a candidate without a stored score follows, in recording order (the sort is stable).
  return events.sort((a, b) => (confidenceOf(b) ?? -1) - (confidenceOf(a) ?? -1));
}
// Floor-calibrated cameras only (site file, cameras.<id>.ground); nothing is shown for a camera without one.
const GROUND_TIP =
  "Estimated from the camera image with this camera's floor calibration: a ranking hint, not a measurement. " +
  'On synthetic tests the typical error was about ±0.3 m with the feet visible, and 1–2 m when they were hidden.';
const SEVERITY_TIP =
  'Ranking tier from the estimated distance, closing speed and time to contact. It only sets the order; ' +
  'every candidate stays in the list.';
const SEVERITY_LABELS = { high: 'High', medium: 'Medium', low: 'Low' };
function groundParts(entry) {
  if (!entry || !('distance_m' in entry)) return [];
  const parts = [
    Number.isFinite(entry.distance_m)
      ? `Closest estimated gap in sampled frames ≈ ${entry.distance_m.toFixed(1)} m${entry.distance_uncertain ? ' (uncertain: feet may be hidden)' : ''}` +
        ' · Image estimate · actual clearance may be smaller'
      : 'Closest estimated gap in sampled frames —',
  ];
  if (Number.isFinite(entry.closing_mps) && entry.closing_mps >= 0.05)
    parts.push(`Forklift speed toward person ${entry.closing_mps.toFixed(1)} m/s`);
  else if (Number.isFinite(entry.closing_mps) && entry.closing_mps <= -0.05) parts.push('moving away');
  if (entry.forklift_moving === true) parts.push('forklift moving');
  else if (entry.forklift_moving === false) parts.push('forklift parked');
  return parts;
}
function confidenceLabel(item) {
  const value = confidenceOf(item);
  return value === null ? 'Detector confidence —' : `Detector confidence ${value.toFixed(2)}`;
}
const formatTime = (value) => {
  const s = Math.max(0, Number(value) || 0);
  return `${Math.floor(s / 60)
    .toString()
    .padStart(2, '0')}:${Math.floor(s % 60)
    .toString()
    .padStart(2, '0')}`;
};
// A recording from the overnight scan knows its wall-clock start; times then read as the site's clock.
function wallClock(seconds, start = state.result?.scan?.start) {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?/.exec(start || '');
  if (!match) return null;
  const [y, mo, d, h, mi, s] = match.slice(1).map(Number);
  const ms = Number((match[7] || '').slice(0, 3).padEnd(3, '0'));
  const t = new Date(Date.UTC(y, mo - 1, d, h, mi, s, ms) + Math.round((Number(seconds) || 0) * 1000));
  return [t.getUTCHours(), t.getUTCMinutes(), t.getUTCSeconds()]
    .map((v) => String(v).padStart(2, '0'))
    .join(':');
}
const moment = (seconds) => wallClock(seconds) || formatTime(seconds);
function observedSpan(event) {
  const times = (event.observations || []).map((observation) => observation.time).filter(Number.isFinite);
  return times.length ? [Math.min(...times), Math.max(...times)] : [event.start, event.end];
}
function element(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function notice(text, type = '') {
  $('notice').textContent = text;
  $('notice').className = `notice ${type}`;
}
async function api(path, options = {}, raw = false) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail, body;
    try {
      body = await response.json();
      detail = body.error || body.detail;
    } catch {}
    const error = new Error(
      typeof detail === 'string' ? detail : `Request failed (${response.status}).`,
    );
    error.status = response.status;
    error.body = body;
    throw error;
  }
  return raw ? response : response.json();
}
function busy(value) {
  state.busy = value;
  $('analyze').disabled = value || !$('sample').value || !$('search-profile').value;
  $('file').disabled = value || !$('search-profile').value;
  $('search-profile').disabled = value || !state.profiles.length;
  $('sample').disabled = value;
  $('progress-wrap').hidden = !value;
  $('analyze').textContent = value ? 'Analyzing recording…' : 'Review recording →';
}
async function loadProfiles() {
  try {
    const data = await api('/api/search-profiles');
    state.profiles = data.profiles || [];
    $('search-profile').replaceChildren(...state.profiles.map((p) => new Option(p.label, p.id)));
    if (state.profiles.length) {
      $('search-profile').value = state.profiles.some((p) => p.id === data.default)
        ? data.default
        : state.profiles[0].id;
      profileHelp();
    } else {
      $('profile-help').textContent = data.reason || 'No search approaches available.';
    }
  } catch {
    $('profile-help').textContent =
      'Search approaches could not be loaded. Reload to start a new review.';
  }
  busy(false);
}
function profileHelp() {
  const profile = state.profiles.find((p) => p.id === $('search-profile').value);
  $('profile-help').textContent = profile
    ? `For the next review: ${profile.description}`
    : 'Choose a search approach for the next review.';
}
// The header badge: the backend /api/health reports (host CPU, or the UGen300 and whether its models are loaded).
function backendBadge(health) {
  if (!health || !health.backend) return { text: 'BACKEND UNKNOWN', kind: 'unknown', title: 'The local server did not say which backend it runs on.' };
  if (health.backend === 'cpu')
    return { text: 'HOST CPU', kind: 'cpu', title: "Detector, visual check and drafts run on this PC's CPU." };
  if (health.backend === 'hailo') {
    // A fault in this session stays on the badge until a later job completes on the device.
    if (health.last_fault)
      return { text: 'UGEN300 · FAULT', kind: 'fault', title: `${health.last_fault.message} (${health.last_fault.at})` };
    if (health.state === 'ready') {
      const proof = health.last_job_at ? ` · last job completed on the device ${health.last_job_at}` : ' · models loaded, no job yet in this session';
      return { text: 'UGEN300 DEVICE', kind: 'device', title: (health.hardware || 'ASUS UGen300 (Hailo-10H)') + proof };
    }
    if (health.state === 'failed')
      return { text: 'UGEN300 · NOT READY', kind: 'fault', title: health.error || 'The UGen300 models could not be loaded.' };
    return { text: 'UGEN300 · LOADING', kind: 'loading', title: 'The UGen300 models are not loaded yet.' };
  }
  return { text: `${String(health.backend).toUpperCase()} BACKEND`, kind: 'unknown', title: '' };
}
async function fetchHealth() {
  const request = new AbortController();
  const deadline = setTimeout(() => request.abort(), 4000);
  try {
    return await api('/api/health', { signal: request.signal });
  } finally {
    clearTimeout(deadline);
  }
}
async function showBackend() {
  let health = null;
  let badge;
  try {
    health = await fetchHealth();
    badge = backendBadge(health);
  } catch (error) {
    badge = error.status
      ? { text: 'SERVER ERROR', kind: 'fault', title: `/api/health returned HTTP ${error.status}.` }
      : { text: 'SERVER NOT RESPONDING', kind: 'fault', title: 'The local TraceBrief server did not answer /api/health.' };
  }
  voiceHealth(health);
  $('backend-badge').textContent = badge.text;
  $('backend-badge').title = badge.title;
  $('backend-badge').dataset.backend = badge.kind;
  // The models load after the server starts, and a fault can come later: keep asking for as long as the page is open.
  setTimeout(showBackend, badge.kind === 'loading' ? 5000 : 15000);
}
async function init() {
  showBackend();
  if (new URLSearchParams(location.search).get('view') === 'overnight') return initOvernight();
  $('view-review').classList.add('active');
  $('view-review').setAttribute('aria-current', 'page');
  $('event-sort').addEventListener('change', () => {
    state.eventOrder = $('event-sort').value;
    if (state.result) renderEvents();
  });
  await loadProfiles();
  try {
    const data = await api('/api/samples');
    const samples = Array.isArray(data) ? data : data.samples || [];
    state.samples = samples;
    $('sample').replaceChildren(new Option('Choose a sample recording', ''));
    samples.forEach((s) => $('sample').add(new Option(s.name || s.title || s.id, s.id)));
    if (samples.length) {
      $('sample').selectedIndex = 1;
      $('analyze').disabled = !$('search-profile').value;
      notice(
        'Sample recordings are synthetic warehouse scenes. Upload your own footage to review another recording.',
      );
    } else notice('Upload a recording to start. No bundled samples are available.');
    await restoreReview();
    if (!state.result) previewSource();
    if (state.restoreError) notice(state.restoreError, 'error');
  } catch (error) {
    $('sample').replaceChildren(new Option('Sample recordings unavailable', ''));
    notice(
      `Could not connect: ${error.message} Start the local server and reload this page.`,
      'error',
    );
  }
}
async function restoreReview() {
  const requested = new URLSearchParams(location.search).get('review');
  const candidate = new URLSearchParams(location.search).get('candidate');
  let id = requested;
  try {
    if (!id) id = localStorage.getItem('tracebrief.lastReview');
  } catch {}
  if (!id) return;
  try {
    if (!/^[a-f0-9]{16}$/.test(id)) throw new Error('Invalid saved review identifier.');
    const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
    if (job.status !== 'completed' || !job.result)
      throw new Error('The saved review has not completed.');
    state.job = id;
    state.result = job.result;
    drafting(false);
    renderResult();
    if (requested && candidate && state.result.events.some((e) => e.id === candidate))
      selectEvent(candidate, false);
    try {
      localStorage.setItem('tracebrief.lastReview', id);
    } catch {}
    notice(
      requested ? 'Saved review loaded.' : 'Your most recent saved review has been restored.',
      'success',
    );
    if (job.result.drafts_pending) draftOnOpen(id, state.event?.id);
  } catch {
    if (requested)
      state.restoreError =
        'This saved review is unavailable. Choose a recording to start a new review.';
    else
      try {
        localStorage.removeItem('tracebrief.lastReview');
      } catch {}
  }
}
async function start(payload, confirmed = false) {
  if (state.busy || !$('search-profile').value) return;
  payload = { ...payload, search_profile: $('search-profile').value };
  if (state.dirty && !confirmed && !confirm('Start a new review without saving your current edits?')) return;
  busy(true);
  state.request += 1;
  const request = state.request;
  notice('Preparing recording for local analysis…');
  $('progress').value = 0;
  try {
    const job = await api('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    state.pendingJob = job.id;
    await poll(job.id, request);
  } catch (error) {
    notice(`Analysis could not finish: ${error.message}`, 'error');
    busy(false);
  }
}
const METHOD_LABELS = {
  'local-qwen-draft': 'Local Qwen draft',
  'fixed-template': 'Fixed template',
  'fixed-template-after-local-rejection': 'Fixed template (model draft rejected by source checks)',
  'ugen300-qwen2-vl-draft': 'UGen300 Qwen2-VL draft',
  'ugen300-qwen2.5-draft': 'UGen300 Qwen2.5 draft',
};
function methodLabel(id) {
  return METHOD_LABELS[id] || id || 'Not recorded';
}
function plural(n, one, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}
async function poll(id, request) {
  if (request !== state.request || id !== state.pendingJob) return;
  try {
    const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
    $('progress').value = Number(job.progress) || 0;
    notice(job.message || 'Analyzing the recording locally…');
    if (job.status === 'completed' || job.status === 'complete') {
      if (!job.result) throw new Error('Analysis returned no review record.');
      state.pendingJob = null;
      if (state.result && (state.dirty || state.saving || voice.pending || voice.busy || voice.requesting || voice.recorder)) {
        const link = $('completed-analysis');
        link.href = `?review=${encodeURIComponent(id)}`;
        link.hidden = false;
        busy(false);
        notice('Analysis complete. You can open it in a new tab and keep working on this review.', 'success');
        return;
      }
      if ($('export-dialog').open) $('export-dialog').close();
      state.job = id;
      state.result = job.result;
      state.dirty = false;
      drafting(false);
      try {
        localStorage.setItem('tracebrief.lastReview', id);
      } catch {}
      renderResult();
      busy(false);
      notice(
        `${plural(state.result.events?.length || 0, 'candidate moment')} found. Inspect the evidence before marking a brief reviewed.`,
        'success',
      );
      return;
    }
    if (job.status === 'failed') throw new Error(job.error || job.message || 'Processing failed.');
    setTimeout(() => poll(id, request), 1000);
  } catch (error) {
    state.pendingJob = null;
    busy(false);
    notice(`Analysis could not finish: ${error.message}`, 'error');
  }
}
function renderResult() {
  const r = state.result;
  $('recorded-profile').hidden = false;
  $('recorded-profile').textContent =
    `This review: ${r.search_profile?.label || 'Earlier analysis'}`;
  if (r.source?.id && state.samples.some((s) => s.id === r.source.id))
    $('sample').value = r.source.id;
  state.sourceSelection = $('sample').value;
  r.events = r.events || [];
  if (r.video_url) $('video').src = r.video_url;
  else $('video').removeAttribute('src');
  $('video-empty').hidden = Boolean(r.video_url);
  $('recording-title').textContent = r.title || 'Recording';
  $('source-badge').textContent = r.source_label || 'Uploaded recording';
  $('source-badge').hidden = false;
  $('recording-type').textContent = r.scan
    ? 'Overnight scan'
    : /synthetic|simulat/i.test(r.source_label || '')
      ? 'Synthetic footage'
      : 'Uploaded footage';
  $('duration').textContent = formatTime(r.duration);
  $('track-end').textContent = formatTime(r.duration);
  $('method-label').textContent =
    [r.method_label, r.generation_method && methodLabel(r.generation_method)]
      .filter(Boolean)
      .join(' · ') || 'Local analysis';
  $('event-count').textContent = r.events.length;
  renderEvents();
  if (r.events.length) selectEvent(orderedEvents()[0].id, false);
  else {
    cancelVoiceRequest();
    state.event = null;
    $('brief-form').hidden = true;
    $('brief-empty').hidden = false;
    $('brief-status').textContent = 'No candidates';
    $('frames').replaceChildren(
      element('div', 'frame-placeholder', 'No candidate evidence frames.'),
    );
    $('evidence-count').textContent = '0 frames';
    $('events').replaceChildren(
      element(
        'div',
        'empty-state',
        'No candidate interactions found. This does not establish that the recording is free of risk. Review the source footage as needed.',
      ),
    );
  }
  updateQueue();
  voiceControls();
}
function renderEvents() {
  const list = $('events');
  list.replaceChildren();
  $('scrubber').replaceChildren();
  $('event-sort').value = state.eventOrder;
  $('event-order-note').textContent =
    state.eventOrder === 'confidence'
      ? 'Highest detector confidence first. Nothing is dropped.'
      : 'In recording order. Nothing is dropped.';
  for (const event of orderedEvents()) {
    const index = state.result.events.indexOf(event);
    const [first] = observedSpan(event);
    const card = element('button', `event-card${state.event?.id === event.id ? ' selected' : ''}`);
    card.type = 'button';
    card.setAttribute('aria-label', `${event.title || 'Candidate'} at ${moment(first)}`);
    card.setAttribute('aria-pressed', String(state.event?.id === event.id));
    const meta = element('div', 'event-meta');
    const confidence = element('span', 'confidence-chip', confidenceLabel(event));
    confidence.title = CONFIDENCE_TIP;
    meta.append(
      element('span', '', `MOMENT ${String(index + 1).padStart(2, '0')}`),
      confidence,
      element('span', '', moment(first)),
    );
    card.append(
      meta,
      element('h3', '', event.title || 'Candidate interaction'),
      element('p', '', event.summary || 'Inspect the linked source evidence.'),
    );
    const ground = groundParts(event.ranking);
    if (ground.length) {
      const line = element('p', 'ground-line', ground.join(' · '));
      line.title = GROUND_TIP;
      card.append(line);
    }
    const look = lookSummary(event.visual_check);
    if (look)
      card.append(
        element('p', `look-chip${event.visual_check.status === 'confirmed' ? '' : ' warn'}`, look),
      );
    const coverage = event.evidence_coverage;
    if (coverage?.state === 'needs-review' && event.status !== 'dismissed')
      card.append(
        element(
          'p',
          'link-chip',
          `${plural(coverage.unsupported, 'sentence')} without an evidence link`,
        ),
      );
    const bottom = element('div', 'event-bottom');
    bottom.append(
      element(
        'span',
        '',
        event.status === 'dismissed'
          ? '− Dismissed'
          : event.status === 'reviewed'
            ? '✓ Reviewed'
            : '● Needs review',
      ),
      element('span', '', `${plural((event.observations || []).length, 'observation')} →`),
    );
    card.append(bottom);
    card.addEventListener('click', () => selectEvent(event.id));
    list.append(card);
    const marker = element(
      'button',
      `track-event${state.event?.id === event.id ? ' selected' : ''}`,
    );
    const duration = Number(state.result.duration) || 1;
    marker.style.left = `${Math.min(99, (100 * event.start) / duration)}%`;
    marker.style.width = `${Math.max(1, Math.min(100 - (100 * event.start) / duration, (100 * (event.end - event.start)) / duration))}%`;
    marker.title = `${event.title} · ${formatTime(event.start)}`;
    marker.setAttribute('aria-label', marker.title);
    marker.addEventListener('click', () => selectEvent(event.id));
    $('scrubber').append(marker);
  }
}
function lookSummary(check) {
  if (!check || !['confirmed', 'check-suggested'].includes(check.status)) return null;
  return check.status === 'confirmed'
    ? 'Visual check: person and forklift seen'
    : 'Visual check: check for a false candidate';
}
function renderLook(event) {
  const check = event.visual_check;
  const box = $('look-box');
  if (!check) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const ok = ['confirmed', 'check-suggested'].includes(check.status);
  $('look-verdict').textContent =
    check.status === 'confirmed'
      ? '✓ Both seen'
      : check.status === 'check-suggested'
        ? 'Check candidate'
        : 'Unavailable';
  $('look-verdict').className =
    `pill${check.status === 'confirmed' ? ' reviewed' : check.status === 'check-suggested' ? ' dismissed' : ''}`;
  $('look-description').textContent = ok
    ? check.description_pending
      ? 'Writing the description of this crop on the UGen300…'
      : check.description || 'No description was generated for this check.'
    : check.reason || 'Visual check unavailable.';
  if (ok && check.description_pending) describeOnOpen(state.job, event.id);
  $('look-meta').textContent = ok
    ? `${check.runtime_label || 'Local vision-language model'} · key frame ${moment(check.time)} · forklift ${check.forklift}, person ${check.person}${check.status === 'check-suggested' ? ' · it did not see both, so check the frame before dismissing' : ''}`
    : '';
  const crop = $('look-crop');
  if (ok && check.crop_url) {
    crop.src = check.crop_url;
    crop.hidden = false;
  } else {
    crop.removeAttribute('src');
    crop.hidden = true;
  }
}
// On the UGen300 the visual check gives its verdict first (look-v2-fast); the description is written when the
// candidate is first opened (POST .../description answers 202 while the device is busy with a job or a draft).
const describing = new Set();
async function describeOnOpen(jobId, eventId) {
  const key = `${jobId}/${eventId}`;
  if (!jobId || describing.has(key)) return;
  describing.add(key);
  try {
    for (;;) {
      const reply = await api(
        `/api/jobs/${encodeURIComponent(jobId)}/events/${encodeURIComponent(eventId)}/description`,
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' },
      );
      if (reply.visual_check) {
        if (state.job !== jobId) return;
        const target = state.result.events.find((e) => e.id === eventId);
        if (target) target.visual_check = reply.visual_check;
        if (state.event?.id === eventId) renderLook(target);
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 3000));
      if (state.job !== jobId) return;
    }
  } catch (error) {
    if (state.event?.id === eventId)
      $('look-description').textContent = `The description could not be written: ${error.message}`;
  } finally {
    describing.delete(key);
  }
}
// Supervisor voice notes: recorded here or uploaded, transcribed on the UGen300 (src/tracebrief/voice_note.py), then
// corrected and saved as text with the review. The host CPU has no speech model, so in CPU mode the note is typed.
const VOICE_MAX_S = 60;
const voice = { available: false, recorder: null, timer: null, pending: null, busy: false, request: null, requesting: false };
function voiceHealth(health) {
  const notes = health?.voice_notes;
  voice.available = Boolean(notes?.available);
  const availability = $('voice-availability');
  availability.textContent = voice.available ? '' :
    health ? notes?.reason || 'Voice notes need the UGen300.' : 'Voice note availability is unknown.';
  availability.hidden = voice.available;
  voiceControls();
}
function voiceStatus(text, kind = '') {
  $('voice-status').textContent = text || '';
  $('voice-status').className = `muted ${kind}`;
}
function voiceControls() {
  const locked = state.drafting || voice.busy;
  const starting = locked || voice.requesting || state.saving;
  $('voice-record').disabled = !voice.recorder && (!voice.available || starting);
  $('voice-upload').disabled = !voice.available || starting || Boolean(voice.recorder);
  $('voice-lang').disabled = !voice.available || starting || Boolean(voice.recorder);
  $('supervisor-note').disabled = locked;
  for (const id of ['save', 'approve', 'dismiss', 'reopen']) $(id).disabled = starting;
  $('export').disabled = !state.result || Boolean(voice.recorder) || voice.busy || state.saving;
}
const LANGUAGE_NAMES = { zh: 'Chinese', en: 'English' };
function voiceMeta(note) {
  if (!note?.text) return '';
  if (note.source !== 'voice') return 'Typed by the supervisor.';
  const seconds = Number(note.audio_seconds) || 0;
  return (
    `Spoken note, ${seconds.toFixed(0)} s · transcribed on the UGen300 by ${note.model?.name || 'Whisper'} ` +
    `(${LANGUAGE_NAMES[note.language] || 'language not detected'}) · ` +
    `${note.edited_by_supervisor ? 'edited by the supervisor' : 'transcript not edited'} · audio ${String(note.audio_sha256).slice(0, 12)}…`
  );
}
function renderVoice(event, preserveText = false) {
  voice.pending = null;
  const note = event.supervisor_note;
  if (!preserveText) $('supervisor-note').value = note?.text || '';
  if (note?.source === 'voice') $('voice-lang').value = note.language_requested || 'auto';
  $('voice-meta').textContent = voiceMeta(note);
  $('voice-state').hidden = !note?.text;
  $('voice-state').textContent = note?.source === 'voice' ? 'Spoken · saved' : 'Saved';
  voiceStatus('');
  voiceControls();
}
// What a save sends: the text as edited, and the recording it was transcribed from (a new one, or the saved one).
function currentNote() {
  const text = $('supervisor-note').value;
  const saved = state.event?.supervisor_note;
  const source =
    voice.pending ||
    (saved?.source === 'voice' ? { audio_sha256: saved.audio_sha256, language: saved.language_requested } : null);
  return source ? { text, audio_sha256: source.audio_sha256, language: source.language } : { text };
}
function voiceEditor(jobId, eventId) {
  const selection = state.editorSelection;
  return () => state.job === jobId && state.event?.id === eventId && state.editorSelection === selection;
}
async function toggleRecording() {
  if (voice.recorder) {
    voice.recorder.stop();
    return;
  }
  const jobId = state.job;
  const eventId = state.event?.id;
  if (voice.requesting || state.saving || !jobId || !eventId) return;
  const inEditor = voiceEditor(jobId, eventId);
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
    voiceStatus(
      'This page cannot use the microphone (browsers allow it on http://localhost or HTTPS only). Upload an audio file instead.',
      'error',
    );
    return;
  }
  let stream;
  voice.requesting = true;
  voiceControls();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    if (inEditor())
      voiceStatus(`The microphone is not available (${error.message}). Upload an audio file instead.`, 'error');
    return;
  } finally {
    voice.requesting = false;
    voiceControls();
  }
  if (!inEditor()) {
    stream.getTracks().forEach((track) => track.stop());
    return;
  }
  const chunks = [];
  const recorder = new MediaRecorder(stream);
  const started = Date.now();
  recorder.addEventListener('dataavailable', (e) => {
    if (e.data.size) chunks.push(e.data);
  });
  recorder.addEventListener('stop', () => {
    stream.getTracks().forEach((track) => track.stop());
    clearInterval(voice.timer);
    voice.recorder = null;
    $('voice-record').classList.remove('recording');
    $('voice-record').textContent = '● Record';
    voiceControls();
    if (!inEditor()) return;
    const type = (recorder.mimeType || 'audio/webm').split(';')[0];
    const blob = new Blob(chunks, { type });
    sendVoice(jobId, eventId, blob, `note.${type.includes('ogg') ? 'ogg' : type.includes('mp4') ? 'm4a' : 'webm'}`);
  });
  voice.recorder = recorder;
  recorder.start(1000);
  $('voice-record').classList.add('recording');
  $('voice-record').textContent = '■ Stop';
  voiceStatus(`Recording… 0 s of ${VOICE_MAX_S} s. Press Stop when done.`);
  voice.timer = setInterval(() => {
    const seconds = (Date.now() - started) / 1000;
    if (inEditor()) voiceStatus(`Recording… ${Math.floor(seconds)} s of ${VOICE_MAX_S} s. Press Stop when done.`);
    if (seconds >= VOICE_MAX_S - 0.5 && recorder.state === 'recording') recorder.stop();
  }, 250);
  voiceControls();
}
async function sendVoice(jobId, eventId, blob, filename) {
  const inEditor = voiceEditor(jobId, eventId);
  if (!jobId || !eventId || state.saving || voice.busy || !inEditor()) return;
  const language = $('voice-lang').value;
  const request = new AbortController();
  voice.request = request;
  voice.busy = true;
  voiceControls();
  const badge = $('voice-state');
  const { hidden, textContent } = badge;
  badge.hidden = false;
  badge.textContent = 'Transcribing';
  voiceStatus('Transcribing on the UGen300… the first note of a session also loads Whisper, a few seconds more.');
  const started = performance.now();
  const base = `/api/jobs/${encodeURIComponent(jobId)}`;
  try {
    let reply = await api(`${base}/events/${encodeURIComponent(eventId)}/voice-note`, {
      method: 'POST',
      headers: {
        'Content-Type': blob.type || 'application/octet-stream',
        'X-Language': language,
        'X-Filename': encodeURIComponent(filename || 'note'),
      },
      body: blob,
      signal: request.signal,
    });
    const name = reply.name;
    while (inEditor() && ['queued', 'running'].includes(reply.status)) {
      voiceStatus('Waiting for the UGen300: it is busy with an analysis or a draft…');
      await new Promise((resolve) => setTimeout(resolve, 2000));
      if (!inEditor()) return;
      reply = await api(`${base}/voice/${encodeURIComponent(name)}`, { signal: request.signal });
    }
    if (!inEditor()) return;
    if (reply.status !== 'done') throw new Error(reply.error || 'Transcription failed.');
    if (!reply.transcript?.trim()) {
      badge.hidden = hidden;
      badge.textContent = textContent;
      voiceStatus('No speech was recognised. Record again or type the note.');
      return;
    }
    voice.pending = { audio_sha256: reply.audio_sha256, language };
    $('supervisor-note').value = reply.transcript;
    markDirty($('supervisor-note'));
    $('voice-state').textContent = 'Draft transcript';
    const total = (performance.now() - started) / 1000;
    $('voice-meta').textContent =
      `Draft transcript · ${reply.model?.name || 'Whisper'} on the UGen300 · ${Number(reply.audio_seconds).toFixed(1)} s of audio ` +
      `transcribed in ${Number(reply.transcription_seconds).toFixed(1)} s (${total.toFixed(1)} s end to end) · ` +
      `${LANGUAGE_NAMES[reply.language] || 'language not detected'}`;
    const missing = reply.unreadable_characters || 0;
    voiceStatus(
      missing
        ? `${missing} character${missing === 1 ? '' : 's'} could not be decoded on the device (shown as �). Type ${missing === 1 ? 'it' : 'them'}, check the rest, then save the review.`
        : 'Check the transcript and correct it, then save the review: the note is saved as you leave it.',
      missing ? 'error' : '',
    );
  } catch (error) {
    if (!inEditor()) return;
    badge.hidden = hidden;
    badge.textContent = textContent;
    voiceStatus(`The note could not be transcribed: ${error.message}`, 'error');
  } finally {
    if (voice.request === request) {
      voice.request = null;
      voice.busy = false;
      voiceControls();
    }
  }
}
function cancelVoiceRequest() {
  if (!voice.request) return;
  voice.request.abort();
  voice.request = null;
  voice.busy = false;
}
// Evidence links: what each sentence of the overview restates or cites (src/tracebrief/evidence.py).
const BASIS = {
  'detector-record': 'Detector record',
  'visual-check': 'Visual check · a model note',
  citation: 'Cites an observation',
};
function shortId(id) {
  return /^event-\d+-(obs-\d+)$/.exec(id || '')?.[1] || id;
}
function renderCoverage(coverage) {
  const list = $('coverage-list');
  list.replaceChildren();
  const badge = $('coverage-badge');
  if (!coverage || !coverage.total) {
    badge.textContent = 'No overview yet';
    badge.className = 'pill';
    return;
  }
  const open = coverage.total - coverage.supported;
  badge.textContent =
    coverage.state === 'linked'
      ? `✓ ${coverage.supported} of ${plural(coverage.total, 'sentence')} linked`
      : coverage.state === 'accepted'
        ? `${plural(open, 'sentence')} accepted as written`
        : `Needs review · ${plural(open, 'sentence')} without a link`;
  badge.className = `pill${coverage.state === 'linked' ? ' reviewed' : ' dismissed'}`;
  for (const row of coverage.sentences) {
    const item = element('li', row.supported ? '' : 'unlinked');
    item.append(element('span', '', row.text));
    if (row.supported) {
      for (const link of row.links) {
        const target =
          link === 'visual-check'
            ? state.event?.visual_check
            : state.event?.observations.find((o) => o.id === link);
        if (!target) continue;
        const chip = element(
          'button',
          'coverage-link',
          link === 'visual-check' ? `Visual check ${moment(target.time)}` : moment(target.time),
        );
        chip.type = 'button';
        chip.setAttribute('aria-label', `View the evidence at ${moment(target.time)}`);
        chip.addEventListener('click', () => seek(target.time));
        item.append(chip);
      }
      item.append(element('span', 'basis', BASIS[row.basis] || row.basis));
    } else
      item.append(
        element('span', 'basis', row.accepted ? `${row.reason} Accepted as written.` : row.reason),
      );
    list.append(item);
  }
}
function observationInput(index) {
  return $('observations').querySelector(`[data-index="${index}"]`);
}
function currentObservations() {
  return (state.event?.observations || []).map((o, i) => ({
    ...o,
    text: observationInput(i)?.value ?? o.text,
  }));
}
let coverageTimer = null;
// While the reviewer types, the server checks the edited overview without saving it.
function queueCoverage() {
  clearTimeout(coverageTimer);
  const event = state.event;
  const job = state.job;
  coverageTimer = setTimeout(async () => {
    if (!event || state.event !== event) return;
    const selection = state.editorSelection;
    const revision = state.editRevision;
    try {
      const coverage = await api(
        `/api/jobs/${encodeURIComponent(job)}/events/${encodeURIComponent(event.id)}/coverage`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            summary: $('summary').value,
            observations: currentObservations().map(({ id, text }) => ({ id, text })),
          }),
        },
      );
      if (state.event === event && state.editorSelection === selection && state.editRevision === revision)
        renderCoverage(coverage);
    } catch {}
  }, 400);
}
function selectEvent(id, checkDirty = true) {
  if (checkDirty && state.dirty && !confirm('Switch candidates without saving your edits?')) return;
  const event = state.result.events.find((e) => e.id === id);
  if (!event) return;
  state.editorSelection += 1;
  state.editRevision = 0;
  fieldEdits.clear();
  cancelVoiceRequest();
  if (voice.recorder?.state === 'recording') voice.recorder.stop();
  state.event = event;
  state.dirty = false;
  renderEvents();
  $('brief-form').hidden = false;
  $('brief-empty').hidden = true;
  $('brief-title').value = event.title || 'Candidate interaction';
  $('summary').value = event.summary || '';
  renderLook(event);
  renderCoverage(event.evidence_coverage);
  $('review-notes').value = event.reviewer_notes || '';
  renderVoice(event);
  $('dismiss-reason').value = event.status === 'dismissed' ? event.dismiss_reason?.code || '' : '';
  const [first, last] = observedSpan(event);
  const offsets = wallClock(first)
    ? ` (${formatTime(first)}–${formatTime(last)} into the recording)`
    : '';
  $('event-range').textContent =
    `Observed incident time · ${moment(first)}–${moment(last)}${offsets} · ` +
    `Playback window · ${formatTime(event.start)}–${formatTime(event.end)} · Candidate ${state.result.events.indexOf(event) + 1}`;
  status(event.status);
  $('observations').replaceChildren();
  $('frames').replaceChildren();
  for (const [index, observation] of (event.observations || []).entries()) {
    const row = element('div', 'observation');
    const timestamp = element('button', 'timestamp', moment(observation.time));
    timestamp.type = 'button';
    timestamp.setAttribute('aria-label', `View evidence at ${moment(observation.time)}`);
    timestamp.addEventListener('click', () => seek(observation.time));
    const input = element('textarea');
    input.value = observation.text || '';
    input.disabled = state.drafting;
    input.rows = 2;
    input.dataset.index = index;
    input.setAttribute('aria-label', `Observation ${index + 1}, ${shortId(observation.id)}`);
    input.addEventListener('input', () => {
      markDirty(input);
      queueCoverage();
    });
    const stamp = element('div', 'obs-stamp');
    stamp.append(timestamp, element('small', 'obs-id', shortId(observation.id)));
    row.append(stamp, input);
    $('observations').append(row);
    if (index < 3) {
      const frame = element('button', 'frame');
      frame.type = 'button';
      frame.setAttribute('aria-label', `Inspect evidence frame at ${moment(observation.time)}`);
      if (observation.frame_url) {
        const img = element('img');
        img.src = observation.frame_url;
        img.alt = `Source frame at ${moment(observation.time)}`;
        img.addEventListener('error', () => {
          img.remove();
          frame.prepend(element('span', '', 'Frame unavailable'));
        });
        frame.append(img);
      }
      frame.append(element('span', '', `↗ ${moment(observation.time)}`));
      frame.addEventListener('click', () => seek(observation.time));
      $('frames').append(frame);
    }
  }
  $('evidence-count').textContent = plural((event.observations || []).length, 'linked observation');
  if (!event.observations?.length)
    $('frames').append(element('div', 'frame-placeholder', 'No linked frames for this candidate.'));
  $('uncertainties').replaceChildren();
  const uncertainties = event.uncertainties?.length
    ? event.uncertainties
    : ['Confirm the visible sequence against the source footage.'];
  uncertainties.forEach((item) =>
    $('uncertainties').append(
      element('li', '', typeof item === 'string' ? item : item.text || String(item)),
    ),
  );
  const warning = event.generation_warning || state.result.generation_warning;
  if (warning) $('uncertainties').append(element('li', '', warning));
  for (const text of state.result.warnings || [])
    if (/decoder reported damaged data/i.test(text)) $('uncertainties').append(element('li', '', text));
  $('review-questions').replaceChildren();
  const questions = event.review_questions || [];
  questions.forEach((q) => $('review-questions').append(element('li', '', q)));
  $('questions-box').hidden = !questions.length;
  $('generation-label').textContent =
    state.result.drafts_pending && !event.generation_method
      ? 'Draft method: the local draft is written when this review is first opened.'
      : `Draft method: ${methodLabel(event.generation_method || state.result.generation_method)}`;
  if (state.drafting) drafting(true);
  seek(event.start);
}
function seek(time) {
  const video = $('video');
  if (!video.src) return;
  const target = Number(time) || 0;
  if (video.readyState >= 1)
    video.currentTime = Math.min(target, Number.isFinite(video.duration) ? video.duration : target);
  else
    video.addEventListener(
      'loadedmetadata',
      () => {
        video.currentTime = Math.min(target, video.duration);
      },
      { once: true },
    );
  video.pause();
}
function status(value, savedVersion = false) {
  const reviewed = value === 'reviewed' || value === 'approved';
  const dismissed = value === 'dismissed';
  $('brief-status').textContent = dismissed ? 'Dismissed' : reviewed ? '✓ Reviewed' : 'Draft';
  if (savedVersion) $('brief-status').textContent += ' · saved version';
  $('brief-status').className = `pill${dismissed ? ' dismissed' : reviewed ? ' reviewed' : ''}`;
  $('approve').textContent = reviewed && !savedVersion ? 'Reviewed ✓' : 'Mark reviewed ✓';
  $('dismiss').textContent = dismissed ? 'Update dismissal' : 'Dismiss candidate';
  $('reopen').hidden = !(reviewed || dismissed);
  $('save-status').textContent = dismissed
    ? 'Dismissed · reason retained. Reopen as draft or mark reviewed.'
    : reviewed
      ? 'Reviewed · the record remains editable.'
      : 'Draft · check the evidence before marking this record reviewed.';
}
// Overnight scans can leave drafting until a review is first opened; editing waits for the draft.
function drafting(value) {
  state.drafting = value;
  for (const id of [
    'brief-title',
    'summary',
    'review-notes',
    'dismiss-reason',
  ])
    $(id).disabled = value;
  $('observations')
    .querySelectorAll('textarea')
    .forEach((input) => (input.disabled = value));
  voiceControls();
}
async function draftOnOpen(id, candidate) {
  drafting(true);
  notice('Writing the local draft for this recording. The evidence is ready to inspect meanwhile.');
  try {
    let job = await api(`/api/jobs/${encodeURIComponent(id)}/drafts`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(candidate ? { candidate } : {}),
    });
    if (state.job !== id) return;
    while (
      job.result?.drafts_pending &&
      !['failed', 'interrupted'].includes(job.drafting?.status)
    ) {
      await new Promise((resolve) => setTimeout(resolve, 1500));
      if (state.job !== id) return;
      job = await api(`/api/jobs/${encodeURIComponent(id)}`);
      if (state.job !== id) return;
      if (job.drafting?.status === 'running')
        notice(
          `Writing the local draft (${job.drafting.done + 1} of ${plural(job.drafting.total, 'candidate')})…`,
        );
      else if (job.drafting?.status === 'queued')
        notice('Draft queued behind the analysis that is running now…');
    }
    if (job.result?.drafts_pending) throw new Error(job.drafting?.error || 'Drafting stopped.');
    const selected = state.event?.id;
    state.result = job.result;
    state.drafting = false;
    renderResult();
    if (selected) selectEvent(selected, false);
    notice(
      'Draft written locally. Check it against the evidence before marking it reviewed.',
      'success',
    );
  } catch (error) {
    if (state.job !== id) return;
    notice(
      `The draft could not be written: ${error.message} The evidence remains available for review.`,
      'error',
    );
  } finally {
    if (state.job === id) drafting(false);
  }
}
function markDirty(field) {
  state.editRevision += 1;
  if (field) fieldEdits.set(field, state.editRevision);
  state.dirty = true;
  $('save-status').textContent = 'Unsaved changes.';
}
async function save(target, accept = false) {
  if (!state.event || state.drafting || state.saving || voice.busy || voice.requesting) return;
  if (voice.recorder) {
    $('save-status').textContent = 'Stop the voice recording first: the note is transcribed before it is saved.';
    return;
  }
  const reason = $('dismiss-reason').value;
  const updateReason = target === 'dismissed' ||
    (!target && state.event.status === 'dismissed' && reason && reason !== state.event.dismiss_reason?.code);
  if (updateReason && !reason) {
    $('save-status').textContent = 'Choose a dismiss reason before dismissing this candidate.';
    $('dismiss-reason').focus();
    return;
  }
  if (updateReason && reason === 'other' && !$('review-notes').value.trim()) {
    $('save-status').textContent =
      'Add a reviewer note explaining the reason: the reason chosen is Other.';
    $('review-notes').focus();
    return;
  }
  const edit = {
    title: $('brief-title').value,
    summary: $('summary').value,
    reviewer_notes: $('review-notes').value,
    observations: currentObservations().map(({ id, text }) => ({ id, text })),
    supervisor_note: currentNote(),
  };
  if (target) edit.status = target;
  if (updateReason) edit.dismiss_reason = reason;
  if (accept) edit.accept_unsupported = true;
  const jobId = state.job;
  const eventId = state.event.id;
  const selection = state.editorSelection;
  const revision = state.editRevision;
  state.saving = true;
  voiceControls();
  let retry = false;
  try {
    const saved = await api(
      `/api/jobs/${encodeURIComponent(jobId)}/events/${encodeURIComponent(eventId)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(edit),
      },
    );
    if (state.job !== jobId) return;
    const event = state.result.events.find((candidate) => candidate.id === eventId);
    if (!event) return;
    Object.assign(event, saved.event);
    if (!saved.event.supervisor_note) delete event.supervisor_note;
    if (!saved.event.dismiss_reason) delete event.dismiss_reason;
    for (const key of ['record_chain', 'record_head', 'evidence_coverage', 'review_status'])
      state.result[key] = saved.result[key];
    renderEvents();
    updateQueue();
    if (state.event !== event) return;
    // A reselected editor started with the old record. Only retain fields edited in this selection.
    const cutoff = state.editorSelection === selection ? revision : 0;
    const edited = state.editRevision > cutoff;
    const preserve = (field) => (fieldEdits.get(field) || 0) > cutoff;
    for (const [id, value] of [
      ['brief-title', event.title || 'Candidate interaction'],
      ['summary', event.summary || ''],
      ['review-notes', event.reviewer_notes || ''],
      ['dismiss-reason', event.dismiss_reason?.code || ''],
    ]) {
      const field = $(id);
      if (!preserve(field)) field.value = value;
    }
    for (const [index, observation] of (event.observations || []).entries()) {
      const field = observationInput(index);
      if (field && !preserve(field)) field.value = observation.text || '';
    }
    renderVoice(event, preserve($('supervisor-note')));
    state.dirty = edited;
    status(event.status, edited);
    renderCoverage(event.evidence_coverage);
    if (edited) {
      $('coverage-badge').textContent += ' · saved version';
      $('save-status').textContent = 'Saved. You edited this again while saving; save once more to keep the latest edit.';
      return;
    }
    $('save-status').textContent =
      target === 'dismissed'
        ? 'Candidate dismissed. Your reason and evidence are retained in the export.'
        : target === 'reviewed'
          ? state.event.evidence_coverage?.state === 'accepted'
            ? 'Marked reviewed. The sentences without a link are exported as accepted by you.'
            : 'Saved and marked reviewed. Your edits are included in the export.'
          : target === 'draft'
            ? 'Candidate reopened as a draft.'
            : 'Changes saved.';
  } catch (error) {
    if (state.job !== jobId || state.editorSelection !== selection) return;
    if (error.status === 409 && error.body?.confirm === 'accept_unsupported') {
      if (state.editRevision !== revision) return;
      const listed = error.body.unsupported.map((sentence) => `• ${sentence}`).join('\n');
      const action = target === 'reviewed' ? 'Mark the brief reviewed' : 'Save these changes';
      retry = confirm(
        `These sentences of the overview have no evidence link:\n\n${listed}\n\n${action} and accept them as written? The export shows them as accepted by the reviewer.`,
      );
      if (!retry)
        $('save-status').textContent =
          'Link each unsupported sentence to an observation, such as [obs-2], or remove it.';
    } else {
      $('save-status').textContent = `Could not save: ${error.message}`;
      notice('Your edits are still on this page. Retry saving before leaving.', 'error');
    }
  } finally {
    state.saving = false;
    voiceControls();
  }
  if (retry && state.job === jobId && state.editorSelection === selection) return save(target, true);
}
function updateQueue() {
  const events = state.result.events;
  const count = events.filter((e) =>
    ['reviewed', 'dismissed', 'approved'].includes(e.status),
  ).length;
  $('queue-status').textContent = `${count} of ${plural(events.length, 'candidate')} resolved`;
}
function previewSource() {
  $('recorded-profile').hidden = true;
  const sample = state.samples.find((s) => s.id === $('sample').value);
  state.sourceSelection = $('sample').value;
  cancelVoiceRequest();
  state.job = null;
  state.result = null;
  state.event = null;
  state.dirty = false;
  drafting(false);
  $('export').disabled = true;
  $('brief-form').hidden = true;
  $('brief-empty').hidden = false;
  $('brief-status').textContent = 'No selection';
  $('brief-status').className = 'pill';
  $('events').replaceChildren(
    element('div', 'empty-state', 'Run a review to find candidate moments in this recording.'),
  );
  $('scrubber').replaceChildren();
  $('frames').replaceChildren(
    element('div', 'frame-placeholder', 'Linked frames appear here after analysis.'),
  );
  $('event-count').textContent = '0';
  $('evidence-count').textContent = 'Awaiting analysis';
  $('queue-status').textContent = 'Waiting for analysis';
  if (sample?.video_url) {
    $('video').src = sample.video_url;
    $('video-empty').hidden = true;
    $('source-badge').hidden = false;
    $('source-badge').textContent = sample.source_label || 'Sample recording';
    $('recording-title').textContent = sample.name || sample.id;
    $('recording-type').textContent = /synthetic|simulat/i.test(sample.source_label || '')
      ? 'Synthetic footage'
      : 'Sample footage';
    $('duration').textContent = formatTime(sample.duration);
    $('track-end').textContent = formatTime(sample.duration);
    notice(
      sample.description || 'Preview the recording, then run a review to find candidate moments.',
    );
  } else {
    $('video').removeAttribute('src');
    $('video-empty').hidden = false;
    $('source-badge').hidden = true;
    $('recording-title').textContent = 'No recording selected';
    $('recording-type').textContent = 'Awaiting footage';
    $('duration').textContent = '—';
    $('track-end').textContent = '—';
  }
}
$('search-profile').addEventListener('change', profileHelp);
$('sample').addEventListener('change', () => {
  if (state.dirty && !confirm('Change recording without saving your current edits?')) {
    $('sample').value = state.sourceSelection;
    return;
  }
  previewSource();
  $('analyze').disabled = !$('sample').value || state.busy || !$('search-profile').value;
});
$('analyze').addEventListener('click', () => start({ sample_id: $('sample').value }));
$('file').addEventListener('change', async () => {
  const file = $('file').files[0];
  if (!file) return;
  if (state.dirty && !confirm('Upload another recording without saving your edits?')) {
    $('file').value = '';
    return;
  }
  busy(true);
  notice(`Uploading ${file.name} to the local workspace…`);
  try {
    const uploaded = await api('/api/uploads', {
      method: 'POST',
      headers: {
        'Content-Type': file.type || 'application/octet-stream',
        'X-Filename': encodeURIComponent(file.name),
      },
      body: file,
    });
    busy(false);
    await start({ upload_id: uploaded.id }, true);
  } catch (error) {
    notice(`Upload failed: ${error.message}`, 'error');
    busy(false);
  } finally {
    $('file').value = '';
  }
});
$('brief-title').addEventListener('input', () => markDirty($('brief-title')));
$('summary').addEventListener('input', () => {
  markDirty($('summary'));
  queueCoverage();
});
$('dismiss-reason').addEventListener('change', () => markDirty($('dismiss-reason')));
$('review-notes').addEventListener('input', () => markDirty($('review-notes')));
$('supervisor-note').addEventListener('input', () => markDirty($('supervisor-note')));
$('voice-record').addEventListener('click', toggleRecording);
let voiceFileEditor = null;
$('voice-upload').addEventListener('click', () => {
  if (!state.job || !state.event) return;
  voiceFileEditor = voiceEditor(state.job, state.event.id);
  $('voice-file').click();
});
$('voice-file').addEventListener('change', () => {
  const inEditor = voiceFileEditor;
  voiceFileEditor = null;
  const file = $('voice-file').files[0];
  $('voice-file').value = '';
  if (file && inEditor?.()) sendVoice(state.job, state.event.id, file, file.name);
});
$('save').addEventListener('click', () => save());
$('approve').addEventListener('click', () => save('reviewed'));
$('dismiss').addEventListener('click', () => save('dismissed'));
$('reopen').addEventListener('click', () => save('draft'));
$('brief-form').addEventListener('submit', (event) => event.preventDefault());
$('export').addEventListener('click', () => {
  if (voice.recorder || voice.busy || state.saving) return;
  if (state.dirty) {
    notice('Save your current changes before exporting the review.', 'error');
    $('save').focus();
    return;
  }
  const base = `/api/jobs/${encodeURIComponent(state.job)}/export`;
  $('export-html').href = `${base}?format=html`;
  $('export-pdf').href = `${base}?format=pdf`;
  $('export-json').href = `${base}?format=json`;
  formLanguage(state.formLang);
  $('export-dialog').showModal();
  exportStatus();
});
for (const [pdfId, htmlId] of [['export-pdf', 'export-html'], ['export-form-pdf', 'export-form']]) {
  const link = $(pdfId);
  link.addEventListener('click', async (event) => {
    event.preventDefault();
    if (link.getAttribute('aria-disabled') === 'true') return;
    const job = state.job;
    const fallback = $(htmlId).href;
    try {
      const response = await api(link.href, {}, true);
      const download = element('a');
      const url = URL.createObjectURL(await response.blob());
      download.href = url;
      download.download = /filename="([^"]+)"/.exec(response.headers.get('Content-Disposition'))?.[1] || 'TraceBrief.pdf';
      download.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      if (state.job !== job) return;
      const html = element('a', '', 'Download the HTML and print it to PDF.');
      html.href = fallback;
      html.download = '';
      $('pdf-status').textContent = `${error.message} `;
      $('pdf-status').append(html);
    }
  });
}
// The export dialog: whether PDFs can be printed here, the form's language and Chinese text, the hash chain.
async function exportStatus() {
  const id = state.job;
  try {
    const health = await fetchHealth();
    state.pdfBrowser = health.pdf_browser || null;
    state.formModel = Boolean(health.form_translation_available);
  } catch {}
  if (state.job !== id) return;
  for (const link of ['export-pdf', 'export-form-pdf'])
    $(link).setAttribute('aria-disabled', String(!state.pdfBrowser));
  $('pdf-status').textContent = state.pdfBrowser
    ? `PDFs are printed on this PC by ${state.pdfBrowser}, headless.`
    : 'PDF export needs Microsoft Edge, Google Chrome or Chromium on this PC, and none was found. Open the HTML and print it to PDF instead.';
  formStatus();
  await verifyExportChain(id, true);
}
let chainCheck = 0;
async function verifyExportChain(id, video = false) {
  const check = ++chainCheck;
  const chain = $('chain-status');
  chain.dataset.head = '';
  chain.className = 'chain-status';
  chain.textContent = "Checking the record's hash chain…";
  try {
    const report = await api(`/api/jobs/${encodeURIComponent(id)}/verify${video ? '?video=1' : ''}`);
    if (state.job !== id || check !== chainCheck) return;
    chain.dataset.head = report.ok ? report.head : '';
    chain.className = `chain-status ${report.ok ? 'ok' : 'broken'}`;
    chain.textContent = report.ok
      ? `✓ Hash chain verified: ${plural(report.entries, 'entry', 'entries')}, head ${report.head.slice(0, 16)}…${report.video_checked ? ' · the source video matches its anchored SHA-256' : ''}`
      : `Hash chain broken${report.broken.entry === null ? '' : ` at entry ${report.broken.entry}`}: ${report.broken.reason}`;
  } catch (error) {
    if (state.job === id && check === chainCheck)
      chain.textContent = `The hash chain could not be checked: ${error.message}`;
  }
}
function formLanguage(lang) {
  state.formLang = lang;
  for (const button of document.querySelectorAll('.lang-toggle button'))
    button.setAttribute('aria-pressed', String(button.dataset.lang === lang));
  const base = `/api/jobs/${encodeURIComponent(state.job)}/export`;
  $('export-form').href = `${base}?format=form&lang=${lang}`;
  $('export-form-pdf').href = `${base}?format=form-pdf&lang=${lang}`;
  formStatus();
}
function formStatus() {
  const events = (state.result?.events || []).filter((e) => e.status !== 'dismissed');
  const missing = events.filter((e) => ['missing', 'stale'].includes(e.translation_state)).length;
  const fallback = events.filter((e) => e.translation_state === 'fallback').length;
  const partial = events.some((e) => e.translation_state === 'partial');
  const prepare = $('prepare-form');
  prepare.hidden = state.formLang !== 'zh' || !(missing || fallback) || !state.formModel;
  prepare.disabled = state.translating;
  prepare.textContent = fallback ? 'Retry the Chinese draft' : 'Draft the Chinese text';
  $('form-status').textContent =
    state.formLang === 'en'
      ? `English form: ${plural(events.length, 'page')}, one per candidate that was not dismissed, with the brief as written, the evidence frames, the hashes and a sign-off box.`
      : !events.length
        ? 'Every candidate was dismissed, so the form lists them without a report page.'
        : [
            partial && 'Some sentences print in English.',
            fallback && `${plural(fallback, 'brief')} fell back to English on the form.`,
            missing && (partial || !fallback) && (state.formModel
              ? `${plural(missing, 'brief')} still need a Chinese draft from the local Qwen2.5 model (about 10–20 s each); until then those sentences print in English.`
              : 'The local language model is not configured, so sentences written by a model print in English, with a note on the form.'),
          ].filter(Boolean).join(' ') ||
          '繁體中文 form ready. Detector sentences use fixed translations; sentences translated by the local model are marked 模型草稿，待主管確認.';
}
async function prepareForm() {
  const id = state.job;
  if (!id || state.translating) return;
  state.translating = true;
  formStatus();
  $('form-status').textContent = 'Drafting the Chinese text locally…';
  let failure;
  try {
    let job = await api(`/api/jobs/${encodeURIComponent(id)}/translations`, { method: 'POST' });
    if (state.job !== id) return;
    while (['queued', 'running'].includes(job.translating?.status)) {
      await new Promise((resolve) => setTimeout(resolve, 1500));
      if (state.job !== id) return;
      job = await api(`/api/jobs/${encodeURIComponent(id)}`);
      if (state.job !== id) return;
      if (job.translating?.status === 'running')
        $('form-status').textContent =
          `Drafting the Chinese text (${job.translating.done + 1} of ${plural(job.translating.total, 'brief')})…`;
    }
    if (job.translating?.status !== 'completed')
      throw new Error(job.translating?.error || 'The translation stopped.');
    const translations = new Map(job.result.events.map((event) => [event.id, event.translation_state]));
    for (const event of state.result.events)
      if (translations.has(event.id)) event.translation_state = translations.get(event.id);
    const head = job.result.record_head?.sha256;
    if (head && $('export-dialog').open && head !== $('chain-status').dataset.head)
      await verifyExportChain(id);
  } catch (error) {
    failure = error;
  } finally {
    state.translating = false;
    formStatus();
    if (failure && state.job === id)
      $('form-status').textContent =
        `The Chinese text could not be drafted: ${failure.message} The form prints those sentences in English.`;
  }
}
for (const button of document.querySelectorAll('.lang-toggle button'))
  button.addEventListener('click', () => formLanguage(button.dataset.lang));
$('prepare-form').addEventListener('click', prepareForm);
$('close-export').addEventListener('click', () => $('export-dialog').close());
$('export-dialog').addEventListener('click', (event) => {
  if (event.target === $('export-dialog')) {
    const box = $('export-dialog').getBoundingClientRect();
    if (
      event.clientX < box.left ||
      event.clientX > box.right ||
      event.clientY < box.top ||
      event.clientY > box.bottom
    )
      $('export-dialog').close();
  }
});
window.addEventListener('beforeunload', (event) => {
  if (state.dirty) {
    event.preventDefault();
    event.returnValue = '';
  }
});
$('video').addEventListener('error', () => {
  if (state.result)
    notice(
      'This recording could not be played in your browser. Evidence frames and the review record remain available.',
      'error',
    );
});
// Overnight view: one list of last night's candidates from every camera of the site scan.
const VERDICTS = {
  confirmed: { label: '✓ Both seen', pill: 'pill reviewed' },
  'check-suggested': { label: 'Check candidate', pill: 'pill dismissed' },
  unavailable: { label: 'Not checked', pill: 'pill' },
};
const REVIEW_STATES = {
  reviewed: '✓ Reviewed',
  approved: '✓ Reviewed',
  dismissed: '− Dismissed',
};
const SHORT_REASONS = {
  'shelf-rack': 'Shelf or rack',
  'other-vehicle': 'Other vehicle',
  'parked-no-person': 'Parked, no person',
  'operator-on-board': 'Operator on board',
  duplicate: 'Duplicate',
  'camera-artefact': 'Camera artefact',
  other: 'Other',
  'not-recorded': 'Reason not recorded',
};
function clockOf(iso) {
  return /T(\d{2}:\d{2}:\d{2})/.exec(iso || '')?.[1] || '—';
}
function dayLabel(iso) {
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso || '');
  if (!match) return '';
  return new Date(Date.UTC(+match[1], +match[2] - 1, +match[3])).toLocaleDateString('en-GB', {
    weekday: 'short',
    day: 'numeric',
    month: 'short',
    timeZone: 'UTC',
  });
}
function hoursLabel(hours) {
  if (!hours) return '0 min';
  return hours >= 1 ? `${hours.toFixed(1)} h` : `${Math.max(0.1, hours * 60).toFixed(1)} min`;
}
function durationLabel(seconds) {
  const s = Math.round(Number(seconds) || 0);
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`;
  return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')} min`;
}
// How the scan decoded a file (sampling.decode_path); records made before it existed give the mode and decoder.
function decodeLabel(sampling) {
  if (sampling?.decode_path) return `decode: ${sampling.decode_path}`;
  return `${sampling?.mode === 'keyframes' ? 'keyframes only' : 'every frame decoded'} · ${sampling?.hwaccel || 'software decode'}`;
}
async function initOvernight() {
  $('review-view').hidden = true;
  $('overnight-view').hidden = false;
  $('view-overnight').classList.add('active');
  $('view-overnight').setAttribute('aria-current', 'page');
  document.title = 'TraceBrief · Overnight scan';
  $('method-label').textContent = 'Overnight scan of the NVR export folder.';
  const requested = new URLSearchParams(location.search).get('night');
  if (requested) state.night = requested;
  for (const id of ['night', 'filter-camera', 'filter-verdict', 'filter-sort'])
    $(id).addEventListener('change', () => {
      if (id === 'night') state.night = $('night').value || null;
      loadNight();
    });
  window.addEventListener('focus', loadNight);
  window.addEventListener('pageshow', (event) => {
    if (event.persisted) return loadNight();
  });
  // Status first: its count of finished files is the baseline for refreshing the list, so a file that finishes
  // between the two requests is already in the list or reloads it at the next poll.
  await loadScanStatus();
  await loadNight();
  setInterval(loadScanStatus, 5000);
}
async function loadNight() {
  // Only the latest request is shown: a slow answer for a night left meanwhile is dropped.
  const ticket = (state.nightTicket = (state.nightTicket || 0) + 1);
  const query = new URLSearchParams();
  if (state.night) query.set('night', state.night);
  for (const [key, id] of [
    ['camera', 'filter-camera'],
    ['verdict', 'filter-verdict'],
    ['sort', 'filter-sort'],
  ])
    if ($(id).value) query.set(key, $(id).value);
  try {
    const data = await api(`/api/scan/candidates?${query}`);
    if (ticket !== state.nightTicket) return;
    renderNight(data);
    if (data.enabled) loadStatic();
  } catch (error) {
    if (ticket !== state.nightTicket) return;
    $('night-notice').textContent = `The overnight list could not be loaded: ${error.message}`;
    $('night-notice').className = 'notice error';
  }
}
// How far the morning review of this night has got: an event is done once every candidate in it is
// reviewed or dismissed (the same rule as the per-row "n of m reviewed").
function renderReviewProgress(events) {
  const total = events.length;
  $('review-progress').hidden = !total;
  if (!total) return;
  const done = events.filter((event) => event.reviewed >= event.candidate_count).length;
  const candidates = events.reduce((sum, event) => sum + event.candidate_count, 0);
  const handled = events.reduce((sum, event) => sum + Math.min(event.reviewed, event.candidate_count), 0);
  $('review-progress-text').textContent =
    done === total
      ? `Morning review complete: all ${plural(total, 'event')} reviewed or dismissed`
      : `Morning review: ${done} of ${plural(total, 'event')} done · ${handled} of ${plural(candidates, 'candidate')} reviewed or dismissed`;
  $('review-progress').dataset.complete = String(done === total);
  $('review-progress-bar').max = total;
  $('review-progress-bar').value = done;
}
function renderNight(data) {
  if (!data.enabled) {
    $('night').replaceChildren(new Option('No site scan configured', ''));
    $('night-notice').textContent =
      'No site scan is running. Start TraceBrief with a site file (TRACEBRIEF_SITE or --site) to scan an NVR export folder overnight.';
    $('night-notice').className = 'notice';
    renderGrid({ hours: [], rows: [] });
    return;
  }
  state.night = data.night;
  $('night').replaceChildren(
    ...(data.nights.length
      ? data.nights.map(
          (night) => new Option(`Night of ${dayLabel(night)} ${night.slice(0, 4)}`, night),
        )
      : [new Option('No scanned nights yet', '')]),
  );
  if (data.night) $('night').value = data.night;
  const camera = $('filter-camera').value;
  $('filter-camera').replaceChildren(
    new Option('All cameras', ''),
    ...data.grid.rows.map(
      (row) => new Option(row.zone ? `${row.name} · ${row.zone}` : row.name, row.camera),
    ),
  );
  $('filter-camera').value = camera;
  const summary = data.summary;
  $('stat-cameras').textContent = `${summary.cameras_scanned.length} of ${summary.cameras}`;
  $('stat-footage').textContent = hoursLabel(summary.footage_hours);
  $('stat-processing').textContent = durationLabel(summary.processing_seconds);
  $('stat-verdicts').replaceChildren(
    ...Object.entries(VERDICTS).map(([key, verdict]) =>
      element(
        'span',
        verdict.pill,
        `${summary.counts[key] || 0} · ${verdict.label.replace('✓ ', '')}`,
      ),
    ),
  );
  const dismissed = summary.dismissed || { total: 0, reasons: [] };
  $('stat-reasons').replaceChildren(
    ...(dismissed.reasons.length
      ? dismissed.reasons.map((reason) =>
          element(
            'span',
            'pill dismissed',
            `${reason.count} · ${SHORT_REASONS[reason.code] || reason.label}`,
          ),
        )
      : [element('span', 'pill', 'None dismissed')]),
  );
  $('night-intro').textContent = data.night
    ? `Night of ${dayLabel(data.night)}: ${plural(summary.files_done, 'recording')} from ${plural(summary.cameras_scanned.length, 'camera')} checked${summary.files_pending ? `, ${summary.files_pending} still to scan` : ''}${summary.files_failed ? `, ${summary.files_failed} could not be read` : ''}. Open a candidate to review its evidence.`
    : "Every camera's footage, checked overnight. Open a candidate to review its evidence.";
  $('night-notice').textContent = summary.counts.total
    ? `${plural(summary.events ?? summary.counts.total, 'event')} (${plural(summary.counts.total, 'candidate')}) from ${data.site.name}. Repeated candidates of one forklift are one event. The visual check is advisory: open each one and check the frames.`
    : data.night && summary.files_pending
      ? `None found so far: ${plural(summary.files_pending, 'recording')} of this night still to scan.`
      : data.night
        ? 'No candidates were found this night. This does not establish that the footage is free of risk.'
        : 'Waiting for the first recordings in the watch folder.';
  $('night-notice').className = 'notice';
  const events = data.events || [];
  renderReviewProgress(events);
  $('night-count').textContent = events.length;
  $('night-count').title = `${plural(events.length, 'event')}, ${plural(data.candidates.length, 'candidate')}`;
  renderNightList(events);
  renderGrid(data.grid);
  $('night-footer').textContent =
    `Times are the site's wall-clock time (UTC${data.site.utc_offset}). Window ${data.site.window ? `${data.site.window.start}–${data.site.window.end}` : 'all day'}.`;
}
function nightTime(item) {
  const when = element('div', 'night-time');
  when.append(element('strong', '', clockOf(item.time)), element('span', '', dayLabel(item.time)));
  if (item.time_source !== 'filename')
    when.append(
      element(
        'small',
        '',
        item.time_source === 'creation_time' ? 'time from file tag' : 'time from file date',
      ),
    );
  return when;
}
function reviewLabel(item) {
  return item.review_status === 'dismissed' && item.dismiss_reason
    ? `− Dismissed · ${SHORT_REASONS[item.dismiss_reason] || item.dismiss_reason}`
    : REVIEW_STATES[item.review_status] || '● Needs review';
}
// One row per event: the candidates of one recording that the scan grouped (the same forklift followed
// continuously, or a parked forklift in the same place within 60 s). The row opens its best candidate;
// the others are listed under it.
function renderNightList(events) {
  const list = $('night-list');
  if (!events.length) {
    list.replaceChildren(
      element('div', 'empty-state', 'No candidates match. Change the filters or the night.'),
    );
    return;
  }
  list.replaceChildren(
    ...events.map((event) => {
      const box = element('div', 'night-event');
      const row = element('a', 'night-row');
      row.href = event.url;
      row.setAttribute(
        'aria-label',
        `${event.camera_name} at ${clockOf(event.time)}: ${plural(event.candidate_count, 'candidate')}, ${VERDICTS[event.verdict].label}. Open review.`,
      );
      const thumb = element('div', 'night-thumb');
      if (event.thumbnail) {
        const img = element('img');
        img.src = event.thumbnail;
        img.alt = `Best candidate crop, ${event.camera_name} at ${clockOf(event.time)}`;
        img.loading = 'lazy';
        thumb.append(img);
      } else thumb.append(element('span', '', 'No image'));
      const body = element('div', 'night-body');
      const meta = element('div', 'night-meta');
      meta.append(element('span', 'night-camera', event.camera_name));
      if (event.zone) meta.append(element('span', '', event.zone));
      const confidence = element('span', 'confidence-chip', confidenceLabel(event));
      confidence.title = CONFIDENCE_TIP;
      meta.append(confidence);
      if (event.calibrated && SEVERITY_LABELS[event.severity]) {
        const severity = element('span', `severity-chip ${event.severity}`, SEVERITY_LABELS[event.severity]);
        severity.title = SEVERITY_TIP;
        meta.append(severity);
      }
      body.append(meta);
      const ground = groundParts(event);
      if (ground.length) {
        const line = element('p', 'ground-line', ground.join(' · '));
        line.title = GROUND_TIP;
        body.append(line);
      }
      const bottom = element('div', 'night-bottom');
      bottom.append(
        element('span', VERDICTS[event.verdict].pill, VERDICTS[event.verdict].label),
        element(
          'span',
          '',
          event.candidate_count > 1
            ? `${event.reviewed} of ${event.candidate_count} reviewed`
            : reviewLabel(event.candidates[0]),
        ),
        element('span', 'night-open', 'Open review →'),
      );
      body.append(
        element('p', 'night-desc', event.description || 'Inspect the linked source evidence.'),
        bottom,
      );
      row.append(nightTime(event), thumb, body);
      box.append(row);
      if (event.candidate_count > 1 || event.candidates_total > event.candidate_count) {
        const more = element('details', 'night-candidates');
        const shown =
          event.candidates_total > event.candidate_count
            ? `${event.candidate_count} of ${event.candidates_total} candidates match`
            : `${event.candidate_count} candidates`;
        more.append(
          element(
            'summary',
            '',
            `${shown} · ${event.verdicts.confirmed || 0} both seen · over ${durationLabel(
              (Date.parse(event.candidates.at(-1).time) - Date.parse(event.candidates[0].time)) / 1000,
            )}`,
          ),
        );
        const items = element('ol');
        for (const item of event.candidates) {
          const entry = element('li');
          const link = element('a', item.event === event.best ? 'best' : '');
          link.href = item.url;
          link.append(
            element('strong', '', clockOf(item.time)),
            element('span', VERDICTS[item.verdict].pill, VERDICTS[item.verdict].label),
            element('span', 'confidence-chip', confidenceLabel(item)),
          );
          const parts = groundParts(item);
          if (parts.length) link.append(element('span', 'ground-line', parts.join(' · ')));
          link.append(
            element('span', item.review_status === 'dismissed' ? 'reason' : '', reviewLabel(item)),
          );
          if (item.event === event.best) link.append(element('small', '', 'shown above'));
          entry.append(link);
          items.append(entry);
        }
        more.append(items);
        box.append(more);
      }
      return box;
    }),
  );
}
function renderGrid(grid) {
  const box = $('hour-grid');
  if (!grid.rows.length) {
    box.replaceChildren(
      element('div', 'frame-placeholder', 'Cameras appear here once they are scanned.'),
    );
    return;
  }
  const most = Math.max(1, ...grid.rows.flatMap((row) => row.counts));
  const table = element('table');
  const head = element('tr');
  head.append(element('th', '', ''));
  grid.hours.forEach((hour) => head.append(element('th', '', String(hour).padStart(2, '0'))));
  table.append(head);
  for (const row of grid.rows) {
    const line = element('tr');
    const name = element('th', '', row.name);
    name.title = row.zone ? `${row.name} · ${row.zone}` : row.name;
    line.append(name);
    row.counts.forEach((count, i) => {
      const cell = element(
        'td',
        count ? `busy${count / most >= 0.5 ? ' hot' : ''}` : '',
        count ? String(count) : '',
      );
      cell.style.setProperty('--level', String(count / most));
      cell.title = `${row.name}, ${String(grid.hours[i]).padStart(2, '0')}:00 · ${plural(count, 'candidate')} (${row.confirmed[i]} both seen)`;
      line.append(cell);
    });
    table.append(line);
  }
  box.replaceChildren(table);
}
// Forklift boxes that recur in the sampled frames (ignore_zones.suggest). Only suggestions:
// the site file changes only when the supervisor accepts one, as an ignore object (the default: only a box
// matching this one is dropped) or as an ignore zone (anything standing in the area is dropped).
async function loadStatic() {
  const ticket = (state.staticTicket = (state.staticTicket || 0) + 1);
  let data;
  try {
    data = await api(`/api/scan/static${state.night ? `?night=${encodeURIComponent(state.night)}` : ''}`);
  } catch (error) {
    if (ticket !== state.staticTicket) return;
    $('static-list').replaceChildren(element('p', 'empty', `Suggestions could not be loaded: ${error.message}`));
    return;
  }
  if (ticket !== state.staticTicket) return; // another night was chosen while this one loaded
  const items = data.suggestions || [];
  $('static-count').textContent = items.length;
  if (!items.length) {
    $('static-list').replaceChildren(
      element('p', 'empty', 'No recurring forklift boxes to suggest for this night.'),
    );
    return;
  }
  $('static-list').replaceChildren(...items.map(staticItem));
}
function staticItem(item) {
  const box = element('div', 'static-item');
  const still = element('div', 'static-still');
  if (item.still) {
    const image = element('img');
    image.src = item.still.url;
    image.alt = `Still from ${item.camera_name}`;
    image.loading = 'lazy';
    still.append(image);
  } else {
    still.append(element('p', 'empty', 'No still could be taken from the recording.'));
  }
  if (item.still) {
    // The box over the still; without a still there is nothing to place it on.
    const [w, h] = item.video_size;
    const mark = element('div', 'static-box');
    Object.assign(mark.style, {
      left: `${(100 * item.box[0]) / w}%`,
      top: `${(100 * item.box[1]) / h}%`,
      width: `${(100 * (item.box[2] - item.box[0])) / w}%`,
      height: `${(100 * (item.box[3] - item.box[1])) / h}%`,
    });
    still.append(mark);
  }
  const text = element(
    'p',
    '',
    `${item.camera_name}: similar forklift boxes appeared in ${Math.round(item.presence * 100)}% of sampled ` +
      `10-second windows, ${clockOf(item.first)}–${clockOf(item.last)}, across ${plural(item.files, 'recording')}. ` +
      'Repeated forklift-like box in sampled footage — confirm this is fixed equipment before saving a rule',
  );
  const actions = element('div', 'static-actions');
  const choice = (mode, text, kind, title) => {
    const button = element('button', kind, text);
    button.type = 'button';
    button.title = title;
    button.addEventListener('click', async () => {
      const label = prompt('Name what is there (for the site file), e.g. "Press 2":', `Recurring forklift box (${item.night})`);
      if (label === null) return;
      for (const b of actions.querySelectorAll('button')) b.disabled = true;
      try {
        await api('/api/scan/static/accept', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ night: item.night, id: item.id, label, mode }),
        });
        loadStatic();
        loadScanStatus();
      } catch (error) {
        for (const b of actions.querySelectorAll('button')) b.disabled = false;
        alert(`Nothing was added: ${error.message}`);
      }
    });
    return button;
  };
  const object = choice(
    'object',
    'Ignore this object',
    'primary',
    'Matching forklift detections are suppressed before pairing, even on a moving forklift.',
  );
  const area = choice(
    'area',
    'Ignore this area',
    'secondary',
    'Adds an ignore zone (this box, padded slightly) for forklift detections on this camera to the site file. ' +
      'Matching forklift detections are suppressed before pairing. Applies from the next recording scanned; rows already listed stay.',
  );
  const edit = element('a', 'calibrate-link', 'Open in the zone editor');
  edit.href = `/static/tools/ignore.html?camera=${encodeURIComponent(item.camera)}`;
  edit.target = '_blank';
  edit.rel = 'noopener';
  actions.append(object, area, edit);
  box.append(still, text, actions);
  return box;
}
// The UGen300 strip on the Overnight view: which of the three device phases runs now, from /api/scan/status.
const DEVICE_PHASES = { detection: 'detection', visual_check: 'visual checks', draft: 'drafts' };
function renderDeviceStrip(status) {
  const strip = $('device-strip');
  if (!status || status.backend !== 'hailo') {
    strip.hidden = true;
    return;
  }
  strip.hidden = false;
  const device = status.device || {};
  const schedule = status.schedule?.mode === 'phased' ? status.schedule : {};
  const running = status.state === 'scanning' && Boolean(status.current);
  strip.dataset.state = device.state === 'ready' ? 'ready' : device.state === 'failed' ? 'fault' : 'loading';
  strip.dataset.running = String(running);
  $('device-headline').textContent =
    device.state === 'failed'
      ? 'Not ready'
      : device.state !== 'ready'
        ? 'Loading models'
        : status.state === 'paused'
          ? 'Paused'
          : running && schedule.phase
            ? `Running ${DEVICE_PHASES[schedule.phase] || schedule.phase}`
            : 'Ready · idle';
  $('device-headline').title = device.hardware || device.error || '';
  const waiting = schedule.waiting_files || {};
  for (const step of strip.querySelectorAll('.device-steps li')) {
    const name = step.dataset.phase;
    const left = waiting[name] || 0;
    const done = schedule.session?.[name];
    const active = schedule.phase === name && (running || left > 0);
    step.dataset.status = active ? 'active' : done?.files && !left ? 'done' : 'idle';
    step.querySelector('em').textContent =
      active && running
        ? `Running now · ${plural(left, 'file')} in this step`
        : left
          ? `${plural(left, 'file')} waiting`
          : done?.files
            ? `${plural(done.files, 'file')} · ${durationLabel(done.seconds)} this session`
            : 'Nothing yet this session';
  }
  const current = status.state !== 'paused' ? status.current : null;
  $('device-now').textContent = current
    ? `${current.camera_name} ${clockOf(current.start)} · ${current.message || 'starting'}`
    : status.paused
      ? `Paused: ${status.paused.reason}`
      : 'Waiting for new recordings';
  const progress = Number(current?.progress);
  $('device-progress').hidden = !current || !Number.isFinite(progress);
  $('device-progress').value = Number.isFinite(progress) ? progress : 0;
}
async function loadScanStatus() {
  let status;
  try {
    status = await api('/api/scan/status');
  } catch {
    $('scan-state').textContent = 'Unreachable';
    renderDeviceStrip(null);
    return;
  }
  if (!status.enabled) {
    $('scan-state').textContent = 'Not configured';
    $('scan-status').replaceChildren();
    renderDeviceStrip(null);
    return;
  }
  const labels = { scanning: 'Scanning', idle: 'Idle', paused: 'Paused', stopped: 'Stopped' };
  $('scan-state').textContent = labels[status.state] || status.state;
  $('scan-state').className =
    `pill${status.state === 'paused' ? ' dismissed' : status.state === 'scanning' ? ' reviewed' : ''}`;
  const q = status.queue;
  const session = status.session;
  const last = status.last;
  const device = status.device || {};
  const rows = [
    ['Backend', status.backend === 'hailo' ? `UGen300 · ${device.state || 'unknown'}` : 'Host CPU'],
    [
      'Device',
      status.backend === 'hailo'
        ? device.hardware || device.error || '—'
        : 'Not used (TRACEBRIEF_BACKEND=cpu)',
    ],
    [
      'Queue',
      `${q.queued + q.processing} to scan · ${q.waiting} settling · ${q.done} done · ${q.failed} failed · ${q.skipped} outside window${q.missing ? ` · ${q.missing} removed before settling` : ''}`,
    ],
    [
      'Now',
      status.current && status.state !== 'paused'
        ? `${status.current.camera_name} ${clockOf(status.current.start)} · ${status.current.message || 'starting'}`
        : status.paused
          ? `Paused: ${status.paused.reason}`
          : 'Waiting for new recordings',
    ],
    [
      'Throughput',
      // Elapsed wall time: files decoded side by side count once, unlike the per-file processing times.
      session.processing_s && session.elapsed_realtime_factor
        ? `${durationLabel(session.footage_s)} of footage in ${durationLabel(session.elapsed_s)} elapsed (${session.elapsed_realtime_factor}× real time) this session`
        : status.scanned?.processing_s
          ? `${durationLabel(status.scanned.footage_s)} of footage, ${durationLabel(status.scanned.processing_s)} of processing summed per file, all scanned files`
          : 'No recording finished yet',
    ],
    [
      'Last file',
      last
        ? `${last.file} · ${plural(last.candidates, 'candidate')} · ${decodeLabel(last.stats?.sampling)}` +
          (last.stats?.sampling?.tail_warning ? ` · ${last.stats.sampling.tail_warning}` : '')
        : '—',
    ],
    ['Watch folder', status.site.watch],
  ];
  const schedule = status.schedule || {};
  if (schedule.mode === 'phased') {
    // On the UGen300 the queue runs in phases: every file detected, then every visual check, then every draft.
    const names = { detection: 'Detection', visual_check: 'Visual checks', draft: 'Drafts' };
    const waiting = schedule.waiting_files || {};
    const timing = schedule.order
      .filter((name) => schedule.session?.[name]?.files)
      .map((name) => `${names[name]} ${durationLabel(schedule.session[name].seconds)}`);
    rows.splice(4, 0, [
      'Phase',
      `${schedule.phase ? `${names[schedule.phase]}${schedule.running ? ' (running)' : ' (next)'}` : 'None waiting'} · ` +
        `waiting: ${schedule.order.map((name) => `${names[name].toLowerCase()} ${waiting[name] || 0}`).join(', ')}` +
        (timing.length ? ` · this session: ${timing.join(', ')}` : ''),
    ]);
  }
  const ignored = Object.entries(status.ignored?.cameras || {});
  if (ignored.length) {
    // Detections dropped by the supervisor's ignore zones and ignore objects (site file), so nothing disappears unseen.
    const names = status.site.cameras || {};
    rows.push([
      'Ignored',
      ignored
        .map(
          ([camera, n]) =>
            `${names[camera]?.name || camera}: ${plural(n.zones, 'zone')}, ${plural(n.objects || 0, 'object')}, ` +
            `${n.forklift} forklift and ${n.person} person ` +
            `detection${n.forklift + n.person === 1 ? '' : 's'} dropped`,
        )
        .join(' · ') + (status.ignored.night ? ` (night of ${status.ignored.night})` : ''),
    ]);
  }
  if (status.note) rows.push(['Note', status.note]);
  $('scan-status').replaceChildren(
    ...rows.flatMap(([term, value]) => [element('dt', '', term), element('dd', '', value)]),
  );
  renderDeviceStrip(status);
  // A finished file adds candidates to the list; refresh it then, not on every status poll.
  if (state.scanDone !== null && state.scanDone !== q.done) loadNight();
  state.scanDone = q.done;
}
init();
