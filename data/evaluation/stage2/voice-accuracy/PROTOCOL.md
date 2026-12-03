# Voice-note accuracy benchmark: protocol (frozen before any device result)

Written 2026-12-02. No clip has been transcribed on the UGen300 yet. If a rule below must change after results exist, the
change is recorded in a "Deviations" section at the end of this file with the date and the reason; the original text stays.

## Question

How accurate is the transcript that TraceBrief's voice note shows the supervisor (Whisper-Small HEF on the UGen300, HailoRT
5.3.2) for warehouse-shift speech, in Traditional Chinese (character error rate, CER) and English (word error rate, WER), on
clean audio and with warehouse-like noise at 10 dB SNR? Until now only latency was measured.

## Limitation that applies to every number (state it wherever a number is quoted)

The speech is synthetic: offline text-to-speech (Piper), two voices per language, one speaker per voice, read speed and
prosody fixed by the model, no hesitation, no real microphone, no room, no accent variation. The Chinese voices are Mainland
Mandarin (zh_CN) voices reading Traditional text converted to Simplified; Taiwan pronunciation is not covered. Real supervisors
will differ, usually for the worse. The result is a repeatable regression and comparison figure for this pipeline, not an
estimate of field accuracy. The noise is synthetic too (below). Only 60 sentences per language: the bootstrap intervals show
how much that matters, and they do not cover voice, speaker or noise variation beyond what is in the set.

## Material

- Sentences: 60 Traditional Chinese and 60 English, written for this benchmark (`sentences.jsonl`, ids `zh-001..zh-060`,
  `en-001..en-060`). Domain: warehouse shift notes (forklifts, aisles, pallets, pedestrians, dock numbers, times, quantities).
  No personal names. Written by the project before TTS and before any device run; never edited after the first transcription.
  Target length when spoken 5-15 s; the actual durations are in `clips.jsonl` and are reported.
- Voices (Piper, ONNX, offline, from the official `rhasspy/piper-voices` repository, run locally): Chinese
  `zh_CN-huayan-medium` and `zh_CN-xiao_ya-medium`; English `en_US-lessac-medium` and `en_US-ryan-medium`. File hashes are
  recorded in `clips.jsonl`'s companion `voices.json`.
- Clips: 60 sentences x 2 voices x 2 languages = 240 clean clips, plus a noisy copy of each = 480 clips. Conditions are named
  `clean` and `noise10`.
- TTS input: the reference text with numbers written out as words (Chinese: Traditional converted to Simplified with OpenCC
  `t2s`, because the zh_CN voices were trained on Simplified; English: digits and times spoken as words using the same
  number-reading rules as the scorer). The reference for scoring is the sentence text, not the TTS input.
- Audio: Piper output (22.05 kHz) resampled to 16 kHz mono with a polyphase filter, scaled to RMS -20 dBFS, 0.3 s of digital
  silence added before and after, written as 16-bit PCM WAV. The device runner passes every file through the app's own
  `voice_note.convert` (ffmpeg, 16 kHz mono 16-bit), so what Whisper receives is exactly what an uploaded note gets.

## Noise (condition noise10)

Reproducible from the clip id. For clip `c` with clean waveform `s` (before the 0.3 s padding; N samples at 16 kHz):

1. `rng = numpy.random.default_rng(int.from_bytes(sha256("accuracy-1202|" + c).digest()[:8], "big"))`, where `c` is the clip
   name without the condition, e.g. `zh-001__huayan`.
2. Pink noise `p`: draw white Gaussian noise `w` over the padded length M (`rng.standard_normal(M)`), take `rfft`, divide
   bin k by `sqrt(k)` for k >= 1 and set bin 0 to 0, `irfft` back to M samples, divide by its RMS (unit RMS).
3. Hum `h`: sum over harmonics j = 1..6 of `a_j * sin(2*pi*60*j*t + phi_j)` with `a_j = 1/j` and `phi_j = rng.uniform(0, 2*pi)`
   (60 Hz mains, as in Taiwan), plus a rumble term `0.5 * lowpass(white, 120 Hz)` (4th-order Butterworth applied to
   `rng.standard_normal(M)`); divide by its RMS (unit RMS).
4. Noise `n = sqrt(0.8) * p + sqrt(0.2) * h` (80 % of the power pink, 20 % hum and rumble; unit RMS up to cross terms).
5. Scale `n` so that `RMS(n) = RMS(s) / 10^(10/20)`, where `RMS(s)` is taken on the unpadded speech `s`. This is a 10 dB
   SNR over the whole clip including its pauses (not speech-active level).
6. `y = padded_s + n`. If `max|y| > 0.98`, scale `y` down so the peak is 0.98 (the SNR is unchanged).

The clean and the noisy copy of a clip are therefore the same speech samples. The constants above are implemented in
`make_audio.py`; `clips.jsonl` records the measured SNR of every noisy clip.

## Text normalisation (identical on reference and hypothesis; `textnorm.py`)

Common: Unicode NFKC (full-width forms to ASCII), then numbers, then the language rules.

Numbers are folded to a spoken form so that "7" and "seven", "14:30" and "fourteen thirty" count as the same:
- English: times `H:MM` -> hours as a number word, then minutes (`00` omitted, `05` -> "oh five", otherwise the number);
  decimals `a.b` -> "a point b" digit by digit; thousands commas removed; `%` -> "percent"; integers up to 999,999 ->
  words ("118" -> "one hundred eighteen", no "and"); `a.m.` / `p.m.` -> `am` / `pm`.
- Chinese: `H:MM` -> `H點MM分` in Chinese numerals (`H:00` -> `H點`; minutes below 10 get 零); decimals -> `X點Y`;
  `N%` -> `百分之N`; integers -> positional Chinese numerals (10 -> 十, 118 -> 一百一十八, 105 -> 一百零五); digit strings with
  a leading zero or longer than 8 digits are read digit by digit.
The sentence set avoids what these rules cannot fold (four-digit identifiers, years, ordinals, on-the-hour `H:00` times).

English (word error rate): lower-case; apostrophes deleted; hyphens and all other punctuation/symbols replaced by a space;
whitespace collapsed; tokens are words. Folds: `fork lift` -> `forklift` (and plural). Nothing else (no spelling or
contraction folding: "okay" vs "ok" would count as an error).

Chinese (character error rate): all whitespace and punctuation removed (ASCII and CJK); Latin letters lower-cased and kept as
characters; tokens are characters. Script: both sides are converted to Simplified with OpenCC `t2s` (character-level, no
phrase conversion) before comparing, so a Simplified answer to a Traditional reference is NOT an error in the primary
metric: the supervisor can read it, and the app already tells users to correct script. Then `兩` -> `二` on both sides
(兩台 / 二台 are spoken and written interchangeably). U+FFFD is kept as one token, so each replacement character counts as
one wrong character (substitution of the missing one, or an insertion).
Secondary metric `cer_strict`: the same without the `t2s` step and the 兩/二 fold, i.e. a Simplified character is an error.
Also reported: `simplified_char_rate`, the share of hypothesis CJK characters that exist only in Simplified form (character
c with `t2s(c) == c` and `s2t(c) != c`).

## Metrics

- Error rate = (S + D + I) / N from a Levenshtein alignment over tokens (unit cost), N = number of reference tokens.
- Primary figure per language x condition x voice (and "all voices"): corpus-level rate, sum of edits over sum of reference
  tokens, over the clips with no device error. Also reported: the mean of per-clip rates and S, D, I totals.
- 95 % confidence interval: percentile bootstrap over sentences (2000 resamples, seed 20261202). A resample draws sentence
  ids with replacement; every clip of a drawn sentence in the cell (both voices in the "all voices" row) enters with its edits
  and reference length. Noise effect: for each language (and voice) the paired difference `rate(noise10) - rate(clean)`
  on the same bootstrap resamples, with its 95 % interval.
- Failures are counted, not hidden, per cell: clips with a device or conversion error (`error` set; excluded from the rate,
  and a second rate with them counted as empty output is also printed); empty or whitespace-only hypotheses (included in the
  rate as all-deletion); clips containing U+FFFD and the number of U+FFFD characters; wrong script (Chinese clip whose letters
  are less than half CJK; English clip with more than 20 % CJK letters); high-error clips (per-clip rate >= 0.5).
  "Garbled" = containing U+FFFD, wrong script, or per-clip rate >= 0.5; the list of garbled clip ids is in `summary.json`.
- Speed (informational, not accuracy): device seconds and real-time factor per cell (median and mean).

## Run conditions

- Same code path as the app: `voice_note.convert` then `voice_note.transcribe(runtime, wav, language, upload)` on a
  `HailoRuntime` built as `server.device_runtime()` builds it; language is the clip's language passed explicitly (`zh` / `en`),
  as when the supervisor picks the note language; model key `whisper_small` (`TRACEBRIEF_VOICE_EN_MODEL` unset). Greedy
  decoding, so a repeat gives the same text (the earlier report records 0.04 s for a repeated note).
- Language auto-detection (`auto`) is not part of this benchmark.
- One pass over all 480 clips; no clip is run twice to pick a better result. Clips with an error are retried once with
  `--retry-errors` and the retry result replaces the error; the first attempt stays in the log.
- Device state (HailoRT 5.3.2, USB-C current limit, firmware) is recorded in the results header.

## What will be reported

The per-cell table (rate, 95 % CI, n, S/D/I, failure counts), the noise-effect table, the list of garbled clips, the
limitation paragraph above, and the exact git/commit-free identifiers: `sentences.jsonl` SHA-256, `clips.jsonl` SHA-256,
Piper and voice hashes. Numbers are quoted only with "synthetic speech, two voices per language" attached.

## Deviations

(none yet)
