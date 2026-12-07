import { useEffect, useRef, useState, type DragEvent } from 'react';
import { getHealth, loadConfig, type Format, type Health } from './api';
import { useTranscription } from './useTranscription';

/** What the transcript should look like. The file type has no default: the user is asked once, then it is remembered. */
type Choices = { timestamps: boolean; speakers: string; format: Format | null };
const KEY = 'transcript-options';
const FORMATS: Record<Format, string> = { docx: 'Word (.docx)', txt: 'Text (.txt)' };
function remembered(): Choices {
  const c: Choices = { timestamps: true, speakers: 'auto', format: null };
  try {
    const o = JSON.parse(localStorage.getItem(KEY) ?? '{}');
    if (typeof o.timestamps === 'boolean') c.timestamps = o.timestamps;
    if (/^(off|auto|[2-6])$/.test(o.speakers)) c.speakers = o.speakers;
    if (o.format === 'docx' || o.format === 'txt') c.format = o.format;
  } catch { /* nothing remembered, or storage is blocked */ }
  return c;
}

const bytes = (n: number) => n >= 1e9 ? `${(n / 1e9).toFixed(n % 1e9 ? 2 : 0)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
const clock = (s: number) => {
  const t = Math.round(s), h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60, p = (v: number) => String(v).padStart(2, '0');
  return h ? `${h}:${p(m)}:${p(t % 60)}` : `${m}:${p(t % 60)}`;
};

const STAGES: Record<string, string> = {
  queued: 'Waiting in queue', preparing: 'Preparing audio', speakers: 'Telling speakers apart', loading_model: 'Loading speech model',
  transcribing: 'Transcribing', generating: 'Writing the transcript', cancelling: 'Cancelling',
};

/** Three faint open rings, after the Integrated logo; decoration only. */
function Rings() {
  return (
    <svg className="rings" viewBox="0 0 760 760" aria-hidden="true">
      <circle cx="380" cy="380" r="350" strokeDasharray="1750 450" transform="rotate(200 380 380)" />
      <circle className="tint" cx="380" cy="380" r="250" strokeDasharray="1250 320" transform="rotate(-70 380 380)" />
      <circle cx="380" cy="380" r="150" strokeDasharray="760 180" transform="rotate(40 380 380)" />
    </svg>
  );
}

function UploadIcon() {
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15V4M7.5 8.5L12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></svg>;
}

function LockIcon() {
  return <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="11" width="14" height="10" rx="2" /><path d="M8 11V8a4 4 0 0 1 8 0v3" /></svg>;
}

function Progress({ value, label }: { value: number | null; label: string }) {
  const pct = value === null ? undefined : Math.round(value * 100);
  return (
    <div className="track" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
      <div className={pct === undefined ? 'bar unknown' : 'bar'} style={pct === undefined ? undefined : { width: `${pct}%` }} />
    </div>
  );
}

export function App() {
  const [service, setService] = useState<'checking' | 'unconfigured' | 'offline' | 'ok'>('checking');
  const [health, setHealth] = useState<Health | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [consent, setConsent] = useState(false);
  const [choices, setChoices] = useState(remembered);
  const [problem, setProblem] = useState('');
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const t = useTranscription();

  const connect = async () => {
    setService('checking');
    const config = await loadConfig();
    if (config !== 'ok') return setService(config);
    try { setHealth(await getHealth()); setService('ok'); } catch { setService('offline'); }
  };
  useEffect(() => { void connect(); }, []);
  useEffect(() => { if (t.phase !== 'idle') heading.current?.focus(); }, [t.phase]);

  const limits = health?.limits;
  const canLabel = health?.speakers === true;
  const speakers = canLabel ? choices.speakers : 'off';
  const pick = (change: Partial<Choices>) => {
    const next = { ...choices, ...change };
    setChoices(next);
    try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* not remembered */ }
  };
  const begin = () => {
    if (file && choices.format) void t.start(file, { timestamps: choices.timestamps, speakers, format: choices.format });
  };
  const other: Format = choices.format === 'txt' ? 'docx' : 'txt';

  const choose = (f: File | undefined) => {
    if (!f || !limits) return;
    setProblem(''); setDuration(null); setConsent(false); setFile(null);
    const ext = f.name.split('.').pop()?.toLowerCase() ?? '';
    if (!limits.extensions.includes(ext)) return setProblem('This file type is not supported.');
    if (!f.size) return setProblem('This file is empty.');
    if (f.size > limits.maxBytes) return setProblem(`This file is larger than ${bytes(limits.maxBytes)}.`);
    setFile(f);
    const url = URL.createObjectURL(f), media = new Audio();
    const end = () => { media.removeAttribute('src'); URL.revokeObjectURL(url); };
    media.preload = 'metadata';
    media.onloadedmetadata = () => {
      const d = media.duration;
      if (Number.isFinite(d)) setFile(cur => { if (cur === f) setDuration(d); return cur; });
      end();
    };
    media.onerror = end;
    media.src = url;
  };
  const clear = () => { setFile(null); setDuration(null); setConsent(false); setProblem(''); if (input.current) input.current.value = ''; };
  const again = () => { clear(); t.reset(); void connect(); };

  const drop = (e: DragEvent) => {
    e.preventDefault(); setOver(false);
    if (service !== 'ok') return;
    if (e.dataTransfer.files.length > 1) return setProblem('Please add one recording at a time.');
    choose(e.dataTransfer.files[0]);
  };
  // A file dropped outside the box must not navigate the page away.
  useEffect(() => {
    const block = (e: globalThis.DragEvent) => e.preventDefault();
    addEventListener('dragover', block); addEventListener('drop', block);
    return () => { removeEventListener('dragover', block); removeEventListener('drop', block); };
  }, []);

  const s = t.status;
  const stage = t.phase === 'uploading' ? (t.uploaded >= 1 ? 'Checking recording' : 'Uploading')
    : t.cancelling ? STAGES.cancelling : STAGES[s?.state ?? 'queued'] ?? 'Working';
  const value = t.phase === 'uploading' ? (t.uploaded >= 1 ? null : t.uploaded) : t.cancelling ? null : s?.progress ?? null;

  return (
    <>
      <Rings />
      <header>
        <img src="/logo.png" alt="" width="40" height="38" />
        <span className="brand"><span className="brand-name">Integrated</span><span className="brand-sub">Transcription</span></span>
      </header>
      <main>
        {t.phase === 'idle' && <div className="intro">
          <h1 ref={heading} tabIndex={-1}>Turn audio into text.</h1>
          <p className="lead">Arabic, English or both, detected automatically. Get a Word or text file back.</p>
        </div>}
        <div className="card">
        {t.phase === 'idle' && <>
          {service === 'unconfigured' && <div className="notice" role="alert"><strong>Backend not configured.</strong> Uploads are disabled until the site owner connects a transcription service.</div>}
          {service === 'offline' && <div className="notice" role="alert"><strong>Service unavailable.</strong> The transcription service could not be reached. <button className="link" onClick={() => void connect()}>Try again</button></div>}
          {service === 'ok' && health?.model === 'error' && <div className="notice" role="alert"><strong>Speech model problem.</strong> The model could not be loaded; transcription may fail.</div>}

          <input ref={input} id="file" className="sr" type="file" disabled={service !== 'ok'} tabIndex={-1} aria-hidden="true"
            accept={limits?.extensions.map(x => `.${x}`).join(',')} onChange={e => { choose(e.target.files?.[0]); e.target.value = ''; }} />

          {!file ? (
            <div className={over ? 'drop over' : 'drop'} onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}>
              <span className="drop-icon"><UploadIcon /></span>
              <p className="drop-title"><span className="no-touch">Drag and drop your recording</span><span className="touch">Choose your recording</span></p>
              <button className="secondary" disabled={service !== 'ok'} onClick={() => input.current?.click()}>Browse files</button>
              {limits && <p className="small">{limits.extensions.map(x => x.toUpperCase()).join(', ')}<br />Up to {bytes(limits.maxBytes)} and {Math.round(limits.maxSeconds / 3600)} hours</p>}
            </div>
          ) : (
            <div className="file" onDragOver={e => e.preventDefault()} onDrop={drop}>
              <div><bdi dir="auto" className="name" title={file.name}>{file.name}</bdi>
                <span className="small">{bytes(file.size)}{duration !== null && ` · ${clock(duration)}`}</span></div>
              <div className="row"><button className="link" onClick={() => input.current?.click()}>Change</button><button className="link" onClick={clear}>Remove</button></div>
            </div>
          )}
          {problem && <p className="error" role="alert">{problem}</p>}
          {file && <fieldset className="options">
            <legend>Your transcript</legend>
            <label><input type="checkbox" checked={choices.timestamps} onChange={e => pick({ timestamps: e.target.checked })} /> Show the time of each paragraph</label>
            <label>Speakers
              <select value={speakers} disabled={!canLabel} onChange={e => pick({ speakers: e.target.value })}>
                <option value="off">Do not label</option>
                <option value="auto">Label them, count for me</option>
                {[2, 3, 4, 5, 6].map(n => <option key={n} value={n}>Label them, {n} speakers</option>)}
              </select>
            </label>
            {!canLabel && <p className="small">Speaker labels are not installed on this server.</p>}
            {canLabel && speakers === 'auto' && <p className="small">If you know how many people speak, choose the number: it is more reliable.</p>}
            <div className="format" role="radiogroup" aria-label="File type">
              <span>Save as</span>
              {(['docx', 'txt'] as Format[]).map(f => <label key={f}>
                <input type="radio" name="format" checked={choices.format === f} onChange={() => pick({ format: f })} /> {FORMATS[f]}</label>)}
            </div>
            {!choices.format && <p className="small">Choose Word or Text to continue.</p>}
          </fieldset>}
          {file && <label className="consent"><input type="checkbox" checked={consent} onChange={e => setConsent(e.target.checked)} /> I confirm that I have permission to process this recording.</label>}
          <button className="primary" disabled={!file || !consent || !choices.format || service !== 'ok'} onClick={begin}>Start transcription</button>
        </>}

        {(t.phase === 'uploading' || t.phase === 'working') && <>
          <h1 ref={heading} tabIndex={-1}>{stage}&hellip;</h1>
          {file && <bdi dir="auto" className="name center">{file.name}</bdi>}
          <Progress value={value} label={stage} />
          <div className="facts">
            <span>{value !== null ? `${Math.round(value * 100)}%` : ' '}</span>
            {s?.state === 'queued' && s.queuePosition && !t.cancelling && <span>Position {s.queuePosition} in queue</span>}
            {t.phase === 'working' && s?.elapsedSeconds != null && <span>Elapsed {clock(s.elapsedSeconds)}</span>}
            {s?.etaSeconds != null && !t.cancelling && <span>About {clock(s.etaSeconds)} left</span>}
          </div>
          {t.downloadError && <p className="error" role="alert">{t.downloadError}</p>}
          <p className="small">Keep this page open, with the screen on, until your transcript has downloaded.</p>
          <button className="secondary wide" disabled={t.cancelling} onClick={() => void t.cancel()}>{t.cancelling ? 'Cancelling…' : 'Cancel'}</button>
        </>}

        {t.phase === 'completed' && <>
          <h1 ref={heading} tabIndex={-1}>Your transcript is ready.</h1>
          <p className="lead">The download should start automatically.</p>
          <bdi dir="auto" className="name center">{s?.filename?.replace(/\.txt$/, `.${choices.format ?? 'txt'}`)}</bdi>
          {t.downloadError && <p className="error" role="alert">{t.downloadError}</p>}
          <button className="primary" onClick={() => void t.download()}>Download {FORMATS[choices.format ?? 'txt']}</button>
          <button className="secondary wide" onClick={() => void t.download(other)}>Download as {FORMATS[other]} instead</button>
          <button className="secondary wide" onClick={again}>Transcribe another file</button>
          <p className="small">Available for {limits?.resultMinutes ?? 10} minutes, then automatically deleted.</p>
        </>}

        {(t.phase === 'failed' || t.phase === 'cancelled' || t.phase === 'expired') && <>
          <h1 ref={heading} tabIndex={-1}>{t.phase === 'failed' ? 'Something went wrong.' : t.phase === 'cancelled' ? 'Transcription cancelled.' : 'This transcript has expired.'}</h1>
          <p className={t.phase === 'failed' ? 'error' : 'lead'} role={t.phase === 'failed' ? 'alert' : undefined}>
            {t.phase === 'failed' ? t.error : t.phase === 'cancelled' ? 'Your recording is being deleted.' : 'Temporary files were deleted. Please upload the recording again.'}</p>
          <button className="primary" onClick={again}>Start over</button>
        </>}
        <div className="sr" role="status" aria-live="polite">{t.phase === 'uploading' || t.phase === 'working' ? stage : t.phase === 'completed' ? 'Transcript ready. Download started.' : ''}</div>
        </div>
        {t.phase === 'idle' && <p className="small privacy"><LockIcon /> Files are processed locally and stored temporarily, then automatically deleted.</p>}
      </main>
      <footer>From Insight to Impact</footer>
    </>
  );
}
