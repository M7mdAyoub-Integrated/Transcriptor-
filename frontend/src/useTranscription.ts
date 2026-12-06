import { useCallback, useEffect, useRef, useState } from 'react';
import * as api from './api';

export type Phase = 'idle' | 'uploading' | 'working' | 'completed' | 'failed' | 'cancelled' | 'expired';

function save(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export function useTranscription() {
  const [phase, setPhase] = useState<Phase>('idle');
  const [uploaded, setUploaded] = useState(0);
  const [status, setStatus] = useState<api.Status | null>(null);
  const [error, setError] = useState('');
  const [downloadError, setDownloadError] = useState('');
  const [cancelling, setCancelling] = useState(false);
  const job = useRef<api.Job | null>(null);      // memory only; never persisted
  const abort = useRef<(() => void) | null>(null);
  const timer = useRef(0);
  const run = useRef(0);                          // invalidates late callbacks after reset/unmount
  const busy = useRef(false);
  const format = useRef<api.Format>('txt');       // the file type chosen before starting

  const stop = useCallback(() => { run.current++; clearTimeout(timer.current); abort.current?.(); abort.current = null; busy.current = false; }, []);
  useEffect(() => stop, [stop]);

  const download = useCallback(async (kind?: api.Format) => {
    if (!job.current) return;
    const mine = run.current, as = kind ?? format.current;
    setDownloadError('');
    try {
      const j = job.current;
      const [blob, s] = [await api.fetchResult(j, as), await api.getStatus(j)];
      if (mine === run.current) save(blob, (s.filename ?? 'transcript.txt').replace(/\.txt$/, `.${as}`));
    } catch (e) {
      if (mine !== run.current) return;
      const f = e as api.ApiFailure;
      if (f.status === 404 || f.status === 410) setPhase('expired');
      else setDownloadError(f.message);
    }
  }, []);

  const poll = useCallback(async (mine: number, failures = 0) => {
    if (mine !== run.current || !job.current) return;
    let next = 0;
    try {
      const s = await api.getStatus(job.current);
      if (mine !== run.current) return;
      setStatus(s);
      if (s.state === 'completed') { busy.current = false; setPhase('completed'); void download(); return; }
      if (s.state === 'failed') { setError(s.error?.message ?? 'Transcription failed.'); setPhase('failed'); return; }
      if (s.state === 'cancelled' || s.state === 'expired') { setPhase(s.state); return; }
    } catch (e) {
      if (mine !== run.current) return;
      const f = e as api.ApiFailure;
      if (f.status === 404 || f.status === 410) { setPhase('expired'); return; }
      next = failures + 1;
      if (next > 8) { setError(f.message); setPhase('failed'); return; }
    }
    timer.current = window.setTimeout(() => void poll(mine, next), 1500 * (1 + Math.min(next, 4)));
  }, [download]);

  const start = useCallback(async (file: File, options: api.Options) => {
    if (busy.current) return;
    busy.current = true;
    format.current = options.format;
    const mine = ++run.current;
    setError(''); setDownloadError(''); setStatus(null); setUploaded(0); setCancelling(false); setPhase('uploading');
    try {
      const h = await api.getHealth();
      if (mine !== run.current) return;
      if (!h.accepting) throw new api.ApiFailure('The service is busy. Please try again shortly.');
      const u = api.upload(file, options, f => mine === run.current && setUploaded(f));
      abort.current = u.abort;
      const j = await u.done;
      abort.current = null;
      if (mine !== run.current) { void api.deleteJob(j).catch(() => {}); return; }
      job.current = j;
      setPhase('working');
      void poll(mine);
    } catch (e) {
      if (mine !== run.current) return;
      busy.current = false;
      setError((e as Error).message);
      setPhase('failed');
    }
  }, [poll]);

  const cancel = useCallback(async () => {
    if (!job.current) { stop(); setPhase('cancelled'); return; }
    setCancelling(true);
    try { await api.cancelJob(job.current); } catch (e) { setCancelling(false); setDownloadError((e as Error).message); }
  }, [stop]);

  const reset = useCallback(() => {
    stop();
    if (job.current) void api.deleteJob(job.current).catch(() => {});
    job.current = null;
    setStatus(null); setError(''); setDownloadError(''); setPhase('idle');
  }, [stop]);

  const active = phase === 'uploading' || phase === 'working';
  useEffect(() => {
    if (!active) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    addEventListener('beforeunload', warn);
    return () => removeEventListener('beforeunload', warn);
  }, [active]);

  // Keep a phone's screen on while the recording uploads and is transcribed. A phone that locks itself pauses the
  // page, which can break the upload or miss the transcript before it is deleted. The phone drops the lock whenever
  // the page is hidden, so it is taken again each time the page comes back.
  useEffect(() => {
    if (!active || !('wakeLock' in navigator)) return;
    let lock: WakeLockSentinel | null = null, live = true;
    const take = () => {
      if (document.visibilityState !== 'visible') return;
      navigator.wakeLock.request('screen').then(l => { if (live) lock = l; else void l.release(); }, () => { /* not allowed now */ });
    };
    take();
    document.addEventListener('visibilitychange', take);
    return () => { live = false; document.removeEventListener('visibilitychange', take); void lock?.release().catch(() => {}); };
  }, [active]);

  return { phase, uploaded, status, error, downloadError, cancelling, start, cancel, reset, download };
}
