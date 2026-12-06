export type Limits = { maxBytes: number; maxSeconds: number; extensions: string[]; resultMinutes: number };
export type Health = { ready: boolean; model: string; accepting: boolean; speakers?: boolean; limits: Limits };
export type Job = { jobId: string; token: string };
export type Format = 'docx' | 'txt';
/** speakers: 'off', 'auto' (count them) or how many, '2'..'8' */
export type Options = { timestamps: boolean; speakers: string; format: Format };
export type Status = {
  state: string; progress: number | null; etaSeconds: number | null; elapsedSeconds: number | null;
  queuePosition: number | null; filename: string | null; error: { code: string; message: string } | null;
};

export class ApiFailure extends Error {
  constructor(message: string, public status = 0) { super(message); }
}

let base: string | null = null;
const LOCAL = ['127.0.0.1', 'localhost'];

/** 'ok'; 'unconfigured' when no valid backend is set (hosted pages never fall back to localhost); or 'offline' when the
 * settings could not be fetched at all, as when the app on this computer has stopped. */
export async function loadConfig(): Promise<'ok' | 'unconfigured' | 'offline'> {
  base = null;
  let r: Response;
  try { r = await fetch('/config.json', { cache: 'no-store' }); } catch { return 'offline'; }
  try {
    const c = r.ok ? await r.json() : null;
    if (c && typeof c === 'object') {
      if (c.localSameOrigin === true && LOCAL.includes(location.hostname)) {
        base = '';
      } else if (typeof c.apiBaseUrl === 'string' && c.apiBaseUrl.trim()) {
        const raw = c.apiBaseUrl.trim().replace(/\/+$/, '');
        const u = new URL(raw);
        if (u.protocol === 'https:' && u.origin === raw.toLowerCase()) base = u.origin;
      }
    }
  } catch { /* malformed configuration */ }
  return base !== null ? 'ok' : 'unconfigured';
}

async function call(path: string, init: RequestInit = {}, token?: string) {
  if (base === null) throw new ApiFailure('The transcription service is not configured.');
  let r: Response;
  try {
    r = await fetch(base + path, {
      ...init, cache: 'no-store', credentials: 'omit',
      signal: AbortSignal.timeout(20000),
      headers: token ? { Authorization: `Bearer ${token}` } : undefined,
    });
  } catch {
    throw new ApiFailure('The transcription service could not be reached.');
  }
  if (!r.ok) throw new ApiFailure(await message(r), r.status);
  return r;
}

async function message(r: Response) {
  try { return (await r.json()).error.message as string; } catch { return 'The request could not be completed.'; }
}

export const getHealth = async (): Promise<Health> => (await call('/api/health')).json();
export const getStatus = async (j: Job): Promise<Status> => (await call(`/api/jobs/${j.jobId}/status`, {}, j.token)).json();
export const cancelJob = (j: Job) => call(`/api/jobs/${j.jobId}/cancel`, { method: 'POST' }, j.token);
export const deleteJob = (j: Job) => call(`/api/jobs/${j.jobId}`, { method: 'DELETE' }, j.token);
export const fetchResult = async (j: Job, format: Format) => (await call(`/api/jobs/${j.jobId}/download?format=${format}`, {}, j.token)).blob();

export function upload(file: File, options: Options, onProgress: (f: number) => void): { done: Promise<Job>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const done = new Promise<Job>((resolve, reject) => {
    if (base === null) return reject(new ApiFailure('The transcription service is not configured.'));
    xhr.open('POST', `${base}/api/transcribe`);
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body: any = null;
      try { body = JSON.parse(xhr.responseText); } catch { /* handled below */ }
      if (xhr.status === 202 && body?.jobId && body?.token) resolve(body);
      else reject(new ApiFailure(body?.error?.message ?? 'The upload could not be completed.', xhr.status));
    };
    xhr.onerror = () => reject(new ApiFailure('The upload was interrupted. Please try again.'));
    xhr.onabort = () => reject(new ApiFailure('cancelled', -1));
    const form = new FormData();
    form.append('consent', 'true');
    form.append('timestamps', String(options.timestamps));
    form.append('speakers', options.speakers);
    form.append('file', file);
    xhr.send(form);
  });
  return { done, abort: () => xhr.abort() };
}
