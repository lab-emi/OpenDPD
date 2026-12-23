/**
 * Thin fetch wrapper over /api/v1: same-origin cookies, CSRF header on
 * writes, and the uniform error envelope turned into ApiError.
 */
import type { SessionInfo } from './types'
import { boundedRead } from './read-queue'

export const WEB_MODE = import.meta.env.VITE_STUDIO_MODE === 'web'
export const API_ORIGIN = WEB_MODE ? String(import.meta.env.VITE_API_ORIGIN).replace(/\/$/, '') : ''
export const API = `${API_ORIGIN}/api/v1`
const SESSION_KEY = `opendpd-web-session:${API_ORIGIN}`
const QUEUE_KEY = `opendpd-web-queue:${API_ORIGIN}`
export type WebSessionInfo = SessionInfo & {
  compute_budget?: { remaining_runs: number; run_seconds: number; remaining_seconds: number }
  mode?: 'web'; expires_at?: string; idle_expires_at?: string; server_time?: string; inactivity_seconds?: number; access_token?: string
}
export type WebQueueInfo = WebSessionInfo & { authenticated: false; status: 'queued'; queue_position: number; waiting: number; reason: 'capacity' | 'cleanup' | 'storage'; retry_after_seconds: number; admission_resumes_at: string | null }
export type WebAdmissionInfo = WebSessionInfo | WebQueueInfo
const CSRF_HEADER = 'X-OpenDPD-CSRF'

export interface ApiErrorDetail {
  field?: string
  message: string
  hint?: string | null
}

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly details: ApiErrorDetail[]
  readonly hint: string | null
  retryAfterMs = 0

  constructor(status: number, code: string, message: string, details: ApiErrorDetail[] = [], hint: string | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.details = details
    this.hint = hint
  }
}

/** Fetch cannot distinguish DNS, offline, TLS and blocked cross-origin requests. */
export class ApiConnectionError extends Error {
  readonly origin: string

  constructor(origin: string) {
    super(`Cannot connect to the compute server at ${origin}`)
    this.name = 'ApiConnectionError'
    this.origin = origin
  }
}

async function fetchApi(input: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init)
  } catch (error) {
    if (WEB_MODE && error instanceof TypeError) throw new ApiConnectionError(API_ORIGIN)
    throw error
  }
}

let csrfToken: string | null = null

function bearerToken(): string | null {
  return WEB_MODE ? sessionStorage.getItem(SESSION_KEY) : null
}

export function clearWebSession(): void {
  sessionStorage.removeItem(SESSION_KEY)
}

function authorizationHeaders(): Record<string, string> {
  const token = bearerToken()
  return token ? { Authorization: `Bearer ${token}` } : {}
}

/** Without a session every request fails: the hosted workspace is gone, or the local Studio was started again. SessionGate takes over. */
function expired(response: Response): void {
  if (response.status !== 401) return
  if (WEB_MODE) clearWebSession()
  window.dispatchEvent(new Event('opendpd-session-expired'))
}

export function setCsrfToken(token: string | null): void {
  csrfToken = token
}

async function parseError(response: Response): Promise<ApiError> {
  let code = 'http_error'
  let message = `${response.status} ${response.statusText}`
  let details: ApiErrorDetail[] = []
  let hint: string | null = null
  try {
    const body = (await response.json()) as { error?: { code: string; message: string; details?: ApiErrorDetail[]; hint?: string | null } }
    if (body.error) {
      code = body.error.code
      message = body.error.message
      details = body.error.details ?? []
      hint = body.error.hint ?? null
    }
  } catch {
    // non-JSON body: keep the HTTP status text
  }
  const error = new ApiError(response.status, code, message, details, hint)
  const retry = response.headers.get('retry-after')
  if (retry) error.retryAfterMs = Math.max(0, Math.min(60_000, /^\d+$/.test(retry) ? Number(retry) * 1000 : Date.parse(retry) - Date.now())) || 0
  return error
}

async function request<T>(method: 'GET' | 'POST' | 'PUT', path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const session = bearerToken()
  const headers: Record<string, string> = { Accept: 'application/json', ...authorizationHeaders() }
  if (body !== undefined || method !== 'GET') headers['Content-Type'] = 'application/json'
  if (!WEB_MODE && method !== 'GET' && csrfToken) headers[CSRF_HEADER] = csrfToken
  const response = await fetchApi(`${API}${path}`, {
    method,
    headers,
    redirect: 'error',
    credentials: WEB_MODE ? 'omit' : 'same-origin',
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  })
  if (WEB_MODE && bearerToken() !== session) throw new DOMException('Session changed', 'AbortError')
  if (!response.ok) { expired(response); throw await parseError(response) }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** Multipart POST (file upload): same cookie/CSRF rules, no JSON body. */
async function upload<T>(path: string, form: FormData): Promise<T> {
  if (WEB_MODE) {
    const file = form.get('file')
    if (!['/datasets/upload', '/signal-analyzer/upload'].includes(path) || !(file instanceof File) || !/\.csv$/i.test(file.name)) throw new ApiError(415, 'csv_required', 'Only CSV signal or dataset uploads are accepted')
    if (file.size > 25 * 1024 * 1024) throw new ApiError(413, 'payload_too_large', 'CSV files must be at most 25 MiB')
    const session = bearerToken()
    const response = await fetchApi(`${API}${path}?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'text/csv', ...authorizationHeaders() },
      credentials: 'omit', redirect: 'error', body: file, signal: AbortSignal.timeout(60_000),
    })
    if (bearerToken() !== session) throw new DOMException('Session changed', 'AbortError')
    if (!response.ok) { expired(response); throw await parseError(response) }
    return await response.json() as T
  }
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (csrfToken) headers[CSRF_HEADER] = csrfToken
  const response = await fetchApi(`${API}${path}`, { method: 'POST', headers, credentials: 'same-origin', redirect: 'error', body: form })
  if (!response.ok) { expired(response); throw await parseError(response) }
  return (await response.json()) as T
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => {
    const session = bearerToken()
    return WEB_MODE ? boundedRead((readSignal) => {
      if (bearerToken() !== session) throw new DOMException('Session changed', 'AbortError')
      return request<T>('GET', path, undefined, readSignal)
    }, signal) : request<T>('GET', path, undefined, signal)
  },
  post: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('POST', path, body, signal),
  put: <T>(path: string, body?: unknown) => request<T>('PUT', path, body),
  upload,
}

/** Loads the session and remembers the CSRF token for later writes. */
export async function loadSession(signal?: AbortSignal): Promise<WebSessionInfo> {
  if (WEB_MODE && !bearerToken()) return { authenticated: false, mode: 'web', version: '' }
  let info: WebSessionInfo
  try {
    info = await api.get<WebSessionInfo>('/session', signal)
  } catch (error) {
    if (WEB_MODE && error instanceof ApiError && error.status === 401) return { authenticated: false, mode: 'web', version: '' }
    throw error
  }
  setCsrfToken(info.csrf_token ?? null)
  return info
}

/** Share the read budget so a foreground heartbeat cannot consume Stop's slot. */
export function reportWebActivity(signal?: AbortSignal): Promise<WebSessionInfo> {
  const session = bearerToken()
  return boundedRead(readSignal => {
    if (bearerToken() !== session) throw new DOMException('Session changed', 'AbortError')
    return request<WebSessionInfo>('POST', '/web/activity', {}, readSignal)
  }, signal)
}

export function hasQueuedWebSession(): boolean {
  return sessionStorage.getItem(QUEUE_KEY) !== null
}

export function clearWebQueue(): void {
  sessionStorage.removeItem(QUEUE_KEY)
}

export async function createWebSession(signal?: AbortSignal): Promise<WebAdmissionInfo> {
  if (bearerToken()) return api.post<WebSessionInfo>('/web/sessions', {})
  let ticket = sessionStorage.getItem(QUEUE_KEY)
  if (!ticket) {
    ticket = Array.from(crypto.getRandomValues(new Uint8Array(32)), byte => byte.toString(16).padStart(2, '0')).join('')
    sessionStorage.setItem(QUEUE_KEY, ticket)
  }
  // Retries during the admission lease reuse one capability and cannot create
  // a second workspace. Neither secret enters a URL or query cache.
  const response = await fetchApi(`${API}/web/sessions`, { method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json', Authorization: `Queue ${ticket}` },
    credentials: 'omit', redirect: 'error', body: '{}', signal: signal ?? AbortSignal.timeout(30_000) })
  if (sessionStorage.getItem(QUEUE_KEY) !== ticket) throw new DOMException('Queue changed', 'AbortError')
  if (!response.ok) { expired(response); throw await parseError(response) }
  const info = await response.json() as WebAdmissionInfo & { queue_token?: string }
  if (sessionStorage.getItem(QUEUE_KEY) !== ticket) throw new DOMException('Queue changed', 'AbortError')
  if (info.access_token) sessionStorage.setItem(SESSION_KEY, info.access_token)
  if (info.authenticated) clearWebQueue()
  // Keep the capability out of React Query caches and browser-visible diagnostics.
  const { access_token: _token, queue_token: _queue, ...publicInfo } = info
  return publicInfo
}

export async function cancelWebQueue(): Promise<void> {
  const ticket = sessionStorage.getItem(QUEUE_KEY)
  clearWebQueue()
  if (!ticket) return
  const response = await fetchApi(`${API}/web/queue/cancel`, { method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Queue ${ticket}` },
    credentials: 'omit', redirect: 'error', body: '{}', signal: AbortSignal.timeout(15_000) })
  if (!response.ok) { expired(response); throw await parseError(response) }
}

export async function endWebSession(): Promise<void> {
  await api.post('/web/sessions/end', {})
  clearWebSession()
  window.dispatchEvent(new Event('opendpd-session-expired'))
}

/** Authenticated downloads never put bearer capabilities into URLs or referrers. */
export async function downloadFile(href: string, filename?: string): Promise<void> {
  const url = new URL(artifactDownloadUrl(href))
  const session = bearerToken()
  const download = async (signal?: AbortSignal) => {
    if (WEB_MODE && bearerToken() !== session) throw new DOMException('Session changed', 'AbortError')
    const response = await fetchApi(url.href, { headers: authorizationHeaders(), credentials: WEB_MODE ? 'omit' : 'same-origin', redirect: 'error', signal })
    if (WEB_MODE && bearerToken() !== session) throw new DOMException('Session changed', 'AbortError')
    if (!response.ok) { expired(response); throw await parseError(response) }
    return { data: await response.blob(), disposition: response.headers.get('content-disposition') ?? '' }
  }
  const { data, disposition } = WEB_MODE ? await boundedRead(download, undefined, 120_000) : await download()
  const suggested = disposition.match(/filename="([^"\r\n]+)"/)?.[1]
  const blob = URL.createObjectURL(data)
  const link = document.createElement('a')
  link.href = blob
  link.download = (filename || suggested || url.pathname.split('/').pop() || 'download').replace(/[/\\]/g, '_')
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(blob), 1000)
}

export async function bootstrapSession(token: string): Promise<SessionInfo> {
  const info = await api.post<SessionInfo>('/session/bootstrap', { token })
  setCsrfToken(info.csrf_token ?? null)
  return info
}

export function artifactUrl(runId: string, artifactId: string): string {
  return `${API}/artifacts/${encodeURIComponent(runId)}/${encodeURIComponent(artifactId)}`
}


/** React Query reads always propagate cancellation to the bounded read queue. */
export const getQuery = <T>(path: string) => ({ signal }: { signal: AbortSignal }) => api.get<T>(path, signal)

export function artifactDownloadUrl(href: string): string {
  const expected = WEB_MODE ? API_ORIGIN : window.location.origin
  const url = new URL(href, expected)
  if (url.origin !== expected || url.username || url.password || !url.pathname.startsWith('/api/v1/')) throw new Error('Invalid artifact URL')
  return url.href
}

export function safePullRequestUrl(value?: string | null): string | undefined {
  return value && /^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/pull\/[0-9]+$/.test(value) ? value : undefined
}


/** An invalid or encoded run path must never throw during layout rendering. */
export function runIdFromPath(pathname: string): string {
  if (!pathname.startsWith('/runs/')) return ''
  try {
    const value = decodeURIComponent(pathname.split('/')[2] ?? '')
    return /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value) ? value : ''
  } catch { return '' }
}
