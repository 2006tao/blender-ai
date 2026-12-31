import type { ServerEvent, StateSnapshot, XiangyangIndex } from './types';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const errMsg = data?.error?.message || data?.detail || data?.message || `HTTP ${res.status}`;
    const err: any = new Error(errMsg);
    err.status = res.status;
    err.body = data;
    throw err;
  }
  return data as T;
}

export const api = {
  getHealth: () => jsonFetch<any>('/health'),
  getProjects: () => jsonFetch<any>('/projects'),
  resetDemo: () => jsonFetch<any>('/projects/reset', { method: 'POST', body: '{}' }),
  createBlank: () => jsonFetch<any>('/projects/blank', { method: 'POST', body: '{}' }),
  getState: (projectId = 'demo-school') =>
    jsonFetch<StateSnapshot>(`/state?projectId=${encodeURIComponent(projectId)}`),
  getRevision: (revision: number, projectId = 'demo-school') =>
    jsonFetch<any>(`/revisions/${revision}?projectId=${encodeURIComponent(projectId)}`),
  postCommand: (body: Record<string, any>) =>
    jsonFetch<any>('/commands', { method: 'POST', body: JSON.stringify(body) }),
  controlRun: (runId: string, action: string, projectId = 'demo-school', targetId?: string) =>
    jsonFetch<any>(`/runs/${encodeURIComponent(runId)}/control`, {
      method: 'POST',
      body: JSON.stringify({ projectId, action, targetId }),
    }),
  undoChange: (changeId: string, projectId = 'demo-school', force = false) =>
    jsonFetch<any>(`/changes/${encodeURIComponent(changeId)}/undo`, {
      method: 'POST',
      body: JSON.stringify({ projectId, force }),
    }),
  confirmField: (objectId: string, field: string, value: any, locked: boolean, projectId = 'demo-school', reason?: string) =>
    jsonFetch<any>(`/objects/${encodeURIComponent(objectId)}/confirm`, {
      method: 'POST',
      body: JSON.stringify({ projectId, field, value, locked, reason: reason || (locked ? '用户确认锁定' : '用户解除锁定') }),
    }),
  deleteFact: (factId: string, projectId = 'demo-school') =>
    jsonFetch<any>(`/facts/${encodeURIComponent(factId)}?projectId=${encodeURIComponent(projectId)}`, {
      method: 'DELETE',
    }),
  postObservation: (body: Record<string, any>) =>
    jsonFetch<any>('/observations', { method: 'POST', body: JSON.stringify(body) }),
  getUsage: (projectId = 'demo-school', runId?: string) =>
    jsonFetch<any>(`/usage?projectId=${encodeURIComponent(projectId)}${runId ? `&runId=${encodeURIComponent(runId)}` : ''}`),
  previewContext: (
    projectId: string,
    strategy: string,
    selectedId: string | null,
    goal: string,
    includeVisual = false,
    allowExternalImageSend = false
  ) =>
    jsonFetch<any>(
      `/context/preview?projectId=${encodeURIComponent(projectId)}&strategy=${encodeURIComponent(strategy)}${
        selectedId ? `&selectedId=${encodeURIComponent(selectedId)}` : ''
      }&goal=${encodeURIComponent(goal)}&includeVisual=${includeVisual ? 'true' : 'false'}&allowExternalImageSend=${
        allowExternalImageSend ? 'true' : 'false'
      }`
    ),
  createReference: (targetId: string, projectId = 'demo-school') =>
    jsonFetch<any>(`/reference/${encodeURIComponent(targetId)}?projectId=${encodeURIComponent(projectId)}`, {
      method: 'POST',
      body: '{}',
    }),
  getXiangyangIndex: () => jsonFetch<XiangyangIndex>('/xiangyang/index'),
  inspectXiangyangBuilding: (sourceId: string) =>
    jsonFetch<any>(`/xiangyang/buildings/${encodeURIComponent(sourceId)}`),
};

export class SseClient {
  private es: EventSource | null = null;
  private lastSeq = 0;
  private closed = false;
  private retryTimer: number | null = null;

  constructor(
    private projectId: string,
    private onEvent: (ev: ServerEvent, recvTs: number) => void,
    private onStatus: (connected: boolean) => void,
    private onGapResync: () => void
  ) {}

  start(afterSeq: number) {
    this.closed = false;
    this.lastSeq = afterSeq;
    this.connect();
  }

  updateLastSeq(seq: number) {
    if (seq > this.lastSeq) this.lastSeq = seq;
  }

  stop() {
    this.closed = true;
    if (this.retryTimer !== null) {
      window.clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    this.onStatus(false);
  }

  private connect() {
    if (this.closed) return;
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    const url = `/events?projectId=${encodeURIComponent(this.projectId)}&after=${this.lastSeq}`;
    const es = new EventSource(url);
    this.es = es;

    const handleMsg = (e: MessageEvent) => {
      const recvTs = performance.now();
      try {
        const ev = JSON.parse(e.data) as ServerEvent;
        if (typeof ev.seq !== 'number') return;
        if (ev.seq <= this.lastSeq) return; // dedup by seq
        if (this.lastSeq > 0 && ev.seq > this.lastSeq + 1) {
          this.lastSeq = ev.seq;
          this.onGapResync();
          return;
        }
        this.lastSeq = ev.seq;
        this.onEvent(ev, recvTs);
      } catch {
        // ignore malformed keepalive
      }
    };

    es.onopen = () => this.onStatus(true);
    es.onerror = () => {
      this.onStatus(false);
      es.close();
      this.es = null;
      if (!this.closed && this.retryTimer === null) {
        this.retryTimer = window.setTimeout(() => {
          this.retryTimer = null;
          this.connect();
        }, 1200);
      }
    };

    const kinds = [
      'project.initialized',
      'plan.updated',
      'plan.proposed',
      'plan.needs_info',
      'command.received',
      'task.started',
      'task.committed',
      'task.failed',
      'task.cancelled',
      'task.superseded',
      'scene.committed',
      'fact.updated',
      'usage.recorded',
      'run.stage',
      'run.paused',
      'run.resumed',
      'run.cancelled',
      'run.completed',
      'run.failed',
    ];
    for (const k of kinds) {
      es.addEventListener(k, handleMsg as EventListener);
    }
    es.onmessage = handleMsg;
  }
}
