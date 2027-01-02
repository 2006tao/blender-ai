import './style.css';
import { api, SseClient } from './api';
import { Viewport3D, type CameraMode } from './viewport';
import type { ChangeRecord, FactRecord, SceneObject, ServerEvent, StateSnapshot, XiangyangIndex } from './types';

interface LatencySample {
  kind: 'ack' | 'render';
  ms: number;
  revision?: number;
  renderedFrames?: number;
}

const SIDE_LABELS: Record<string, string> = {
  north: '北侧',
  south: '南侧',
  east: '东侧',
  west: '西侧',
};

const TASK_STATUS_LABELS: Record<string, string> = {
  queued: '等待',
  running: '进行中',
  committed: '完成',
  failed: '失败',
  cancelled: '已停止',
  superseded: '已替换',
  interrupted: '已中断',
};

const FACT_STATUS_LABELS: Record<string, string> = {
  confirmed: '已确认',
  observed: '已观察',
  estimated: '估算',
  unresolved: '未确认',
  failed_attempt: '失败记录',
  stale: '已过期',
  unlocked: '已解锁',
};

/** Escape untrusted text for safe HTML content and attribute interpolation (prevents XSS/event injection). */
function esc(val: unknown): string {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtNum(n: number): string {
  const r = Math.round(n * 100) / 100;
  return Object.is(r, -0) ? '0' : String(r);
}

function formatEnuPos(pos: [number, number, number] | undefined): string {
  if (!Array.isArray(pos) || pos.length < 2) return '-';
  const [e, n, u = 0] = pos.map((v) => Number(v) || 0);
  const ePart = e < 0 ? `西 ${fmtNum(Math.abs(e))} m` : `东 ${fmtNum(e)} m`;
  const nPart = n < 0 ? `南 ${fmtNum(Math.abs(n))} m` : `北 ${fmtNum(n)} m`;
  return Math.abs(u) > 0.01 ? `${ePart} · ${nPart} · 高 ${fmtNum(u)} m` : `${ePart} · ${nPart}`;
}

function formatDeltaPreview(delta: [number, number, number]): string {
  const [dx, dy] = delta;
  const parts: string[] = [];
  if (Math.abs(dx) >= 0.05) parts.push(`${dx > 0 ? '向东' : '向西'} ${fmtNum(Math.abs(dx))} 米`);
  if (Math.abs(dy) >= 0.05) parts.push(`${dy > 0 ? '向北' : '向南'} ${fmtNum(Math.abs(dy))} 米`);
  if (parts.length === 0) return '拖动红/蓝轴调整位置 · 松开提交';
  return `${parts.join(' · ')} · 松开提交`;
}

function getWallSideLabel(obj: SceneObject | undefined, wallId: string): string {
  const wall = obj?.state?.walls?.find((w: any) => w.id === wallId);
  if (wall?.side && SIDE_LABELS[wall.side]) return SIDE_LABELS[wall.side];
  return wallId;
}

function formatCorridorVal(val: unknown): string {
  if (val === 'open') return '开放';
  if (val === 'closed') return '封闭';
  return String(val ?? '-');
}

function formatFieldAndValue(
  field: string,
  value: unknown,
  obj?: SceneObject
): { label: string; valueText: string } {
  if (field.startsWith('corridors.')) {
    const wallId = field.slice('corridors.'.length);
    return { label: `${getWallSideLabel(obj, wallId)}外廊`, valueText: formatCorridorVal(value) };
  }
  if (field.startsWith('windows.')) {
    const wallId = field.slice('windows.'.length);
    return { label: `${getWallSideLabel(obj, wallId)}窗户`, valueText: `每层 ${fmtNum(Number(value) || 0)} 扇` };
  }
  if (field === 'position' && Array.isArray(value)) {
    return { label: '位置', valueText: formatEnuPos(value as [number, number, number]) };
  }
  if (field === 'built') {
    return { label: '建造状态', valueText: value ? '已建成' : '仅底图' };
  }
  return { label: field, valueText: typeof value === 'string' ? value : JSON.stringify(value) };
}

function formatChangeText(c: ChangeRecord, objects: SceneObject[]): { targetName: string; desc: string } {
  const obj = objects.find((o) => o.id === c.objectId);
  const targetName = obj ? obj.name : c.objectId;
  if (c.op === 'build_site_layer') return { targetName, desc: `构建${targetName}` };
  if (c.op === 'build_building') return { targetName, desc: `构建${targetName}` };
  if (c.op === 'unbuild_object') return { targetName, desc: `撤回${targetName}构建` };
  if (c.op === 'move') {
    const d = c.params?.delta as [number, number, number] | undefined;
    if (Array.isArray(d)) {
      const parts: string[] = [];
      if (Math.abs(d[0]) >= 0.01) parts.push(`${d[0] > 0 ? '向东' : '向西'}移动 ${fmtNum(Math.abs(d[0]))} 米`);
      if (Math.abs(d[1]) >= 0.01) parts.push(`${d[1] > 0 ? '向北' : '向南'}移动 ${fmtNum(Math.abs(d[1]))} 米`);
      if (parts.length > 0) return { targetName, desc: parts.join('、') };
    }
    if (Array.isArray(c.after?.position)) {
      return { targetName, desc: `移至 ${formatEnuPos(c.after.position)}` };
    }
    return { targetName, desc: '调整位置' };
  }
  if (c.op === 'set_windows') {
    const wallId = c.params?.wall || Object.keys(c.after?.windows || {})[0] || '';
    const count = c.params?.perFloor ?? c.after?.windows?.[wallId];
    return { targetName, desc: `${getWallSideLabel(obj, wallId)}改为每层 ${count ?? '-'} 窗` };
  }
  if (c.op === 'set_corridor') {
    const wallId = c.params?.wall || Object.keys(c.after?.corridors || {})[0] || '';
    const val = c.params?.value ?? c.after?.corridors?.[wallId];
    return { targetName, desc: `${getWallSideLabel(obj, wallId)}外廊设为${formatCorridorVal(val)}` };
  }
  return { targetName, desc: c.op };
}

class WorkbenchApp {
  private root: HTMLElement;
  private viewport!: Viewport3D;
  private sse: SseClient | null = null;
  private clientId = `web_${Math.random().toString(36).slice(2, 8)}`;

  private projectId = 'demo-school';
  private viewMode: 'project' | 'xiangyang' = 'project';
  private state: StateSnapshot | null = null;
  private xiangyangIndex: XiangyangIndex | null = null;
  private xiangyangSelected: any = null;

  private selectedId: string | null = null;
  private runMode: 'replay' | 'real' = 'replay';
  private contextStrategy: 'on_demand' | 'full' = 'on_demand';
  private includeVisual = false;
  private allowExternalImageSend = false;
  private cameraMode: CameraMode = 'orbit';
  private followTask = false;
  private timelineOpen = false;
  private tasksOpen = false;
  private otherFactsOpen = false;
  private diagOpen = false;
  private showRawContext = false;
  private moreMenuOpen = false;
  private leftCollapsed = false;
  private rightCollapsed = false;
  private moveGizmo = false;
  private isImeComposing = false;
  private dragPreviewDelta: [number, number, number] | null = null;
  private expandedChanges = new Set<string>();

  private sseConnected = false;
  private drawnRevision = -1;
  private assetError: { objectId: string; assetKey: string; message: string } | null = null;
  private historyRevision: number | null = null;
  private historyObjects: SceneObject[] | null = null;

  private fps = 0;
  private statusMessage = '就绪';
  private lastActionLog: string[] = [];
  private contextPreview: any = null;
  private compareData: {
    beforeImg?: string;
    afterImg?: string;
    cropImg?: string;
    minimapImg?: string;
    refImgUrl?: string;
    beforeRev?: number;
    afterRev?: number;
    targetId?: string;
  } | null = null;

  private latencySamples: LatencySample[] = [];
  private syncQueue: Promise<void> = Promise.resolve();
  private contextPreviewTimer: number | null = null;
  private fullStateTimer: number | null = null;

  constructor(root: HTMLElement) {
    this.root = root;
    this.renderShell();
    this.bindPersistentBottomBar();
    this.bindGlobalShortcuts();
    const canvas = this.root.querySelector<HTMLCanvasElement>('#scene-canvas')!;
    this.viewport = new Viewport3D(canvas, {
      onSelectObject: (id) => this.selectObject(id),
      onGizmoDragPreview: (_id, delta) => {
        this.dragPreviewDelta = delta;
        this.updateStageHint();
      },
      onGizmoMoveCommit: (id, delta) => {
        this.dragPreviewDelta = null;
        this.updateStageHint();
        if (this.historyRevision !== null || this.viewMode !== 'project') return;
        void this.sendCommandPayload({
          text: '画布拖动建筑',
          selectedId: id,
          mode: 'replay',
          includeVisual: false,
          ops: [{ op: 'move', target: id, delta }],
        }).catch(() => {});
      },
      onSelectXiangyang: (osmId, nodeName) => this.selectXiangyangBuilding(osmId, nodeName),
      onFpsUpdate: (fps) => {
        this.fps = fps;
        const el = this.root.querySelector('#hud-fps');
        if (el) el.textContent = fps > 0 ? `${fps} FPS` : '按需渲染（空闲）';
      },
      onAssetLoadError: (objectId, assetKey, message) => {
        this.assetError = { objectId, assetKey, message };
        this.pushLog(`建筑加载失败（${objectId}），已保留 v${this.drawnRevision} 画面`);
        this.renderOverlays();
        this.renderTopbar();
      },
      onAssetLoadRecovered: () => {
        if (this.assetError) {
          this.assetError = null;
          this.renderOverlays();
          this.renderTopbar();
        }
      },
    });

    this.exposeDebugHandle();
    this.init();
  }

  private exposeDebugHandle() {
    (window as any).__worldforge = {
      getState: () => this.state,
      getDrawnRevision: () => this.drawnRevision,
      getHistoryRevision: () => this.historyRevision,
      getAssetError: () => this.assetError,
      getSelectedId: () => this.selectedId,
      getMoveGizmoAttached: () => this.viewport.isMoveGizmoAttached(),
      getCamera: () => this.viewport.getCameraState(),
      setCamera: (p: [number, number, number], t: [number, number, number]) => this.viewport.setCameraState(p, t),
      projectObjectScreenPoint: (id: string, anchor?: 'center' | 'gizmo_x') =>
        this.viewport.projectObjectScreenPoint(id, anchor),
      captureCropped: (id: string) => this.viewport.captureCroppedForTarget(id),
      getFps: () => this.fps,
      getRenderedFrameCount: () => this.viewport.getRenderedFrameCount(),
      isSoftwareRenderer: () => this.viewport.isSoftwareRenderer(),
      getLatencySamples: () => this.latencySamples,
      clearLatencySamples: () => {
        this.latencySamples = [];
      },
      selectObject: (id: string | null) => this.selectObject(id),
      retryAssets: () => this.retryAssetSync(),
      switchToXiangyang: () => this.switchProject('xiangyang-readonly'),
      focusXiangyangBuilding: (osmId: string) => this.selectXiangyangBuilding(osmId),
      getXiangyangSelected: () => this.xiangyangSelected,
      getXiangyangIndex: () => this.xiangyangIndex,
      sendCommandRaw: (payload: Record<string, any>) => this.sendCommandPayload(payload),
    };
  }

  private async init() {
    await this.loadProject('demo-school');
  }

  private isNarrowViewport(): boolean {
    return window.innerWidth <= 1080;
  }

  private renderShell() {
    // Persistent command-bar input DOM is created ONCE so SSE/state refreshes NEVER wipe user draft, focus, or IME composition!
    this.root.innerHTML = `
      <div class="workbench" id="workbench">
        <header class="topbar" id="topbar"></header>
        <aside class="left-panel" id="left-panel"></aside>
        <main class="center-stage">
          <div class="viewport-toolbar" id="viewport-toolbar"></div>
          <div class="canvas-wrap" id="canvas-wrap">
            <canvas id="scene-canvas"></canvas>
            <div class="stage-overlay-top" id="stage-overlay-top"></div>
            <div class="stage-hud-bottom" id="stage-hud-bottom"></div>
          </div>
        </main>
        <aside class="right-panel" id="right-panel"></aside>
        <footer class="bottom-dock" id="bottom-dock">
          <div class="command-bar" id="command-bar-persistent">
            <span class="cmd-target" id="cmd-target-chip">未选中</span>
            <span class="tool-sep"></span>
            <input type="text" id="cmd-input" placeholder="本地回放请使用下方操作，自然语言需切换至真实模型" autocomplete="off" />
            <label class="inline-check" title="勾选后采集当前视口截图；默认仅保存在本机">
              <input type="checkbox" id="chk-include-vis" /> 附带视口图
            </label>
            <span class="vis-privacy-note" id="vis-privacy-note" style="display:none;"></span>
            <button id="btn-send" class="primary">发送</button>
          </div>
          <div class="command-bar" id="xiangyang-status-bar" style="display:none;">
            <span class="muted" id="xiangyang-status-text"></span>
          </div>
          <div class="quick-actions" id="bottom-row-2">
            <div id="quick-actions-slot" style="display:flex;align-items:center;gap:6px;flex-shrink:0;"></div>
            <span class="status-line" id="status-line"></span>
            <button id="btn-toggle-timeline" class="flat">历史</button>
          </div>
          <div id="timeline-slot"></div>
        </footer>
      </div>
      <div id="more-menu-root"></div>
      <div id="modal-root"></div>
    `;
  }

  private bindPersistentBottomBar() {
    const input = this.root.querySelector<HTMLInputElement>('#cmd-input')!;
    const sendBtn = this.root.querySelector<HTMLButtonElement>('#btn-send')!;
    const toggleBtn = this.root.querySelector<HTMLButtonElement>('#btn-toggle-timeline')!;
    const visChk = this.root.querySelector<HTMLInputElement>('#chk-include-vis')!;

    input.addEventListener('compositionstart', () => {
      this.isImeComposing = true;
    });
    input.addEventListener('compositionend', () => {
      this.isImeComposing = false;
    });

    const submitText = () => {
      const txt = input.value.trim();
      if (!txt) return;
      if (this.historyRevision !== null || this.viewMode !== 'project') return;
      this.sendCommandPayload({ text: txt })
        .then((resp) => {
          if (resp?.ok && input.value.trim() === txt) input.value = '';
        })
        .catch(() => {});
    };

    sendBtn.addEventListener('click', submitText);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !this.isImeComposing && !e.isComposing) {
        submitText();
      }
    });
    visChk.addEventListener('change', () => {
      this.includeVisual = visChk.checked;
      this.updateCommandBarState();
      this.scheduleContextPreview();
    });
    toggleBtn.addEventListener('click', () => {
      this.timelineOpen = !this.timelineOpen;
      this.updateTimelineToggleBtn();
      this.renderTimelineSlot();
    });
  }

  private bindGlobalShortcuts() {
    window.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      if (this.compareData) {
        this.compareData = null;
        this.renderModal();
        return;
      }
      if (this.moreMenuOpen) {
        this.moreMenuOpen = false;
        this.renderMoreMenu();
        return;
      }
      const wb = this.root.querySelector('#workbench');
      if (wb && (wb.classList.contains('drawer-left-open') || wb.classList.contains('drawer-right-open'))) {
        wb.classList.remove('drawer-left-open', 'drawer-right-open');
        this.renderTopbar();
      }
    });

    window.addEventListener('pointerdown', (e) => {
      if (!this.moreMenuOpen) return;
      const target = e.target as HTMLElement | null;
      if (target?.closest('#more-menu-root') || target?.closest('#btn-more')) return;
      this.moreMenuOpen = false;
      this.renderMoreMenu();
      this.renderTopbar();
    });
  }

  private pushLog(msg: string) {
    const ts = new Date().toLocaleTimeString('zh-CN', { hour12: false });
    this.lastActionLog.unshift(`[${ts}] ${msg}`);
    if (this.lastActionLog.length > 30) this.lastActionLog.pop();
    this.statusMessage = msg;
    const stLine = this.root.querySelector<HTMLElement>('#status-line');
    if (stLine) {
      stLine.textContent = msg;
      stLine.title = msg;
    }
    const xySt = this.root.querySelector('#xiangyang-status-text');
    if (xySt) xySt.textContent = `襄阳四中 · 只读：${msg}`;
  }

  private getCurrentObjects(): SceneObject[] {
    return this.historyObjects || this.state?.objects || [];
  }

  private getSelectedObject(): SceneObject | null {
    return this.getCurrentObjects().find((o) => o.id === this.selectedId) || null;
  }

  private canUseMoveGizmo(): { ok: boolean; reason?: string } {
    if (this.viewMode !== 'project') return { ok: false, reason: '只读模式不可拖动' };
    if (this.historyRevision !== null) return { ok: false, reason: '历史只读模式不可拖动' };
    if (this.cameraMode !== 'orbit') return { ok: false, reason: '需切换至轨道模式后拖动' };
    const sel = this.getSelectedObject();
    if (!sel || sel.kind !== 'building') return { ok: false, reason: '请先选中一栋建筑' };
    if (!sel.built) return { ok: false, reason: '该建筑尚未建成，请先构建' };
    return { ok: true };
  }

  private syncMoveGizmoAvailability() {
    const check = this.canUseMoveGizmo();
    const shouldAttach = this.moveGizmo && check.ok;
    this.viewport.setMoveGizmoEnabled(shouldAttach);
  }

  private async loadProject(projectId: string) {
    if (this.sse) {
      this.sse.stop();
      this.sse = null;
    }
    this.viewMode = 'project';
    this.projectId = projectId;
    this.historyRevision = null;
    this.historyObjects = null;
    this.assetError = null;
    this.dragPreviewDelta = null;
    this.moreMenuOpen = false;

    const snap = await api.getState(projectId);
    this.state = snap;
    if (!this.selectedId || !snap.objects.some((o) => o.id === this.selectedId)) {
      const firstB = snap.objects.find((o) => o.id === 'teach-a') || snap.objects.find((o) => o.kind === 'building');
      this.selectedId = firstB ? firstB.id : null;
    }
    this.viewport.setSelectedObject(this.selectedId);
    this.viewport.setReadOnly(false);
    this.syncMoveGizmoAvailability();
    this.viewport.fitCameraToDemoBuildings(snap.objects);
    this.renderAll();

    await this.syncViewportToLive(snap, performance.now());

    this.sse = new SseClient(
      projectId,
      (ev, recvTs) => this.handleServerEvent(ev, recvTs),
      (connected) => {
        this.sseConnected = connected;
        this.renderTopbar();
        if (this.moreMenuOpen) this.renderMoreMenu();
      },
      () => this.refreshFullState()
    );
    this.sse.start(snap.lastSeq);
    this.scheduleContextPreview();
  }

  private async switchProject(choice: string) {
    this.moreMenuOpen = false;
    this.renderMoreMenu();
    if (choice === 'xiangyang-readonly') {
      if (this.sse) {
        this.sse.stop();
        this.sse = null;
      }
      this.viewMode = 'xiangyang';
      this.historyRevision = null;
      this.historyObjects = null;
      this.moveGizmo = false;
      this.viewport.setMoveGizmoEnabled(false);
      this.viewport.setReadOnly(true);
      this.pushLog('正在加载襄阳四中只读场景...');
      this.renderAll();
      try {
        const idx = await api.getXiangyangIndex();
        this.xiangyangIndex = idx;
        if (idx.available && idx.glbUrl) {
          await this.viewport.loadXiangyangReadOnly(idx.glbUrl);
          this.pushLog(
            `已加载 ${idx.totalCampusBuildings} 栋 OSM 建筑（已映射 ${idx.mappedCount}，未映射 ${idx.unmappedCount}）`
          );
        } else {
          this.pushLog(`襄阳四中不可用：${idx.reason || '未配置'}`);
        }
      } catch (err: any) {
        this.pushLog(`襄阳四中加载失败：${err.message}`);
      }
      this.renderAll();
      return;
    }
    if (choice === 'blank-school') {
      await api.createBlank();
      await this.loadProject('blank-school');
      return;
    }
    await this.loadProject(choice);
  }

  private async selectXiangyangBuilding(osmId: string, nodeName?: string) {
    const focusRes = this.viewport.focusXiangyangBuilding(osmId);
    try {
      const info = await api.inspectXiangyangBuilding(osmId);
      this.xiangyangSelected = { ...info, pickedNodeName: nodeName || focusRes.nodeName };
      this.pushLog(`已选中 ${info.building.name}（源 ID ${osmId}）`);
    } catch (err: any) {
      this.pushLog(`读取建筑 ${osmId} 失败：${err.message}`);
    }
    this.renderAll();
  }

  private async refreshFullState(recvTs?: number) {
    if (this.viewMode !== 'project') return;
    const snap = await api.getState(this.projectId);
    this.state = snap;
    if (this.sse) this.sse.updateLastSeq(snap.lastSeq);
    this.syncMoveGizmoAvailability();
    this.renderAll();
    if (this.historyRevision === null) {
      const sameFailedAsset =
        this.assetError &&
        snap.objects.some((o) => o.id === this.assetError!.objectId && o.assetKey === this.assetError!.assetKey);
      if (!sameFailedAsset) {
        await this.syncViewportToLive(snap, recvTs);
      }
    }
    this.scheduleContextPreview();
  }

  private syncViewportToLive(snap: StateSnapshot, eventRecvTs?: number): Promise<void> {
    this.syncQueue = this.syncQueue.then(async () => {
      if (this.historyRevision !== null) return;
      const framesBefore = this.viewport.getRenderedFrameCount();
      const recoveringStatus = this.statusMessage.startsWith('建筑加载失败（') ? this.statusMessage : null;
      const res = await this.viewport.syncSceneObjects(snap.objects);
      if (res.ok) {
        await this.viewport.waitNextFrame();
        if (recoveringStatus && this.statusMessage === recoveringStatus) {
          this.pushLog(`建筑已重新加载，画面已更新至 v${snap.headRevision}`);
        }
        const framesAfter = this.viewport.getRenderedFrameCount();
        if (eventRecvTs !== undefined && framesAfter > framesBefore) {
          this.latencySamples.push({
            kind: 'render',
            ms: Math.round((performance.now() - eventRecvTs) * 100) / 100,
            revision: snap.headRevision,
            renderedFrames: framesAfter,
          });
        }
        if (this.drawnRevision !== snap.headRevision) {
          this.drawnRevision = snap.headRevision;
          this.syncMoveGizmoAvailability();
          this.renderTopbar();
          this.renderViewportToolbar();
          this.updateStageHint();
          api
            .postObservation({
              projectId: this.projectId,
              clientId: this.clientId,
              drawnRevision: this.drawnRevision,
              camera: this.viewport.getCameraState(),
              selectedId: this.selectedId,
            })
            .catch(() => {});
        }
      } else {
        this.renderTopbar();
        this.renderOverlays();
      }
    });
    return this.syncQueue;
  }

  private async retryAssetSync() {
    this.assetError = null;
    this.renderOverlays();
    this.renderTopbar();
    if (this.state) {
      await this.syncViewportToLive(this.state);
    }
  }

  private handleServerEvent(ev: ServerEvent, recvTs: number) {
    if (ev.kind === 'command.received') {
      this.pushLog(`已接收：${ev.payload?.commandText || ''}`);
      return;
    }
    if (ev.kind === 'usage.recorded') {
      this.scheduleFullStateRefresh();
      return;
    }
    if (ev.kind === 'task.started') {
      this.pushLog(`正在${ev.payload?.title || '执行任务'}`);
      if (this.followTask && ev.payload?.targetId) {
        this.viewport.focusObject(ev.payload.targetId);
      }
      this.scheduleFullStateRefresh();
      return;
    }
    if (ev.kind === 'scene.committed') {
      this.pushLog(`已更新至 v${ev.revision}：${ev.payload?.summary || ''}`);
      if (this.state && Array.isArray(ev.payload?.objects) && typeof ev.revision === 'number') {
        const byId = new Map(this.state.objects.map((o) => [o.id, o]));
        for (const updated of ev.payload.objects as SceneObject[]) {
          byId.set(updated.id, updated);
        }
        this.state.objects = Array.from(byId.values());
        this.state.headRevision = Math.max(this.state.headRevision, ev.revision);
        this.state.lastSeq = Math.max(this.state.lastSeq, ev.seq);
        if (this.historyRevision === null) {
          this.syncViewportToLive(this.state, recvTs);
        }
        this.scheduleFullStateRefresh();
        return;
      }
    } else if (ev.kind === 'task.failed') {
      this.pushLog(`任务失败：${ev.payload?.error?.message || ev.payload?.title}`);
    } else if (ev.kind === 'fact.updated') {
      const f = ev.payload;
      const obj = this.state?.objects.find((o) => o.id === f.objectId);
      const { label, valueText } = formatFieldAndValue(f.field, f.value, obj);
      this.pushLog(`${obj ? obj.name : f.objectId || '全局'} ${label} = ${valueText}（${f.locked ? '已锁定' : '已解锁'}）`);
    } else if (ev.kind === 'plan.needs_info') {
      this.pushLog(ev.payload?.message || '需要提供校园基础资料');
    } else if (ev.kind === 'run.completed' || ev.kind === 'run.cancelled') {
      if (ev.payload?.message) {
        this.pushLog(ev.payload.message);
      }
    }
    this.scheduleFullStateRefresh(recvTs);
  }

  private scheduleFullStateRefresh(recvTs?: number) {
    if (this.fullStateTimer !== null) return;
    this.fullStateTimer = window.setTimeout(() => {
      this.fullStateTimer = null;
      this.refreshFullState(recvTs);
    }, 140);
  }

  private scheduleContextPreview() {
    if (this.contextPreviewTimer !== null) window.clearTimeout(this.contextPreviewTimer);
    this.contextPreviewTimer = window.setTimeout(() => {
      this.contextPreviewTimer = null;
      this.refreshContextPreview();
    }, 220);
  }

  private async selectObject(id: string | null) {
    this.selectedId = id;
    this.viewport.setSelectedObject(id);
    this.syncMoveGizmoAvailability();
    this.renderAll();
    this.scheduleContextPreview();
  }

  private async refreshContextPreview() {
    if (this.viewMode !== 'project') return;
    try {
      this.contextPreview = await api.previewContext(
        this.projectId,
        this.contextStrategy,
        this.selectedId,
        '当前检查面板预览',
        this.includeVisual,
        this.allowExternalImageSend
      );
      this.renderRightPanel();
    } catch {
      // ignore transient error
    }
  }

  private async captureAndUploadCurrentVisual(targetId: string | null, strategy: 'on_demand' | 'full') {
    if (this.viewMode !== 'project' || !this.state) return;
    const obsBody: Record<string, any> = {
      projectId: this.projectId,
      clientId: this.clientId,
      drawnRevision: this.state.headRevision,
      camera: this.viewport.getCameraState(),
      selectedId: targetId,
    };
    if (strategy === 'full' || !targetId) {
      obsBody.fullDataUrl = this.viewport.captureFullFrame();
    } else {
      const cropped = this.viewport.captureCroppedForTarget(targetId);
      obsBody.cropDataUrl = cropped.cropDataUrl;
      obsBody.minimapDataUrl = cropped.minimapDataUrl;
    }
    await api.postObservation(obsBody);
  }

  private async sendCommandPayload(extra: Record<string, any>) {
    if (this.viewMode !== 'project' || this.historyRevision !== null) {
      this.pushLog('当前为只读视图，请返回实时场景后修改。');
      return { ok: false, code: 'READ_ONLY_VIEW' };
    }
    const useVisual = extra.includeVisual !== undefined ? Boolean(extra.includeVisual) : this.includeVisual;
    const useStrategy = (extra.strategy || this.contextStrategy) as 'on_demand' | 'full';
    const targetId = extra.selectedId !== undefined ? extra.selectedId : this.selectedId;

    if (useVisual && this.viewMode === 'project') {
      await this.captureAndUploadCurrentVisual(targetId, useStrategy);
    }

    const t0 = performance.now();
    const requestId = extra.requestId || `cmd_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const payload = {
      projectId: this.projectId,
      selectedId: targetId,
      drawnRevision: this.drawnRevision,
      requestId,
      mode: extra.mode || this.runMode,
      strategy: useStrategy,
      includeVisual: useVisual,
      allowExternalImageSend:
        extra.allowExternalImageSend !== undefined ? Boolean(extra.allowExternalImageSend) : this.allowExternalImageSend,
      ...extra,
    };
    try {
      const resp = await api.postCommand(payload);
      const ackMs = Math.round((performance.now() - t0) * 100) / 100;
      this.latencySamples.push({ kind: 'ack', ms: ackMs });
      if (!resp.ok) {
        this.pushLog(`提示：${resp.message}`);
      } else if (resp.answer) {
        this.pushLog(`核对结果：${resp.answer}`);
      } else if (resp.needsInput) {
        this.pushLog(resp.message);
      } else {
        this.pushLog(`已提交操作（${ackMs} ms）`);
      }
      this.scheduleFullStateRefresh();
      return resp;
    } catch (err: any) {
      const ackMs = Math.round((performance.now() - t0) * 100) / 100;
      this.latencySamples.push({ kind: 'ack', ms: ackMs });
      this.pushLog(`操作未执行：${err.message}`);
      this.renderTopbar();
      throw err;
    }
  }

  private async enterHistoryRevision(rev: number) {
    if (!this.state) return;
    if (rev === this.state.headRevision) {
      await this.exitHistoryMode();
      return;
    }
    const data = await api.getRevision(rev, this.projectId);
    this.historyRevision = rev;
    this.historyObjects = data.objects;
    this.dragPreviewDelta = null;
    this.viewport.setReadOnly(true);
    this.syncMoveGizmoAvailability();
    await this.viewport.syncSceneObjects(data.objects);
    this.pushLog(`正在看 v${rev}，实时 v${this.state.headRevision} · 只读`);
    this.renderAll();
  }

  private async exitHistoryMode() {
    this.historyRevision = null;
    this.historyObjects = null;
    this.viewport.setReadOnly(this.viewMode !== 'project');
    this.syncMoveGizmoAvailability();
    if (this.state) {
      await this.syncViewportToLive(this.state);
    }
    this.pushLog(`已返回实时 v${this.state?.headRevision ?? 0}`);
    this.renderAll();
  }

  private async openCompareView(beforeRev: number, afterRev: number) {
    const camSnapshot = this.viewport.getCameraState();
    const targetId = this.selectedId || 'teach-a';

    const beforeData = await api.getRevision(beforeRev, this.projectId);
    await this.viewport.syncSceneObjects(beforeData.objects);
    await this.viewport.waitNextFrame();
    const beforeImg = this.viewport.captureFullFrame();

    const afterData = await api.getRevision(afterRev, this.projectId);
    await this.viewport.syncSceneObjects(afterData.objects);
    await this.viewport.waitNextFrame();
    const afterImg = this.viewport.captureFullFrame();
    const cropped = this.viewport.captureCroppedForTarget(targetId);

    this.viewport.setCameraState(camSnapshot.position as any, camSnapshot.target as any);
    if (this.historyObjects) {
      await this.viewport.syncSceneObjects(this.historyObjects);
    } else if (this.state) {
      await this.viewport.syncSceneObjects(this.state.objects);
    }

    let refImgUrl: string | undefined;
    try {
      const ref = await api.createReference(targetId, this.projectId);
      refImgUrl = ref.url;
    } catch {
      // optional
    }

    this.compareData = {
      beforeImg,
      afterImg,
      cropImg: cropped.cropDataUrl,
      minimapImg: cropped.minimapDataUrl,
      refImgUrl,
      beforeRev,
      afterRev,
      targetId,
    };
    this.renderModal();
  }

  private renderAll() {
    this.syncPanelClasses();
    this.renderTopbar();
    this.renderMoreMenu();
    this.renderLeftPanel();
    this.renderViewportToolbar();
    this.renderOverlays();
    this.updateStageHint();
    this.renderRightPanel();
    this.renderBottomDock();
    this.renderModal();
  }

  private syncPanelClasses() {
    const wb = this.root.querySelector('#workbench');
    if (!wb) return;
    wb.classList.toggle('left-collapsed', this.leftCollapsed);
    wb.classList.toggle('right-collapsed', this.rightCollapsed);
  }

  private renderTopbar() {
    const el = this.root.querySelector('#topbar')!;
    const wb = this.root.querySelector('#workbench');
    const headRev = this.state?.headRevision ?? 0;
    const isStaleDraw = this.drawnRevision >= 0 && this.drawnRevision < headRev;
    const activeRun = this.state?.activeRun;
    const modelCfg = this.state?.modelConfig;

    const narrow = this.isNarrowViewport();
    const leftActive = narrow ? Boolean(wb?.classList.contains('drawer-left-open')) : !this.leftCollapsed;
    const rightActive = narrow ? Boolean(wb?.classList.contains('drawer-right-open')) : !this.rightCollapsed;

    let revStatusHtml = '';
    if (this.viewMode === 'xiangyang') {
      revStatusHtml = `<span class="topbar-status warn" id="pill-rev">襄阳四中 · 只读</span>`;
    } else if (this.historyRevision !== null) {
      revStatusHtml = `<span class="topbar-status warn" id="pill-rev">正在看 v${this.historyRevision}，实时 v${headRev} · 只读</span>`;
    } else if (this.assetError) {
      revStatusHtml = `<span class="topbar-status err" id="pill-rev">加载失败 · 保留 v${this.drawnRevision}</span>`;
    } else if (isStaleDraw) {
      revStatusHtml = `<span class="topbar-status warn" id="pill-rev">正在更新 · 当前画面 v${this.drawnRevision}</span>`;
    } else {
      revStatusHtml = `<span class="topbar-status" id="pill-rev">实时 v${headRev}</span>`;
    }

    const providerText = !modelCfg?.configured
      ? '真实模型（未配置）'
      : modelCfg.syntheticTextOnly || modelCfg.visionSupported === false
        ? `真实模型（${modelCfg.provider} · 仅文本）`
        : `真实模型（${modelCfg.provider}）`;

    const showRunControls =
      this.viewMode === 'project' && activeRun && ['running', 'interrupted'].includes(activeRun.status);

    el.innerHTML = `
      <span class="brand">blender-ai</span>
      <select id="sel-project" title="切换工程">
        <option value="demo-school" ${this.viewMode === 'project' && this.projectId === 'demo-school' ? 'selected' : ''}>示例校园</option>
        <option value="blank-school" ${this.viewMode === 'project' && this.projectId === 'blank-school' ? 'selected' : ''}>空白校园</option>
        <option value="xiangyang-readonly" ${this.viewMode === 'xiangyang' ? 'selected' : ''}>襄阳四中（只读）</option>
      </select>
      ${revStatusHtml}
      ${
        this.viewMode === 'project' && !this.sseConnected && this.drawnRevision >= 0
          ? `<span class="topbar-status warn" id="pill-sse">离线重连中</span>`
          : ''
      }
      <span class="topbar-spacer"></span>
      ${
        showRunControls
          ? `
        <span class="topbar-group">
          ${
            activeRun.status === 'interrupted' && activeRun.mode === 'real'
              ? `<button id="btn-dismiss-run" class="danger">结束中断任务</button>`
              : `
            <button id="btn-pause" ${activeRun.paused ? 'disabled' : ''}>暂停</button>
            <button id="btn-resume" ${!activeRun.paused && activeRun.status !== 'interrupted' ? 'disabled' : ''}>继续</button>
            <button id="btn-cancel" class="danger">停止</button>
          `
          }
        </span>
      `
          : ''
      }
      ${
        this.viewMode === 'project'
          ? `
        <select id="sel-mode" title="执行模式：本地回放不调用外部模型">
          <option value="replay" ${this.runMode === 'replay' ? 'selected' : ''}>本地回放</option>
          <option value="real" ${this.runMode === 'real' ? 'selected' : ''}>${esc(providerText)}</option>
        </select>
      `
          : ''
      }
      <span class="topbar-group">
        <button id="btn-drawer-left" class="flat ${leftActive ? 'active' : ''}" title="显示/隐藏对象栏">对象</button>
        <button id="btn-drawer-right" class="flat ${rightActive ? 'active' : ''}" title="显示/隐藏属性栏">属性</button>
        ${
          this.viewMode === 'project'
            ? `<button id="btn-more" class="flat ${this.moreMenuOpen ? 'active' : ''}" title="上下文策略、重置示例与连接状态">更多</button>`
            : ''
        }
      </span>
    `;

    el.querySelector('#btn-drawer-left')?.addEventListener('click', () => {
      if (this.isNarrowViewport()) {
        const w = this.root.querySelector('#workbench')!;
        const opening = !w.classList.contains('drawer-left-open');
        w.classList.remove('drawer-left-open', 'drawer-right-open');
        if (opening) w.classList.add('drawer-left-open');
      } else {
        this.leftCollapsed = !this.leftCollapsed;
        this.syncPanelClasses();
      }
      this.renderTopbar();
    });

    el.querySelector('#btn-drawer-right')?.addEventListener('click', () => {
      if (this.isNarrowViewport()) {
        const w = this.root.querySelector('#workbench')!;
        const opening = !w.classList.contains('drawer-right-open');
        w.classList.remove('drawer-left-open', 'drawer-right-open');
        if (opening) w.classList.add('drawer-right-open');
      } else {
        this.rightCollapsed = !this.rightCollapsed;
        this.syncPanelClasses();
      }
      this.renderTopbar();
    });

    el.querySelector('#btn-more')?.addEventListener('click', () => {
      this.moreMenuOpen = !this.moreMenuOpen;
      this.renderMoreMenu();
      this.renderTopbar();
    });

    el.querySelector('#sel-project')?.addEventListener('change', (e) => {
      this.switchProject((e.target as HTMLSelectElement).value);
    });
    el.querySelector('#sel-mode')?.addEventListener('change', (e) => {
      this.runMode = (e.target as HTMLSelectElement).value as 'replay' | 'real';
      this.updateCommandBarState();
      this.renderTopbar();
    });
    el.querySelector('#btn-pause')?.addEventListener('click', async () => {
      if (activeRun) {
        await api.controlRun(activeRun.id, 'pause', this.projectId);
        await this.refreshFullState();
      }
    });
    el.querySelector('#btn-resume')?.addEventListener('click', async () => {
      if (activeRun) {
        await api.controlRun(activeRun.id, 'resume', this.projectId);
        await this.refreshFullState();
      }
    });
    el.querySelector('#btn-cancel')?.addEventListener('click', async () => {
      if (activeRun) {
        await api.controlRun(activeRun.id, 'cancel', this.projectId);
        await this.refreshFullState();
      }
    });
    el.querySelector('#btn-dismiss-run')?.addEventListener('click', async () => {
      if (activeRun) {
        await api.controlRun(activeRun.id, 'dismiss', this.projectId);
        await this.refreshFullState();
      }
    });
  }

  private renderMoreMenu() {
    const root = this.root.querySelector('#more-menu-root')!;
    if (!this.moreMenuOpen || this.viewMode !== 'project') {
      root.innerHTML = '';
      return;
    }
    const modelCfg = this.state?.modelConfig;
    const modelStatus = !modelCfg?.configured
      ? `未配置密钥${modelCfg?.reason ? `（${modelCfg.reason}）` : ''}`
      : `${modelCfg.provider} / ${modelCfg.model}${modelCfg.syntheticTextOnly || modelCfg.visionSupported === false ? ' · 仅发送文本' : ''}`;

    root.innerHTML = `
      <div class="more-popover" id="more-popover">
        <div class="more-row">
          <span class="muted">上下文策略</span>
          <select id="sel-strategy" title="上下文策略">
            <option value="on_demand" ${this.contextStrategy === 'on_demand' ? 'selected' : ''}>按需上下文</option>
            <option value="full" ${this.contextStrategy === 'full' ? 'selected' : ''}>完整上下文</option>
          </select>
        </div>
        <div class="more-divider"></div>
        <div class="more-row">
          <span class="muted">事件流</span>
          <span>${this.sseConnected ? '已连接' : '断线重连中'}</span>
        </div>
        <div class="more-row">
          <span class="muted">在线模型</span>
          <span style="text-align:right;max-width:165px;word-break:break-word;">${esc(modelStatus)}</span>
        </div>
        <div class="more-divider"></div>
        <button id="btn-reset" title="重置示例校园至初始底图" ${this.historyRevision !== null ? 'disabled' : ''}>重置示例校园</button>
      </div>
    `;

    root.querySelector('#sel-strategy')?.addEventListener('change', (e) => {
      this.contextStrategy = (e.target as HTMLSelectElement).value as 'on_demand' | 'full';
      this.scheduleContextPreview();
    });

    root.querySelector('#btn-reset')?.addEventListener('click', async () => {
      if (this.historyRevision !== null || !window.confirm('确认重置当前示例校园至初始底图？')) return;
      this.moreMenuOpen = false;
      this.renderMoreMenu();
      await api.resetDemo();
      this.drawnRevision = -1;
      await this.loadProject('demo-school');
    });
  }

  private renderViewportToolbar() {
    const el = this.root.querySelector('#viewport-toolbar')!;
    const gizmoCheck = this.canUseMoveGizmo();
    const gizmoActive = this.moveGizmo && gizmoCheck.ok;

    el.innerHTML = `
      <span class="tool-group">
        <button data-cam="orbit" class="${this.cameraMode === 'orbit' ? 'active' : ''}">轨道</button>
        <button data-cam="fly" class="${this.cameraMode === 'fly' ? 'active' : ''}">飞行</button>
        <button data-cam="fps" class="${this.cameraMode === 'fps' ? 'active' : ''}">第一人称</button>
      </span>
      <span class="tool-sep"></span>
      <span class="tool-group">
        ${
          this.viewMode === 'project'
            ? `<button id="btn-move-gizmo" class="${gizmoActive ? 'active' : ''}" ${gizmoCheck.ok ? '' : 'disabled'} title="${esc(
                gizmoCheck.ok ? '在画布中拖动选中建筑（0.5m 吸附，松开提交）' : gizmoCheck.reason || '当前不可拖动'
              )}">拖动建筑</button>`
            : ''
        }
        <button id="btn-follow" class="${this.followTask ? 'active' : ''}" title="默认关闭，避免构建任务切换视角">跟随任务</button>
      </span>
      ${
        this.viewMode === 'project' && !gizmoCheck.ok && gizmoCheck.reason
          ? `<span class="tool-hint">${esc(gizmoCheck.reason)}</span>`
          : ''
      }
    `;

    el.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cameraMode = btn.dataset.cam as CameraMode;
        this.viewport.setCameraMode(this.cameraMode);
        this.syncMoveGizmoAvailability();
        this.renderViewportToolbar();
        this.updateStageHint();
      });
    });

    el.querySelector('#btn-move-gizmo')?.addEventListener('click', () => {
      if (!this.canUseMoveGizmo().ok) return;
      this.moveGizmo = !this.moveGizmo;
      this.syncMoveGizmoAvailability();
      this.renderViewportToolbar();
      this.updateStageHint();
    });

    el.querySelector('#btn-follow')?.addEventListener('click', () => {
      this.followTask = !this.followTask;
      this.renderViewportToolbar();
    });
  }

  private renderOverlays() {
    const el = this.root.querySelector('#stage-overlay-top')!;
    const headRev = this.state?.headRevision ?? 0;

    const parts: string[] = [];
    if (this.historyRevision !== null) {
      parts.push(`
        <div class="history-banner" id="history-banner">
          <span><strong>正在看 v${this.historyRevision}</strong>，实时 v${headRev} · 只读</span>
          <button id="btn-exit-history" class="primary sm">返回实时</button>
        </div>
      `);
    }
    if (this.assetError) {
      const errObj = this.getCurrentObjects().find((o) => o.id === this.assetError!.objectId);
      const errName = errObj ? errObj.name : this.assetError.objectId;
      parts.push(`
        <div class="error-banner" id="asset-error-banner">
          <span><strong>${esc(errName)} 加载失败</strong>，已保留 v${this.drawnRevision} 画面</span>
          <button id="btn-retry-asset" class="sm">重试加载</button>
        </div>
      `);
    }
    el.innerHTML = parts.join('');

    el.querySelector('#btn-exit-history')?.addEventListener('click', () => this.exitHistoryMode());
    el.querySelector('#btn-retry-asset')?.addEventListener('click', () => this.retryAssetSync());
  }

  private updateStageHint() {
    const el = this.root.querySelector<HTMLElement>('#stage-hud-bottom');
    if (!el) return;

    let hint = '';
    if (this.dragPreviewDelta) {
      hint = formatDeltaPreview(this.dragPreviewDelta);
    } else if (this.viewMode === 'xiangyang') {
      hint = '襄阳四中 · 只读视角 · 点击建筑查看来源 ID 与近邻';
    } else if (this.historyRevision !== null) {
      hint = '历史只读浏览 · 可自由旋转缩放视角，编辑已锁定';
    } else if (this.cameraMode === 'fly') {
      hint = '右键转向 · WASD 移动 · Q/E 升降';
    } else if (this.cameraMode === 'fps') {
      hint = '右键转向 · WASD 行走';
    } else {
      const objs = this.getCurrentObjects();
      const anyBuilt = objs.some((o) => o.built);
      const sel = this.getSelectedObject();
      if (this.projectId === 'blank-school' && !anyBuilt) {
        hint = '当前没有校园底图。可切换至示例校园体验。';
      } else if (!anyBuilt) {
        hint = '点击「开始建造示例校园」，生成教学楼和图书馆。';
      } else if (sel && sel.kind === 'building' && sel.built && this.moveGizmo) {
        hint = `拖动红/蓝轴移动${sel.name}，松开后提交。`;
      } else if (sel && sel.kind === 'building' && sel.built) {
        hint = `已选中${sel.name}，可开启「拖动建筑」调整位置。`;
      } else {
        hint = '点击建筑查看属性，拖动画面旋转视角。';
      }
    }
    el.textContent = hint;
  }

  private renderLeftPanel() {
    const el = this.root.querySelector('#left-panel')!;

    if (this.viewMode === 'xiangyang') {
      const idx = this.xiangyangIndex;
      if (!idx || !idx.available) {
        el.innerHTML = `<div class="panel-header"><span>襄阳四中 · 只读</span></div><div class="panel-sec muted">${esc(idx?.reason || '正在加载...')}</div>`;
        return;
      }
      const keyIds = new Set(['1124148387', '789741119']);
      const sorted = [...(idx.buildings || [])].sort((a, b) => Number(keyIds.has(b.id)) - Number(keyIds.has(a.id)));
      el.innerHTML = `
        <div class="panel-header">
          <span>襄阳四中建筑</span>
          <span>${idx.totalCampusBuildings} 栋</span>
        </div>
        <div class="panel-sec" style="padding:6px 10px;">
          <div class="muted-sm">已映射 ${idx.mappedCount} · 未映射 ${idx.unmappedCount} · 歧义 ${idx.ambiguousCount}</div>
        </div>
        <div class="outliner-list">
          ${sorted
            .map(
              (b) => `
            <div class="obj-item ${this.xiangyangSelected?.building?.id === b.id ? 'selected' : ''}" data-xy-id="${esc(b.id)}" title="${esc(b.name)} (ID ${esc(b.id)})">
              <span class="obj-name">${esc(b.name)}</span>
              <span class="obj-meta ${b.matchStatus === 'mapped' ? '' : 'warn'}">${b.matchStatus === 'mapped' ? (b.levels ? `${b.levels}层` : '已映射') : '未映射'}</span>
            </div>
          `
            )
            .join('')}
        </div>
      `;
      el.querySelectorAll<HTMLElement>('[data-xy-id]').forEach((item) => {
        item.addEventListener('click', () => this.selectXiangyangBuilding(item.dataset.xyId!));
      });
      return;
    }

    const objs = this.getCurrentObjects();
    const tasks = this.state?.tasks || [];
    const activeRun = this.state?.activeRun;
    const doneCount = tasks.filter((t) => t.status === 'committed').length;
    const failCount = tasks.filter((t) => t.status === 'failed').length;
    const runningTask = tasks.find((t) => t.status === 'running');

    let taskHeaderText = `任务 ${doneCount}/${tasks.length}`;
    if (runningTask) {
      const targetObj = objs.find((o) => o.id === runningTask.targetId);
      taskHeaderText = `正在${targetObj ? `构建${targetObj.name}` : runningTask.title} · ${doneCount}/${tasks.length}`;
    } else if (activeRun && activeRun.paused) {
      taskHeaderText = `已暂停 · ${doneCount}/${tasks.length}`;
    } else if (this.state?.runStage?.label && activeRun && ['planning', 'running'].includes(activeRun.status)) {
      taskHeaderText = this.state.runStage.label;
    } else if (tasks.length === 0) {
      taskHeaderText = '任务 0';
    }

    el.innerHTML = `
      <div class="panel-header">
        <span>场景对象</span>
        <span>${objs.length}</span>
      </div>
      <div class="outliner-list">
        ${
          objs.length === 0
            ? '<div class="panel-sec muted">当前工程无场景对象。</div>'
            : objs
                .map(
                  (o) => `
          <div class="obj-item ${this.selectedId === o.id ? 'selected' : ''}" data-select-id="${esc(o.id)}" title="${esc(o.name)}">
            <span class="obj-name">${esc(o.name)}</span>
            <span class="obj-meta">${o.built ? '已建成' : '底图'}</span>
          </div>
        `
                )
                .join('')
        }
      </div>
      <div class="task-fold">
        <button class="task-fold-toggle" id="btn-toggle-tasks">
          <span class="obj-name">${this.tasksOpen ? '▾' : '▸'} ${esc(taskHeaderText)}</span>
          ${failCount > 0 ? `<span class="tag-err">${failCount} 失败</span>` : ''}
        </button>
        ${
          this.tasksOpen
            ? `
          <div class="task-fold-body" id="task-fold-body">
            ${
              tasks.length === 0
                ? '<div class="panel-sec muted">尚未执行构建任务。</div>'
                : tasks
                    .map((t) => {
                      const targetObj = objs.find((o) => o.id === t.targetId);
                      const statusLabel = TASK_STATUS_LABELS[t.status] || t.status;
                      return `
                        <div class="task-item" data-focus-target="${esc(t.targetId || '')}">
                          <div class="row-between">
                            <span class="obj-name">${t.seq}. ${esc(t.title)}</span>
                            <span class="${t.status === 'failed' ? 'tag-err' : 'muted-sm'}">${esc(statusLabel)}</span>
                          </div>
                          <div class="muted-sm">
                            ${esc(targetObj ? targetObj.name : t.targetId || '-')}${t.durationMs != null ? ` · ${Math.round(t.durationMs)} ms` : ''}
                          </div>
                          ${t.error ? `<div class="task-err">${esc(t.error.message || t.error.code)}</div>` : ''}
                        </div>
                      `;
                    })
                    .join('')
            }
          </div>
        `
            : ''
        }
      </div>
    `;

    el.querySelectorAll<HTMLElement>('[data-select-id]').forEach((item) => {
      item.addEventListener('click', () => this.selectObject(item.dataset.selectId!));
    });
    el.querySelector('#btn-toggle-tasks')?.addEventListener('click', () => {
      this.tasksOpen = !this.tasksOpen;
      this.renderLeftPanel();
    });
    el.querySelectorAll<HTMLElement>('[data-focus-target]').forEach((item) => {
      item.addEventListener('click', () => {
        const tid = item.dataset.focusTarget;
        if (tid) {
          this.selectObject(tid);
          this.viewport.focusObject(tid);
        }
      });
    });
  }

  private renderRightPanel() {
    const el = this.root.querySelector<HTMLElement>('#right-panel')!;

    if (this.viewMode === 'xiangyang') {
      const sel = this.xiangyangSelected;
      if (!sel) {
        el.innerHTML = `
          <div class="panel-sec">
            <div class="sec-title">对象属性（只读）</div>
            <div class="muted">点选画面或左侧列表中的建筑（如明德楼、至美楼）查看来源 ID、层数与近邻。</div>
          </div>
        `;
        return;
      }
      const b = sel.building;
      el.innerHTML = `
        <div class="panel-sec">
          <div class="obj-title-row">
            <span class="obj-title">${esc(b.name)}</span>
            <span class="muted-sm">${b.matchStatus === 'mapped' ? '已映射' : esc(b.matchStatus)}</span>
          </div>
          <div class="kv-grid">
            <span class="k">来源 ID</span><span class="v">${esc(b.id)}</span>
            <span class="k">层数</span><span class="v">${b.levels != null ? `${esc(b.levels)} 层` : '未标注'}</span>
            <span class="k">映射状态</span><span class="v">${esc(b.matchStatus)}</span>
            <span class="k">占地面积</span><span class="v">${b.area ? `${esc(b.area)} ㎡` : '未采集'}</span>
          </div>
          ${b.notes ? `<div class="muted-sm" style="margin-top:6px;">${esc(b.notes)}</div>` : ''}
        </div>
        <div class="panel-sec">
          <div class="sec-title">最近 3 个邻居</div>
          ${(sel.directNeighbors || [])
            .map(
              (n: any) => `
            <div class="fact-row">
              <div class="row-between">
                <span>${esc(n.name)}</span>
                <span class="muted-sm">${esc(n.distanceM)} m</span>
              </div>
              <div class="muted-sm">ID ${esc(n.id)} · ${n.levels != null ? `${esc(n.levels)} 层` : '层数未标注'}</div>
            </div>
          `
            )
            .join('')}
        </div>
      `;
      return;
    }

    const objs = this.getCurrentObjects();
    const obj = this.getSelectedObject();
    const allFacts = this.state?.facts || [];
    const usage = this.state?.usageSummary;
    const runUsage = this.state?.activeRunUsage;
    const ctx = this.contextPreview;
    const lastSent = this.state?.lastSentContext;
    const modelCfg = this.state?.modelConfig;
    const fmtTok = (v: number | null | undefined) => (v == null ? '未采集' : String(v));
    const fmtUsageLine = (u: typeof usage | null | undefined) =>
      u?.hasRealMetrics
        ? `${fmtTok(u.realTotalTokens)}（入 ${fmtTok(u.realInputTokens)} / 出 ${fmtTok(u.realOutputTokens)}）`
        : '未采集';
    const canOfferExternalImg =
      this.state?.project?.provenance === 'synthetic' &&
      modelCfg?.visionSupported !== false &&
      !modelCfg?.syntheticTextOnly;

    const lockedMap = new Map<string, FactRecord>();
    for (const f of allFacts) {
      if (f.locked && f.objectId) lockedMap.set(`${f.objectId}:${f.field}`, f);
    }

    // Build readable building property rows dynamically from walls[]
    let objHtml = '<div class="muted">点击三维画布中的建筑或左侧列表查看属性。</div>';
    if (obj) {
      if (obj.kind === 'building') {
        const size = (obj.state.size || [0, 0, 0]) as [number, number, number];
        const winEntries = Object.entries(obj.state.windows || {}) as [string, number][];
        const corrEntries = Object.entries(obj.state.corridors || {}) as [string, string][];
        const entryWall = obj.state.entry?.wall ? getWallSideLabel(obj, obj.state.entry.wall) : null;

        objHtml = `
          <div class="obj-title-row">
            <span class="obj-title">${esc(obj.name)}</span>
            <span class="muted-sm">${obj.built ? '已建成' : '仅底图'}</span>
          </div>
          <div class="kv-grid">
            <span class="k">位置</span><span class="v">${esc(formatEnuPos(obj.state.position))}</span>
            <span class="k">尺寸</span><span class="v">${fmtNum(size[0])} × ${fmtNum(size[1])} × ${fmtNum(size[2])} m</span>
            <span class="k">层数</span><span class="v">${esc(obj.state.floors)} 层</span>
            ${entryWall ? `<span class="k">主入口</span><span class="v">${esc(entryWall)}</span>` : ''}
            ${winEntries
              .map(
                ([wid, cnt]) =>
                  `<span class="k">${esc(getWallSideLabel(obj, wid))}窗户</span><span class="v">每层 ${esc(cnt)} 扇</span>`
              )
              .join('')}
            ${corrEntries
              .map(
                ([wid, val]) =>
                  `<span class="k">${esc(getWallSideLabel(obj, wid))}外廊</span><span class="v">${esc(formatCorridorVal(val))}</span>`
              )
              .join('')}
          </div>
        `;
      } else {
        objHtml = `
          <div class="obj-title-row">
            <span class="obj-title">${esc(obj.name)}</span>
            <span class="muted-sm">${obj.built ? '已建成' : '仅底图'}</span>
          </div>
          <div class="kv-grid">
            <span class="k">类型</span><span class="v">场地底图</span>
            ${
              Array.isArray(obj.state?.size)
                ? `<span class="k">范围</span><span class="v">${fmtNum(obj.state.size[0])} × ${fmtNum(obj.state.size[1])} m</span>`
                : ''
            }
          </div>
        `;
      }
    }

    // Quick edit & lock controls (only for buildings in live mode)
    let quickEditSection = '';
    let lockSection = '';
    if (obj && obj.kind === 'building') {
      const winKeys = Object.keys(obj.state.windows || {});
      const firstWinWall = winKeys[0] || obj.state.walls?.[2]?.id || 'ta-s';
      const firstWinSide = getWallSideLabel(obj, firstWinWall);
      const curWin = obj.state.windows?.[firstWinWall];

      const corrKeys = Object.keys(obj.state.corridors || {});
      const firstCorrWall = corrKeys[0];
      const firstCorrSide = firstCorrWall ? getWallSideLabel(obj, firstCorrWall) : null;
      const curCorr = firstCorrWall ? obj.state.corridors?.[firstCorrWall] : undefined;

      const corrLock = firstCorrWall ? lockedMap.get(`${obj.id}:corridors.${firstCorrWall}`) : undefined;
      const winLock = curWin !== undefined ? lockedMap.get(`${obj.id}:windows.${firstWinWall}`) : undefined;

      if (this.historyRevision === null) {
        quickEditSection = `
          <div class="panel-sec">
            <div class="sec-title">快速修改</div>
            <div class="btn-row">
              <button id="btn-move-e3">向东移动 3 米</button>
              ${
                curWin !== undefined
                  ? `<button id="btn-win-12">${esc(firstWinSide)}改为每层 12 窗</button>`
                  : ''
              }
            </div>
          </div>
        `;
      }

      const lockRows: string[] = [];
      if (firstCorrWall && curCorr !== undefined) {
        lockRows.push(`
          <div class="lock-row">
            <span>${esc(firstCorrSide)}外廊 · ${esc(formatCorridorVal(curCorr))}${corrLock ? '<span class="lock-state">已锁定</span>' : ''}</span>
            ${
              this.historyRevision === null
                ? corrLock
                  ? `<button class="sm" data-unlock-obj="${esc(obj.id)}" data-unlock-field="corridors.${esc(firstCorrWall)}" data-unlock-val="${esc(JSON.stringify(corrLock.value))}">解锁</button>`
                  : `<button id="btn-confirm-corridor" class="sm" title="确认并锁定外廊状态，防止后续修改覆盖">锁定</button>`
                : ''
            }
          </div>
        `);
      }
      if (curWin !== undefined) {
        lockRows.push(`
          <div class="lock-row">
            <span>${esc(firstWinSide)}窗数 · ${esc(curWin)} 扇${winLock ? '<span class="lock-state">已锁定</span>' : ''}</span>
            ${
              this.historyRevision === null
                ? winLock
                  ? `<button class="sm" data-unlock-obj="${esc(obj.id)}" data-unlock-field="windows.${esc(firstWinWall)}" data-unlock-val="${esc(JSON.stringify(winLock.value))}">解锁</button>`
                  : `<button id="btn-confirm-win" class="sm" title="确认并锁定当前窗数">锁定</button>`
                : ''
            }
          </div>
        `);
      }
      if (lockRows.length > 0) {
        lockSection = `
          <div class="panel-sec">
            <div class="sec-title">锁定属性</div>
            ${lockRows.join('')}
          </div>
        `;
      }
    }

    // Other facts / confirmed records across all buildings (explicitly showing building name!)
    const factsHtml =
      allFacts.length === 0
        ? '<div class="muted-sm">暂无记录。</div>'
        : allFacts
            .slice(0, 12)
            .map((f) => {
              const fObj = objs.find((o) => o.id === f.objectId);
              const ownerLabel = fObj ? fObj.name : f.objectId || '全局';
              const { label, valueText } = formatFieldAndValue(f.field, f.value, fObj);
              const statusTxt = f.locked ? '已锁定' : FACT_STATUS_LABELS[f.status] || f.status;
              return `
                <div class="fact-row">
                  <div class="row-between">
                    <span><strong>${esc(ownerLabel)}</strong> · ${esc(label)}：${esc(valueText)}</span>
                    <span class="${f.locked ? 'tag-warn' : f.status === 'failed_attempt' ? 'tag-err' : 'muted-sm'}">${esc(statusTxt)}</span>
                  </div>
                  <div class="row-between muted-sm" style="margin-top:3px;">
                    <span>v${f.revision}</span>
                    <span style="display:inline-flex;gap:4px;">
                      ${
                        f.locked && f.objectId && this.historyRevision === null
                          ? `<button class="sm" data-unlock-obj="${esc(f.objectId)}" data-unlock-field="${esc(f.field)}" data-unlock-val="${esc(JSON.stringify(f.value))}">解锁</button>`
                          : ''
                      }
                      <button class="sm" data-del-fact="${esc(f.id)}" ${this.historyRevision !== null || f.locked ? 'disabled' : ''}>删除</button>
                    </span>
                  </div>
                </div>
              `;
            })
            .join('');

    const modelDiagText = !modelCfg?.configured
      ? '未配置密钥'
      : `${modelCfg.provider} / ${modelCfg.model}${modelCfg.syntheticTextOnly || modelCfg.visionSupported === false ? '（仅发送文本）' : ''}`;

    el.innerHTML = `
      <div class="panel-sec">
        ${objHtml}
      </div>
      ${quickEditSection}
      ${lockSection}
      <details class="fold-sec" id="fold-facts" ${this.otherFactsOpen ? 'open' : ''}>
        <summary><span>其他已确认记录 (${allFacts.length})</span></summary>
        <div class="fold-body">${factsHtml}</div>
      </details>
      <details class="fold-sec" id="fold-diag" ${this.diagOpen ? 'open' : ''}>
        <summary><span>诊断与上下文</span></summary>
        <div class="fold-body">
          ${
            obj
              ? `
            <div class="kv-grid" style="margin-bottom:8px;">
              <span class="k">对象 ID</span><span class="v">${esc(obj.id)}</span>
              <span class="k">版本/来源</span><span class="v">v${obj.version} · ${esc(obj.provenance)}</span>
              ${
                obj.kind === 'building'
                  ? `
                <span class="k">ENU 坐标</span><span class="v">[${esc(obj.state.position.join(', '))}]</span>
                <span class="k">GLB 资源</span><span class="v">${esc(obj.assetKey || '尚未导出')}</span>
              `
                  : ''
              }
            </div>
          `
              : ''
          }
          <div class="sec-title" style="margin-top:6px;">运行与实际请求</div>
          <div class="kv-grid" style="margin-bottom:8px;">
            <span class="k">当前阶段</span><span class="v">${esc(this.state?.runStage?.label || '就绪')}</span>
            <span class="k">渲染帧率</span><span class="v" id="hud-fps">${this.fps > 0 ? `${this.fps} FPS` : '按需渲染（空闲）'}</span>
            <span class="k">事件流</span><span class="v">${this.sseConnected ? '已连接' : '断线重连中'}</span>
            <span class="k">模型配置</span><span class="v">${esc(modelDiagText)}</span>
            <span class="k">本轮真实用量</span><span class="v">${esc(fmtUsageLine(runUsage))}</span>
            <span class="k">模型等待耗时</span><span class="v">${runUsage?.modelWaitMsTotal != null ? `${Math.round(runUsage.modelWaitMsTotal)} ms` : '未采集'}</span>
            <span class="k">项目累计请求</span><span class="v">${usage?.requestCount ?? 0} 次（真实 Token：${esc(fmtUsageLine(usage))}）</span>
            <span class="k">上次实际发送</span><span class="v">${lastSent?.isActualSent ? `${lastSent.promptBytes} B（${esc(lastSent.sentProvider || lastSent.sentMode)}）` : '尚未发送'}</span>
            <span class="k">上次外传图</span><span class="v">${lastSent?.externalImageBytesAttached ? `${lastSent.imagePixels} px` : '0 px（未外传）'}</span>
          </div>

          <div class="sec-title" style="margin-top:6px;">当前上下文预览（未发送）</div>
          <div class="kv-grid">
            <span class="k">策略</span><span class="v">${ctx?.strategy === 'full' ? '完整上下文' : '按需上下文'}</span>
            <span class="k">预计载荷</span><span class="v">${ctx?.promptBytes != null ? `${ctx.promptBytes} B（约 ${ctx.estimatedTokensProxy}）` : '加载中'}</span>
            <span class="k">锁定保留</span><span class="v">${ctx ? `${ctx.lockedFactsIncluded} 项` : '-'}</span>
            <span class="k">预览附图</span><span class="v">${ctx?.externalImageBytesAttached ? `${ctx.imagePixels} px（授权后外传）` : ctx?.capturedImagePixels ? `${ctx.capturedImagePixels} px（仅本机）` : '无'}</span>
          </div>
          <div class="privacy-note-box ${this.allowExternalImageSend && canOfferExternalImg ? 'warn' : ''}">
            ${
              canOfferExternalImg
                ? `
              <label style="display:flex;align-items:flex-start;gap:6px;cursor:pointer;">
                <input type="checkbox" id="chk-ext-img" ${this.allowExternalImageSend ? 'checked' : ''} style="margin-top:2px;" />
                <span>允许向外部视觉模型发送当前合成项目的裁图（默认关闭，襄阳四中私有图禁止外传）</span>
              </label>
            `
                : `
              <label style="display:flex;align-items:flex-start;gap:6px;opacity:0.65;">
                <input type="checkbox" id="chk-ext-img" disabled style="margin-top:2px;" />
                <span>${esc(modelCfg?.syntheticTextOnly || modelCfg?.visionSupported === false ? '当前模型（DeepSeek）仅发送文本，截图仅保存在本机。' : '当前项目不支持外传图像，截图仅保存在本机。')}</span>
              </label>
            `
            }
          </div>
          ${
            ctx?.whyLoaded?.length
              ? `<div class="muted-sm" style="margin-top:6px;">${ctx.whyLoaded.map((w: string) => `• ${esc(w)}`).join('<br/>')}</div>`
              : ''
          }
          <div class="btn-row" style="margin-top:8px;">
            <button id="btn-toggle-ctx" class="sm">${this.showRawContext ? '收起原始预览' : '查看原始预览'}</button>
          </div>
          ${this.showRawContext && ctx ? `<pre class="code-box">${esc(JSON.stringify(ctx.payload, null, 2))}</pre>` : ''}
        </div>
      </details>
      <div class="panel-sec">
        <button id="btn-open-crop" style="width:100%;">同机位对照</button>
      </div>
    `;

    this.bindRightPanelEvents(el, obj);
  }

  private bindRightPanelEvents(el: HTMLElement, obj: SceneObject | null) {
    el.querySelector('#fold-facts')?.addEventListener('toggle', (e) => {
      this.otherFactsOpen = (e.currentTarget as HTMLDetailsElement).open;
    });
    el.querySelector('#fold-diag')?.addEventListener('toggle', (e) => {
      this.diagOpen = (e.currentTarget as HTMLDetailsElement).open;
    });

    el.querySelector('#btn-move-e3')?.addEventListener('click', () => {
      if (!obj) return;
      this.sendCommandPayload({
        text: `把 ${obj.name} 往东移 3 米`,
        mode: 'replay',
        selectedId: obj.id,
        ops: [{ op: 'move', target: obj.id, delta: [3, 0, 0] }],
      });
    });
    el.querySelector('#btn-win-12')?.addEventListener('click', () => {
      if (!obj) return;
      const wall = Object.keys(obj.state.windows || {})[0] || obj.state.walls?.[2]?.id;
      this.sendCommandPayload({
        text: `把 ${obj.name} ${getWallSideLabel(obj, wall)} 每层窗数改成 12`,
        mode: 'replay',
        selectedId: obj.id,
        ops: [{ op: 'set_windows', target: obj.id, wall, perFloor: 12 }],
      });
    });
    el.querySelector('#btn-confirm-corridor')?.addEventListener('click', async () => {
      if (!obj) return;
      const wall = Object.keys(obj.state.corridors || {})[0];
      const val = wall ? obj.state.corridors?.[wall] : undefined;
      if (val === undefined || this.historyRevision !== null) return;
      await api.confirmField(obj.id, `corridors.${wall}`, val, true, this.projectId);
      await this.refreshFullState();
    });
    el.querySelector('#btn-confirm-win')?.addEventListener('click', async () => {
      if (!obj) return;
      const wall = Object.keys(obj.state.windows || {})[0] || obj.state.walls?.[2]?.id;
      const val = obj.state.windows?.[wall];
      if (val === undefined || this.historyRevision !== null) return;
      await api.confirmField(obj.id, `windows.${wall}`, val, true, this.projectId);
      await this.refreshFullState();
    });

    el.querySelectorAll<HTMLButtonElement>('[data-unlock-obj]').forEach((b) => {
      b.addEventListener('click', async () => {
        await api.confirmField(
          b.dataset.unlockObj!,
          b.dataset.unlockField!,
          JSON.parse(b.dataset.unlockVal!),
          false,
          this.projectId
        );
        await this.refreshFullState();
      });
    });

    el.querySelectorAll<HTMLButtonElement>('[data-del-fact]').forEach((b) => {
      b.addEventListener('click', async () => {
        await api.deleteFact(b.dataset.delFact!, this.projectId);
        await this.refreshFullState();
      });
    });

    el.querySelector('#chk-ext-img')?.addEventListener('change', (e) => {
      this.allowExternalImageSend = (e.target as HTMLInputElement).checked;
      this.updateCommandBarState();
      this.scheduleContextPreview();
    });
    el.querySelector('#btn-toggle-ctx')?.addEventListener('click', () => {
      this.showRawContext = !this.showRawContext;
      this.renderRightPanel();
    });
    el.querySelector('#btn-open-crop')?.addEventListener('click', () => {
      const head = this.state?.headRevision ?? 0;
      this.openCompareView(Math.max(0, head - 1), head);
    });
  }

  private updateCommandBarState() {
    const cmdBar = this.root.querySelector<HTMLElement>('#command-bar-persistent')!;
    const input = cmdBar.querySelector<HTMLInputElement>('#cmd-input')!;
    const sendBtn = cmdBar.querySelector<HTMLButtonElement>('#btn-send')!;
    const chip = cmdBar.querySelector<HTMLElement>('#cmd-target-chip')!;
    const note = cmdBar.querySelector<HTMLElement>('#vis-privacy-note')!;
    const modelCfg = this.state?.modelConfig;

    sendBtn.disabled = this.historyRevision !== null;
    input.readOnly = this.historyRevision !== null;

    if (this.historyRevision !== null) {
      input.placeholder = '当前为历史只读视图，返回实时后可编辑';
    } else if (this.runMode === 'replay') {
      input.placeholder = '本地回放请使用下方操作，自然语言需切换至真实模型';
    } else if (!modelCfg?.configured) {
      input.placeholder = '真实模型未配置密钥，发送将提示配置方式';
    } else {
      input.placeholder = '描述你希望如何修改当前对象…';
    }

    const selObj = this.getSelectedObject();
    chip.textContent = selObj ? selObj.name : '未选中';

    if (!this.includeVisual) {
      note.style.display = 'none';
      note.textContent = '';
      note.classList.remove('warn');
    } else {
      note.style.display = 'inline';
      const isTextOnly = modelCfg?.syntheticTextOnly || modelCfg?.visionSupported === false;
      const willSendExternally =
        this.runMode === 'real' &&
        Boolean(modelCfg?.configured) &&
        !isTextOnly &&
        this.allowExternalImageSend &&
        this.state?.project?.provenance === 'synthetic';
      if (willSendExternally) {
        note.textContent = '将外传合成裁图';
        note.classList.add('warn');
      } else if (this.runMode === 'real' && isTextOnly) {
        note.textContent = '仅发送文本 · 截图仅存本机';
        note.classList.remove('warn');
      } else {
        note.textContent = '截图仅保存在本机';
        note.classList.remove('warn');
      }
    }
  }

  private updateTimelineToggleBtn() {
    const toggleBtn = this.root.querySelector<HTMLButtonElement>('#btn-toggle-timeline');
    if (!toggleBtn) return;
    const revCount = (this.state?.revisions || []).length;
    toggleBtn.classList.toggle('active', this.timelineOpen);
    toggleBtn.textContent = revCount > 1 ? `历史 (${revCount})` : '历史';
  }

  private renderBottomDock() {
    const cmdBar = this.root.querySelector<HTMLElement>('#command-bar-persistent')!;
    const xyBar = this.root.querySelector<HTMLElement>('#xiangyang-status-bar')!;
    const row2 = this.root.querySelector<HTMLElement>('#bottom-row-2')!;
    const qaSlot = this.root.querySelector<HTMLElement>('#quick-actions-slot')!;
    const tlSlot = this.root.querySelector<HTMLElement>('#timeline-slot')!;

    if (this.viewMode === 'xiangyang') {
      cmdBar.style.display = 'none';
      row2.style.display = 'none';
      tlSlot.style.display = 'none';
      xyBar.style.display = 'flex';
      const xySt = this.root.querySelector('#xiangyang-status-text');
      if (xySt) xySt.textContent = `襄阳四中 · 只读：${this.statusMessage}`;
      return;
    }

    cmdBar.style.display = 'flex';
    row2.style.display = 'flex';
    tlSlot.style.display = 'block';
    xyBar.style.display = 'none';

    this.updateCommandBarState();
    this.updateTimelineToggleBtn();

    if (this.historyRevision !== null) {
      qaSlot.innerHTML = `<span class="tag-warn">历史只读模式（返回实时后可继续操作）</span>`;
    } else {
      const anyBuilt = (this.state?.objects || []).some((o) => o.built);
      qaSlot.innerHTML = `
        <span class="qa-label">本地回放</span>
        <button id="qa-build" class="${!anyBuilt && this.projectId === 'demo-school' ? 'primary sm' : 'sm'}">${!anyBuilt ? '开始建造示例校园' : '按布局建校'}</button>
        <button id="qa-intervene" class="sm">东移并开放北廊</button>
        <button id="qa-refine" class="sm">修改南窗</button>
        <button id="qa-resume" class="sm">核对记录</button>
        ${this.projectId === 'blank-school' ? `<button id="qa-use-demo" class="primary sm">使用示例校园</button>` : ''}
      `;

      qaSlot.querySelector('#qa-build')?.addEventListener('click', () =>
        this.sendCommandPayload({
          text: '帮我造一个我的学校。按示例布局先造地面和路，再造教学楼 A，最后做图书馆。',
          scenarioStep: 'build',
          mode: 'replay',
        })
      );
      qaSlot.querySelector('#qa-intervene')?.addEventListener('click', () =>
        this.sendCommandPayload({
          text: '把这栋楼往东移三米，北侧走廊保持开放。',
          selectedId: 'teach-a',
          scenarioStep: 'intervene',
          mode: 'replay',
        })
      );
      qaSlot.querySelector('#qa-refine')?.addEventListener('click', () =>
        this.sendCommandPayload({
          text: '只把南侧每层窗户改成十二扇。',
          selectedId: 'teach-a',
          scenarioStep: 'refine',
          mode: 'replay',
        })
      );
      qaSlot.querySelector('#qa-resume')?.addEventListener('click', () =>
        this.sendCommandPayload({
          text: '我上次确认的走廊是什么状态？哪面墙改过窗户？',
          scenarioStep: 'resume',
          mode: 'replay',
        })
      );
      qaSlot.querySelector('#qa-use-demo')?.addEventListener('click', () => this.switchProject('demo-school'));
    }

    const stLine = this.root.querySelector<HTMLElement>('#status-line');
    if (stLine) {
      stLine.textContent = this.statusMessage;
      stLine.title = this.statusMessage;
    }

    this.renderTimelineSlot();
  }

  private renderTimelineSlot() {
    const tlSlot = this.root.querySelector<HTMLElement>('#timeline-slot')!;
    if (!this.timelineOpen) {
      tlSlot.innerHTML = '';
      return;
    }

    const revs = this.state?.revisions || [];
    const objs = this.state?.objects || [];
    const activeRevNum = this.historyRevision !== null ? this.historyRevision : this.state?.headRevision ?? 0;
    const allChanges = revs.flatMap((r) => r.changes || []);

    tlSlot.innerHTML = `
      <div class="timeline-drawer" id="timeline-drawer">
        <div class="rev-strip">
          ${revs
            .map((r) => {
              const cleanSummary = r.summary
                .replace(/\s*\(Blender GLB\)/g, '')
                .replace(/\s*（未构建几何）/g, '')
                .replace(/\bta-s\b/g, '南侧')
                .replace(/\bta-n\b/g, '北侧')
                .replace(/\blb-s\b/g, '南侧');
              return `
            <button class="rev-pill ${r.revision === activeRevNum ? 'active' : ''}" data-rev="${r.revision}" title="${esc(r.summary)}">
              v${r.revision} ${esc(cleanSummary.slice(0, 10))}
            </button>
          `;
            })
            .join('')}
        </div>
        ${
          allChanges.length === 0
            ? '<div class="muted-sm">尚无已提交变更。</div>'
            : [...allChanges]
                .reverse()
                .slice(0, 12)
                .map((c) => {
                  const { targetName, desc } = formatChangeText(c, objs);
                  const expanded = this.expandedChanges.has(c.id);
                  return `
                    <div class="change-row">
                      <span class="change-main" title="v${c.revision} ${esc(targetName)} ${esc(desc)}">
                        <strong>v${c.revision}</strong>
                        <span>${esc(targetName)}</span>
                        <span class="muted">${esc(desc)}</span>
                        ${c.undoneByChangeId ? '<span class="tag-warn">已撤销</span>' : ''}
                      </span>
                      <span style="display:inline-flex;gap:4px;flex-shrink:0;">
                        <button class="sm flat" data-toggle-raw="${esc(c.id)}">${expanded ? '收起' : '详情'}</button>
                        <button class="sm" data-compare-rev="${c.revision}">前后对照</button>
                        <button class="sm" data-undo-change="${esc(c.id)}" ${c.undoneByChangeId || this.historyRevision !== null ? 'disabled' : ''}>
                          ${c.op === 'move' || c.op === 'set_windows' || c.op === 'set_corridor' ? '局部撤销' : '撤销'}
                        </button>
                      </span>
                    </div>
                    ${
                      expanded
                        ? `<div class="change-detail-raw">ID: ${esc(c.id)} · op: ${esc(c.op)} · after: ${esc(JSON.stringify(c.after))}</div>`
                        : ''
                    }
                  `;
                })
                .join('')
        }
      </div>
    `;

    tlSlot.querySelectorAll<HTMLButtonElement>('[data-rev]').forEach((btn) => {
      btn.addEventListener('click', () => this.enterHistoryRevision(Number(btn.dataset.rev)));
    });
    tlSlot.querySelectorAll<HTMLButtonElement>('[data-toggle-raw]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.toggleRaw!;
        if (this.expandedChanges.has(cid)) this.expandedChanges.delete(cid);
        else this.expandedChanges.add(cid);
        this.renderTimelineSlot();
      });
    });
    tlSlot.querySelectorAll<HTMLButtonElement>('[data-compare-rev]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const r = Number(btn.dataset.compareRev);
        this.openCompareView(Math.max(0, r - 1), r);
      });
    });
    tlSlot.querySelectorAll<HTMLButtonElement>('[data-undo-change]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (this.historyRevision !== null) return;
        const cid = btn.dataset.undoChange!;
        try {
          const res = await api.undoChange(cid, this.projectId, false);
          this.pushLog(`已局部撤销，生成新版本 v${res.revision}`);
          await this.refreshFullState();
        } catch (err: any) {
          if (err.body?.error?.code === 'UNDO_CONFLICT') {
            const ok = window.confirm(`${err.message}\n\n是否强制执行反向变更？`);
            if (ok) {
              const res = await api.undoChange(cid, this.projectId, true);
              this.pushLog(`已强制撤销，生成新版本 v${res.revision}`);
              await this.refreshFullState();
            }
          } else {
            this.pushLog(`撤销失败：${err.message}`);
          }
        }
      });
    });
  }

  private renderModal() {
    const modalRoot = this.root.querySelector('#modal-root')!;
    if (!this.compareData) {
      modalRoot.innerHTML = '';
      return;
    }
    const d = this.compareData;
    const obj = this.getCurrentObjects().find((o) => o.id === d.targetId);
    const targetLabel = obj ? obj.name : d.targetId;
    modalRoot.innerHTML = `
      <div class="compare-modal" id="compare-modal">
        <div class="row-between">
          <strong>同机位对照（${esc(targetLabel)} · v${d.beforeRev} → v${d.afterRev}）</strong>
          <button id="btn-close-compare">关闭</button>
        </div>
        <div class="compare-grid">
          <div class="compare-card">
            <span class="muted">修改前（v${d.beforeRev}）</span>
            <img src="${esc(d.beforeImg)}" alt="before" />
          </div>
          <div class="compare-card">
            <span class="muted">修改后（v${d.afterRev}）</span>
            <img src="${esc(d.afterImg)}" alt="after" />
          </div>
          <div class="compare-card">
            <span class="muted">局部裁图（仅本机）</span>
            <img src="${esc(d.cropImg)}" alt="crop" />
            <span class="muted">全景定位缩略图（256×144）</span>
            <img src="${esc(d.minimapImg)}" alt="minimap" style="max-width:256px;" />
          </div>
          ${
            d.refImgUrl
              ? `
            <div class="compare-card">
              <span class="muted">本地合成示意图（非实景，不外传）</span>
              <img src="${esc(d.refImgUrl)}" alt="reference" />
            </div>
          `
              : ''
          }
        </div>
      </div>
    `;
    modalRoot.querySelector('#btn-close-compare')?.addEventListener('click', () => {
      this.compareData = null;
      this.renderModal();
    });
  }
}

new WorkbenchApp(document.getElementById('app')!);
