import './style.css';
import { api, SseClient } from './api';
import { Viewport3D, type CameraMode } from './viewport';
import type { SceneObject, ServerEvent, StateSnapshot, XiangyangIndex } from './types';

interface LatencySample {
  kind: 'ack' | 'render';
  ms: number;
  revision?: number;
  renderedFrames?: number;
}

/** Escape untrusted text for safe HTML content and attribute interpolation (prevents XSS/event injection). */
function esc(val: unknown): string {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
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
  private timelineOpen = true;
  private showRawContext = false;
  private moveGizmo = false;
  private isImeComposing = false;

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
    const canvas = this.root.querySelector<HTMLCanvasElement>('#scene-canvas')!;
    this.viewport = new Viewport3D(canvas, {
      onSelectObject: (id) => this.selectObject(id),
      onGizmoMoveCommit: (id, delta) => {
        if (this.historyRevision !== null || this.viewMode !== 'project') return;
        void this.sendCommandPayload({text: '画布拖动建筑', selectedId: id, mode: 'replay',
          includeVisual: false, ops: [{op: 'move', target: id, delta}]}).catch(() => {});
      },
      onSelectXiangyang: (osmId, nodeName) => this.selectXiangyangBuilding(osmId, nodeName),
      onFpsUpdate: (fps) => {
        this.fps = fps;
        const el = this.root.querySelector('#hud-fps');
        if (el) el.textContent = `${fps} FPS`;
      },
      onAssetLoadError: (objectId, assetKey, message) => {
        this.assetError = { objectId, assetKey, message };
        this.pushLog(`资源加载失败（${objectId} / ${assetKey}）：保留上一可见版本 v${this.drawnRevision}`);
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
      projectObjectScreenPoint: (id: string) => this.viewport.projectObjectScreenPoint(id),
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

  private renderShell() {
    // Persistent command-bar input DOM is created ONCE so SSE/state refreshes NEVER wipe user draft, focus, or IME composition!
    this.root.innerHTML = `
      <div class="workbench">
        <header class="topbar" id="topbar"></header>
        <aside class="left-panel" id="left-panel"></aside>
        <main class="center-stage">
          <canvas id="scene-canvas"></canvas>
          <div class="stage-overlay-top" id="stage-overlay-top"></div>
          <div class="stage-hud-bottom" id="stage-hud-bottom">
            <span id="hud-fps">按需渲染</span> · 轨道：左键旋转 / 滚轮缩放 / 点击选中 · 飞行/步行：点击画布后 WASD（输入框聚焦自动释放）
          </div>
        </main>
        <aside class="right-panel" id="right-panel"></aside>
        <footer class="bottom-dock" id="bottom-dock">
          <div class="command-bar" id="command-bar-persistent">
            <span class="pill info" id="cmd-target-chip">目标：未选中</span>
            <input type="text" id="cmd-input" placeholder="输入创作指令（真实模型模式可用自然语言；回放模式请点下方结构化步骤）..." autocomplete="off" />
            <label class="pill" style="cursor:pointer;" title="勾选后先采集当前视口真实 PNG 截图">
              <input type="checkbox" id="chk-include-vis" /> 附带视口图
            </label>
            <button id="btn-send" class="primary">发送</button>
            <button id="btn-toggle-timeline">收起时间轴</button>
          </div>
          <div class="command-bar" id="xiangyang-status-bar" style="display:none;">
            <span class="muted" id="xiangyang-status-text"></span>
          </div>
          <div class="quick-actions" id="quick-actions-slot"></div>
          <div id="timeline-slot"></div>
        </footer>
      </div>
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
      this.sendCommandPayload({ text: txt }).then((resp) => {
        if (resp?.ok && input.value.trim() === txt) input.value = '';
      }).catch(() => {});
    };

    sendBtn.addEventListener('click', submitText);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !this.isImeComposing && !e.isComposing) {
        submitText();
      }
    });
    visChk.addEventListener('change', () => {
      this.includeVisual = visChk.checked;
      this.scheduleContextPreview();
    });
    toggleBtn.addEventListener('click', () => {
      this.timelineOpen = !this.timelineOpen;
      toggleBtn.textContent = this.timelineOpen ? '收起时间轴' : '展开时间轴';
      this.renderTimelineSlot();
    });
  }

  private pushLog(msg: string) {
    const ts = new Date().toLocaleTimeString('zh-CN', { hour12: false });
    this.lastActionLog.unshift(`[${ts}] ${msg}`);
    if (this.lastActionLog.length > 30) this.lastActionLog.pop();
    this.statusMessage = msg;
    const stLine = this.root.querySelector('#status-line');
    if (stLine) stLine.textContent = msg;
    const xySt = this.root.querySelector('#xiangyang-status-text');
    if (xySt) xySt.textContent = `襄阳四中只读兼容视图：${msg}`;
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

    const snap = await api.getState(projectId);
    this.state = snap;
    if (!this.selectedId || !snap.objects.some((o) => o.id === this.selectedId)) {
      const firstB = snap.objects.find((o) => o.kind === 'building');
      this.selectedId = firstB ? firstB.id : null;
    }
    this.viewport.setSelectedObject(this.selectedId);
    this.viewport.setReadOnly(false);
    this.viewport.fitCameraToDemoBuildings(snap.objects);
    this.renderAll();

    await this.syncViewportToLive(snap, performance.now());

    this.sse = new SseClient(
      projectId,
      (ev, recvTs) => this.handleServerEvent(ev, recvTs),
      (connected) => {
        this.sseConnected = connected;
        this.renderTopbar();
      },
      () => this.refreshFullState()
    );
    this.sse.start(snap.lastSeq);
    this.scheduleContextPreview();
  }

  private async switchProject(choice: string) {
    if (choice === 'xiangyang-readonly') {
      if (this.sse) {
        this.sse.stop();
        this.sse = null;
      }
      this.viewMode = 'xiangyang';
      this.viewport.setReadOnly(true);
      this.pushLog('正在只读加载襄阳四中基线数据与 campus_normal.glb...');
      this.renderAll();
      try {
        const idx = await api.getXiangyangIndex();
        this.xiangyangIndex = idx;
        if (idx.available && idx.glbUrl) {
          const loaded = await this.viewport.loadXiangyangReadOnly(idx.glbUrl);
          this.pushLog(
            `襄阳四中只读加载完成：${idx.totalCampusBuildings} 栋 OSM 建筑，GLB 可映射 ${idx.mappedCount}，未映射 ${idx.unmappedCount}，场景节点 ${loaded.nodeCount}`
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
      this.pushLog(`只读点选：${info.building.name}（源 ID ${osmId}，层数 ${info.building.levels ?? '未标注'}）`);
    } catch (err: any) {
      this.pushLog(`读取襄阳四中建筑 ${osmId} 失败：${err.message}`);
    }
    this.renderAll();
  }

  private async refreshFullState(recvTs?: number) {
    if (this.viewMode !== 'project') return;
    const snap = await api.getState(this.projectId);
    this.state = snap;
    if (this.sse) this.sse.updateLastSeq(snap.lastSeq);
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
      const res = await this.viewport.syncSceneObjects(snap.objects);
      if (res.ok) {
        // Wait for an ACTUAL WebGL render() frame (never resolves on idle no-op rAF!)
        await this.viewport.waitNextFrame();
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
          this.renderTopbar();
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
    if (this.state) {
      await this.syncViewportToLive(this.state);
    }
  }

  private handleServerEvent(ev: ServerEvent, recvTs: number) {
    if (ev.kind === 'command.received') {
      const targets = (ev.payload?.affectedTargets || []).join(', ') || '无特定对象';
      this.pushLog(`已接收指令：影响 [${targets}] — ${ev.payload?.commandText || ''}`);
      return;
    }
    if (ev.kind === 'usage.recorded') {
      this.scheduleFullStateRefresh();
      return;
    }
    if (ev.kind === 'task.started') {
      this.pushLog(`开始任务：${ev.payload?.title || ev.taskId}`);
      if (this.followTask && ev.payload?.targetId) {
        this.viewport.focusObject(ev.payload.targetId);
      }
      this.scheduleFullStateRefresh();
      return;
    }
    if (ev.kind === 'scene.committed') {
      this.pushLog(`已提交 v${ev.revision}：${ev.payload?.summary || ''}`);
      // Apply incremental object updates directly to Three.js BEFORE fetching full state (low-latency SSE delta path!)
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
      this.pushLog(`事实更新：${f.objectId}.${f.field} = ${JSON.stringify(f.value)} (${f.locked ? '已锁定' : '已解锁'})`);
    } else if (ev.kind === 'plan.needs_info') {
      this.pushLog(ev.payload?.message || '需要提供学校资料');
    } else if (ev.kind === 'run.completed' || ev.kind === 'run.cancelled') {
      if (ev.payload?.message) {
        this.pushLog(`运行结束（${ev.payload.status}）：${ev.payload.message}`);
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
      return {ok: false, code: 'READ_ONLY_VIEW'};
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
        this.pushLog(`提示 [${resp.code || 'ERROR'}]：${resp.message}`);
      } else if (resp.answer) {
        this.pushLog(`回复：${resp.answer}`);
      } else if (resp.needsInput) {
        this.pushLog(resp.message);
      } else {
        this.pushLog(`已受理（${ackMs} ms）${resp.runId ? ` run=${resp.runId}` : ''}`);
      }
      this.scheduleFullStateRefresh();
      return resp;
    } catch (err: any) {
      const ackMs = Math.round((performance.now() - t0) * 100) / 100;
      this.latencySamples.push({ kind: 'ack', ms: ackMs });
      this.pushLog(`执行拒绝：${err.message}`);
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
    this.viewport.setReadOnly(true);
    await this.viewport.syncSceneObjects(data.objects);
    this.pushLog(`正在只读查看历史版本 v${rev}（实时 v${this.state.headRevision}，视角未重置）`);
    this.renderAll();
  }

  private async exitHistoryMode() {
    this.historyRevision = null;
    this.historyObjects = null;
    this.viewport.setReadOnly(this.viewMode !== 'project');
    if (this.state) {
      await this.syncViewportToLive(this.state);
    }
    this.pushLog(`已返回实时版本 v${this.state?.headRevision ?? 0}（保持当前视角）`);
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
    this.renderTopbar();
    this.renderLeftPanel();
    this.renderOverlays();
    this.renderRightPanel();
    this.renderBottomDock();
    this.renderModal();
  }

  private renderTopbar() {
    const el = this.root.querySelector('#topbar')!;
    const headRev = this.state?.headRevision ?? 0;
    const isStaleDraw = this.drawnRevision < headRev || Boolean(this.assetError);
    const activeRun = this.state?.activeRun;
    const modelCfg = this.state?.modelConfig;

    el.innerHTML = `
      <span class="brand"><span class="brand-dot"></span>blender-ai</span>
      <button class="drawer-toggle" id="btn-drawer-left">任务 / 对象</button><button class="drawer-toggle" id="btn-drawer-right">属性</button>
      <select id="sel-project" title="切换工程">
        <option value="demo-school" ${this.viewMode === 'project' && this.projectId === 'demo-school' ? 'selected' : ''}>示例校园 (demo-school)</option>
        <option value="blank-school" ${this.viewMode === 'project' && this.projectId === 'blank-school' ? 'selected' : ''}>空白校园（缺资料测试）</option>
        <option value="xiangyang-readonly" ${this.viewMode === 'xiangyang' ? 'selected' : ''}>襄阳四中（只读兼容案例）</option>
      </select>
      ${
        this.viewMode === 'project'
          ? `
        <span class="pill ${this.historyRevision !== null ? 'warn' : 'info'}" id="pill-rev">
          ${this.historyRevision !== null ? `正在看 v${this.historyRevision}，实时 v${headRev}` : `实时 v${headRev}`}
        </span>
        <span class="pill ${isStaleDraw ? 'err' : 'ok'}" id="pill-drawn">
          ${this.assetError ? `加载失败 · 保留 v${this.drawnRevision}` : isStaleDraw ? `已绘制 v${this.drawnRevision}（落后）` : `已绘制 v${this.drawnRevision}`}
        </span>
        <span class="pill ${this.sseConnected ? 'ok' : 'warn'}" id="pill-sse">
          ${this.sseConnected ? 'SSE 已连接' : 'SSE 断线/过期'}
        </span>
        <select id="sel-mode" title="执行模式">
          <option value="replay" ${this.runMode === 'replay' ? 'selected' : ''}>本地回放（结构化）</option>
          <option value="real" ${this.runMode === 'real' ? 'selected' : ''}>真实模型 (${esc(modelCfg?.provider || '未配置')} / ${esc(modelCfg?.configured ? modelCfg.model : '未配置密钥')})</option>
        </select>
        <select id="sel-strategy" title="上下文策略">
          <option value="on_demand" ${this.contextStrategy === 'on_demand' ? 'selected' : ''}>B 按需上下文</option>
          <option value="full" ${this.contextStrategy === 'full' ? 'selected' : ''}>A 完整上下文</option>
        </select>
        ${
          activeRun && ['running', 'interrupted'].includes(activeRun.status)
            ? `
          <button id="btn-pause" ${activeRun.paused ? 'disabled' : ''}>暂停</button>
          <button id="btn-resume" ${!activeRun.paused && activeRun.status !== 'interrupted' ? 'disabled' : ''}>继续</button>
          <button id="btn-cancel" class="danger">停止任务</button>
        `
            : ''
        }
        <button id="btn-reset" title="重置示例校园至初始底图">重置示例</button>
      `
          : `
        <span class="pill warn">只读模式 · 严格不改四中原工程</span>
        <span class="pill info">基线 ${esc(this.xiangyangIndex?.commit?.slice(0, 10) || '加载中')}</span>
      `
      }
    `;

    for (const side of ['left', 'right']) {
      el.querySelector('#btn-drawer-' + side)?.addEventListener('click', () => {
        const w = this.root.querySelector('.workbench')!;
        const cls = 'drawer-' + side + '-open';
        const opening = !w.classList.contains(cls);
        w.classList.remove('drawer-left-open', 'drawer-right-open');
        if (opening) w.classList.add(cls);
      });
    }
    el.querySelector('#sel-project')?.addEventListener('change', (e) => {
      this.switchProject((e.target as HTMLSelectElement).value);
    });
    el.querySelector('#sel-mode')?.addEventListener('change', (e) => {
      this.runMode = (e.target as HTMLSelectElement).value as 'replay' | 'real';
      this.renderTopbar();
    });
    el.querySelector('#sel-strategy')?.addEventListener('change', (e) => {
      this.contextStrategy = (e.target as HTMLSelectElement).value as 'on_demand' | 'full';
      this.scheduleContextPreview();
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
    el.querySelector('#btn-reset')?.addEventListener('click', async () => {
      if (this.historyRevision !== null || !window.confirm('确认重置当前示例校园？')) return;
      await api.resetDemo();
      this.drawnRevision = -1;
      await this.loadProject('demo-school');
    });
  }

  private renderOverlays() {
    const el = this.root.querySelector('#stage-overlay-top')!;
    const headRev = this.state?.headRevision ?? 0;

    el.innerHTML = `
      <div style="display:flex;flex-direction:column;gap:6px;">
        ${
          this.historyRevision !== null
            ? `
          <div class="history-banner" id="history-banner">
            <span>正在看 v${this.historyRevision}，实时 v${headRev}（只读浏览）</span>
            <button id="btn-exit-history">返回实时（保持视角）</button>
          </div>
        `
            : ''
        }
        ${
          this.assetError
            ? `
          <div class="error-banner" id="asset-error-banner">
            <span>GLB 加载失败（${esc(this.assetError.objectId)}）：已保留上一可见版本 v${this.drawnRevision}</span>
            <button id="btn-retry-asset">重试加载</button>
          </div>
        `
            : ''
        }
      </div>
      <div class="cam-toolbar">
        <button data-cam="orbit" class="${this.cameraMode === 'orbit' ? 'active' : ''}">轨道</button>
        <button data-cam="fly" class="${this.cameraMode === 'fly' ? 'active' : ''}">飞行</button>
        <button data-cam="fps" class="${this.cameraMode === 'fps' ? 'active' : ''}">第一人称</button>
        ${this.viewMode === 'project' && this.historyRevision === null && this.cameraMode === 'orbit' ? `<button id="btn-move-gizmo" class="${this.moveGizmo ? 'active' : ''}">拖动建筑:${this.moveGizmo ? '开' : '关'}</button>` : ''}
        <button id="btn-follow" class="${this.followTask ? 'active' : ''}" title="默认关闭，避免构建抢镜头">
          跟随任务:${this.followTask ? '开' : '关'}
        </button>
      </div>
    `;

    el.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cameraMode = btn.dataset.cam as CameraMode;
        this.viewport.setCameraMode(this.cameraMode);
        this.viewport.setMoveGizmoEnabled(this.moveGizmo && this.cameraMode === 'orbit');
        this.renderOverlays();
      });
    });
    el.querySelector('#btn-move-gizmo')?.addEventListener('click', () => {
      this.moveGizmo = !this.moveGizmo;
      this.viewport.setMoveGizmoEnabled(this.moveGizmo);
      this.renderOverlays();
    });
    el.querySelector('#btn-follow')?.addEventListener('click', () => {
      this.followTask = !this.followTask;
      this.renderOverlays();
    });
    el.querySelector('#btn-exit-history')?.addEventListener('click', () => this.exitHistoryMode());
    el.querySelector('#btn-retry-asset')?.addEventListener('click', () => this.retryAssetSync());
  }

  private renderLeftPanel() {
    const el = this.root.querySelector('#left-panel')!;

    if (this.viewMode === 'xiangyang') {
      const idx = this.xiangyangIndex;
      if (!idx || !idx.available) {
        el.innerHTML = `<div class="panel-sec"><h3>襄阳四中（只读）</h3><div class="muted">${esc(idx?.reason || '正在加载...')}</div></div>`;
        return;
      }
      const keyIds = new Set(['1124148387', '789741119']);
      const sorted = [...(idx.buildings || [])].sort((a, b) => Number(keyIds.has(b.id)) - Number(keyIds.has(a.id)));
      el.innerHTML = `
        <div class="panel-sec">
          <h3>映射统计（只读）</h3>
          <div class="kv-grid">
            <span class="k">OSM 建筑</span><span>${idx.totalCampusBuildings} 栋</span>
            <span class="k">已映射主体</span><span style="color:#86efac">${idx.mappedCount}</span>
            <span class="k">未映射</span><span style="color:#fcd34d">${idx.unmappedCount}</span>
            <span class="k">歧义/重名</span><span>${idx.ambiguousCount}</span>
          </div>
        </div>
        <div class="scroll-list">
          ${sorted
            .map(
              (b) => `
            <div class="obj-item ${this.xiangyangSelected?.building?.id === b.id ? 'selected' : ''}" data-xy-id="${esc(b.id)}">
              <div class="row-between">
                <strong>${esc(b.name)}</strong>
                <span class="pill ${b.matchStatus === 'mapped' ? 'ok' : 'warn'}">${esc(b.matchStatus)}</span>
              </div>
              <div class="muted">ID: ${esc(b.id)} · 层数: ${esc(b.levels ?? '未标注')}</div>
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

    const tasks = this.state?.tasks || [];
    const activeRun = this.state?.activeRun;
    const doneCount = tasks.filter((t) => t.status === 'committed').length;
    const runningTask = tasks.find((t) => t.status === 'running');
    const progressText = this.state?.runStage?.label || (!activeRun
      ? '尚未开始构建任务'
      : activeRun.status === 'planning'
        ? '正在规划...'
        : activeRun.paused
          ? `已暂停（已完成 ${doneCount}/${tasks.length}）`
          : `已完成 ${doneCount}/${tasks.length}${runningTask ? `，${runningTask.title}中` : activeRun.status === 'completed' ? '（全部完成）' : `（${activeRun.status}）`}`);

    const objs = this.historyObjects || this.state?.objects || [];

    el.innerHTML = `
      <div class="panel-sec">
        <h3>任务进度 <span class="muted">${esc(activeRun ? activeRun.mode : '-')}</span></h3>
        <div id="progress-summary" style="font-weight:600;margin-bottom:6px;">${esc(progressText)}</div>
        ${tasks.length === 0 ? '<div class="muted">点击下方“回放: 按布局建校”或发送指令启动。</div>' : ''}
      </div>
      <div class="scroll-list" style="max-height:42%;border-bottom:1px solid var(--border);">
        ${tasks
          .map(
            (t) => `
          <div class="task-item" data-focus-target="${esc(t.targetId || '')}">
            <div class="row-between">
              <span>${t.seq}. ${esc(t.title)}</span>
              <span class="pill ${
                t.status === 'committed' ? 'ok' : t.status === 'failed' ? 'err' : t.status === 'running' ? 'info' : 'warn'
              }">${esc(t.status)}</span>
            </div>
            <div class="muted">
              目标: ${esc(t.targetId || '-')} · 用时: ${t.durationMs != null ? `${Math.round(t.durationMs)} ms` : '未采集'}
              ${t.error ? `<div style="color:#fca5a5">错误: ${esc(t.error.message || t.error.code)}</div>` : ''}
            </div>
          </div>
        `
          )
          .join('')}
      </div>
      <div class="panel-sec">
        <h3>场景对象（${objs.length}）</h3>
      </div>
      <div class="scroll-list">
        ${objs
          .map(
            (o) => `
          <div class="obj-item ${this.selectedId === o.id ? 'selected' : ''}" data-select-id="${esc(o.id)}">
            <div class="row-between">
              <strong>${esc(o.name)}</strong>
              <span class="pill ${o.built ? 'ok' : ''}">${o.built ? (o.assetKey ? 'GLB' : '已建') : '仅底图'}</span>
            </div>
            <div class="muted">ID: ${esc(o.id)} · v${o.version} · ${esc(o.provenance)}</div>
          </div>
        `
          )
          .join('')}
      </div>
    `;

    el.querySelectorAll<HTMLElement>('[data-focus-target]').forEach((item) => {
      item.addEventListener('click', () => {
        const tid = item.dataset.focusTarget;
        if (tid) {
          this.selectObject(tid);
          this.viewport.focusObject(tid);
        }
      });
    });
    el.querySelectorAll<HTMLElement>('[data-select-id]').forEach((item) => {
      item.addEventListener('click', () => this.selectObject(item.dataset.selectId!));
    });
  }

  private renderRightPanel() {
    const el = this.root.querySelector<HTMLElement>('#right-panel')!;

    if (this.viewMode === 'xiangyang') {
      const sel = this.xiangyangSelected;
      if (!sel) {
        el.innerHTML = `
          <div class="panel-sec">
            <h3>襄阳四中对象检查（只读）</h3>
            <div class="muted">请在画面或左侧列表点选明德楼（1124148387）或至美楼（789741119）查看源 ID、层数与局部上下文。</div>
          </div>
        `;
        return;
      }
      const b = sel.building;
      el.innerHTML = `
        <div class="panel-sec">
          <h3>只读对象详情</h3>
          <div class="kv-grid">
            <span class="k">名称</span><span><strong>${esc(b.name)}</strong></span>
            <span class="k">源 OSM ID</span><span>${esc(b.id)}</span>
            <span class="k">层数</span><span>${esc(b.levels ?? '未标注')}</span>
            <span class="k">匹配状态</span><span>${esc(b.matchStatus)}</span>
            <span class="k">GLB 节点</span><span style="word-break:break-all">${esc((b.glbNodes || []).join(', ') || '无')}</span>
            <span class="k">占地面积</span><span>${b.area ? `${esc(b.area)} ㎡` : '未采集'}</span>
          </div>
          <div class="muted" style="margin-top:6px;">${esc(b.notes)}</div>
        </div>
        <div class="panel-sec">
          <h3>局部上下文（仅最近 3 个邻居）</h3>
          <div class="muted" style="margin-bottom:6px;">${esc(sel.contextPolicy)}</div>
          ${(sel.directNeighbors || [])
            .map((n: any) => `<div class="fact-card">${esc(n.name)} (${esc(n.id)}) · 距离 ${esc(n.distanceM)} m · ${esc(n.levels ?? '?')}层</div>`)
            .join('')}
        </div>
      `;
      return;
    }

    const objs = this.historyObjects || this.state?.objects || [];
    const obj = objs.find((o) => o.id === this.selectedId) || null;
    const facts = (this.state?.facts || []).filter((f) => !obj || f.objectId === obj.id || f.locked);
    const usage = this.state?.usageSummary;
    const ctx = this.contextPreview || this.state?.lastSentContext;

    el.innerHTML = `
      <div class="panel-sec">
        <h3>对象属性与人工锁定 ${obj ? `<span class="muted">${esc(obj.id)}</span>` : ''}</h3>
        ${
          !obj
            ? '<div class="muted">点击三维建筑或左侧对象列表进行检查。</div>'
            : `
          <div class="kv-grid">
            <span class="k">名称</span><span><strong>${esc(obj.name)}</strong></span>
            <span class="k">类型 / 来源</span><span>${esc(obj.kind)} · ${esc(obj.provenance)}</span>
            <span class="k">状态 / 版本</span><span>${obj.built ? '已构建' : '仅底图'} · ver ${obj.version}</span>
            ${
              obj.kind === 'building'
                ? `
              <span class="k">位置 (ENU)</span><span>[${esc(obj.state.position.join(', '))}] m</span>
              <span class="k">南/主入口</span><span>${obj.state.entryWorldEnu ? `[${esc(obj.state.entryWorldEnu.join(', '))}] m` : '-'}</span>
              <span class="k">尺寸 / 层数</span><span>${esc(obj.state.size.join('×'))} m · ${esc(obj.state.floors)} 层</span>
              <span class="k">窗格配置</span><span>${esc(JSON.stringify(obj.state.windows))}</span>
              <span class="k">外廊配置</span><span>${esc(JSON.stringify(obj.state.corridors))}</span>
              <span class="k">GLB 资源</span><span style="word-break:break-all">${esc(obj.assetKey || '尚未导出')}</span>
            `
                : ''
            }
          </div>
          ${
            obj.kind === 'building' && this.historyRevision === null
              ? this.renderBuildingQuickEditors(obj)
              : ''
          }
        `
        }
      </div>

      <div class="panel-sec">
        <h3>已确认与跨会话事实（${facts.length}）</h3>
        ${
          facts.length === 0
            ? '<div class="muted">暂无事实记录。</div>'
            : facts
                .slice(0, 10)
                .map(
                  (f) => `
            <div class="fact-card ${f.locked ? 'locked' : ''}">
              <div class="row-between">
                <span><strong>${esc(f.objectId || 'global')}.${esc(f.field)}</strong> = ${esc(JSON.stringify(f.value))}</span>
                <span class="pill ${f.locked ? 'warn' : f.status === 'stale' ? '' : f.status === 'failed_attempt' ? 'err' : 'ok'}">
                  ${f.locked ? '已锁定' : esc(f.status)}
                </span>
              </div>
              <div class="row-between muted" style="margin-top:3px;">
                <span>v${f.revision} · ${esc(f.source)}</span>
                <span>
                  ${
                    f.locked && f.objectId && this.historyRevision === null
                      ? `<button data-unlock-obj="${esc(f.objectId)}" data-unlock-field="${esc(f.field)}" data-unlock-val="${esc(JSON.stringify(f.value))}" style="padding:2px 5px;">解锁</button>`
                      : ''
                  }
                  <button data-del-fact="${esc(f.id)}" ${this.historyRevision !== null || f.locked ? "disabled" : ""} style="padding:2px 5px;">删</button>
                </span>
              </div>
            </div>
          `
                )
                .join('')
        }
      </div>

      <div class="panel-sec">
        <h3>项目用量与上下文预览</h3>
        <div class="kv-grid">
          <span class="k">请求次数</span><span>${usage?.requestCount ?? 0}</span>
          <span class="k">真实 Token</span><span>${usage?.hasRealMetrics ? `${usage.realTotalTokens} (入 ${usage.realInputTokens} / 出 ${usage.realOutputTokens})` : '未采集（本地回放）'}</span>
          <span class="k">当前策略</span><span>${ctx?.strategy === 'full' ? 'A 完整上下文' : 'B 按需上下文'}</span>
          <span class="k">上下文载荷</span><span>${ctx?.promptBytes != null ? `${ctx.promptBytes} B（文本代理≈${ctx.estimatedTokensProxy}）` : '未采集'}</span>
          <span class="k">实际附图</span><span>${ctx?.externalImageBytesAttached ? `${ctx.imagePixels} px（已授权合成图）` : '0 px（默认不外传）'}</span>
          <span class="k">锁定项保留</span><span>${ctx ? `${ctx.lockedFactsIncluded} 项（零丢失）` : '-'}</span>
        </div>
        <div style="margin-top:6px;">
          <label style="font-size:11px;display:flex;align-items:center;gap:5px;cursor:pointer;">
            <input type="checkbox" id="chk-ext-img" ${this.allowExternalImageSend ? 'checked' : ''} />
            允许向外部模型发送合成裁图（默认零上传，四中私有图禁止外传）
          </label>
        </div>
        <div class="muted" style="margin-top:6px;">
          ${(ctx?.whyLoaded || []).map((w: string) => `• ${esc(w)}`).join('<br/>')}
        </div>
        <div class="edit-row">
          <button id="btn-toggle-ctx">${this.showRawContext ? '折叠上下文预览' : '查看当前上下文预览'}</button>
          <button id="btn-open-crop">同机位裁图/对照</button>
        </div>
        ${this.showRawContext && ctx ? `<pre class="code-box">${esc(JSON.stringify(ctx.payload, null, 2))}</pre>` : ''}
      </div>
    `;

    this.bindRightPanelEvents(el, obj);
  }

  private renderBuildingQuickEditors(obj: SceneObject): string {
    const firstWinWall = Object.keys(obj.state.windows || {})[0] || obj.state.walls?.[2]?.id || 'ta-s';
    const curWin = obj.state.windows?.[firstWinWall] ?? 10;
    const firstCorrWall = Object.keys(obj.state.corridors || {})[0];
    const curCorr = firstCorrWall ? obj.state.corridors?.[firstCorrWall] : undefined;

    return `
      <div class="edit-row" style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--border);">
        <button id="btn-move-e3">本次指令：东移 +3m</button>
        <button id="btn-win-12">本次指令：${esc(firstWinWall)} 改 12 窗</button>
      </div>
      <div class="edit-row">
        <span class="muted">持久锁定区分：</span>
        <button id="btn-confirm-corridor" ${curCorr === undefined ? "disabled" : ""} title="显式确认并锁定该字段，防止模型修改">
          确认并锁定 ${esc(firstCorrWall)}=${esc(curCorr)}
        </button>
        <button id="btn-confirm-win" title="显式确认当前窗数">确认窗数=${esc(curWin)}</button>
      </div>
    `;
  }

  private bindRightPanelEvents(el: HTMLElement, obj: SceneObject | null) {
    el.querySelector('#btn-move-e3')?.addEventListener('click', () => {
      if (!obj) return;
      this.sendCommandPayload({
        text: `把 ${obj.name} 往东移 3 米`, mode: 'replay', selectedId: obj.id,
        ops: [{ op: 'move', target: obj.id, delta: [3, 0, 0] }],
      });
    });
    el.querySelector('#btn-win-12')?.addEventListener('click', () => {
      if (!obj) return;
      const wall = Object.keys(obj.state.windows || {})[0] || obj.state.walls?.[2]?.id;
      this.sendCommandPayload({
        text: `把 ${obj.name} ${wall} 每层窗数改成 12`, mode: 'replay', selectedId: obj.id,
        ops: [{ op: 'set_windows', target: obj.id, wall, perFloor: 12 }],
      });
    });
    el.querySelector('#btn-confirm-corridor')?.addEventListener('click', async () => {
      if (!obj) return;
      const wall = Object.keys(obj.state.corridors || {})[0] || obj.state.walls?.[0]?.id;
      const val = obj.state.corridors?.[wall];
      if (val === undefined || this.historyRevision !== null) return;
      await api.confirmField(obj.id, `corridors.${wall}`, val, true, this.projectId);
      await this.refreshFullState();
    });
    el.querySelector('#btn-confirm-win')?.addEventListener('click', async () => {
      if (!obj) return;
      const wall = Object.keys(obj.state.windows || {})[0] || obj.state.walls?.[2]?.id;
      const val = obj.state.windows?.[wall] ?? 10;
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

  private renderBottomDock() {
    const cmdBar = this.root.querySelector<HTMLElement>('#command-bar-persistent')!;
    const xyBar = this.root.querySelector<HTMLElement>('#xiangyang-status-bar')!;
    const qaSlot = this.root.querySelector<HTMLElement>('#quick-actions-slot')!;
    const tlSlot = this.root.querySelector<HTMLElement>('#timeline-slot')!;

    if (this.viewMode === 'xiangyang') {
      cmdBar.style.display = 'none';
      qaSlot.style.display = 'none';
      tlSlot.style.display = 'none';
      xyBar.style.display = 'flex';
      const xySt = this.root.querySelector('#xiangyang-status-text');
      if (xySt) xySt.textContent = `襄阳四中只读兼容视图：${this.statusMessage}`;
      return;
    }

    cmdBar.style.display = 'flex';
    qaSlot.style.display = this.historyRevision === null ? 'flex' : 'none';
    cmdBar.querySelector<HTMLButtonElement>('#btn-send')!.disabled = this.historyRevision !== null;
    cmdBar.querySelector<HTMLInputElement>('#cmd-input')!.readOnly = this.historyRevision !== null;
    tlSlot.style.display = 'block';
    xyBar.style.display = 'none';

    // Update persistent target chip via textContent ONLY (never touches #cmd-input!)
    const selObj = (this.state?.objects || []).find((o) => o.id === this.selectedId);
    const chip = this.root.querySelector('#cmd-target-chip');
    if (chip) {
      chip.textContent = `目标：${selObj ? `${selObj.name} (${selObj.id})` : '未选中'}`;
    }

    qaSlot.innerHTML = `
      <button id="qa-build">回放: 按布局建校</button>
      <button id="qa-intervene">回放: 教学楼东移3m+北廊开放</button>
      <button id="qa-refine">回放: 教学楼南侧改12窗</button>
      <button id="qa-resume">回放: 新会话核对事实</button>
      ${this.projectId === 'blank-school' ? `<button id="qa-use-demo" class="primary">授权使用示例校园</button>` : ''}
      <span class="muted" id="status-line" style="margin-left:auto;"></span>
    `;
    const stLine = qaSlot.querySelector('#status-line');
    if (stLine) stLine.textContent = this.statusMessage;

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

    this.renderTimelineSlot();
  }

  private renderTimelineSlot() {
    const tlSlot = this.root.querySelector<HTMLElement>('#timeline-slot')!;
    if (!this.timelineOpen) {
      tlSlot.innerHTML = '';
      return;
    }

    const revs = this.state?.revisions || [];
    const activeRevNum = this.historyRevision !== null ? this.historyRevision : this.state?.headRevision ?? 0;
    const allChanges = revs.flatMap((r) => r.changes || []);

    tlSlot.innerHTML = `
      <div class="timeline-drawer" id="timeline-drawer">
        <div class="rev-strip">
          ${revs
            .map(
              (r) => `
            <button class="rev-pill ${r.revision === activeRevNum ? 'active' : ''}" data-rev="${r.revision}" title="${esc(r.summary)}">
              v${r.revision} ${esc(r.summary.slice(0, 14))}
            </button>
          `
            )
            .join('')}
        </div>
        ${
          allChanges.length === 0
            ? '<div class="muted">尚无已提交变更。</div>'
            : [...allChanges]
                .reverse()
                .slice(0, 10)
                .map(
                  (c) => `
            <div class="change-row">
              <span>
                <strong>v${c.revision}</strong> · ${esc(c.objectId)} · <code>${esc(c.op)}</code>
                <span class="muted">${esc(JSON.stringify(c.after))}</span>
                ${c.undoneByChangeId ? '<span class="pill warn">已撤销</span>' : ''}
              </span>
              <span style="display:flex;gap:5px;">
                <button data-compare-rev="${c.revision}">前后对照</button>
                <button data-undo-change="${esc(c.id)}" ${c.undoneByChangeId || this.historyRevision !== null ? 'disabled' : ''}>
                  ${c.op === 'move' || c.op === 'set_windows' || c.op === 'set_corridor' ? '局部撤销' : '撤销'}
                </button>
              </span>
            </div>
          `
                )
                .join('')
        }
      </div>
    `;

    tlSlot.querySelectorAll<HTMLButtonElement>('[data-rev]').forEach((btn) => {
      btn.addEventListener('click', () => this.enterHistoryRevision(Number(btn.dataset.rev)));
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
          this.pushLog(`已局部撤销 ${cid} -> 生成新版本 v${res.revision}（可对新变更再撤销以恢复）`);
          await this.refreshFullState();
        } catch (err: any) {
          if (err.body?.error?.code === 'UNDO_CONFLICT') {
            const ok = window.confirm(`${err.message}\n\n是否强制执行反向变更？`);
            if (ok) {
              const res = await api.undoChange(cid, this.projectId, true);
              this.pushLog(`已强制撤销 ${cid} -> v${res.revision}`);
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
    modalRoot.innerHTML = `
      <div class="compare-modal" id="compare-modal">
        <div class="row-between">
          <strong>同机位前后对照与按需裁图（目标：${esc(d.targetId)} · v${d.beforeRev} → v${d.afterRev}）</strong>
          <button id="btn-close-compare">关闭</button>
        </div>
        <div class="compare-grid">
          <div class="compare-card">
            <span class="muted">修改前（锁定机位 v${d.beforeRev}）</span>
            <img src="${esc(d.beforeImg)}" alt="before" />
          </div>
          <div class="compare-card">
            <span class="muted">修改后（锁定机位 v${d.afterRev}）</span>
            <img src="${esc(d.afterImg)}" alt="after" />
          </div>
          <div class="compare-card">
            <span class="muted">包围盒局部裁图（策略 B 省像素）</span>
            <img src="${esc(d.cropImg)}" alt="crop" />
            <span class="muted">全景定位缩略图（256×144）</span>
            <img src="${esc(d.minimapImg)}" alt="minimap" style="max-width:256px;" />
          </div>
          ${
            d.refImgUrl
              ? `
            <div class="compare-card">
              <span class="muted">本地合成参考图（未配准立面示意，不外传）</span>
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
