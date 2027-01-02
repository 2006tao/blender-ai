/**
 * Real Chrome Playwright E2E test & evidence generator for blender-ai (M0-M5 + Iteration 4 UX polish).
 * Drives the exact user entry point (http://127.0.0.1:<port>) with real FastAPI + real Blender 4.5 + real Three.js WebGL.
 */
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const WINDOWS = process.platform === 'win32';
const PORT = Number(process.env.WORLDFORGE_E2E_PORT || 8766);
const BASE_URL = `http://127.0.0.1:${PORT}`;
const EVIDENCE_DIR = path.join(ROOT, 'evidence');
const DEMO_DIR = path.join(EVIDENCE_DIR, 'demo');
const UX_DIR = path.join(EVIDENCE_DIR, 'ux-polish');
const CHROME_PATH = process.env.WORLDFORGE_CHROME || '/usr/bin/google-chrome';

fs.mkdirSync(DEMO_DIR, { recursive: true });
fs.mkdirSync(UX_DIR, { recursive: true });

function percentile(arr, p) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1));
  return Math.round(s[idx] * 100) / 100;
}

async function waitForHealth(timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`${BASE_URL}/health`);
      if (r.ok) return await r.json();
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Server did not become healthy at ${BASE_URL}`);
}

async function stopServer(proc, dataDir) {
  if (proc.pid && proc.exitCode === null && proc.signalCode === null) {
    const exited = once(proc, 'exit');
    // On Windows the venv launcher starts the interpreter as a child.
    if (WINDOWS) {
      const result = spawnSync('taskkill.exe', ['/pid', String(proc.pid), '/t', '/f'], { windowsHide: true });
      if (result.status !== 0 && proc.exitCode === null) proc.kill();
    } else {
      proc.kill('SIGTERM');
    }
    await exited;
  }
  fs.rmSync(dataDir, { recursive: true, force: true, maxRetries: 5 });
}

async function startServer() {
  const python = path.join(ROOT, WINDOWS ? '.venv/Scripts/python.exe' : '.venv/bin/python');
  if (!fs.existsSync(python)) throw new Error('Install the project virtual environment first.');
  const existing = await fetch(BASE_URL + '/health').catch(() => null);
  if (existing) throw new Error(`E2E port already in use: ${PORT}`);
  fs.mkdirSync(path.join(ROOT, 'data'), { recursive: true });
  const dataDir = fs.mkdtempSync(path.join(ROOT, 'data', 'e2e_run-'));

  const proc = spawn(
    python,
    ['-m', 'uvicorn', 'server.app:app', '--host', '127.0.0.1', '--port', String(PORT)],
    {
      cwd: ROOT,
      env: { ...process.env, WORLDFORGE_DATA_DIR: dataDir },
      stdio: ['ignore', 'ignore', 'pipe'],
    }
  );
  let stderrBuf = '';
  proc.stderr.on('data', (d) => {
    stderrBuf += d.toString();
  });
  try {
    const health = await waitForHealth();
    return { proc, health, dataDir };
  } catch (err) {
    await stopServer(proc, dataDir);
    throw new Error(`${err.message}\nServer stderr:\n${stderrBuf}`);
  }
}

async function waitUntil(page, fn, arg = undefined, timeout = 30000) {
  return page.waitForFunction(fn, arg, { timeout });
}

async function run() {
  const { proc, health, dataDir } = await startServer();
  const report = {
    startedAt: new Date().toISOString(),
    baseUrl: BASE_URL,
    health,
    consoleErrors: [],
    pageErrors: [],
    milestones: {},
    uxMetrics: {},
    latency: {},
    screenshots: [],
  };

  let browser;
  try {
    browser = await chromium.launch({
      executablePath: CHROME_PATH,
      headless: true,
      args: [
        '--use-gl=angle',
        '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader',
        '--enable-webgl',
        '--ignore-gpu-blocklist',
        '--no-sandbox',
      ],
    });
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        report.consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      report.pageErrors.push(err.message);
    });

    // --- M0: Open Chinese workbench on clean demo-school ---
    await page.goto(BASE_URL, { waitUntil: 'networkidle' });
    await waitUntil(page, () => {
      const wf = window.__worldforge;
      return wf && wf.getState() && wf.getDrawnRevision() === 0;
    });
    const initialState = await page.evaluate(() => window.__worldforge.getState());
    assert.equal(initialState.project.id, 'demo-school');
    assert.equal(initialState.headRevision, 0);
    assert.equal(initialState.objects.every((o) => !o.built), true);

    // Verify Iteration 4 default layout: timeline, tasks, diagnostics collapsed; generous net canvas (>=55% of 1440x900)
    // AND verify BOTH teach-a and lib-b are inside the default initial camera frame BEFORE any setCamera()!
    const desktopInitialCheck = await page.evaluate(() => {
      const canvas = document.querySelector('#scene-canvas');
      const rect = canvas.getBoundingClientRect();
      const topbar = document.querySelector('#topbar');
      const taPt = window.__worldforge.projectObjectScreenPoint('teach-a');
      const lbPt = window.__worldforge.projectObjectScreenPoint('lib-b');
      const inside = (pt) =>
        Boolean(pt) && pt.x >= rect.left + 20 && pt.x <= rect.right - 20 && pt.y >= rect.top + 20 && pt.y <= rect.bottom - 20;
      const areaPct = Math.round(((rect.width * rect.height) / (window.innerWidth * window.innerHeight)) * 1000) / 10;
      return {
        canvasW: Math.round(rect.width),
        canvasH: Math.round(rect.height),
        canvasAreaPct: areaPct,
        defaultSelectedId: window.__worldforge.getSelectedId(),
        teachAInDefaultFrame: inside(taPt),
        libBInDefaultFrame: inside(lbPt),
        timelineCollapsed: !document.querySelector('#timeline-drawer'),
        tasksCollapsed: !document.querySelector('#task-fold-body'),
        diagCollapsed: !document.querySelector('#fold-diag')?.hasAttribute('open'),
        topbarOverflowX: topbar.scrollWidth - topbar.clientWidth,
        gizmoDisabledOnUnbuilt: Boolean(document.querySelector('#btn-move-gizmo')?.disabled),
      };
    });
    assert.equal(desktopInitialCheck.defaultSelectedId, 'teach-a', 'Default selection must be teach-a, not lib-b');
    assert.equal(desktopInitialCheck.teachAInDefaultFrame, true, 'Default camera must frame teach-a without cropping');
    assert.equal(desktopInitialCheck.libBInDefaultFrame, true, 'Default camera must frame lib-b without cropping');
    assert.ok(desktopInitialCheck.canvasAreaPct >= 55, `Expected canvas area >= 55%, got ${desktopInitialCheck.canvasAreaPct}%`);
    assert.equal(desktopInitialCheck.timelineCollapsed, true, 'Timeline must be collapsed by default');
    assert.equal(desktopInitialCheck.tasksCollapsed, true, 'Task details must be collapsed by default');
    assert.equal(desktopInitialCheck.diagCollapsed, true, 'Diagnostics must be collapsed by default');
    assert.ok(desktopInitialCheck.canvasW >= 960, `Expected wide net canvas width >= 960, got ${desktopInitialCheck.canvasW}`);
    assert.ok(desktopInitialCheck.canvasH >= 740, `Expected wide net canvas height >= 740, got ${desktopInitialCheck.canvasH}`);
    assert.equal(desktopInitialCheck.gizmoDisabledOnUnbuilt, true, 'Move gizmo must be disabled before building is built');
    report.uxMetrics.desktopInitial = desktopInitialCheck;

    const lockedCamera = await page.evaluate(() => window.__worldforge.getCamera());

    const s0 = path.join(DEMO_DIR, '00_initial_layout.png');
    const ux0 = path.join(UX_DIR, 'desktop_01_initial_1440x900.png');
    await page.screenshot({ path: s0 });
    fs.copyFileSync(s0, ux0);
    report.screenshots.push(path.relative(ROOT, s0), path.relative(ROOT, ux0));

    // Verify independent desktop panel collapse + ResizeObserver canvas resize without resetting camera
    await page.click('#btn-drawer-left');
    await page.click('#btn-drawer-right');
    await page.waitForTimeout(150);
    const collapsedCanvas = await page.evaluate(() => {
      const c = document.querySelector('#scene-canvas');
      const r = c.getBoundingClientRect();
      return { rectW: Math.round(r.width), backingW: c.width, cam: window.__worldforge.getCamera().position };
    });
    assert.ok(collapsedCanvas.rectW >= 1430, `Canvas should fill width when panels collapsed, got ${collapsedCanvas.rectW}`);
    assert.equal(collapsedCanvas.backingW, collapsedCanvas.rectW, 'ResizeObserver must update WebGL backing width');
    assert.deepEqual(collapsedCanvas.cam, lockedCamera.position, 'Panel collapse must not reset camera');
    await page.click('#btn-drawer-left');
    await page.click('#btn-drawer-right');
    await page.waitForTimeout(150);

    report.milestones.M0 = { passed: true, headRevision: 0, objects: initialState.objects.length };

    // --- M1: Trigger build with deterministic gate BEFORE lib-b ---
    // Focus #cmd-input and type a draft WHILE build SSE events are streaming in (NO focus/draft loss!)
    await page.click('#cmd-input');
    await page.keyboard.type('草稿：准备东移', { delay: 10 });

    const buildResp = await page.evaluate(async () => {
      return window.__worldforge.sendCommandRaw({
        text: '帮我造一个我的学校。按示例布局先造地面和路，再造教学楼 A，最后做图书馆。',
        scenarioStep: 'build',
        mode: 'replay',
        holdBeforeTargets: ['lib-b'],
      });
    });
    assert.ok(buildResp.runId, 'Expected build runId');

    // Type more into #cmd-input while ground/roads/teach-a SSE events arrive!
    await page.keyboard.type('三米不失焦', { delay: 25 });

    // Wait until ground, roads, and teach-a are built & drawn in WebGL while lib-b is STILL unbuilt!
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      const drawn = window.__worldforge.getDrawnRevision();
      if (!st || drawn < st.headRevision) return false;
      const byId = Object.fromEntries(st.objects.map((o) => [o.id, o]));
      return byId.ground?.built && byId.roads?.built && byId['teach-a']?.built && Boolean(byId['teach-a']?.assetKey) && !byId['lib-b']?.built;
    });

    // Verify pause/resume/cancel controls are reachable while run is active
    const runBtns = await page.evaluate(() => ({
      pause: Boolean(document.querySelector('#btn-pause')),
      resume: Boolean(document.querySelector('#btn-resume')),
      cancel: Boolean(document.querySelector('#btn-cancel')),
    }));
    assert.equal(runBtns.pause && runBtns.resume && runBtns.cancel, true, 'Pause/Resume/Stop controls must be reachable during build');

    // Verify input focus AND typed draft survived all SSE updates completely intact!
    const inputCheck = await page.evaluate(() => {
      const inp = document.querySelector('#cmd-input');
      return {
        value: inp ? inp.value : null,
        isFocused: document.activeElement === inp,
      };
    });
    assert.equal(inputCheck.isFocused, true, 'SSE updates must NOT steal focus from #cmd-input');
    assert.equal(inputCheck.value, '草稿：准备东移三米不失焦', 'SSE updates must NOT wipe draft text in #cmd-input');

    // Verify IME composition Enter does NOT prematurely submit or clear draft
    const imeCheck = await page.evaluate(() => {
      const inp = document.querySelector('#cmd-input');
      inp.dispatchEvent(new CompositionEvent('compositionstart', { bubbles: true }));
      inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      const valDuring = inp.value;
      inp.dispatchEvent(new CompositionEvent('compositionend', { bubbles: true }));
      return { valDuring };
    });
    assert.equal(imeCheck.valDuring, '草稿：准备东移三米不失焦', 'Enter during IME composition must not submit');

    // XSS injection regression via real #cmd-input + real #btn-send click!
    await page.fill('#cmd-input', '<img src=x onerror="window.__xssTriggered=1">');
    await page.click('#btn-send');
    await page.waitForTimeout(200);
    const xssCheck = await page.evaluate(() => ({
      triggered: Boolean(window.__xssTriggered),
      badImgs: document.querySelectorAll('img[onerror]').length,
      statusText: document.querySelector('#status-line')?.textContent || '',
    }));
    assert.equal(xssCheck.triggered, false, 'Untrusted input must NEVER execute XSS script');
    assert.equal(xssCheck.badImgs, 0, 'Untrusted input must NEVER inject raw img/onerror HTML');
    await page.fill('#cmd-input', '');
    report.milestones.M3_ui_input_and_xss = {
      passed: true,
      draftPreservedDuringSse: true,
      focusPreservedDuringSse: true,
      imeEnterSafe: true,
      xssBlocked: true,
    };
    await page.waitForTimeout(250);
    const midState = await page.evaluate(() => window.__worldforge.getState());
    const teachAMid = midState.objects.find((o) => o.id === 'teach-a');
    assert.ok(teachAMid.assetKey.startsWith('glb_teach-a_'), 'teach-a GLB must come from fresh Blender export');

    // Verify teach-a is really pickable on the 3D canvas!
    await page.evaluate(() => window.__worldforge.selectObject(null));
    const pickPt = await page.evaluate(() => window.__worldforge.projectObjectScreenPoint('teach-a'));
    assert.ok(pickPt, 'Expected projected screen point for teach-a');
    await page.mouse.click(pickPt.x, pickPt.y);
    await page.waitForTimeout(150);
    const pickedId = await page.evaluate(() => window.__worldforge.getSelectedId());
    assert.equal(pickedId, 'teach-a', 'Clicking teach-a on 3D canvas must pick teach-a');

    const s1 = path.join(DEMO_DIR, '01_building_mid_teach_a.png');
    const ux1 = path.join(UX_DIR, 'desktop_02_building_mid.png');
    await page.screenshot({ path: s1 });
    fs.copyFileSync(s1, ux1);
    report.screenshots.push(path.relative(ROOT, s1), path.relative(ROOT, ux1));

    // Verify camera did NOT get hijacked during build!
    const camAfterBuild = await page.evaluate(() => window.__worldforge.getCamera());
    assert.deepEqual(camAfterBuild.position, lockedCamera.position, 'Build must not hijack camera');

    // --- M2: Intervene while lib-b is still gated (move east 3m + keep ta-n open + user confirm lock) ---
    await page.click('#qa-intervene');
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      const ta = st?.objects.find((o) => o.id === 'teach-a');
      return ta && ta.state.position[0] === 3 && window.__worldforge.getDrawnRevision() === st.headRevision;
    });
    await page.click('#btn-confirm-corridor');
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      return st?.facts.some((f) => f.objectId === 'teach-a' && f.field === 'corridors.ta-n' && f.locked);
    });
    await page.waitForTimeout(200);
    const s2 = path.join(DEMO_DIR, '02_after_intervene_locked.png');
    await page.screenshot({ path: s2 });
    report.screenshots.push(path.relative(ROOT, s2));

    // Verify camera remained unchanged after intervention!
    const camAfterIntervene = await page.evaluate(() => window.__worldforge.getCamera());
    assert.deepEqual(camAfterIntervene.position, lockedCamera.position, 'Intervene must keep camera unchanged');

    // Release lib-b gate and wait for lib-b Blender GLB to render at [46, 12, 0]
    await page.evaluate(async (rid) => {
      await fetch(`/runs/${encodeURIComponent(rid)}/control`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ projectId: 'demo-school', action: 'release_gate', targetId: 'lib-b' }),
      });
    }, buildResp.runId);

    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      const lb = st?.objects.find((o) => o.id === 'lib-b');
      return lb?.built && Boolean(lb?.assetKey) && window.__worldforge.getDrawnRevision() === st.headRevision;
    });
    const afterLibState = await page.evaluate(() => window.__worldforge.getState());
    const libObj = afterLibState.objects.find((o) => o.id === 'lib-b');
    assert.deepEqual(libObj.state.position, [46, 12, 0]);
    const libAssetBeforeRefine = libObj.assetKey;

    // Verify Library inspector hides corridor lock when library has no corridor config
    // AND moving selected lib-b moves ONLY lib-b (teach-a unchanged!), then undo restores lib-b cleanly!
    await page.click('[data-select-id="lib-b"]');
    await page.waitForTimeout(100);
    const libHasCorridorBtn = await page.evaluate(() => Boolean(document.querySelector('#btn-confirm-corridor')));
    assert.equal(libHasCorridorBtn, false, 'Library without corridors must not show corridor lock button');
    const taPosBeforeLibMove = await page.evaluate(() => window.__worldforge.getState().objects.find((o) => o.id === 'teach-a').state.position);
    await page.click('#btn-move-e3');
    await waitUntil(page, () => {
      const lb = window.__worldforge.getState()?.objects.find((o) => o.id === 'lib-b');
      return lb && lb.state.position[0] === 49 && window.__worldforge.getDrawnRevision() === window.__worldforge.getState().headRevision;
    });
    const taPosAfterLibMove = await page.evaluate(() => window.__worldforge.getState().objects.find((o) => o.id === 'teach-a').state.position);
    assert.deepEqual(taPosAfterLibMove, taPosBeforeLibMove, 'Moving selected lib-b must leave teach-a completely unchanged');
    // Undo lib-b move so lib-b returns to [46,12,0] (wait until debounced revisions sync contains the change)
    await waitUntil(page, () =>
      Boolean(
        window.__worldforge
          .getState()
          ?.revisions?.flatMap((r) => r.changes)
          .find((c) => c.objectId === 'lib-b' && c.op === 'move' && !c.undoneByChangeId)
      )
    );
    const libMoveCid = await page.evaluate(() =>
      window.__worldforge
        .getState()
        .revisions.flatMap((r) => r.changes)
        .find((c) => c.objectId === 'lib-b' && c.op === 'move' && !c.undoneByChangeId)?.id
    );
    assert.ok(libMoveCid, 'Expected lib-b move change id');
    await page.evaluate(async (cid) => {
      await fetch(`/changes/${encodeURIComponent(cid)}/undo`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ projectId: 'demo-school', force: false }),
      });
    }, libMoveCid);
    await waitUntil(page, () => {
      const lb = window.__worldforge.getState()?.objects.find((o) => o.id === 'lib-b');
      return lb && lb.state.position[0] === 46 && window.__worldforge.getDrawnRevision() === window.__worldforge.getState().headRevision;
    });
    report.milestones.WP1_target_binding = { passed: true, libBMovedIndependently: true, teachAUnchanged: true };
    await page.click('[data-select-id="teach-a"]');
    await page.waitForTimeout(100);

    // --- M1 resilience check: Block GLB asset download during refine -> verify old visible version stays & error banner appears, then recover! ---
    const revBeforeRefine = await page.evaluate(() => window.__worldforge.getState().headRevision);
    let blockGlb = true;
    await page.route('**/assets/glb_*.glb', (route) => {
      if (blockGlb) return route.abort('failed');
      return route.continue();
    });
    await page.click('#qa-refine');
    await waitUntil(page, () => Boolean(window.__worldforge.getAssetError()));
    const errInfo = await page.evaluate(() => ({
      err: window.__worldforge.getAssetError(),
      drawn: window.__worldforge.getDrawnRevision(),
      head: window.__worldforge.getState().headRevision,
    }));
    assert.ok(errInfo.err, 'Expected asset load error when GLB route aborted');
    assert.equal(errInfo.drawn, revBeforeRefine, 'Must preserve previous drawn revision on GLB load failure');
    assert.ok(errInfo.head > revBeforeRefine);
    const uxErr = path.join(UX_DIR, 'desktop_04_asset_error.png');
    await page.screenshot({ path: uxErr });
    report.screenshots.push(path.relative(ROOT, uxErr));

    // Unblock GLB and click Retry -> recovers cleanly to 12-window GLB!
    blockGlb = false;
    await page.click('#btn-retry-asset');
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      return !window.__worldforge.getAssetError() && window.__worldforge.getDrawnRevision() === st.headRevision;
    });
    await page.waitForTimeout(200);
    const recoveredStatus = await page.textContent('#status-line');
    assert.ok(!recoveredStatus.includes('加载失败'), 'Successful asset recovery must clear stale failure status');
    const refinedState = await page.evaluate(() => window.__worldforge.getState());
    const taRef = refinedState.objects.find((o) => o.id === 'teach-a');
    const lbRef = refinedState.objects.find((o) => o.id === 'lib-b');
    assert.equal(taRef.state.windows['ta-s'], 12);
    assert.equal(lbRef.assetKey, libAssetBeforeRefine, 'Library asset must be unchanged by refine');
    const s3 = path.join(DEMO_DIR, '03_after_refine_12win.png');
    await page.screenshot({ path: s3 });
    report.screenshots.push(path.relative(ROOT, s3));
    report.milestones.M1 = { passed: true, teachAAsset: taRef.assetKey, libAsset: lbRef.assetKey, glbFailRecoveryVerified: true };

    // --- M2 History read-only preview (open collapsed timeline via real user button first!) ---
    // Turn gizmo on before entering history to verify history read-only detaches gizmo
    await page.click('#btn-move-gizmo');
    await waitUntil(page, () => window.__worldforge.getMoveGizmoAttached() === true);

    const framesBeforeHistoryResize = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());
    await page.click('#btn-toggle-timeline');
    await page.waitForSelector('[data-rev="0"]');
    await waitUntil(page, (before) => {
      const c = document.querySelector('#scene-canvas');
      const r = c.getBoundingClientRect();
      return c.width === Math.floor(r.width) && c.height === Math.floor(r.height)
        && window.__worldforge.getRenderedFrameCount() > before;
    }, framesBeforeHistoryResize);
    const uxHistOpen = path.join(UX_DIR, 'desktop_05_history_open.png');
    await page.screenshot({ path: uxHistOpen });
    report.screenshots.push(path.relative(ROOT, uxHistOpen));

    await page.click('[data-rev="0"]');
    await waitUntil(page, () => window.__worldforge.getHistoryRevision() === 0);
    const histBannerText = await page.textContent('#history-banner');
    assert.ok(histBannerText.includes('正在看 v0'), 'History banner must clearly show viewed vs live revision');
    const histGuards = await page.evaluate(() => ({
      gizmoAttached: window.__worldforge.getMoveGizmoAttached(),
      sendDisabled: Boolean(document.querySelector('#btn-send')?.disabled),
      cam: window.__worldforge.getCamera().position,
    }));
    assert.equal(histGuards.gizmoAttached, false, 'History read-only mode must detach move gizmo');
    assert.equal(histGuards.sendDisabled, true, 'History read-only mode must disable send button');
    assert.deepEqual(histGuards.cam, lockedCamera.position, 'History preview must not reset camera');
    await page.click('#btn-exit-history');
    await waitUntil(page, () => window.__worldforge.getHistoryRevision() === null);
    await page.click('#btn-move-gizmo');

    // --- M2 Partial Undo: Undo ONLY the move change from intervene ---
    const moveChangeId = refinedState.revisions
      .flatMap((r) => r.changes)
      .find((c) => c.objectId === 'teach-a' && c.op === 'move' && !c.undoneByChangeId)?.id;
    assert.ok(moveChangeId, 'Expected move change ID');
    await page.click(`[data-undo-change="${moveChangeId}"]`);
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      const ta = st?.objects.find((o) => o.id === 'teach-a');
      return ta && ta.state.position[0] === 0 && window.__worldforge.getDrawnRevision() === st.headRevision;
    });
    await page.waitForTimeout(200);
    const undoneState = await page.evaluate(() => window.__worldforge.getState());
    const taUn = undoneState.objects.find((o) => o.id === 'teach-a');
    const lbUn = undoneState.objects.find((o) => o.id === 'lib-b');
    assert.deepEqual(taUn.state.position, [0, 12, 0]);
    assert.deepEqual(taUn.state.entryWorldEnu, [0, 6, 0]);
    assert.equal(taUn.state.windows['ta-s'], 12);
    assert.equal(lbUn.built, true);
    assert.ok(undoneState.facts.some((f) => f.objectId === 'teach-a' && f.field === 'corridors.ta-n' && f.locked));
    const s4 = path.join(DEMO_DIR, '04_after_partial_undo.png');
    await page.screenshot({ path: s4 });
    report.screenshots.push(path.relative(ROOT, s4));
    await page.click('#btn-toggle-timeline'); // collapse timeline again

    // --- UX Gizmo Drag: real mouse drag on red X-axis with live preview + single commit & zero GLB re-export ---
    await page.click('[data-select-id="teach-a"]');
    await page.click('#btn-move-gizmo');
    await waitUntil(page, () => window.__worldforge.getMoveGizmoAttached() === true);
    await page.waitForTimeout(150);
    const uxGizmo = path.join(UX_DIR, 'desktop_03_selected_gizmo.png');
    await page.screenshot({ path: uxGizmo });
    report.screenshots.push(path.relative(ROOT, uxGizmo));

    const beforeDragState = await page.evaluate(() => window.__worldforge.getState());
    const taBeforeDrag = beforeDragState.objects.find((o) => o.id === 'teach-a');
    const gizmoPt = await page.evaluate(() => window.__worldforge.projectObjectScreenPoint('teach-a', 'gizmo_x'));
    assert.ok(gizmoPt, 'Expected gizmo_x projected point');
    await page.mouse.move(gizmoPt.x, gizmoPt.y);
    await page.mouse.down();
    await page.mouse.move(gizmoPt.x + 48, gizmoPt.y, { steps: 6 });
    const previewHint = await page.textContent('#stage-hud-bottom');
    await page.mouse.up();
    await waitUntil(page, (prevRev) => {
      const st = window.__worldforge.getState();
      return (
        st &&
        st.headRevision === prevRev + 1 &&
        st.revisions.some((r) => r.revision === prevRev + 1) &&
        window.__worldforge.getDrawnRevision() === st.headRevision
      );
    }, beforeDragState.headRevision);
    const afterDragState = await page.evaluate(() => window.__worldforge.getState());
    const taAfterDrag = afterDragState.objects.find((o) => o.id === 'teach-a');
    const lbAfterDrag = afterDragState.objects.find((o) => o.id === 'lib-b');
    assert.ok(previewHint.includes('松开提交'), `Expected live drag preview hint, got: ${previewHint}`);
    assert.ok(taAfterDrag.state.position[0] > taBeforeDrag.state.position[0], 'Dragging red X axis must move teach-a east');
    assert.equal(taAfterDrag.assetKey, taBeforeDrag.assetKey, 'Pure move must not re-export teach-a GLB');
    assert.equal(lbAfterDrag.assetKey, libAssetBeforeRefine, 'Pure move must not re-export lib-b GLB');
    report.milestones.UX_gizmo_drag = {
      passed: true,
      previewHint,
      beforePos: taBeforeDrag.state.position,
      afterPos: taAfterDrag.state.position,
    };
    await page.click('#btn-move-gizmo');

    // --- M4 Visual Crop & Before/After Compare modal ---
    await page.click('#btn-open-crop');
    await page.waitForSelector('#compare-modal', { timeout: 10000 });
    await page.waitForTimeout(250);
    const s5 = path.join(DEMO_DIR, '05_compare_crop_modal.png');
    await page.screenshot({ path: s5 });
    report.screenshots.push(path.relative(ROOT, s5));
    await page.click('#btn-close-compare');

    // Real UI check: toggle #chk-include-vis -> verify inline privacy note & local capture only
    await page.check('#chk-include-vis');
    const visNoteText = await page.textContent('#vis-privacy-note');
    assert.ok(visNoteText.includes('仅保存在本机'), `Expected local-only privacy hint, got: ${visNoteText}`);
    await page.click('#qa-resume');
    await page.waitForTimeout(300);
    const visPreview = await page.evaluate(async () => {
      const r = await fetch('/context/preview?projectId=demo-school&strategy=on_demand&selectedId=teach-a&includeVisual=true&allowExternalImageSend=false');
      return r.json();
    });
    assert.equal(visPreview.externalImageBytesAttached, false, 'Default must NOT attach external image bytes');
    assert.ok(visPreview.capturedImagePixels > 0, 'Real browser crop+minimap PNG capture must record actual >0 pixels');
    await page.uncheck('#chk-include-vis');
    report.milestones.M4_real_ui_visual_capture = {
      passed: true,
      privacyHintText: visNoteText,
      capturedImagePixels: visPreview.capturedImagePixels,
      externalImageBytesAttachedByDefault: visPreview.externalImageBytesAttached,
    };

    // --- Reload browser to verify SSE reconnect / no duplicate buildings ---
    await page.reload({ waitUntil: 'networkidle' });
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      return st && window.__worldforge.getDrawnRevision() === st.headRevision;
    });
    const afterReload = await page.evaluate(() => window.__worldforge.getState());
    assert.equal(afterReload.objects.filter((o) => o.kind === 'building').length, 2, 'Reconnect must not duplicate buildings');

    // --- On-demand rendering idle verification & Browser same-clock latency benchmark ---
    await page.evaluate(() => {
      window.__worldforge.setCamera([14, 28, 56], [16, 6, -12]);
    });
    await page.waitForTimeout(450);
    const idleBefore = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());
    await page.waitForTimeout(450);
    const idleAfter = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());
    const idleRenderedDelta = idleAfter - idleBefore;

    for (let i = 0; i < 3; i++) {
      const dx = i % 2 === 0 ? 0.5 : -0.5;
      const prevRev = await page.evaluate(() => window.__worldforge.getState().headRevision);
      await page.evaluate(
        (deltaX) => window.__worldforge.sendCommandRaw({ text: 'warmup', ops: [{ op: 'move', target: 'teach-a', delta: [deltaX, 0, 0] }], mode: 'replay' }),
        dx
      );
      await waitUntil(
        page,
        (prev) => window.__worldforge.getState().headRevision > prev && window.__worldforge.getDrawnRevision() === window.__worldforge.getState().headRevision,
        prevRev
      );
    }
    await page.waitForTimeout(300);
    await page.evaluate(() => window.__worldforge.clearLatencySamples());
    const framesAtStart = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());

    for (let i = 0; i < 20; i++) {
      const dx = i % 2 === 0 ? 0.5 : -0.5;
      const beforeRev = await page.evaluate(() => window.__worldforge.getState().headRevision);
      await page.evaluate(
        (deltaX) => window.__worldforge.sendCommandRaw({ text: 'latency-move', ops: [{ op: 'move', target: 'teach-a', delta: [deltaX, 0, 0] }], mode: 'replay' }),
        dx
      );
      await waitUntil(
        page,
        (prev) => window.__worldforge.getState().headRevision > prev && window.__worldforge.getDrawnRevision() === window.__worldforge.getState().headRevision,
        beforeRev
      );
    }
    const framesAtEnd = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());
    assert.ok(framesAtEnd - framesAtStart >= 20, `Every move must render a real visible WebGL frame, got ${framesAtEnd - framesAtStart}`);

    const samples = await page.evaluate(() => window.__worldforge.getLatencySamples());
    const isSwGl = await page.evaluate(() => window.__worldforge.isSoftwareRenderer());
    const acks = samples.filter((s) => s.kind === 'ack').map((s) => s.ms);
    const renders = samples.filter((s) => s.kind === 'render').map((s) => s.ms);
    report.latency = {
      samples: 20,
      softwareWebGL: isSwGl,
      viewport: '1440x900',
      onDemandRendering: true,
      idleRenderedFramesIn450ms: idleRenderedDelta,
      realRenderedFramesFor20Moves: framesAtEnd - framesAtStart,
      ackMedianMs: percentile(acks, 50),
      ackP95Ms: percentile(acks, 95),
      ackTarget300MsMet: percentile(acks, 95) <= 300,
      renderMedianMs: percentile(renders, 50),
      renderP95Ms: percentile(renders, 95),
      renderTarget200MsMet: percentile(renders, 95) <= 200,
    };
    report.milestones.M2 = { passed: true, partialUndoVerified: true, historyCameraUnchanged: true, reconnectNoDup: true };

    // --- Responsive Viewport 1024x768 & 768x700 UX verification ---
    await page.setViewportSize({ width: 1024, height: 768 });
    await page.waitForTimeout(200);
    const check1024 = await page.evaluate(() => {
      const topbar = document.querySelector('#topbar');
      return {
        docOverflowX: document.documentElement.scrollWidth - window.innerWidth,
        topbarOverflowX: topbar.scrollWidth - topbar.clientWidth,
      };
    });
    assert.ok(check1024.docOverflowX <= 0, `1024x768 must not overflow horizontally (${check1024.docOverflowX})`);
    assert.ok(check1024.topbarOverflowX <= 2, `1024x768 topbar must not overflow (${check1024.topbarOverflowX})`);
    report.uxMetrics.viewport1024 = check1024;

    await page.setViewportSize({ width: 768, height: 700 });
    await page.waitForTimeout(250);
    await page.evaluate(() => {
      window.__worldforge.setCamera([14, 28, 56], [16, 6, -12]);
    });
    await page.waitForTimeout(200);
    const narrowCheck = await page.evaluate(() => {
      const c = document.querySelector('#scene-canvas');
      const r = c.getBoundingClientRect();
      const topbar = document.querySelector('#topbar');
      return {
        canvasW: Math.round(r.width),
        canvasH: Math.round(r.height),
        topbarScrollW: topbar.scrollWidth,
        topbarClientW: topbar.clientWidth,
        docOverflowX: document.documentElement.scrollWidth - window.innerWidth,
      };
    });
    assert.ok(narrowCheck.canvasW >= 768, `Expected narrow net canvas width >= 768, got ${narrowCheck.canvasW}`);
    assert.ok(narrowCheck.canvasH >= 540, `Expected narrow net canvas height >= 540, got ${narrowCheck.canvasH}`);
    assert.ok(
      narrowCheck.topbarScrollW <= narrowCheck.topbarClientW + 2,
      `Topbar must not horizontally overflow at 768px (${narrowCheck.topbarScrollW} > ${narrowCheck.topbarClientW})`
    );
    report.uxMetrics.narrow768 = narrowCheck;
    const uxN1 = path.join(UX_DIR, 'narrow_01_canvas_768x700.png');
    await page.screenshot({ path: uxN1 });
    report.screenshots.push(path.relative(ROOT, uxN1));

    // Open right props drawer -> screenshot -> switch to left drawer (mutual exclusion) -> Esc closes
    await page.click('#btn-drawer-right');
    await page.waitForTimeout(150);
    const rightOpen = await page.evaluate(() => document.querySelector('#workbench').classList.contains('drawer-right-open'));
    assert.equal(rightOpen, true, 'Right drawer must open on 768x700');
    const uxN2 = path.join(UX_DIR, 'narrow_02_props_drawer.png');
    await page.screenshot({ path: uxN2 });
    report.screenshots.push(path.relative(ROOT, uxN2));

    await page.click('#btn-drawer-left');
    await page.waitForTimeout(100);
    const mutualCheck = await page.evaluate(() => {
      const wb = document.querySelector('#workbench');
      return {
        left: wb.classList.contains('drawer-left-open'),
        right: wb.classList.contains('drawer-right-open'),
      };
    });
    assert.equal(mutualCheck.left, true);
    assert.equal(mutualCheck.right, false, 'Left and right drawers must be mutually exclusive');

    await page.keyboard.press('Escape');
    await page.waitForTimeout(100);
    const escClosed = await page.evaluate(() => !document.querySelector('#workbench').classList.contains('drawer-left-open'));
    assert.equal(escClosed, true, 'Escape must close active drawer');

    // Expand timeline on 768x700 and verify horizontal rev-strip does NOT widen page beyond 768px
    await page.click('#btn-toggle-timeline');
    await page.waitForSelector('#timeline-drawer');
    await page.waitForTimeout(200);
    const narrowTimelineCheck = await page.evaluate(() => {
      const btn = document.querySelector('#btn-toggle-timeline').getBoundingClientRect();
      return {
        docScrollW: document.documentElement.scrollWidth,
        toggleBtnRight: Math.round(btn.right),
      };
    });
    assert.ok(narrowTimelineCheck.docScrollW <= 768, `Timeline expansion must not widen 768px layout, got ${narrowTimelineCheck.docScrollW}`);
    assert.ok(narrowTimelineCheck.toggleBtnRight <= 768, `Timeline toggle button must stay inside 768px viewport, got right=${narrowTimelineCheck.toggleBtnRight}`);
    const uxN3 = path.join(UX_DIR, 'narrow_03_history_open.png');
    await page.screenshot({ path: uxN3 });
    report.screenshots.push(path.relative(ROOT, uxN3));
    await page.click('#btn-toggle-timeline');
    report.milestones.UX_narrow_768x700 = { passed: true, ...narrowCheck, ...narrowTimelineCheck };

    // --- M5: Xiangyang No. 4 Read-Only Campus Compatibility (768x700 + 1440x900) ---
    if (process.argv.includes('--skip-xiangyang')) {
      report.milestones.M5_xiangyang = { skipped: true };
    } else {
      await page.evaluate(() => window.__worldforge.switchToXiangyang());
      await waitUntil(page, () => {
        const idx = window.__worldforge.getXiangyangIndex();
        return idx && idx.available && idx.totalCampusBuildings === 46;
      }, undefined, 45000);
      await page.waitForTimeout(1500);

      // Verify zero edit entry points in Xiangyang read-only view
      const xyGuards = await page.evaluate(() => ({
        cmdVisible: getComputedStyle(document.querySelector('#command-bar-persistent')).display !== 'none',
        hasSendBtnInView: getComputedStyle(document.querySelector('#command-bar-persistent')).display !== 'none',
        hasMoveGizmo: Boolean(document.querySelector('#btn-move-gizmo')),
      }));
      assert.equal(xyGuards.cmdVisible, false, 'Xiangyang read-only must hide command bar');
      assert.equal(xyGuards.hasMoveGizmo, false, 'Xiangyang read-only must hide move gizmo');

      // Select Mingde Building (A5) = 1124148387 on 768x700 and open right drawer for narrow QA
      await page.evaluate(() => window.__worldforge.focusXiangyangBuilding('1124148387'));
      await waitUntil(page, () => window.__worldforge.getXiangyangSelected()?.building?.id === '1124148387');
      await page.click('#btn-drawer-right');
      await page.waitForTimeout(300);
      const uxN4 = path.join(UX_DIR, 'narrow_04_xiangyang_readonly.png');
      await page.screenshot({ path: uxN4 });
      report.screenshots.push(path.relative(ROOT, uxN4));
      await page.keyboard.press('Escape');

      // Restore 1440x900 for M5 desktop screenshots (A5 + A4)
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.waitForTimeout(400);
      const a5Sel = await page.evaluate(() => window.__worldforge.getXiangyangSelected());
      assert.equal(a5Sel.building.name, '明德楼（A5）');
      assert.equal(a5Sel.building.levels, 5);
      const s6 = path.join(DEMO_DIR, '06_xiangyang_a5_mingde.png');
      await page.screenshot({ path: s6 });
      report.screenshots.push(path.relative(ROOT, s6));

      // Select Zhimei Building (A4) = 789741119
      await page.evaluate(() => window.__worldforge.focusXiangyangBuilding('789741119'));
      await waitUntil(page, () => window.__worldforge.getXiangyangSelected()?.building?.id === '789741119');
      await page.waitForTimeout(400);
      const a4Sel = await page.evaluate(() => window.__worldforge.getXiangyangSelected());
      assert.equal(a4Sel.building.name, '至美楼（A4）');
      assert.equal(a4Sel.building.levels, 5);
      const s7 = path.join(DEMO_DIR, '07_xiangyang_a4_zhimei.png');
      await page.screenshot({ path: s7 });
      report.screenshots.push(path.relative(ROOT, s7));

      const xyIdx = await page.evaluate(() => window.__worldforge.getXiangyangIndex());
      report.milestones.M5_xiangyang = {
        passed: true,
        commit: xyIdx.commit,
        totalCampusBuildings: xyIdx.totalCampusBuildings,
        mappedCount: xyIdx.mappedCount,
        unmappedCount: xyIdx.unmappedCount,
        ambiguousCount: xyIdx.ambiguousCount,
        a5Matched: a5Sel.building.glbNodes,
        a4Matched: a4Sel.building.glbNodes,
      };
    }

    // Export sanitized evidence/trace.jsonl from the live E2E server events
    const finalStateResp = await fetch(`${BASE_URL}/state?projectId=demo-school`).then((r) => r.json());
    const eventsLines = [];
    for (const rev of finalStateResp.revisions) {
      eventsLines.push(
        JSON.stringify({
          type: 'revision',
          revision: rev.revision,
          runId: rev.runId,
          taskId: rev.taskId,
          source: rev.source,
          summary: rev.summary,
          changes: rev.changes.map((c) => ({
            id: c.id,
            objectId: c.objectId,
            op: c.op,
            assetAfter: c.assetAfter,
            undoneBy: c.undoneByChangeId,
          })),
        })
      );
    }
    for (const t of finalStateResp.tasks || []) {
      eventsLines.push(
        JSON.stringify({
          type: 'task',
          taskId: t.id,
          runId: t.runId,
          targetId: t.targetId,
          status: t.status,
          durationMs: t.durationMs,
          errorCode: t.error?.code || null,
        })
      );
    }
    fs.writeFileSync(path.join(EVIDENCE_DIR, 'trace.jsonl'), eventsLines.join('\n') + '\n', 'utf-8');
    fs.writeFileSync(path.join(EVIDENCE_DIR, 'e2e_summary.json'), JSON.stringify(report, null, 2), 'utf-8');

    assert.equal(report.pageErrors.length, 0, `Unexpected page errors: ${report.pageErrors.join('; ')}`);
    console.log(JSON.stringify(report, null, 2));
  } finally {
    if (browser) await browser.close();
    await stopServer(proc, dataDir);
  }
}

run().catch((err) => {
  console.error('E2E FAILED:', err);
  process.exit(1);
});
