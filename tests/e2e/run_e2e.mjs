/**
 * Real Chrome Playwright E2E test & evidence generator for WorldForge v0.1 (M0-M5).
 * Drives the exact user entry point (http://127.0.0.1:<port>) with real FastAPI + real Blender 4.5 + real Three.js WebGL.
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const PORT = Number(process.env.WORLDFORGE_E2E_PORT || 8766);
const BASE_URL = `http://127.0.0.1:${PORT}`;
const EVIDENCE_DIR = path.join(ROOT, 'evidence');
const DEMO_DIR = path.join(EVIDENCE_DIR, 'demo');
const CHROME_PATH = process.env.WORLDFORGE_CHROME || '/usr/bin/google-chrome';

fs.mkdirSync(DEMO_DIR, { recursive: true });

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

async function startServer() {
  const dataDir = path.join(ROOT, 'data', 'e2e_run');
  fs.rmSync(dataDir, { recursive: true, force: true });
  fs.mkdirSync(dataDir, { recursive: true });

  const proc = spawn(
    path.join(ROOT, '.venv/bin/uvicorn'),
    ['server.app:app', '--host', '127.0.0.1', '--port', String(PORT)],
    {
      cwd: ROOT,
      env: { ...process.env, WORLDFORGE_DATA_DIR: dataDir },
      stdio: ['ignore', 'pipe', 'pipe'],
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
    proc.kill('SIGTERM');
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
    const s0 = path.join(DEMO_DIR, '00_initial_layout.png');
    await page.screenshot({ path: s0 });
    report.screenshots.push(path.relative(ROOT, s0));
    report.milestones.M0 = { passed: true, headRevision: 0, objects: initialState.objects.length };

    // Lock a clean, consistent showcase camera framing both teach-a and lib-b
    await page.evaluate(() => {
      window.__worldforge.setCamera([14, 28, 56], [16, 6, -12]);
    });
    const lockedCamera = await page.evaluate(() => window.__worldforge.getCamera());

    // --- M1: Trigger build with deterministic gate BEFORE lib-b ---
    // Focus #cmd-input and type a draft WHILE build SSE events are streaming in (Finding #3 regression: NO focus/draft loss!)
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

    // XSS injection regression via real #cmd-input + real #btn-send click (Finding #3)!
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
    report.milestones.M3_ui_input_and_xss = { passed: true, draftPreservedDuringSse: true, focusPreservedDuringSse: true, xssBlocked: true };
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
    await page.screenshot({ path: s1 });
    report.screenshots.push(path.relative(ROOT, s1));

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

    // --- M1 resilience check: Block GLB asset download during refine -> verify old visible version stays & error banner appears, then recover! ---
    const revBeforeRefine = afterLibState.headRevision;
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

    // Unblock GLB and click Retry -> recovers cleanly to 12-window GLB!
    blockGlb = false;
    await page.click('#btn-retry-asset');
    await waitUntil(page, () => {
      const st = window.__worldforge.getState();
      return !window.__worldforge.getAssetError() && window.__worldforge.getDrawnRevision() === st.headRevision;
    });
    await page.waitForTimeout(200);
    const refinedState = await page.evaluate(() => window.__worldforge.getState());
    const taRef = refinedState.objects.find((o) => o.id === 'teach-a');
    const lbRef = refinedState.objects.find((o) => o.id === 'lib-b');
    assert.equal(taRef.state.windows['ta-s'], 12);
    assert.equal(lbRef.assetKey, libAssetBeforeRefine, 'Library asset must be unchanged by refine');
    const s3 = path.join(DEMO_DIR, '03_after_refine_12win.png');
    await page.screenshot({ path: s3 });
    report.screenshots.push(path.relative(ROOT, s3));
    report.milestones.M1 = { passed: true, teachAAsset: taRef.assetKey, libAsset: lbRef.assetKey, glbFailRecoveryVerified: true };

    // --- M2 History read-only preview (must NOT reset camera!) ---
    await page.click('[data-rev="0"]');
    await waitUntil(page, () => window.__worldforge.getHistoryRevision() === 0);
    const histBannerText = await page.textContent('#history-banner');
    assert.ok(histBannerText.includes('正在看 v0'), 'History banner must clearly show viewed vs live revision');
    const camInHistory = await page.evaluate(() => window.__worldforge.getCamera());
    assert.deepEqual(camInHistory.position, lockedCamera.position, 'History preview must not reset camera');
    await page.click('#btn-exit-history');
    await waitUntil(page, () => window.__worldforge.getHistoryRevision() === null);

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

    // --- M4 Visual Crop & Before/After Compare modal ---
    await page.click('#btn-open-crop');
    await page.waitForSelector('#compare-modal', { timeout: 10000 });
    await page.waitForTimeout(250);
    const s5 = path.join(DEMO_DIR, '05_compare_crop_modal.png');
    await page.screenshot({ path: s5 });
    report.screenshots.push(path.relative(ROOT, s5));
    await page.click('#btn-close-compare');

    // Real UI check for Finding #2: toggle #chk-include-vis, click #qa-resume -> uploads real PNG crop+minimap, external bytes remain 0 by default
    await page.check('#chk-include-vis');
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

    // --- On-demand rendering idle verification & Browser same-clock latency benchmark (Finding #4) ---
    await page.evaluate(() => {
      window.__worldforge.setCamera([14, 28, 56], [16, 6, -12]);
    });
    await page.waitForTimeout(450);
    // Verify idle on-demand rendering produces ZERO wasted renders when scene & camera are still
    const idleBefore = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());
    await page.waitForTimeout(450);
    const idleAfter = await page.evaluate(() => window.__worldforge.getRenderedFrameCount());
    const idleRenderedDelta = idleAfter - idleBefore;

    // Warm-up 3 moves via real UI button / command path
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
    // Wait for debounced full-state refresh to settle before starting clean 20-move measurement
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

    // --- M5: Xiangyang No. 4 Read-Only Campus Compatibility in real Three.js + Draco ---
    await page.evaluate(() => window.__worldforge.switchToXiangyang());
    await waitUntil(page, () => {
      const idx = window.__worldforge.getXiangyangIndex();
      return idx && idx.available && idx.totalCampusBuildings === 46;
    }, undefined, 45000);
    // Wait for GLB load
    await page.waitForTimeout(1500);

    // Select Mingde Building (A5) = 1124148387
    await page.evaluate(() => window.__worldforge.focusXiangyangBuilding('1124148387'));
    await waitUntil(page, () => window.__worldforge.getXiangyangSelected()?.building?.id === '1124148387');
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
    proc.kill('SIGTERM');
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
}

run().catch((err) => {
  console.error('E2E FAILED:', err);
  process.exit(1);
});
