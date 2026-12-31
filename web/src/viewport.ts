import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import type { SceneObject } from './types';

export type CameraMode = 'orbit' | 'fly' | 'fps';

export function enuToThree(enu: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(Number(enu[0]) || 0, Number(enu[2]) || 0, -(Number(enu[1]) || 0));
}

export function threeToEnu(v: THREE.Vector3): [number, number, number] {
  return [
    Math.round(v.x * 1000) / 1000,
    Math.round(-v.z * 1000) / 1000,
    Math.round(v.y * 1000) / 1000,
  ];
}

function disposeObject3D(obj: THREE.Object3D) {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.geometry) {
      mesh.geometry.dispose();
    }
    const mat = mesh.material;
    if (Array.isArray(mat)) {
      mat.forEach((m) => m.dispose());
    } else if (mat) {
      mat.dispose();
    }
  });
}

export interface ViewportCallbacks {
  onSelectObject: (id: string | null) => void;
  onSelectXiangyang: (osmId: string, nodeName: string) => void;
  onFpsUpdate: (fps: number) => void;
  onAssetLoadError: (objectId: string, assetKey: string, errorMessage: string) => void;
  onAssetLoadRecovered: () => void;
  onGizmoMoveCommit?: (objectId: string, deltaEnu: [number, number, number]) => void;
  onGizmoDragPreview?: (objectId: string, deltaEnu: [number, number, number] | null) => void;
}

export class Viewport3D {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly controls: OrbitControls;
  public readonly transformControls: TransformControls;

  private canvas: HTMLCanvasElement;
  private gltfLoader: GLTFLoader;
  private dracoLoader: DRACOLoader;
  private raycaster = new THREE.Raycaster();
  private callbacks: ViewportCallbacks;

  private demoRoot = new THREE.Group();
  private xiangyangRoot = new THREE.Group();
  private objectGroups = new Map<string, THREE.Group>();
  private buildingBoxes = new Map<string, THREE.Box3>();
  private selectionHelper: THREE.Box3Helper | null = null;
  private selectedId: string | null = null;
  private moveGizmoEnabled = false;
  private readOnlyMode = false;
  private isGizmoDragging = false;
  private gizmoStartPos: THREE.Vector3 | null = null;
  private gizmoTargetId: string | null = null;

  private mode: CameraMode = 'orbit';
  private keys = new Set<string>();
  private pointerDownPos = { x: 0, y: 0 };
  private isLookDragging = false;
  private lastLookPos = { x: 0, y: 0 };
  private yaw = 0;
  private pitch = -0.3;

  private activeMode: 'demo' | 'xiangyang' = 'demo';
  private xiangyangLoaded = false;
  private xiangyangNodesByOsmId = new Map<string, THREE.Object3D[]>();

  private loadGeneration = new Map<string, number>();
  private dirty = true;
  private isSoftwareGl = false;
  private renderedFrames = 0;
  private fpsFrames = 0;
  private fpsLastTs = performance.now();
  private lastFrameTs = performance.now();
  private rafId = 0;
  private nextFrameResolvers: Array<() => void> = [];
  private resizeObserver: ResizeObserver | null = null;
  private lastWidth = 0;
  private lastHeight = 0;
  private resizePending = false;

  constructor(canvas: HTMLCanvasElement, callbacks: ViewportCallbacks) {
    this.canvas = canvas;
    this.callbacks = callbacks;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    const gl = this.renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererStr = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : '';
    this.isSoftwareGl = /swiftshader|llvmpipe|software/i.test(rendererStr);
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xcce2f6);
    this.scene.fog = new THREE.FogExp2(0xd2e4f4, 0.0022);

    this.camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 2500);
    // Clean default architectural view framing teach-a and lib-b from the south-southwest
    this.camera.position.set(14, 34, 62);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(22, 6, -12);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.addEventListener('change', () => this.markDirty());
    this.controls.update();

    // Reuse official Three.js TransformControls (MIT) constrained to ground ENU X/Z plane; commits through SceneEngine
    this.transformControls = new TransformControls(this.camera, canvas);
    this.transformControls.setMode('translate');
    this.transformControls.showX = true;
    this.transformControls.showY = false;
    this.transformControls.showZ = true;
    this.transformControls.setTranslationSnap(0.5);
    this.transformControls.addEventListener('change', () => {
      if (this.isGizmoDragging && this.gizmoStartPos && this.gizmoTargetId) {
        const grp = this.objectGroups.get(this.gizmoTargetId);
        if (grp) {
          const dThree = new THREE.Vector3().subVectors(grp.position, this.gizmoStartPos);
          const dEnu: [number, number, number] = [
            Math.round(dThree.x * 10) / 10,
            Math.round(-dThree.z * 10) / 10,
            0,
          ];
          this.refreshSelectionHelper();
          this.callbacks.onGizmoDragPreview?.(this.gizmoTargetId, dEnu);
        }
      }
      this.markDirty();
    });
    this.transformControls.addEventListener('dragging-changed', (ev: any) => {
      const dragging = Boolean(ev.value);
      this.isGizmoDragging = dragging;
      this.controls.enabled = !dragging && this.mode === 'orbit';
      const targetId = this.selectedId;
      if (dragging && targetId) {
        const grp = this.objectGroups.get(targetId);
        if (grp) {
          this.gizmoTargetId = targetId;
          this.gizmoStartPos = grp.position.clone();
        }
      } else if (!dragging && this.gizmoStartPos && this.gizmoTargetId) {
        const gid = this.gizmoTargetId;
        const start = this.gizmoStartPos;
        const grp = this.objectGroups.get(gid);
        this.gizmoStartPos = null;
        this.gizmoTargetId = null;
        this.callbacks.onGizmoDragPreview?.(gid, null);
        if (grp) {
          const dThree = new THREE.Vector3().subVectors(grp.position, start);
          const dx = Math.round(dThree.x * 10) / 10;
          const dy = Math.round(-dThree.z * 10) / 10;
          // Restore visual transform to server-authoritative position; SceneEngine commit drives actual update
          grp.position.copy(start);
          this.refreshSelectionHelper();
          this.markDirty();
          if (Math.abs(dx) >= 0.1 || Math.abs(dy) >= 0.1) {
            this.callbacks.onGizmoMoveCommit?.(gid, [dx, dy, 0]);
          }
        }
      }
    });
    this.scene.add(this.transformControls.getHelper());

    this.dracoLoader = new DRACOLoader();
    this.dracoLoader.setDecoderPath('/draco/');
    this.gltfLoader = new GLTFLoader();
    this.gltfLoader.setDRACOLoader(this.dracoLoader);

    this.setupLightsAndGrid();
    this.scene.add(this.demoRoot);
    this.scene.add(this.xiangyangRoot);
    this.xiangyangRoot.visible = false;

    this.bindInputs();
    this.resize();
    this.loop();
  }

  private setupLightsAndGrid() {
    const hemi = new THREE.HemisphereLight(0xdff0ff, 0x6f746b, 0.95);
    this.scene.add(hemi);

    const sun = new THREE.DirectionalLight(0xfff4df, 2.2);
    sun.position.set(65, 110, 85);
    sun.castShadow = true;
    const shadowRes = this.isSoftwareGl ? 1024 : 2048;
    sun.shadow.mapSize.set(shadowRes, shadowRes);
    sun.shadow.camera.left = -120;
    sun.shadow.camera.right = 120;
    sun.shadow.camera.top = 120;
    sun.shadow.camera.bottom = -120;
    sun.shadow.camera.near = 10;
    sun.shadow.camera.far = 350;
    sun.shadow.bias = -0.0005;
    this.scene.add(sun);

    const fill = new THREE.DirectionalLight(0x9ec5ff, 0.45);
    fill.position.set(-70, 50, -60);
    this.scene.add(fill);

    const grid = new THREE.GridHelper(220, 44, 0x64748b, 0x94a3b8);
    grid.position.y = -0.04;
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.28;
    this.demoRoot.add(grid);

    // Subtle East (+X red) / North (-Z green) / Up (+Y blue) compass triad at origin
    const axes = new THREE.AxesHelper(6);
    axes.position.set(-64, 0.1, 48);
    this.demoRoot.add(axes);
  }

  private bindInputs() {
    window.addEventListener('resize', () => this.resize());
    if (typeof ResizeObserver !== 'undefined' && this.canvas.parentElement) {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.canvas.parentElement);
    }

    this.canvas.setAttribute('tabindex', '0');

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.focus();
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
      if (this.mode !== 'orbit' && e.button === 2) {
        this.isLookDragging = true;
        this.lastLookPos = { x: e.clientX, y: e.clientY };
      }
    });

    window.addEventListener('pointermove', (e) => {
      if (!this.isLookDragging) return;
      const dx = e.clientX - this.lastLookPos.x;
      const dy = e.clientY - this.lastLookPos.y;
      this.lastLookPos = { x: e.clientX, y: e.clientY };
      this.yaw -= dx * 0.004;
      this.pitch = Math.max(-1.3, Math.min(1.3, this.pitch - dy * 0.004));
      this.applyFlyOrientation();
      this.markDirty();
    });

    window.addEventListener('pointerup', (e) => {
      this.isLookDragging = false;
      if (this.isGizmoDragging) return;
      if (e.target !== this.canvas || e.button !== 0) return;
      const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
      if (dist < 5) {
        this.handlePick(e.clientX, e.clientY);
      }
    });

    this.canvas.addEventListener('contextmenu', (e) => {
      if (this.mode !== 'orbit') e.preventDefault();
    });

    this.canvas.addEventListener('keydown', (e) => {
      // Only handle WASD when canvas itself has focus (never when typing in inputs)
      if (document.activeElement !== this.canvas) return;
      const k = e.key.toLowerCase();
      if (['w', 'a', 's', 'd', 'q', 'e', 'shift'].includes(k)) {
        this.keys.add(k);
        e.preventDefault();
      }
    });

    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.key.toLowerCase());
    });

    this.canvas.addEventListener('blur', () => {
      this.keys.clear();
    });
  }

  public markDirty() {
    this.dirty = true;
  }

  public getRenderedFrameCount(): number {
    return this.renderedFrames;
  }

  public isSoftwareRenderer(): boolean {
    return this.isSoftwareGl;
  }

  public resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = Math.max(160, Math.floor(parent.clientWidth));
    const h = Math.max(160, Math.floor(parent.clientHeight));
    if (w === this.lastWidth && h === this.lastHeight) return;
    this.lastWidth = w;
    this.lastHeight = h;
    // Resize the WebGL drawing buffer in the same RAF that redraws it, so
    // opening a drawer never presents a newly cleared, undrawn canvas.
    this.resizePending = true;
    this.markDirty();
  }

  public setCameraMode(mode: CameraMode) {
    this.mode = mode;
    this.controls.enabled = mode === 'orbit';
    if (mode !== 'orbit') {
      const dir = new THREE.Vector3();
      this.camera.getWorldDirection(dir);
      this.yaw = Math.atan2(-dir.x, -dir.z);
      this.pitch = Math.asin(Math.max(-0.99, Math.min(0.99, dir.y)));
      if (mode === 'fps') {
        this.camera.position.y = 1.68;
      }
      this.applyFlyOrientation();
    } else {
      const dir = new THREE.Vector3();
      this.camera.getWorldDirection(dir);
      this.controls.target.copy(this.camera.position).addScaledVector(dir, 24);
      this.controls.update();
    }
  }

  private applyFlyOrientation() {
    this.camera.rotation.order = 'YXZ';
    this.camera.rotation.y = this.yaw;
    this.camera.rotation.x = this.pitch;
    this.camera.rotation.z = 0;
  }

  public getCameraState() {
    return {
      mode: this.mode,
      position: [
        Math.round(this.camera.position.x * 1000) / 1000,
        Math.round(this.camera.position.y * 1000) / 1000,
        Math.round(this.camera.position.z * 1000) / 1000,
      ],
      target: [
        Math.round(this.controls.target.x * 1000) / 1000,
        Math.round(this.controls.target.y * 1000) / 1000,
        Math.round(this.controls.target.z * 1000) / 1000,
      ],
      enuPosition: threeToEnu(this.camera.position),
    };
  }

  public setCameraState(pos: [number, number, number], target: [number, number, number]) {
    this.camera.position.set(pos[0], pos[1], pos[2]);
    this.controls.target.set(target[0], target[1], target[2]);
    this.controls.update();
    this.markDirty();
  }

  public focusObject(objectId: string) {
    const grp = this.objectGroups.get(objectId);
    if (!grp) return;
    const box = new THREE.Box3().setFromObject(grp);
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(12, size.length() * 0.85);
    this.controls.target.copy(center);
    this.camera.position.set(center.x + radius * 0.45, center.y + radius * 0.55, center.z + radius * 1.15);
    this.controls.update();
    this.markDirty();
  }

  public setSelectedObject(objectId: string | null) {
    this.selectedId = objectId;
    this.refreshSelectionHelper();
    this.refreshMoveGizmo();
    this.markDirty();
  }

  public setMoveGizmoEnabled(enabled: boolean) {
    const prevAttached = this.transformControls.object;
    const changed = this.moveGizmoEnabled !== enabled;
    this.moveGizmoEnabled = enabled;
    this.refreshMoveGizmo();
    if (changed || this.transformControls.object !== prevAttached) {
      this.markDirty();
    }
  }

  public isMoveGizmoEnabled(): boolean {
    return this.moveGizmoEnabled;
  }

  public isMoveGizmoAttached(): boolean {
    return Boolean(this.transformControls.object);
  }

  public setReadOnly(readOnly: boolean) {
    this.readOnlyMode = readOnly;
    this.refreshMoveGizmo();
    this.markDirty();
  }

  private refreshMoveGizmo() {
    if (
      this.readOnlyMode ||
      !this.moveGizmoEnabled ||
      this.mode !== 'orbit' ||
      this.activeMode !== 'demo' ||
      !this.selectedId
    ) {
      this.transformControls.detach();
      return;
    }
    const grp = this.objectGroups.get(this.selectedId);
    if (grp && grp.userData.kind === 'building' && grp.userData.builtState && grp.userData.builtState !== 'layout') {
      this.transformControls.attach(grp);
    } else {
      this.transformControls.detach();
    }
  }

  /** Frame initial architectural view based on scene buildings bounds & current canvas aspect ratio. */
  public fitCameraToDemoBuildings(objects: SceneObject[]) {
    const buildings = objects.filter((o) => o.kind === 'building');
    if (buildings.length === 0) {
      this.setCameraState([20, 42, 76], [20, 4, -12]);
      return;
    }
    const box = new THREE.Box3();
    for (const b of buildings) {
      const pos = enuToThree(b.state.position || [0, 0, 0]);
      const [ew, nd, h] = (b.state.size || [20, 12, 15]) as [number, number, number];
      box.expandByPoint(new THREE.Vector3(pos.x - ew / 2, pos.y, pos.z - nd / 2));
      box.expandByPoint(new THREE.Vector3(pos.x + ew / 2, pos.y + h, pos.z + nd / 2));
    }
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const vFov = THREE.MathUtils.degToRad(this.camera.fov);
    const aspect = Math.max(0.65, this.camera.aspect || 1.5);
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * aspect);
    const radiusW = Math.max(size.x, size.z) * 0.58;
    const distH = radiusW / Math.tan(hFov / 2);
    const distV = (Math.max(size.y, size.z) * 0.72) / Math.tan(vFov / 2);
    const dist = Math.max(distH, distV, 48) * 1.24;

    this.controls.target.set(center.x, Math.max(4, center.y * 0.65), center.z);
    this.camera.position.set(center.x - dist * 0.16, center.y + dist * 0.48, center.z + dist * 0.92);
    this.controls.update();
    this.markDirty();
  }

  private refreshSelectionHelper() {
    if (this.selectionHelper) {
      this.scene.remove(this.selectionHelper);
      this.selectionHelper.dispose();
      this.selectionHelper = null;
    }
    if (this.activeMode === 'demo' && this.selectedId) {
      const grp = this.objectGroups.get(this.selectedId);
      if (grp) {
        const box = new THREE.Box3().setFromObject(grp);
        if (!box.isEmpty()) {
          box.expandByScalar(0.35);
          this.selectionHelper = new THREE.Box3Helper(box, new THREE.Color(0x38bdf8));
          this.scene.add(this.selectionHelper);
        }
      }
    }
  }

  public async syncSceneObjects(objects: SceneObject[]): Promise<{ ok: boolean; errors: string[] }> {
    this.activeMode = 'demo';
    this.demoRoot.visible = true;
    this.xiangyangRoot.visible = false;

    const incomingIds = new Set(objects.map((o) => o.id));
    for (const [id, grp] of this.objectGroups.entries()) {
      if (!incomingIds.has(id)) {
        this.demoRoot.remove(grp);
        disposeObject3D(grp);
        this.objectGroups.delete(id);
        this.buildingBoxes.delete(id);
      }
    }

    const errors: string[] = [];
    const jobs: Promise<void>[] = [];

    for (const obj of objects) {
      if (obj.kind === 'site_layer') {
        this.syncSiteLayer(obj);
      } else if (obj.kind === 'building') {
        jobs.push(
          this.syncBuilding(obj).catch((err) => {
            errors.push(`${obj.id}: ${err?.message || String(err)}`);
          })
        );
      }
    }

    await Promise.all(jobs);
    this.refreshSelectionHelper();
    this.refreshMoveGizmo();
    this.renderer.shadowMap.needsUpdate = true;
    this.markDirty();
    if (errors.length === 0) {
      this.callbacks.onAssetLoadRecovered();
    }
    return { ok: errors.length === 0, errors };
  }

  private syncSiteLayer(obj: SceneObject) {
    let grp = this.objectGroups.get(obj.id);
    const sig = `${obj.built}:${JSON.stringify(obj.state)}`;
    if (grp && grp.userData.sig === sig) return;

    if (grp) {
      this.demoRoot.remove(grp);
      disposeObject3D(grp);
    }

    grp = new THREE.Group();
    grp.userData = { objectId: obj.id, sig, kind: 'site_layer' };

    if (obj.state?.layer === 'ground') {
      const [w, d] = obj.state.size as [number, number];
      const pos = enuToThree(obj.state.position || [0, 0, 0]);
      if (obj.built) {
        const geo = new THREE.BoxGeometry(w, 0.2, d);
        const mat = new THREE.MeshStandardMaterial({ color: 0x7b9a6d, roughness: 0.92 });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(pos.x, pos.y - 0.1, pos.z);
        mesh.receiveShadow = true;
        grp.add(mesh);

        // Subtle courtyard paving around campus core
        const plaza = new THREE.Mesh(
          new THREE.BoxGeometry(74, 0.06, 38),
          new THREE.MeshStandardMaterial({ color: 0xc8c3b8, roughness: 0.85 })
        );
        plaza.position.set(22, 0.02, -10);
        plaza.receiveShadow = true;
        grp.add(plaza);
      } else {
        // Unbuilt dashed layout boundary
        const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, 0.1, d));
        const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x475569 }));
        line.position.set(pos.x, 0.05, pos.z);
        grp.add(line);
      }
    } else if (obj.state?.layer === 'roads') {
      const roads = obj.state.roads || [];
      for (const road of roads) {
        const pts: [number, number, number][] = road.points || [];
        const width = Number(road.width || 4);
        for (let i = 0; i < pts.length - 1; i++) {
          const p0 = enuToThree(pts[i]);
          const p1 = enuToThree(pts[i + 1]);
          const dir = new THREE.Vector3().subVectors(p1, p0);
          const len = dir.length();
          if (len < 0.05) continue;
          const mid = new THREE.Vector3().addVectors(p0, p1).multiplyScalar(0.5);
          const angle = Math.atan2(dir.x, dir.z);

          if (obj.built) {
            const roadMesh = new THREE.Mesh(
              new THREE.BoxGeometry(width, 0.08, len + width * 0.5),
              new THREE.MeshStandardMaterial({ color: 0x4a5058, roughness: 0.88 })
            );
            roadMesh.position.set(mid.x, 0.05, mid.z);
            roadMesh.rotation.y = angle;
            roadMesh.receiveShadow = true;
            grp.add(roadMesh);

            const stripe = new THREE.Mesh(
              new THREE.BoxGeometry(0.14, 0.09, len),
              new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.6 })
            );
            stripe.position.set(mid.x, 0.06, mid.z);
            stripe.rotation.y = angle;
            grp.add(stripe);
          } else {
            const lineGeo = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(p0.x, 0.12, p0.z),
              new THREE.Vector3(p1.x, 0.12, p1.z),
            ]);
            grp.add(new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x64748b })));
          }
        }
      }
    }

    this.demoRoot.add(grp);
    this.objectGroups.set(obj.id, grp);
  }

  private async syncBuilding(obj: SceneObject): Promise<void> {
    let grp = this.objectGroups.get(obj.id);
    if (!grp) {
      grp = new THREE.Group();
      grp.userData = { objectId: obj.id, kind: 'building', loadedAssetKey: null, builtState: null };
      this.demoRoot.add(grp);
      this.objectGroups.set(obj.id, grp);
    }

    const pos = enuToThree(obj.state.position);
    const [ew, nd, h] = obj.state.size as [number, number, number];

    // Always update root transform & simplified AABB collider (pure translation stays <1ms, zero GLB reload!)
    grp.position.copy(pos);
    this.buildingBoxes.set(
      obj.id,
      new THREE.Box3(
        new THREE.Vector3(pos.x - ew / 2, pos.y, pos.z - nd / 2),
        new THREE.Vector3(pos.x + ew / 2, pos.y + h, pos.z + nd / 2)
      )
    );

    if (!obj.built) {
      if (grp.userData.builtState === 'layout') return;
      this.clearChildren(grp);
      const fpGeo = new THREE.BoxGeometry(ew, 0.3, nd);
      const fpMat = new THREE.MeshBasicMaterial({ color: 0x3b82f6, transparent: true, opacity: 0.18 });
      const fpMesh = new THREE.Mesh(fpGeo, fpMat);
      fpMesh.position.y = 0.15;
      fpMesh.userData.objectId = obj.id;
      grp.add(fpMesh);

      const outline = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(ew, h, nd)),
        new THREE.LineBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.5 })
      );
      outline.position.y = h / 2;
      grp.add(outline);
      grp.userData.builtState = 'layout';
      grp.userData.loadedAssetKey = null;
      return;
    }

    // Built building with Blender GLB asset
    if (obj.assetKey) {
      if (grp.userData.loadedAssetKey === obj.assetKey && grp.userData.builtState === 'glb') {
        return; // Same GLB geometry, position already updated above!
      }
      const gen = (this.loadGeneration.get(obj.id) || 0) + 1;
      this.loadGeneration.set(obj.id, gen);

      try {
        const gltf = await this.loadGlb(`/assets/${encodeURIComponent(obj.assetKey)}`);
        // Stale async load guard: drop late callback if a newer asset load superseded it!
        if (this.loadGeneration.get(obj.id) !== gen) {
          disposeObject3D(gltf.scene);
          return;
        }
        gltf.scene.traverse((child: THREE.Object3D) => {
          child.userData.objectId = obj.id;
          const m = child as THREE.Mesh;
          if (m.isMesh) {
            m.castShadow = true;
            m.receiveShadow = true;
          }
        });
        // Atomic same-frame replacement: swap children & dispose old geometry only after new GLB is ready!
        this.clearChildren(grp);
        grp.add(gltf.scene);
        grp.userData.loadedAssetKey = obj.assetKey;
        grp.userData.builtState = 'glb';
      } catch (err: any) {
        const msg = err?.message || 'GLB 加载失败';
        this.callbacks.onAssetLoadError(obj.id, obj.assetKey, msg);
        throw new Error(msg);
      }
    } else {
      // Fallback simple proxy massing (e.g. for synthetic extra-bldg-001..100 without individual Blender export)
      if (grp.userData.builtState === 'proxy') return;
      this.clearChildren(grp);
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(ew, h, nd),
        new THREE.MeshStandardMaterial({ color: 0xb9c2ce, roughness: 0.8 })
      );
      mesh.position.y = h / 2;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.userData.objectId = obj.id;
      grp.add(mesh);
      grp.userData.builtState = 'proxy';
      grp.userData.loadedAssetKey = null;
    }
  }

  private clearChildren(grp: THREE.Group) {
    while (grp.children.length > 0) {
      const ch = grp.children[0];
      grp.remove(ch);
      disposeObject3D(ch);
    }
  }

  private loadGlb(url: string): Promise<any> {
    return new Promise((resolve, reject) => {
      this.gltfLoader.load(url, resolve, undefined, (e) => reject(e));
    });
  }

  public async loadXiangyangReadOnly(glbUrl: string): Promise<{ nodeCount: number; mappedIds: string[] }> {
    this.activeMode = 'xiangyang';
    this.demoRoot.visible = false;
    this.xiangyangRoot.visible = true;
    this.transformControls.detach();
    this.refreshSelectionHelper();

    if (!this.xiangyangLoaded) {
      const gltf = await this.loadGlb(glbUrl);
      this.xiangyangRoot.add(gltf.scene);
      this.xiangyangNodesByOsmId.clear();

      let count = 0;
      gltf.scene.traverse((node: THREE.Object3D) => {
        count++;
        const m = node.name.match(/(?:^|_)(\d{6,})(?:_|$)/);
        if (m) {
          const list = this.xiangyangNodesByOsmId.get(m[1]) || [];
          list.push(node);
          this.xiangyangNodesByOsmId.set(m[1], list);
        }
      });
      this.xiangyangLoaded = true;
      this.renderer.shadowMap.needsUpdate = true;
      this.camera.position.set(15, 110, 185);
      this.controls.target.set(-20, 4, 0);
      this.controls.update();
      this.markDirty();
      return { nodeCount: count, mappedIds: Array.from(this.xiangyangNodesByOsmId.keys()) };
    }
    this.markDirty();
    return { nodeCount: this.xiangyangRoot.children.length, mappedIds: Array.from(this.xiangyangNodesByOsmId.keys()) };
  }

  public focusXiangyangBuilding(osmId: string): { found: boolean; nodeName?: string } {
    const nodes = this.xiangyangNodesByOsmId.get(osmId);
    if (!nodes || nodes.length === 0) return { found: false };
    const node = nodes[0];
    const box = new THREE.Box3().setFromObject(node);
    if (box.isEmpty()) return { found: false };
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(24, size.length() * 0.9);
    this.controls.target.copy(center);
    this.camera.position.set(center.x + radius * 0.45, center.y + radius * 0.5, center.z + radius * 0.9);
    this.controls.update();

    if (this.selectionHelper) {
      this.scene.remove(this.selectionHelper);
      this.selectionHelper.dispose();
    }
    box.expandByScalar(0.5);
    this.selectionHelper = new THREE.Box3Helper(box, new THREE.Color(0xf59e0b));
    this.scene.add(this.selectionHelper);
    this.markDirty();
    return { found: true, nodeName: node.name };
  }

  private handlePick(clientX: number, clientY: number) {
    const rect = this.canvas.getBoundingClientRect();
    const mouse = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(mouse, this.camera);

    if (this.activeMode === 'xiangyang') {
      const hits = this.raycaster.intersectObjects(this.xiangyangRoot.children, true);
      for (const hit of hits) {
        let cur: THREE.Object3D | null = hit.object;
        while (cur) {
          const m = cur.name.match(/(?:^|_)(\d{6,})(?:_|$)/);
          if (m) {
            this.focusXiangyangBuilding(m[1]);
            this.callbacks.onSelectXiangyang(m[1], cur.name);
            return;
          }
          cur = cur.parent;
        }
      }
      return;
    }

    const buildingGroups = Array.from(this.objectGroups.values()).filter((g) => g.userData.kind === 'building');
    const hits = this.raycaster.intersectObjects(buildingGroups, true);
    for (const hit of hits) {
      let cur: THREE.Object3D | null = hit.object;
      while (cur) {
        if (cur.userData?.objectId) {
          const oid = String(cur.userData.objectId);
          this.setSelectedObject(oid);
          this.callbacks.onSelectObject(oid);
          return;
        }
        cur = cur.parent;
      }
    }
  }

  public projectObjectScreenPoint(
    objectId: string,
    anchor: 'center' | 'gizmo_x' = 'center'
  ): { x: number; y: number } | null {
    const grp = this.objectGroups.get(objectId);
    if (!grp) return null;
    const pt = new THREE.Vector3();
    if (anchor === 'gizmo_x') {
      const dist = this.camera.position.distanceTo(grp.position);
      pt.copy(grp.position).add(new THREE.Vector3(dist * 0.08, 0, 0));
    } else {
      const box = new THREE.Box3().setFromObject(grp);
      if (box.isEmpty()) return null;
      box.getCenter(pt);
    }
    pt.project(this.camera);
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: rect.left + ((pt.x + 1) / 2) * rect.width,
      y: rect.top + ((-pt.y + 1) / 2) * rect.height,
    };
  }

  public captureFullFrame(): string {
    this.renderer.render(this.scene, this.camera);
    return this.canvas.toDataURL('image/png');
  }

  public captureCroppedForTarget(objectId: string): {
    cropDataUrl: string;
    minimapDataUrl: string;
    cropRect: { x: number; y: number; w: number; h: number };
    outOfFrame: boolean;
  } {
    this.renderer.render(this.scene, this.camera);
    const cw = this.canvas.width;
    const ch = this.canvas.height;

    // Small 256x144 overview minimap
    const mini = document.createElement('canvas');
    mini.width = 256;
    mini.height = 144;
    const mctx = mini.getContext('2d')!;
    mctx.drawImage(this.canvas, 0, 0, cw, ch, 0, 0, 256, 144);

    const grp = this.objectGroups.get(objectId);
    if (!grp) {
      return {
        cropDataUrl: this.canvas.toDataURL('image/png'),
        minimapDataUrl: mini.toDataURL('image/png'),
        cropRect: { x: 0, y: 0, w: cw, h: ch },
        outOfFrame: true,
      };
    }

    const box = new THREE.Box3().setFromObject(grp);
    const corners = [
      new THREE.Vector3(box.min.x, box.min.y, box.min.z),
      new THREE.Vector3(box.min.x, box.min.y, box.max.z),
      new THREE.Vector3(box.min.x, box.max.y, box.min.z),
      new THREE.Vector3(box.min.x, box.max.y, box.max.z),
      new THREE.Vector3(box.max.x, box.min.y, box.min.z),
      new THREE.Vector3(box.max.x, box.min.y, box.max.z),
      new THREE.Vector3(box.max.x, box.max.y, box.min.z),
      new THREE.Vector3(box.max.x, box.max.y, box.max.z),
    ];

    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (const c of corners) {
      c.project(this.camera);
      const sx = ((c.x + 1) / 2) * cw;
      const sy = ((-c.y + 1) / 2) * ch;
      minX = Math.min(minX, sx);
      maxX = Math.max(maxX, sx);
      minY = Math.min(minY, sy);
      maxY = Math.max(maxY, sy);
    }

    const outOfFrame = maxX < 0 || minX > cw || maxY < 0 || minY > ch;
    const padX = Math.max(24, (maxX - minX) * 0.18);
    const padY = Math.max(24, (maxY - minY) * 0.18);
    const rx = Math.max(0, Math.floor(minX - padX));
    const ry = Math.max(0, Math.floor(minY - padY));
    const rw = Math.max(64, Math.min(cw - rx, Math.ceil(maxX - minX + padX * 2)));
    const rh = Math.max(64, Math.min(ch - ry, Math.ceil(maxY - minY + padY * 2)));

    // Draw highlight rect on minimap
    mctx.strokeStyle = '#38bdf8';
    mctx.lineWidth = 2;
    mctx.strokeRect((rx / cw) * 256, (ry / ch) * 144, (rw / cw) * 256, (rh / ch) * 144);

    // Output capped to 512x320 for token-saving visual payload
    const scale = Math.min(1, 512 / rw, 320 / rh);
    const outW = Math.max(64, Math.round(rw * scale));
    const outH = Math.max(64, Math.round(rh * scale));
    const crop = document.createElement('canvas');
    crop.width = outW;
    crop.height = outH;
    const cctx = crop.getContext('2d')!;
    cctx.drawImage(this.canvas, rx, ry, rw, rh, 0, 0, outW, outH);

    return {
      cropDataUrl: crop.toDataURL('image/png'),
      minimapDataUrl: mini.toDataURL('image/png'),
      cropRect: { x: rx, y: ry, w: rw, h: rh },
      outOfFrame,
    };
  }

  public waitNextFrame(): Promise<void> {
    this.markDirty();
    return new Promise((resolve) => {
      this.nextFrameResolvers.push(resolve);
    });
  }

  private updateCameraMovement(dt: number) {
    if (this.mode === 'orbit') {
      // OrbitControls emits 'change' -> markDirty() whenever user drags/zooms or damping is active; idle = 0 renders!
      this.controls.update();
      return;
    }
    const speed = (this.keys.has('shift') ? 22 : 11) * dt;
    const forward = new THREE.Vector3();
    this.camera.getWorldDirection(forward);
    if (this.mode === 'fps') {
      forward.y = 0;
      forward.normalize();
    }
    const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();
    const move = new THREE.Vector3();
    if (this.keys.has('w')) move.addScaledVector(forward, speed);
    if (this.keys.has('s')) move.addScaledVector(forward, -speed);
    if (this.keys.has('d')) move.addScaledVector(right, speed);
    if (this.keys.has('a')) move.addScaledVector(right, -speed);
    if (this.mode === 'fly') {
      if (this.keys.has('e')) move.y += speed;
      if (this.keys.has('q')) move.y -= speed;
    }
    if (move.lengthSq() > 0) {
      const candidate = this.camera.position.clone().add(move);
      if (this.mode === 'fps') {
        candidate.y = 1.68;
        let blocked = false;
        for (const box of this.buildingBoxes.values()) {
          const expanded = box.clone().expandByScalar(0.5);
          if (expanded.containsPoint(candidate)) {
            blocked = true;
            break;
          }
        }
        if (!blocked) {
          this.camera.position.copy(candidate);
          this.markDirty();
        }
      } else {
        this.camera.position.copy(candidate);
        this.markDirty();
      }
    }
  }

  private loop = () => {
    this.rafId = requestAnimationFrame(this.loop);
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrameTs) / 1000);
    this.lastFrameTs = now;

    this.updateCameraMovement(dt);

    // On-demand rendering: only render WebGL when scene/camera actually changed!
    if (this.dirty) {
      this.dirty = false;
      if (this.resizePending) {
        this.resizePending = false;
        this.camera.aspect = this.lastWidth / this.lastHeight;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(this.lastWidth, this.lastHeight, false);
      }
      this.renderer.render(this.scene, this.camera);
      this.renderedFrames++;
      this.fpsFrames++;

      if (this.nextFrameResolvers.length > 0) {
        const resolvers = this.nextFrameResolvers.splice(0, this.nextFrameResolvers.length);
        for (const r of resolvers) r();
      }
    }

    if (now - this.fpsLastTs >= 600) {
      const fps = Math.round((this.fpsFrames * 1000) / (now - this.fpsLastTs));
      this.callbacks.onFpsUpdate(fps);
      this.fpsFrames = 0;
      this.fpsLastTs = now;
    }
  };

  public destroy() {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    cancelAnimationFrame(this.rafId);
    this.renderer.dispose();
  }
}
