export interface WallDef {
  id: string;
  side: 'north' | 'south' | 'east' | 'west';
}

export interface BuildingState {
  id: string;
  name: string;
  position: [number, number, number];
  size: [number, number, number];
  floors: number;
  walls: WallDef[];
  windows: Record<string, number>;
  corridors: Record<string, 'open' | 'closed'>;
  entry?: { wall: string; offsetFromMidpoint: number };
  entryWorldEnu?: [number, number, number] | null;
  bboxEnu?: { min: [number, number, number]; max: [number, number, number] };
}

export interface SceneObject {
  id: string;
  kind: 'site_layer' | 'building';
  name: string;
  provenance: string;
  built: boolean;
  state: any;
  assetKey: string | null;
  assetMeta: any;
  version: number;
  updatedAt: number;
}

export interface FactRecord {
  id: string;
  objectId: string | null;
  field: string;
  value: any;
  status: 'confirmed' | 'observed' | 'estimated' | 'unresolved' | 'failed_attempt' | 'stale' | 'unlocked';
  source: string;
  evidence: any;
  revision: number;
  locked: boolean;
  updatedAt: number;
}

export interface ChangeRecord {
  id: string;
  revision: number;
  objectId: string;
  op: string;
  params: any;
  before: any;
  after: any;
  fieldDeps: string[];
  assetBefore: string | null;
  assetAfter: string | null;
  undoneByChangeId: string | null;
  createdAt: number;
}

export interface RevisionRecord {
  revision: number;
  runId: string | null;
  taskId: string | null;
  commandId: string | null;
  summary: string;
  source: string;
  reason: string;
  createdAt: number;
  changes: ChangeRecord[];
}

export interface TaskRecord {
  id: string;
  runId: string;
  seq: number;
  title: string;
  targetId: string | null;
  op: any;
  status: 'queued' | 'running' | 'committed' | 'failed' | 'cancelled' | 'superseded' | 'interrupted';
  startedAt: number | null;
  finishedAt: number | null;
  durationMs: number | null;
  error: any;
  artifact: any;
}

export interface RunRecord {
  id: string;
  mode: string;
  status: string;
  paused: boolean;
  interventionGen: number;
  commandText: string | null;
  plan: any[];
}

export interface ModelConfig {
  configured: boolean;
  status?: string;
  provider: string;
  model: string | null;
  endpoint?: string;
  visionSupported?: boolean;
  syntheticTextOnly?: boolean;
  maxOutputTokens?: number;
  timeoutSec?: number;
  defaultMode: 'replay' | 'real' | 'auto';
  maxCallsPerRun: number;
  reason: string | null;
}

export interface RunStageInfo {
  stage: string;
  label: string;
  detail: string | null;
  updatedAt: number;
}

export interface UsageSummary {
  requestCount: number;
  hasRealMetrics: boolean;
  realInputTokens: number | null;
  realOutputTokens: number | null;
  realCachedTokens: number | null;
  realImageTokens: number | null;
  realTotalTokens: number | null;
  modelWaitMsTotal?: number | null;
  proxyPromptBytesTotal: number;
}

export interface StateSnapshot {
  project: {
    id: string;
    name: string;
    provenance: string;
    site: any;
  };
  headRevision: number;
  lastSeq: number;
  objects: SceneObject[];
  facts: FactRecord[];
  revisions: RevisionRecord[];
  activeRun: RunRecord | null;
  runStage?: RunStageInfo | null;
  activeRunUsage?: UsageSummary | null;
  tasks: TaskRecord[];
  lastObservation: any;
  modelConfig: ModelConfig;
  blenderAvailable: boolean;
  lastSentContext: any;
  usageSummary: UsageSummary;
}

export interface ServerEvent {
  seq: number;
  projectId: string;
  runId: string | null;
  taskId: string | null;
  kind: string;
  revision: number | null;
  payload: any;
  createdAt: number;
}

export interface XiangyangBuilding {
  id: string;
  name: string;
  altName: string;
  nameEn: string;
  levels: number | null;
  buildingType: string;
  center: [number, number] | null;
  area: number | null;
  matchStatus: 'mapped' | 'unmapped' | 'ambiguous';
  glbNodes: string[];
  readOnly: boolean;
  notes: string;
}

export interface XiangyangIndex {
  available: boolean;
  readOnly?: boolean;
  reason?: string;
  commit?: string;
  glbUrl?: string;
  totalCampusBuildings?: number;
  mappedCount?: number;
  unmappedCount?: number;
  ambiguousCount?: number;
  totalGlbNodes?: number;
  buildings?: XiangyangBuilding[];
  teleports?: any[];
}
