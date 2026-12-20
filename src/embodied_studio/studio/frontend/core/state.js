// Shared browser state. Task budgets and execution remain owned by the server.
export const connectionState = {
  connectionPoll: null,
  connectionDialogRole: 'scene',
  connectionDialogGeneration: 0,
};

export const environmentState = {
  environmentData: null,
  environmentDraft: null,
  environmentStep: 0,
  environmentReport: null,
  environmentBusy: false,
  environmentGeneration: 0,
};

export const policyState = {
  policyOptions: {task: null, strategies: []},
  policyChoices: new Map(),
  // "reading" while the selected task's policies are read, "unavailable" when they could not be.
  policyList: "",
  policyGeneration: 0,
  policyCheckGeneration: 0,
  policyCheck: null,
  pendingServiceStrategy: "",
  policyServiceDirectory: null,
};

export const projectState = {
  deletionTarget: null,
  deletionPreview: null,
  deletionBusy: false,
};

export const reviewOptionsState = {
  // /api/authoring/review-options: the defaults and limits the server enforces.
  options: null,
  qualityForm: {key: ""},
  refinementForm: {key: "", inherited: null},
};

export const resultStateStore = {
  resultReport: null,
  resultEpisode: null,
  resultRenderKey: "",
  resultPending: null,
};

export const sceneState = {
  sceneEditor: { key: "", job: null, objects: [] },
  mediaKey: "",
  sceneView: "scene",
};

export const workspaceState = {
  options: { profiles: [], catalog: [], model_families: [], providers: [], routes: [], motion_backends: [] },
  project: localStorage.getItem("studio-project"),
  selected: localStorage.getItem("studio-job"),
  jobs: [],
  draftProject: null,
  projectRefreshGeneration: 0,
  projectLoadGeneration: 0,
  projectLoading: false,
  projectLoadError: null,
};

export const runState = {
  jobsKey: "",
  eventsKey: "",
  runRefreshGeneration: 0,
  runPollBusy: false,
  modelJob: null,
};

export const authoringState = {
  packageSubmitting: false,
  decisionSubmitting: null,
};

export const evaluationState = {
  evaluationSubmitting: false,
  uploadingRuntime: false,
};

export const liveState = {
  liveBusy: false,
  liveSequence: "",
  liveJob: "",
  liveGeneration: 0,
};

export const modelState = {
  modelCatalog: [],
  catalogRequest: 0,
  vlmReady: false,
  sceneModels: [],
  sceneReady: false,
  sceneCatalogRequest: 0,
};

export const lifecycleStore = {
  lifecycleState: null,
  lifecycleProject: null,
  taskHistoryListKey: "",
};

export const importState = {
  importBusy: false,
  importPaused: false,
  bundleImportResult: null,
  importActionBusy: false,
};

export const taskStateStore = {
  taskReview: null,
  taskState: { candidates: [], reviews: [] },
  taskStateProject: null,
  openedTaskReview: "",
  taskHistoryReview: "",
  taskReviewRequest: 0,
  taskSettingsRequest: 0,
  taskReviewLoading: false,
};

export const uiState = {
  uiLanguage: localStorage.getItem("studio-language") === "zh" ? "zh" : "en",
  workflowStage: ["build","task","evaluate","results"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "build",
  workflowProjects: [],
  workflowProject: null,
  staticText: [],
  staticAttributes: [],
  intakeHasRun: false,
};

export const playbackState = {
  recordingKey: "",
  recordingJob: null,
};
