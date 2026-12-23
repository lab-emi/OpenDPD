import { WEB_MODE } from '@/api/client'
import { WebComputeBudget } from '@/components/WebComputeBudget'
import Accordion from '@mui/material/Accordion'
import AccordionDetails from '@mui/material/AccordionDetails'
import AccordionSummary from '@mui/material/AccordionSummary'
import ExpandMoreIcon from '@mui/icons-material/ExpandMore'
import Box from '@mui/material/Box'
import Chip from '@mui/material/Chip'
import ArrowForwardIcon from '@mui/icons-material/ArrowForward'
import ArrowBackIcon from '@mui/icons-material/ArrowBack'
import Alert from '@mui/material/Alert'
import AlertTitle from '@mui/material/AlertTitle'
import Button from '@mui/material/Button'
import Grid from '@mui/material/Grid'
import MenuItem from '@mui/material/MenuItem'
import Paper from '@mui/material/Paper'
import Stack from '@mui/material/Stack'
import TextField from '@mui/material/TextField'
import Typography from '@mui/material/Typography'
import Tabs from '@mui/material/Tabs'
import Tab from '@mui/material/Tab'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link as RouterLink, useLocation, useNavigate, useSearchParams } from 'react-router'
import { versionNames } from '@/api/datasets'
import { deviceOptions, deviceSpec, executionDevice, recommendedDevice } from '@/api/devices'
import { useCapabilities, useDatasets, useMetricProfiles, useModels, useRecipes, useRunConfig, useRuns, useSubmitRun, validateConfig } from '@/api/hooks'
import { offeredProfiles, profileLabel } from '@/api/profiles'
import type { ConfigIssue, ExperimentConfigInput, ModelInfo, RecipeInfo, ValidationReport } from '@/api/types'
import { datasetLabel, message, phaseLabel, t, type MessageKey } from '@/i18n'
import { DatasetName } from '@/components/DatasetName'
import { WorkflowSteps } from '@/components/WorkflowSteps'
import { ExperimentTasks, isExperimentTask, taskGroup, taskLabel, type ExperimentTask } from '@/components/ExperimentTasks'
import { TestingSampleSummary } from '@/components/TestingSampleSummary'
import { JsonConfigDialog, importableConfig } from '@/components/JsonConfigDialog'
import { ErrorState, LoadingState } from '@/components/StateBlock'
import { useStudioWorkflow } from '@/workflow/StudioWorkflow'
import { BackbonePicker, type BackboneEntry } from '@/components/BackbonePicker'

interface FormState {
  recipeId: string
  datasetId: string
  dataVersion: string
  paRunId: string
  device: string
  seed: string
  name: string
  epochs: string
  batchSize: string
  learningRate: string
  frameLength: string
  frameStride: string
  params: Record<string, string>
  profileId: string
  sourceRunId: string
  variantKey: string
  numThreads: string
  chunkSamples: string
  optimizer: string
  loss: string
  previewMode: string
  previewBatches: string
}

function num(s: string, fallback: number): number {
  const v = Number(s)
  return s.trim() === '' || !Number.isFinite(v) ? fallback : v
}

type ParamSpec = ModelInfo['params'][number]

function uploadedName(model?: ExperimentConfigInput['model']): string | undefined {
  if (model?.key !== 'user_template' || typeof model.parameters?.definition !== 'string') return
  try {
    const value = JSON.parse(model.parameters.definition) as { name?: unknown }
    return typeof value.name === 'string' && value.name.length <= 64 ? value.name : undefined
  } catch { return }
}

/** Coerces a text edit by the registry's declared type; empty or unparsable edits keep the recipe value. */
function coerceParam(spec: ParamSpec, raw: string): number | boolean | string | undefined {
  const s = raw.trim()
  if (s === '') return undefined
  if (spec.type === 'bool') return s === 'true'
  if (spec.type === 'str') return s
  const v = Number(s)
  // Preserve fractional edits so the server can reject invalid integer parameters.
  return Number.isFinite(v) ? v : undefined
}

/** An existing configuration that the form starts from: a stored run (`?from=<run>`) or an imported file. */
interface Loaded { config: ExperimentConfigInput; source: string }

const EMPTY: FormState = { recipeId: '', datasetId: '', dataVersion: '', paRunId: '', device: '', seed: '', name: '', epochs: '', batchSize: '', learningRate: '', frameLength: '', frameStride: '', params: {}, profileId: '', sourceRunId: '', variantKey: '', numThreads: '', chunkSamples: '', optimizer: '', loss: '', previewMode: 'epoch', previewBatches: '' }

function formOf(config: ExperimentConfigInput): FormState {
  const text = (value: unknown) => value === null || value === undefined ? '' : String(value)
  const { training, execution, evaluation } = config, preview = text(execution?.preview_every_batches)
  const source = config.task === 'evaluate_pa' ? config.pa_reference : config.task === 'run_dpd' ? config.dpd_reference : null
  return {
    ...EMPTY, datasetId: config.dataset.id, dataVersion: text(config.dataset.preprocessing_version), paRunId: config.task === 'evaluate_pa' ? '' : text(config.pa_reference?.run_id),
    device: deviceSpec(execution), numThreads: text(execution?.num_threads), previewMode: preview ? 'batch' : 'epoch', previewBatches: preview,
    name: text(config.name), profileId: text(evaluation?.profile_id), chunkSamples: text(evaluation?.chunk_samples), sourceRunId: text(source?.run_id), variantKey: source ? config.model.key : '',
    seed: text(training?.seed), epochs: text(training?.epochs), batchSize: text(training?.batch_size), learningRate: text(training?.learning_rate), frameLength: text(training?.frame_length),
    frameStride: text(training?.frame_stride), optimizer: text(training?.optimizer), loss: text(training?.loss),
    params: Object.fromEntries(Object.entries(config.model.parameters ?? {}).map(([name, value]) => [name, String(value)])),
  }
}

/** Whether the form has the fields that decide this run. A measured evaluation, a transfer to another dataset or an unknown model stays JSON. */
function fitsForm(config: ExperimentConfigInput, models: ModelInfo[], recipes: RecipeInfo[]): boolean {
  if (!isExperimentTask(config.task) || !models.some((m) => m.key === config.model.key)) return false
  if (config.task === 'evaluate_pa') return !!config.pa_reference
  if (config.task === 'run_dpd') return !!config.dpd_reference && !config.dpd_reference.transfer
  return recipes.some((r) => r.task === config.task)
}

/** Builds the ExperimentConfig sent to validate/submit: recipe defaults + user edits. Settings of `base` that have no field are passed on. */
function buildConfig(recipe: RecipeInfo, f: FormState, specs: ParamSpec[], base: ExperimentConfigInput | null): ExperimentConfigInput {
  const { device: kind, device_index: index, num_threads: _threads, preview_every_batches: _preview, ...execution } = base?.execution ?? {}
  // A stored configuration names device_index for every device; an unchanged device must not look like an edit.
  const device = kind && index !== undefined && deviceSpec(base?.execution) === f.device ? { device: kind, device_index: index } : executionDevice(f.device)
  const training = {
    ...recipe.training,
    epochs: num(f.epochs, recipe.training.epochs),
    batch_size: num(f.batchSize, recipe.training.batch_size),
    learning_rate: num(f.learningRate, recipe.training.learning_rate),
    frame_length: num(f.frameLength, recipe.training.frame_length),
    frame_stride: num(f.frameStride, recipe.training.frame_stride),
    seed: num(f.seed, recipe.training.seed),
    optimizer: (f.optimizer || recipe.training.optimizer) as RecipeInfo['training']['optimizer'],
    loss: (f.loss || recipe.training.loss) as RecipeInfo['training']['loss'],
  }
  const parameters = { ...recipe.model.parameters }
  for (const spec of specs) {
    const v = coerceParam(spec, f.params[spec.name] ?? '')
    if (v !== undefined) parameters[spec.name] = v
  }
  const config: ExperimentConfigInput = {
    ...base,
    task: recipe.task,
    recipe_id: base ? base.recipe_id ?? null : recipe.recipe_id,
    name: f.name.trim() || (uploadedName(recipe.model) ? `${uploadedName(recipe.model)} · ${recipe.task === 'train_pa' ? 'PA' : 'DPD'}` : null),
    dataset: { ...(base?.dataset.id === f.datasetId ? base.dataset : {}), id: f.datasetId, ...(f.dataVersion ? { preprocessing_version: f.dataVersion } : {}) },
    model: { key: recipe.model.key, parameters },
    training,
    execution: { ...execution, ...device, ...(f.numThreads.trim() ? { num_threads: num(f.numThreads, 0) } : {}),
      preview_every_batches: f.previewMode === 'batch' ? num(f.previewBatches, 100) : null },
  }
  if (recipe.task === 'train_dpd' && f.paRunId && f.paRunId !== base?.pa_reference?.run_id) config.pa_reference = { run_id: f.paRunId }
  if (f.profileId && f.profileId !== base?.evaluation?.profile_id) config.evaluation = { profile_id: f.profileId }
  return config
}

const FIELD_MAP: Record<string, keyof FormState> = {
  'training.epochs': 'epochs',
  'training.batch_size': 'batchSize',
  'training.learning_rate': 'learningRate',
  'training.frame_length': 'frameLength',
  'training.frame_stride': 'frameStride',
  'training.seed': 'seed',
  'dataset.id': 'datasetId',
  'dataset.preprocessing_version': 'dataVersion',
  'pa_reference': 'paRunId',
  'pa_reference.run_id': 'paRunId',
  'execution.device': 'device',
  'execution.device_index': 'device',
  'model.key': 'recipeId',
  'evaluation.profile_id': 'profileId',
  'execution.num_threads': 'numThreads',
  'evaluation.chunk_samples': 'chunkSamples',
  'training.optimizer': 'optimizer',
  'training.loss': 'loss',
  'execution.preview_every_batches': 'previewBatches',
}

const FIELD_LABEL: Partial<Record<keyof FormState, MessageKey>> = {
  epochs: 'form.epochs', batchSize: 'form.batchSize', learningRate: 'form.learningRate', frameLength: 'form.frameLength', frameStride: 'form.frameStride',
  seed: 'form.seed', datasetId: 'form.dataset', dataVersion: 'form.dataVersion', paRunId: 'form.paRun', device: 'form.device', recipeId: 'tasks.model',
  profileId: 'form.profile', numThreads: 'tasks.threads', chunkSamples: 'testing.chunk', optimizer: 'tasks.optimizer', loss: 'tasks.loss', previewBatches: 'form.preview.batches',
}
/** The label of the setting in the form; a field that the form does not show keeps its configuration path. */
function IssueField({ field }: { field: string }) {
  const label = FIELD_LABEL[FIELD_MAP[field]!] ?? (field.startsWith('dpd_reference') ? 'testing.model' : null)
  const parameter = /^model\.parameters\.(.+)$/.exec(field)?.[1]
  return label || parameter ? <strong title={field}>{label ? t(label) : parameterLabel(parameter!)}</strong> : <code>{field}</code>
}
const PARAMETER_LABEL: Record<string, MessageKey> = {
  hidden_size: 'param.hidden_size', num_layers: 'param.num_layers', thx: 'param.thx', thh: 'param.thh', num_dvr_units: 'param.num_dvr_units', rcond: 'param.rcond',
  iterations: 'param.iterations', learning_gain: 'param.learning_gain', target_nmse_db: 'param.target_nmse_db', peak_factor: 'param.peak_factor',
  backtracking_steps: 'param.backtracking_steps', min_improvement_db: 'param.min_improvement_db', fit_samples: 'param.fit_samples',
}
/** The identifier stays visible, because configurations and the command line use it; symbols such as K and Q are their own name. */
const parameterLabel = (name: string) => PARAMETER_LABEL[name] ? `${t(PARAMETER_LABEL[name])} (${name})` : name

export function NewExperimentPage() {
  const [params] = useSearchParams()
  const { state, key } = useLocation()
  const fromRunId = params.get('from') ?? ''
  const run = useRunConfig(fromRunId, fromRunId !== '')
  if (fromRunId && run.isPending) return <LoadingState />
  if (fromRunId && run.isError) return <ErrorState error={run.error} onRetry={() => void run.refetch()} />
  const file = (state as { loaded?: Loaded } | null)?.loaded
  const loaded = file ?? (run.data ? { config: importableConfig(run.data), source: run.data.name ? `${run.data.name} (${fromRunId})` : fromRunId } : null)
  const requested = loaded?.config.task ?? params.get('task')
  const task = isExperimentTask(requested) ? requested : 'train_pa'
  const ilc = task === 'train_dpd' && (loaded ? loaded.config.model.key === 'ilc_dpd' : params.get('method') === 'ilc')
  return <ExperimentForm key={`${task}:${ilc}:${file ? key : fromRunId}`} task={task} ilcRequested={ilc} loaded={loaded} />
}

function ExperimentForm({ task, ilcRequested, loaded }: { task: ExperimentTask; ilcRequested: boolean; loaded: Loaded | null }) {
  const navigate = useNavigate()
  const { selectDataset, selectPAReference, trackRun } = useStudioWorkflow()
  const recipes = useRecipes()
  const datasets = useDatasets()
  const models = useModels()
  const caps = useCapabilities()
  const metricProfiles = useMetricProfiles()
  const succeeded = useRuns('succeeded')
  const submit = useSubmitRun()
  const [params, setParams] = useSearchParams()
  const [importedFile, setImportedFile] = useState<Loaded | null>(null)
  const [jsonOpen, setJsonOpen] = useState(false)
  const [selectedBackbone, setSelectedBackbone] = useState<BackboneEntry | null>(null)
  const idempotencyKey = useRef(crypto.randomUUID())
  const [edits, setEdits] = useState<FormState>(() => loaded ? formOf(loaded.config) : EMPTY)
  // The report is stored with the config it validated, so "checking" is derived, not duplicated state.
  const [validated, setValidated] = useState<{ configJson: string; attempt: number; report: ValidationReport | null; error: unknown } | null>(null)
  const [validationAttempt, setValidationAttempt] = useState(0)
  const [step, setStep] = useState(0)
  const [confirmed, setConfirmed] = useState<Record<number, string>>({})

  const testing = task === 'evaluate_pa' || task === 'run_dpd'
  const taskRecipes = (recipes.data ?? []).filter((entry) => entry.task === task
    && (ilcRequested ? entry.model.key === 'ilc_dpd' : entry.model.key !== 'ilc_dpd'))
  const sourceRunId = edits.sourceRunId || params.get('modelRun') || ''
  const source = useRunConfig(sourceRunId, testing && !!sourceRunId)
  const sourceRuns = (succeeded.data ?? []).filter((run) => run.task === (task === 'evaluate_pa' ? 'train_pa' : 'train_dpd'))
  const sourceRun = sourceRuns.find((run) => run.run_id === sourceRunId)
  // The loaded configuration is the starting point until the user picks a recipe.
  const loadedHere = loaded && fitsForm(loaded.config, models.data ?? [], taskRecipes) ? loaded : null
  const base = loadedHere && !edits.recipeId ? loadedHere.config : null
  // Every training starting point comes from the shared service. Testing binds
  // the checkpoint's weights and training settings through that same service.
  const datasetId = edits.datasetId || params.get('dataset') || source.data?.dataset.id || sourceRun?.dataset_id || datasets.data?.[0]?.dataset_id || ''
  const dataset = datasets.data?.find((d) => d.dataset_id === datasetId)
  const versions = dataset ? versionNames(dataset) : ['raw-v1']
  // '' means "server default (raw-v1)"; a version that no longer exists for the chosen dataset falls back too.
  const requestedVersion = edits.dataVersion || (datasetId === params.get('dataset') ? params.get('version') : '') || (testing && source.data?.dataset.id === datasetId ? source.data.dataset.preprocessing_version : '') || ''
  // Capability discovery is asynchronous. Derive the initial device until the
  // user chooses one; later refetches must never overwrite that explicit choice.
  const devices = deviceOptions(caps.data?.devices ?? [{ device: 'cpu', detected: true, count: 1, tested_models: [], instances: [] }])
  const paRunId = edits.paRunId || params.get('paRun') || ''
  // Full training can take hours on a CPU, so without CUDA the quick trial of the same model comes first; the user can choose either. A DPD run must
  // have the frame length of its PA run, so a PA model from full training keeps full training here.
  const paTraining = useRunConfig(paRunId, task === 'train_dpd' && !!paRunId).data?.training
  const noCuda = !!caps.data && !devices.some(d => d.device === 'cuda' && d.detected)
  const quickOf = (entry?: RecipeInfo) => entry?.purpose === 'research' ? taskRecipes.find(r => r.purpose === 'smoke' && r.model.key === entry.model.key) : undefined
  const startWith = (entry?: RecipeInfo) => {
    const quick = noCuda ? quickOf(entry) : undefined
    return quick && (!paTraining || paTraining.frame_length === quick.training.frame_length) ? quick : entry
  }
  const form: FormState = { ...edits, paRunId, device: edits.device, recipeId: base ? '' : edits.recipeId || startWith(taskRecipes[0])?.recipe_id || '', datasetId,
    // A version that is gone from the loaded configuration is an error to show, not a reason to train on other data.
    dataVersion: versions.includes(requestedVersion) || (loadedHere && datasetId === loadedHere.config.dataset.id) ? requestedVersion : '' }
  const like = base && (taskRecipes.find((r) => r.recipe_id === base.recipe_id) ?? taskRecipes.find((r) => r.model.key === base.model.key) ?? taskRecipes[0])
  const baseRecipe: RecipeInfo | null = base ? (like ? { ...like, purpose: like.recipe_id === base.recipe_id ? like.purpose : 'research', model: { ...base.model, parameters: (base.model.parameters ?? {}) as RecipeInfo['model']['parameters'] }, training: { ...like.training, ...base.training } } : null)
    : taskRecipes.find((r) => r.recipe_id === form.recipeId) ?? null
  const recipe = baseRecipe?.model.key === 'user_template' && selectedBackbone ? { ...baseRecipe, model: selectedBackbone.model } : baseRecipe

  const paRuns = (succeeded.data ?? []).filter((r) => r.task === 'train_pa' && r.dataset_id === datasetId
    && models.data?.some(m => m.key === r.model_key && m.training_method === 'gradient'))
  const modelKey = testing ? (form.variantKey || source.data?.model.key) : recipe?.model.key
  const model = models.data?.find((m) => m.key === modelKey)
  const leastSquares = model?.training_method === 'least_squares'
  const polynomialPA = (task === 'train_pa' || task === 'evaluate_pa') && leastSquares
  const paModel = task === 'run_dpd' ? source.data?.pa_reference?.model?.key : paRuns.find(r => r.run_id === paRunId)?.model_key
  const recommended = recommendedDevice(devices, [modelKey, paModel])
  if (polynomialPA) form.device = 'cpu'
  else form.device ||= recommended
  const architectureRecipes = task === 'train_pa' ? taskRecipes.filter(r =>
    (models.data?.find(m => m.key === r.model.key)?.training_method === 'least_squares') === !!leastSquares) : taskRecipes
  const fullRecipe = taskRecipes.find(r => quickOf(r)?.recipe_id === recipe?.recipe_id)
  const streaming = model?.execution_semantics === 'streaming_stateful'
  const specs = model?.params.filter(spec => model.key !== 'user_template' || spec.name !== 'definition') ?? []
  // A configuration that the form cannot show, and one edited as JSON, runs exactly as written.
  const imported = importedFile ?? (loaded && !loadedHere ? loaded : null)
  const testConfig: ExperimentConfigInput | null = testing && source.data && sourceRunId && form.datasetId ? {
    task, name: form.name.trim() || null,
    dataset: { id: form.datasetId, ...(form.dataVersion ? { preprocessing_version: form.dataVersion } : {}) },
    model: { ...source.data.model, key: modelKey! },
    execution: { ...executionDevice(form.device), ...(form.numThreads.trim() ? { num_threads: num(form.numThreads, 0) } : {}) },
    evaluation: { ...(form.profileId ? { profile_id: form.profileId } : {}), ...(streaming && form.chunkSamples.trim() ? { chunk_samples: num(form.chunkSamples, 0) } : {}) },
    ...(task === 'evaluate_pa' ? { pa_reference: { run_id: sourceRunId } } : { dpd_reference: { run_id: sourceRunId }, ...(form.paRunId ? { pa_reference: { run_id: form.paRunId } } : {}) }),
  } : null
  const config = imported ? { ...imported.config, name: form.name.trim() || imported.config.name || null } : testing ? testConfig : recipe && form.datasetId ? buildConfig(recipe, form, specs, base) : null
  const displayTask = config?.task ?? task
  const displayTesting = displayTask === 'evaluate_pa' || displayTask === 'run_dpd'
  const displayGroup = taskGroup(displayTask)
  const displayLeastSquares = models.data?.some(m => m.key === config?.model.key && m.training_method === 'least_squares')
  const configJson = config ? JSON.stringify(config) : ''
  const workflowDataset = config?.dataset.id ?? dataset?.dataset_id
  const workflowVersion = config?.dataset.preprocessing_version ?? (form.dataVersion || 'raw-v1')
  const workflowPA = config?.pa_reference?.run_id
  useEffect(() => {
    if (workflowDataset && datasets.data?.some(d => d.dataset_id === workflowDataset)) {
      selectDataset(workflowDataset, workflowVersion)
      if (workflowPA) selectPAReference(workflowPA)
    }
  }, [workflowDataset, workflowVersion, workflowPA, datasets.data, selectDataset, selectPAReference])
  const currentValidation = validated?.configJson === configJson && validated.attempt === validationAttempt
  const report = currentValidation ? validated.report : null
  const validationError = currentValidation ? validated.error : null
  const checking = !!configJson && !currentValidation

  // Server-side validation, debounced; the server is the only source of rules.
  useEffect(() => {
    if (!configJson) return
    let active = true
    const timer = window.setTimeout(() => {
      validateConfig(JSON.parse(configJson))
        .then((r) => active && setValidated({ configJson, attempt: validationAttempt, report: r, error: null }))
        .catch((error: unknown) => active && setValidated({ configJson, attempt: validationAttempt, report: null, error }))
    }, 300)
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [configJson, validationAttempt])

  if (recipes.isPending || datasets.isPending || models.isPending) return <LoadingState />
  if (recipes.isError) return <ErrorState error={recipes.error} onRetry={() => void recipes.refetch()} />
  if (datasets.isError) return <ErrorState error={datasets.error} onRetry={() => void datasets.refetch()} />
  if (models.isError) return <ErrorState error={models.error} onRetry={() => void models.refetch()} />

  const issuesFor = (key: keyof FormState): ConfigIssue[] => (report?.errors ?? []).filter((e) => FIELD_MAP[e.field] === key)
  const errorText = (key: keyof FormState) => issuesFor(key).map((e) => (e.hint ? `${message(e.message)} (${message(e.hint)})` : message(e.message))).join(' ')
  // The service refuses a DPD run whose seed or frame length differs from its PA run, in the words of the configuration; the form says it in its own.
  const paValues: Partial<Record<keyof FormState, number>> | null = !imported && task === 'train_dpd' && paTraining?.frame_length !== undefined && report?.errors.some((e) => e.field === 'training')
    ? { ...(config?.pa_reference?.seed_policy === 'fixed_surrogate' ? {} : { seed: paTraining.seed ?? 0 }), frameLength: paTraining.frame_length } : null
  const paDiffers = (key: keyof FormState) => paValues?.[key] !== undefined && paValues[key] !== (key === 'seed' ? config?.training?.seed : config?.training?.frame_length)
  const paText = (key: keyof FormState) => paDiffers(key) ? t('form.paMatch.field', { value: paValues![key]! }) : ''
  // Until a PA model is chosen, the field asks for it; the missing reference is no error of the user yet.
  const needsPA = !imported && task === 'train_dpd' && !form.paRunId
  const errors = (report?.errors ?? []).filter((e) => !(paValues && e.field === 'training') && !(needsPA && e.field === 'config' && e.message.includes('requires pa_reference')))
  const paramIssues = (name: string) => (report?.errors ?? []).filter((e) => e.field === `model.parameters.${name}`)
  const set = (key: keyof FormState) => (e: { target: { value: string } }) => setEdits((f) => ({ ...f, [key]: e.target.value }))
  const setParam = (name: string) => (e: { target: { value: string } }) => setEdits((f) => ({ ...f, params: { ...f.params, [name]: e.target.value } }))
  const untested = model && !model.devices_tested.includes(executionDevice(form.device).device ?? 'cpu')
  const startOver = () => setParams({ task, ...(ilcRequested ? { method: 'ilc' } : {}), ...(dataset ? { dataset: datasetId } : {}) })
  const discardImport = () => {
    if (!importedFile) return startOver()
    setImportedFile(null)
    setConfirmed({}); setStep(0)
  }
  const editInForm = () => {
    const file: Loaded = { config: { ...importableConfig(report?.resolved ?? config), name: config?.name }, source: imported!.source }
    navigate('/experiments/new?' + new URLSearchParams({ task: file.config.task }), { state: { loaded: file } })
  }
  const selectStartingPoint = (entry: RecipeInfo) => setEdits((old) => ({ ...old, recipeId: entry.recipe_id, params: {}, epochs: '', batchSize: '', learningRate: '', frameLength: '', frameStride: '', seed: '', optimizer: '', loss: '', previewMode: 'epoch', previewBatches: '' }))
  const purposeLabel = (purpose: string) => t(purpose === 'smoke' ? 'tasks.quick' : purpose === 'research' ? 'tasks.full' : 'tasks.fit')
  const dataSignature = JSON.stringify(config && { dataset: config.dataset, recipe: config.recipe_id, task: config.task, model: testing && !imported ? source.data?.model.key : config.model.key, pa: config.pa_reference, dpd: config.dpd_reference })
  const signatures = [dataSignature, JSON.stringify(config && { dataSignature, training: config.training, model: config.model, execution: config.execution, evaluation: config.evaluation })]
  const dataErrors = (report?.errors ?? []).filter((e) => /^(dataset|pa_reference|dpd_reference|recipe_id|task|model\.key)(\.|$)/.test(e.field))
  const completed = [confirmed[0] === signatures[0] && !!report && dataErrors.length === 0 && !checking, confirmed[1] === signatures[1] && !!report?.ok && !checking]
  const canOpen = (next: number) => next === 0 || (next === 1 ? completed[0]! : completed.every(Boolean))
  const dataReady = !!imported || (!!form.datasetId && (testing ? !!source.data : task !== 'train_dpd' || !!form.paRunId))
  const canNext = dataReady && !!config && !!report && !checking && (step === 0 ? dataErrors.length === 0 : completed[0] && report.ok)
  const canSubmit = step === 2 && completed.every(Boolean) && !!config && !!report?.ok && !checking && !submit.isPending
  const next = () => { if (canNext) { setConfirmed((old) => ({ ...old, [step]: signatures[step]! })); setStep(step + 1) } }

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!config || !canSubmit) return
    submit.mutate({ config, name: form.name.trim() || undefined, idempotency_key: idempotencyKey.current }, { onSuccess: (run) => {
      trackRun(run, config.dataset.preprocessing_version ?? 'raw-v1', config.pa_reference?.run_id, config.dpd_reference?.run_id)
      navigate(`/runs/${encodeURIComponent(run.run_id)}`)
    } })
  }

  return (
    <Stack component="form" spacing={2} onSubmit={onSubmit} noValidate aria-labelledby="form-title" sx={{ maxWidth: 1120, mx: 'auto' }}>
      <Stack direction="row" sx={{ alignItems: 'center', justifyContent: 'space-between', gap: 1, flexWrap: 'wrap' }}>
        <Typography variant="h1" id="form-title">{t(`modelWorkflow.${displayGroup}`)}</Typography>
        <Button variant="outlined" size="small" onClick={() => setJsonOpen(true)} disabled={submit.isPending}>{t('json.open')}</Button>
      </Stack>
      {params.get('matlink') && datasetId === params.get('dataset') && <Alert severity="success" action={<Button component={RouterLink} to="/matlink">{t('matlink.back')}</Button>}>
        <Typography variant="body2">{t('matlink.experimentReady')}</Typography>
        {params.get('matlab_variable') && <Typography variant="body2" sx={{ mt: .5 }}>{t('matlink.savedAs', { variable: params.get('matlab_variable')! })} · <code>{params.get('matlab_variable')}.captures(1).x</code> / <code>.y</code></Typography>}
        {dataset && <Typography variant="caption">Fs {Number(dataset.signal.sample_rate_hz) / 1e6} MS/s · BW {Number(dataset.signal.bandwidth_hz) / 1e6} MHz · nperseg {dataset.signal.nperseg} · {form.device}</Typography>}
        {(dataset?.captures?.length ?? 0) > 1 && <Typography variant="body2">{t('matlink.collectionReady', { n: dataset!.captures!.length })}</Typography>}
      </Alert>}
      <ExperimentTasks active={displayTask} dataset={workflowDataset} version={workflowVersion} compact />
      <Tabs value={ilcRequested ? 'ilc' : displayTesting ? 'test' : 'train'} aria-label={t('modelWorkflow.mode')}>
        {(['train', 'test'] as const).map((mode) => {
          const nextTask = displayGroup === 'pa' ? (mode === 'train' ? 'train_pa' : 'evaluate_pa') : (mode === 'train' ? 'train_dpd' : 'run_dpd')
          const query = new URLSearchParams({ task: nextTask })
          if (workflowDataset) query.set('dataset', workflowDataset)
          if (workflowVersion) query.set('version', workflowVersion)
          return <Tab key={mode} value={mode} label={t(`modelWorkflow.${mode}`)} component={RouterLink} to={`/experiments/new?${query}`} />
        })}
        {displayGroup === 'dpd' && <Tab value="ilc" label={t('ilc.title')} component={RouterLink}
          to={`/experiments/new?task=train_dpd&method=ilc&dataset=${encodeURIComponent(workflowDataset ?? '')}${workflowVersion ? `&version=${encodeURIComponent(workflowVersion)}` : ''}`} />}
      </Tabs>
      {displayGroup === 'pa' && <Typography variant="body2" color="text.secondary">
        {t('paMethod.ilcHelp')}{' '}
        <Button size="small" component={RouterLink} to={`/experiments/new?task=train_dpd&method=ilc&dataset=${encodeURIComponent(workflowDataset ?? '')}&version=${encodeURIComponent(workflowVersion)}`}>
          {t('ilc.title')}
        </Button>
      </Typography>}
      {(config?.task === 'evaluate_pa' || config?.task === 'run_dpd' || testing) && <TestingSampleSummary datasetId={config?.dataset.id ?? form.datasetId} version={config?.dataset.preprocessing_version ?? (form.dataVersion || 'raw-v1')} />}
      {WEB_MODE && <WebComputeBudget />}
      <WorkflowSteps active={step} labels={[t('workflow.data'), t(displayTesting ? 'workflow.testConfigure' : 'workflow.configure'), t('workflow.review')]} completed={completed} onChange={setStep} canOpen={canOpen} />
      <Stack sx={{ alignItems: 'center', flexWrap: 'wrap', gap: 1, '& .MuiButton-root': { flexShrink: 0 } }} direction="row">
        {step > 0 && <Button startIcon={<ArrowBackIcon />} onClick={() => setStep(step - 1)}>{t('workflow.back')}</Button>}
        {step < 2 && <Button variant="contained" endIcon={<ArrowForwardIcon />} onClick={next} disabled={!canNext}>{t('workflow.next')}</Button>}
        <Button endIcon={<ArrowForwardIcon />} type="submit" variant="contained" disabled={!canSubmit} sx={{ display: step === 2 ? 'inline-flex' : 'none' }}>
          {submit.isPending ? t('form.submitting') : t('form.submit')}
        </Button>
        <Button component={RouterLink} to="/experiments" variant="text">
          {t('form.cancel')}
        </Button>
        <Typography variant="body2" color="text.secondary" role="status">
          {checking ? t('form.validating') : report?.ok ? t('form.valid') : ''}
        </Typography>
      </Stack>
      {paValues && <Alert severity="error" data-testid="pa-values">
        <Typography variant="body2">{t('form.paMatch', { values: Object.entries(paValues).map(([key, value]) => `${t(FIELD_LABEL[key as keyof FormState]!)}: ${value}`).join(' · ') })}</Typography>
        <Button color="inherit" variant="outlined" size="small" sx={{ mt: 1 }} onClick={() => setEdits((old) => ({ ...old, ...Object.fromEntries(Object.entries(paValues).map(([key, value]) => [key, String(value)])) }))}>{t('form.paMatch.apply')}</Button>
      </Alert>}
      {modelKey === 'ilc_dpd' && <Alert severity="info"><Typography>{t('ilc.help')}</Typography><Typography variant="body2" sx={{ mt: 1 }}>{t('ilc.defaults')}</Typography></Alert>}
      {loadedHere && !imported && <Alert severity="info" action={<Button color="inherit" size="small" onClick={startOver}>{t('form.loaded.discard')}</Button>} data-testid="loaded-banner">{t('form.loaded', { source: loadedHere.source })}</Alert>}
      {recipe?.purpose === 'smoke' && !imported && <Alert severity="info">{noCuda && fullRecipe && !base ? t(recommended === 'mps' && form.device === 'mps' ? 'form.quickFirst.mps' : 'form.quickFirst', { full: fullRecipe.training.epochs, quick: recipe.training.epochs }) : t('form.smokeBanner')}</Alert>}
      {jsonOpen && <JsonConfigDialog config={config} onClose={() => setJsonOpen(false)} onApply={(edited, label) => { setImportedFile({ config: edited, source: label }); setJsonOpen(false); setStep(0); setConfirmed({}) }} />}
      {imported && (
        <Alert severity="info" action={<>
          {fitsForm(imported.config, models.data, recipes.data) && <Button color="inherit" size="small" onClick={editInForm}>{t('form.import.edit')}</Button>}
          <Button color="inherit" size="small" onClick={discardImport}>{t('form.import.discard')}</Button>
        </>} data-testid="imported-banner">
          {t('form.imported', { source: imported.source })}
          <Typography variant="body2" sx={{ mt: 1 }}>{taskLabel(config!.task)} · {config?.dataset.id} · {config?.model.key}</Typography>
        </Alert>
      )}
      <Paper role="tabpanel" id="workflow-panel-0" aria-labelledby="workflow-step-0" sx={{ p: 2.5, display: step === 0 && !imported ? 'block' : 'none' }}>
        <Grid container spacing={2}>
          {!imported && <>
          {testing && <Grid size={{ xs: 12 }}>
            <Typography color="text.secondary" sx={{ mb: 2 }}>{t(task === 'evaluate_pa' ? 'tasks.evaluate_pa.help' : 'tasks.run_dpd.help')}</Typography>
            <TextField select fullWidth required label={t('testing.model')} value={sourceRunId} onChange={(event) => {
              setEdits((old) => ({ ...old, sourceRunId: event.target.value, datasetId: '', dataVersion: '', variantKey: '', paRunId: '', chunkSamples: '' }))
              if (params.has('modelRun')) setParams({ task })
            }} helperText={sourceRuns.length ? t('testing.model.help') : t('testing.model.none')}>
              {sourceRuns.map((run) => <MenuItem key={run.run_id} value={run.run_id}>{run.name || run.run_id} · {run.model_key}</MenuItem>)}
              {sourceRunId && !sourceRun && <MenuItem value={sourceRunId}>{sourceRunId}</MenuItem>}
            </TextField>
            {succeeded.isError && <ErrorState error={succeeded.error} onRetry={() => void succeeded.refetch()} />}
            {sourceRunId && source.isPending && <LoadingState />}
            {sourceRunId && source.isError && <ErrorState error={source.error} onRetry={() => void source.refetch()} />}
            {!succeeded.isPending && sourceRuns.length === 0 && <Button component={RouterLink} to={`/experiments/new?task=${task === 'evaluate_pa' ? 'train_pa' : 'train_dpd'}`} sx={{ mt: 1 }}>{taskLabel(task === 'evaluate_pa' ? 'train_pa' : 'train_dpd')}</Button>}
          </Grid>}
          <Grid size={{ xs: 12, md: 6 }}>
            <TextField select fullWidth required label={t('form.dataset')} value={form.datasetId} onChange={set('datasetId')} error={issuesFor('datasetId').length > 0} helperText={errorText('datasetId') || (datasets.data.length === 0 ? t('form.dataset.none') : ' ')}>
              {datasets.data.filter((d) => task !== 'run_dpd' || !source.data || d.dataset_id === source.data.dataset.id).map((d) => (
                <MenuItem key={d.dataset_id} value={d.dataset_id}>
                  {datasetLabel(d)}
                </MenuItem>
              ))}
              {form.datasetId && !dataset && <MenuItem value={form.datasetId}>{form.datasetId}</MenuItem>}
            </TextField>
          </Grid>
          {!testing && <>
            {task === 'train_pa' && <Grid size={{ xs: 12, md: 6 }}>
              <TextField select fullWidth label={t('paMethod.label')} value={leastSquares ? 'polynomial' : 'neural'} onChange={event => {
                const polynomial = event.target.value === 'polynomial'
                const entry = taskRecipes.find(r => r.recipe_id === (polynomial ? 'pa-mp-studio-v1' : 'pa-tres_gru-research-v1'))
                  ?? taskRecipes.find(r => (models.data.find(m => m.key === r.model.key)?.training_method === 'least_squares') === polynomial)
                if (entry) { setSelectedBackbone(null); selectStartingPoint(startWith(entry)!) }
              }} helperText={t(leastSquares ? 'paMethod.polynomialHelp' : 'paMethod.neuralHelp')}>
                <MenuItem value="neural">{t('paMethod.neural')}</MenuItem>
                <MenuItem value="polynomial" disabled={!taskRecipes.some(r => models.data.find(m => m.key === r.model.key)?.training_method === 'least_squares')}>{t('paMethod.polynomial')}</MenuItem>
              </TextField>
            </Grid>}
            <Grid size={{ xs: 12, md: 6 }}>
              <TextField select fullWidth required label={t('tasks.model')} value={recipe?.model.key ?? ''} onChange={(event) => { if (event.target.value === 'user_template') return; const entry = taskRecipes.find((r) => r.model.key === event.target.value && r.purpose === recipe?.purpose) ?? taskRecipes.find((r) => r.model.key === event.target.value); if (entry) { setSelectedBackbone(null); selectStartingPoint(entry) } }} helperText={errorText('recipeId') || t('tasks.model.help')} error={issuesFor('recipeId').length > 0}>
                {[...new Set(architectureRecipes.filter(entry => entry.model.key !== 'user_template').map((entry) => entry.model.key))].map((key) => <MenuItem key={key} value={key}>{message(models.data.find((entry) => entry.key === key)?.display_name ?? key)}</MenuItem>)}
                {(selectedBackbone || recipe?.model.key === 'user_template') && <MenuItem value="user_template">{selectedBackbone?.name ?? uploadedName(recipe?.model) ?? 'user_template'}</MenuItem>}
              </TextField>
            </Grid>
            <Grid size={{ xs: 12, md: 6 }}>
              <TextField select fullWidth label={t('tasks.startingSettings')} value={form.recipeId} slotProps={loadedHere ? { select: { displayEmpty: true }, inputLabel: { shrink: true } } : undefined} onChange={(event) => { if (!event.target.value) { setSelectedBackbone(null); setEdits((old) => ({ ...formOf(loadedHere!.config), name: old.name })); return } const entry = taskRecipes.find((r) => r.recipe_id === event.target.value); if (entry) selectStartingPoint(entry) }} helperText={t('tasks.startingSettings.help')}>
                {loadedHere && <MenuItem value="">{t('form.loaded.settings', { source: loadedHere.source })}</MenuItem>}
                {taskRecipes.filter((entry) => entry.model.key === recipe?.model.key).map((entry) => <MenuItem key={entry.recipe_id} value={entry.recipe_id}>{leastSquares ? message(entry.title) : purposeLabel(entry.purpose)}</MenuItem>)}
              </TextField>
            </Grid>
            {polynomialPA && <Grid size={{ xs: 12 }}><Alert severity="info">{t('paMethod.fitHelp', { samples: recipe?.training.train_samples ?? t('paMethod.allSamples') })}</Alert></Grid>}
            {!leastSquares && models.data.some(m => m.key === 'user_template') && <Grid size={{ xs: 12 }}><BackbonePicker selected={selectedBackbone} onSelect={entry => {
              setSelectedBackbone(entry)
              const key = entry ? 'user_template' : 'tres_gru'
              const point = taskRecipes.find(r => r.model.key === key && r.purpose === (recipe?.purpose ?? 'research')) ?? taskRecipes.find(r => r.model.key === key)
              if (point) selectStartingPoint(point)
            }} /></Grid>}
          </>}
          {(versions.length > 1 || (form.dataVersion && !versions.includes(form.dataVersion))) && (
            <Grid size={{ xs: 12, md: 6 }}>
              <TextField select fullWidth label={t('form.dataVersion')} value={form.dataVersion || 'raw-v1'} onChange={(e) => setEdits((f) => ({ ...f, dataVersion: e.target.value }))} error={issuesFor('dataVersion').length > 0} helperText={errorText('dataVersion') || ' '}>
                {versions.map((v) => (
                  <MenuItem key={v} value={v}>
                    {v}
                  </MenuItem>
                ))}
                {form.dataVersion && !versions.includes(form.dataVersion) && <MenuItem value={form.dataVersion}>{form.dataVersion}</MenuItem>}
              </TextField>
            </Grid>
          )}
          {(task === 'train_dpd' || task === 'run_dpd') && (
            <Grid size={{ xs: 12, md: 6 }}>
              <TextField select fullWidth required={task === 'train_dpd'} label={t(task === 'run_dpd' ? 'testing.surrogate' : 'form.paRun')} value={form.paRunId} onChange={set('paRunId')} slotProps={task === 'run_dpd' ? { select: { displayEmpty: true }, inputLabel: { shrink: true } } : undefined} error={issuesFor('paRunId').length > 0} helperText={errorText('paRunId') || (task === 'run_dpd' ? t('testing.surrogate.help') : paRuns.length === 0 ? t('form.paRun.none') : t(needsPA ? 'form.paRun.choose' : 'form.paRun.help'))}>
                {task === 'run_dpd' && <MenuItem value="">{t('testing.trainingSurrogate')}</MenuItem>}
                {paRuns.map((r) => (
                  <MenuItem key={r.run_id} value={r.run_id}>
                    {r.name || r.run_id}
                  </MenuItem>
                ))}
                {form.paRunId && !paRuns.some((r) => r.run_id === form.paRunId) && <MenuItem value={form.paRunId}>{form.paRunId}</MenuItem>}
              </TextField>
              {task === 'train_dpd' && paRuns.length === 0 && <Button component={RouterLink} to={`/experiments/new?task=train_pa&dataset=${encodeURIComponent(form.datasetId)}`}>{taskLabel('train_pa')}</Button>}
            </Grid>
          )}
          </>}
        </Grid>
      </Paper>
      <Box role="tabpanel" id="workflow-panel-1" aria-labelledby="workflow-step-1" sx={{ display: step === 1 ? 'block' : 'none' }}>
      <Paper sx={{ p: 2.5, mb: 1.5 }}><Grid container spacing={2}>
          {!imported && <>
          <Grid size={{ xs: 12, md: testing || leastSquares ? 6 : 4 }}>
            <TextField select fullWidth label={t('form.device')} value={form.device} onChange={set('device')} disabled={polynomialPA} error={issuesFor('device').length > 0} helperText={errorText('device') || (polynomialPA ? t('paMethod.cpuHelp') : untested ? t('form.device.untested', { device: form.device }) : ' ')}>
              {devices.map((d) => (
                <MenuItem key={d.value} value={d.value} disabled={!d.detected}>
                  {d.label}
                  {d.name ? ` · ${d.name}` : ''}
                  {!d.detected ? ` (${t('settings.devices.notDetected')})` : ''}
                </MenuItem>
              ))}
              {!devices.some((d) => d.value === form.device) && <MenuItem value={form.device}>{form.device} ({t('settings.devices.notDetected')})</MenuItem>}
            </TextField>
          </Grid>
          {!testing && !leastSquares && <Grid size={{ xs: 6, md: 4 }}>
            <TextField fullWidth type="number" label={t('form.seed')} value={form.seed} onChange={set('seed')} placeholder={String(recipe?.training.seed ?? 0)} slotProps={{ inputLabel: { shrink: true } }} error={issuesFor('seed').length > 0 || paDiffers('seed')} helperText={errorText('seed') || paText('seed') || ' '} />
          </Grid>}
          </>}
          <Grid size={{ xs: 12, md: testing || leastSquares || imported ? 6 : 4 }}>
            <TextField fullWidth label={t('form.name')} value={form.name} onChange={set('name')} helperText=" " />
          </Grid>
      </Grid></Paper>
      {!imported && !testing && <Paper sx={{ p: 2.5 }}>
          <Typography variant="h2" sx={{ mb: 2 }}>{t(leastSquares ? 'tasks.fitParameters' : 'tasks.hyperparameters')}</Typography>
          <Grid container spacing={2}>
            {!leastSquares && (
              [
                ['epochs', 'form.epochs', recipe?.training.epochs],
                ['batchSize', 'form.batchSize', recipe?.training.batch_size],
                ['learningRate', 'form.learningRate', recipe?.training.learning_rate],
                ['frameLength', 'form.frameLength', recipe?.training.frame_length],
                ['frameStride', 'form.frameStride', recipe?.training.frame_stride],
              ] as const
            ).map(([key, label, placeholder]) => (
              <Grid key={key} size={{ xs: 6, md: 4 }}>
                <TextField fullWidth type="number" label={t(label)} value={form[key]} onChange={set(key)} placeholder={placeholder === undefined ? '' : String(placeholder)} error={issuesFor(key).length > 0 || paDiffers(key)} helperText={errorText(key) || paText(key) || ' '} slotProps={{ inputLabel: { shrink: true }, htmlInput: { step: key === 'learningRate' ? 'any' : 1 } }} />
              </Grid>
            ))}
            {!leastSquares && <>
              <Grid size={{ xs: 6, md: 4 }}><TextField select fullWidth label={t('tasks.optimizer')} value={form.optimizer || recipe?.training.optimizer || ''} onChange={set('optimizer')}>{(['adamw', 'adam', 'sgd', 'rmsprop'] as const).map((value) => <MenuItem key={value} value={value}>{value}</MenuItem>)}</TextField></Grid>
              <Grid size={{ xs: 6, md: 4 }}><TextField select fullWidth label={t('tasks.loss')} value={form.loss || recipe?.training.loss || ''} onChange={set('loss')}><MenuItem value="l2">L2</MenuItem><MenuItem value="l1">L1</MenuItem></TextField></Grid>
            </>}
            {specs.length > 0 && (
              <Grid size={{ xs: 12 }}>
                <Typography variant="h3" component="h3">
                  {t('form.params')}
                </Typography>
              </Grid>
            )}
            {specs.map((spec) => {
              const current = recipe?.model.parameters?.[spec.name] ?? spec.default
              const issues = paramIssues(spec.name)
              const help = issues.map((e) => (e.hint ? `${message(e.message)} (${message(e.hint)})` : message(e.message))).join(' ') || message(spec.description)
              return (
                <Grid key={spec.name} size={{ xs: 6, md: 4 }}>
                  {spec.type === 'bool' || spec.choices ? (
                    <TextField select fullWidth label={parameterLabel(spec.name)} value={form.params[spec.name] ?? String(current)} onChange={setParam(spec.name)} error={issues.length > 0} helperText={help}>
                      {(spec.choices ?? [true, false]).map((c) => (
                        <MenuItem key={String(c)} value={String(c)}>
                          {String(c)}
                        </MenuItem>
                      ))}
                    </TextField>
                  ) : (
                    <TextField fullWidth type={spec.type === 'str' ? 'text' : 'number'} label={parameterLabel(spec.name)} value={form.params[spec.name] ?? ''} onChange={setParam(spec.name)} placeholder={String(current)} error={issues.length > 0} helperText={help} slotProps={{ inputLabel: { shrink: true }, htmlInput: { step: spec.type === 'int' ? 1 : 'any', min: spec.minimum ?? undefined, max: spec.maximum ?? undefined } }} />
                  )}
                </Grid>
              )
            })}
          </Grid>
      </Paper>}
      {!imported && testing && source.data && <Paper sx={{ p: 2.5 }}>
        <Typography variant="h2" gutterBottom>{t('testing.settings')}</Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>{t('testing.frozen')}</Typography>
        <Grid container spacing={2}>
          <Grid size={{ xs: 12, md: 6 }}><TextField select fullWidth label={t('testing.execution')} value={form.variantKey || source.data.model.key} onChange={set('variantKey')} helperText={t('testing.execution.help')}>
            <MenuItem value={source.data.model.key}>{t('testing.sameExecution')}</MenuItem>
            {models.data.filter((entry) => entry.weights_from === source.data!.model.key && entry.execution_semantics === 'streaming_stateful').map((entry) => <MenuItem key={entry.key} value={entry.key}>{message(entry.display_name)}</MenuItem>)}
          </TextField></Grid>
          {streaming && <Grid size={{ xs: 12, md: 6 }}><TextField fullWidth type="number" label={t('testing.chunk')} value={form.chunkSamples} onChange={set('chunkSamples')} helperText={errorText('chunkSamples') || t('testing.chunk.help')} error={issuesFor('chunkSamples').length > 0} /></Grid>}
        </Grid>
        <Typography variant="body2" sx={{ mt: 1.5 }}>{t('tasks.model')}: {source.data.model.key} · {t('form.frameLength')}: {source.data.training?.frame_length ?? t('common.na')}</Typography>
      </Paper>}
      {!imported && <Accordion disableGutters sx={{ mt: 1.5 }}>
        <AccordionSummary expandIcon={<ExpandMoreIcon />} aria-controls="advanced-panel" id="advanced-header"><Typography>{t('form.advanced')}</Typography></AccordionSummary>
        <AccordionDetails id="advanced-panel">
          <Grid container spacing={2}>
            <Grid size={{ xs: 12, md: 6 }}>
              <TextField select fullWidth label={t('form.profile')} value={form.profileId || offeredProfiles(metricProfiles.data)[0]?.profile_id || ''} onChange={set('profileId')} error={issuesFor('profileId').length > 0} helperText={errorText('profileId') || t('form.profile.help')}>
                {offeredProfiles(metricProfiles.data).map((p) => (
                  <MenuItem key={p.profile_id} value={p.profile_id}>
                    {profileLabel(p.profile_id)}
                    {p.frozen ? ` · ${t('results.detail.frozen')}` : ''}
                  </MenuItem>
                ))}
                {form.profileId && !offeredProfiles(metricProfiles.data).some((p) => p.profile_id === form.profileId) && <MenuItem value={form.profileId}>{profileLabel(form.profileId)}</MenuItem>}
              </TextField>
            </Grid>
            <Grid size={{ xs: 12, md: 6 }}><TextField fullWidth type="number" label={t('tasks.threads')} value={form.numThreads} onChange={set('numThreads')} helperText={errorText('numThreads') || t('tasks.threads.help')} error={issuesFor('numThreads').length > 0} /></Grid>
            {!testing && !leastSquares && <>
              <Grid size={{ xs: 12, md: 6 }}>
                <TextField select fullWidth label={t('form.preview')} value={form.previewMode} onChange={set('previewMode')} sx={form.previewMode === 'batch' ? { '& .MuiSelect-select': { color: 'error.main' } } : undefined} helperText={form.previewMode === 'batch' ? t('live.cadence.batch', { batches: num(form.previewBatches, 100) }) : t('form.preview.epochHelp')}>
                  <MenuItem value="epoch">{t('form.preview.epoch')}</MenuItem>
                  <MenuItem value="batch" sx={{ color: 'error.main' }}>{t('form.preview.batch')}</MenuItem>
                </TextField>
              </Grid>
              {form.previewMode === 'batch' && <>
                <Grid size={{ xs: 12, md: 6 }}><TextField fullWidth type="number" color="error" label={t('form.preview.batches')} value={form.previewBatches} onChange={set('previewBatches')} placeholder="100" sx={{ '& .MuiInputLabel-root': { color: 'error.main' }, '& .MuiOutlinedInput-notchedOutline': { borderColor: 'error.main' } }} slotProps={{ inputLabel: { shrink: true }, htmlInput: { min: 1, max: 1000000, step: 1 } }} helperText={errorText('previewBatches') || ' '} error={issuesFor('previewBatches').length > 0} /></Grid>
                <Grid size={{ xs: 12 }}><Alert severity="error">{t('form.preview.warning')}</Alert></Grid>
              </>}
            </>}
          </Grid>
        </AccordionDetails>
      </Accordion>}
      </Box>
      {step === 2 && <Paper role="tabpanel" id="workflow-panel-2" aria-labelledby="workflow-step-2" sx={{ p: 2.5 }}>
        <Stack direction="row" sx={{ justifyContent: 'space-between', mb: 2 }}><Typography variant="h2">{t('workflow.reviewTitle')}</Typography>{report?.ok && !checking && <Chip size="small" color="success" variant="outlined" label={t('form.valid')} />}</Stack>
        <Box component="dl" sx={{ display: 'grid', gridTemplateColumns: 'max-content 1fr', columnGap: 3, rowGap: 1, m: 0, '& dt': { color: 'text.secondary' }, '& dd': { m: 0, overflowWrap: 'anywhere' } }}>
          <dt>{t('form.dataset')}</dt><dd><DatasetName id={config?.dataset.id} /> · {config?.dataset.preprocessing_version || 'raw-v1'}</dd>
          <dt>{t('tasks.task')}</dt><dd>{taskLabel(config?.task ?? task)}</dd>
          <dt>{t('tasks.model')}</dt><dd>{uploadedName(config?.model) ?? message(models.data.find((entry) => entry.key === config?.model.key)?.display_name ?? config?.model.key)}</dd>
          <dt>{t('form.device')}</dt><dd>{deviceSpec(config?.execution)}</dd>
          {displayLeastSquares && <><dt>{t('paMethod.label')}</dt><dd>{t(config?.model.key === 'ilc_dpd' ? 'ilc.title' : 'tasks.fit')}</dd></>}
          {!displayLeastSquares && (config?.task === 'train_pa' || config?.task === 'train_dpd') && <>
            <dt>{t('form.epochs')}</dt><dd>{config?.training?.epochs}</dd>
            <dt>{t('form.batchSize')}</dt><dd>{config?.training?.batch_size}</dd>
            <dt>{t('form.learningRate')}</dt><dd>{config?.training?.learning_rate}</dd>
            <dt>{t('form.preview')}</dt><dd>{config?.execution?.preview_every_batches ? t('live.cadence.batch', { batches: config.execution.preview_every_batches }) : t('form.preview.epoch')}</dd>
          </>}
          {(config?.task === 'evaluate_pa' || config?.task === 'run_dpd') && <><dt>{t('testing.model')}</dt><dd>{config?.pa_reference && config.task === 'evaluate_pa' ? config.pa_reference.run_id : config?.dpd_reference?.run_id}</dd><dt>{t('testing.partition')}</dt><dd>{phaseLabel('test')}</dd></>}
        </Box>
      </Paper>}
      {validationError != null && <ErrorState error={validationError} onRetry={() => {
        setValidated(null)
        setValidationAttempt((attempt) => attempt + 1)
      }} />}
      {errors.length > 0 && (
        <Alert severity="error" role="alert">
          <AlertTitle>{t('form.errors')}</AlertTitle>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {errors.map((e, i) => (
              <li key={`${e.field}-${i}`}>
                <IssueField field={e.field} />: {message(e.message)}
                {e.hint ? ` — ${message(e.hint)}` : ''}
              </li>
            ))}
          </ul>
        </Alert>
      )}
      {report?.ok && report.warnings.length > 0 && (
        <Alert severity="warning">
          <AlertTitle>{t('form.warnings')}</AlertTitle>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {report.warnings.map((w, i) => (
              <li key={`${w.field}-${i}`}>
                <IssueField field={w.field} />: {message(w.message)}
              </li>
            ))}
          </ul>
        </Alert>
      )}
      {submit.isError && <ErrorState error={submit.error} />}

    </Stack>
  )
}
