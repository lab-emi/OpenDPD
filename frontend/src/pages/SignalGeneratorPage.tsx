import ArrowForwardIcon from '@mui/icons-material/ArrowForward'
import { datasetName, validDatasetName } from '@/utils/datasetNames'
import Checkbox from '@mui/material/Checkbox'
import AddIcon from '@mui/icons-material/Add'
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutlined'
import DownloadIcon from '@mui/icons-material/Download'
import ExpandMoreIcon from '@mui/icons-material/ExpandMore'
import WarningAmberIcon from '@mui/icons-material/WarningAmber'
import GraphicEqIcon from '@mui/icons-material/GraphicEq'
import PlayArrowIcon from '@mui/icons-material/PlayArrow'
import UploadFileIcon from '@mui/icons-material/UploadFile'
import Accordion from '@mui/material/Accordion'
import AccordionDetails from '@mui/material/AccordionDetails'
import AccordionSummary from '@mui/material/AccordionSummary'
import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import ButtonBase from '@mui/material/ButtonBase'
import Chip from '@mui/material/Chip'
import FormControlLabel from '@mui/material/FormControlLabel'
import Grid from '@mui/material/Grid'
import IconButton from '@mui/material/IconButton'
import LinearProgress from '@mui/material/LinearProgress'
import MenuItem from '@mui/material/MenuItem'
import Paper from '@mui/material/Paper'
import Stack from '@mui/material/Stack'
import Switch from '@mui/material/Switch'
import TextField from '@mui/material/TextField'
import Tooltip from '@mui/material/Tooltip'
import ToggleButton from '@mui/material/ToggleButton'
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup'
import Typography from '@mui/material/Typography'
import { useEffect, useRef, useState } from 'react'
import { Link as RouterLink, useLocation, useNavigate } from 'react-router'
import { api, ApiError, downloadFile, WEB_MODE } from '@/api/client'
import { analyzerLink } from '@/api/signalAnalyzer'
import { useNrTestModelCatalog, type NrTmCatalog, type NrTmResolution } from '@/api/nrTestModels'
import { isGeneratorConfig, useGenerateBatch, useGeneratedSignal, useGeneratorPresets, type GeneratedSignal, type GeneratorConfig, type GeneratorPreset } from '@/api/signalGenerator'
import { SignalImport } from '@/components/SignalImport'
import { PAStandardSignals } from '@/components/PAStandardSignals'
import { useCustomDatasetImports } from '@/api/hooks'
import { useStudioWorkflow } from '@/workflow/StudioWorkflow'
import { useMatlinkGenerator } from '@/components/MatlinkGenerator'
import { NrTestModelPanel } from '@/components/NrTestModelPanel'
import { PresetMatrix } from '@/components/PresetMatrix'
import { SignalGeneratorPlots } from '@/components/SignalGeneratorPlots'
import { Reveal } from '@/components/Reveal'
import { ErrorState, LoadingState } from '@/components/StateBlock'
import { formatNumber, t, type MessageKey } from '@/i18n'
import { useStudioColors } from '@/theme'
import { BATCH_SAMPLE_LIMIT, explainGenerateError } from '@/utils/apiErrorText'
import { describeNrTmError, isTestModel, MAX_SELECTED, mergeEditable, rekey, recipeOf, uniqueRecipeLabels } from '@/utils/nrTestModel'
import { useNrTmEditor } from '@/components/useNrTmEditor'

const FAMILIES = ['nr', 'wifi6', 'wifi7', 'custom', 'paStandard'] as const
type SignalFamily = typeof FAMILIES[number]
const ORDERS = [2, 4, 16, 64, 256, 1024, 4096]
const modulation = (m: number) => m === 2 ? 'BPSK' : m === 4 ? 'QPSK' : `${m}-QAM`
function NumberField({ label, value, onChange, unit = '', help }: { label: MessageKey; value: number; onChange: (value: number) => void; unit?: string; help?: string }) {
  const [raw, setRaw] = useState(String(value))
  const focused = useRef(false)
  useEffect(() => { if (!focused.current) setRaw(Number.isFinite(value) ? String(value) : '') }, [value])
  return <TextField fullWidth type="number" label={`${t(label)}${unit ? ` (${unit})` : ''}`} value={raw} onFocus={() => { focused.current = true }} onBlur={() => { focused.current = false; setRaw(Number.isFinite(value) ? String(value) : '') }} onChange={e => { setRaw(e.target.value); onChange(e.target.value === '' ? NaN : Number(e.target.value)) }} error={!Number.isFinite(value)} helperText={help} slotProps={{ inputLabel: { shrink: true }, htmlInput: { step: 'any' } }} />
}

const selectionLimit = () => t('generator.selectionLimit') + (WEB_MODE ? ` ${t('generator.selectionLimit.hosted')}` : '')

export function SignalGeneratorPage() {
  const presets = useGeneratorPresets()
  // A catalogue that this server does not offer (403 on a public API that predates it, 404) is an answer, not an error (`data` is null): the generator
  // keeps the preset matrix without a notice, and nothing refetches it in the background. Any other failure (5xx, offline, a reply that is not a
  // catalogue) keeps the matrix too, but says so and offers a retry.
  const catalog = useNrTestModelCatalog()
  const workflow = useStudioWorkflow()
  // Returning to this tab restores x instead of silently generating a new source.
  const [restoreId] = useState(workflow.state.origin === 'generated' ? workflow.state.inputId : null)
  const saved = useGeneratedSignal(restoreId)
  // A retry puts the query back to pending; the page that is already on screen (with the user's selection) must not be replaced by the loading state.
  const retrying = catalog.data === undefined && catalog.errorUpdateCount > 0
  if (presets.isPending || (catalog.isPending && !retrying) || (restoreId && saved.isPending)) return <LoadingState />
  if (presets.isError) return <ErrorState error={presets.error} onRetry={() => void presets.refetch()} />
  const problem = retrying ? { fetching: catalog.isFetching, retry: () => void catalog.refetch() } : undefined
  return <Generator presets={presets.data} catalog={catalog.data ?? undefined} catalogProblem={problem} saved={saved.data} />
}

function Generator({ presets, catalog, catalogProblem, saved }: { presets: GeneratorPreset[]; catalog?: NrTmCatalog; catalogProblem?: { fetching: boolean; retry: () => void }; saved?: GeneratedSignal }) {
  const importsAllowed = useCustomDatasetImports()
  const navigate = useNavigate()
  const { pathname, search } = useLocation()
  const showPreview = pathname === '/signal-generator/preview'
  useEffect(() => {
    if (pathname.startsWith('/signal-generator')) window.scrollTo({ top: 0, left: 0, behavior: 'instant' })
  }, [pathname])
  const colors = useStudioColors()
  const workflow = useStudioWorkflow()
  const generate = useGenerateBatch()
  const matlink = useMatlinkGenerator()
  const working = generate.isPending || matlink.busy
  const imported = saved?.config.waveform === 'imported' || workflow.state.inputConfigs?.some(c => !isGeneratorConfig(c))
  const initial = !imported && workflow.state.origin === 'generated' && workflow.state.inputConfigs?.length
    ? workflow.state.inputConfigs.filter(isGeneratorConfig) : [(!imported && saved?.config) || catalog?.default_config || presets[0]!.config] as GeneratorConfig[]
  const [configs, setConfigs] = useState<Record<string, GeneratorConfig>>(() => Object.fromEntries(initial.map(c => [c.preset_id, c])))
  // The page opens with one signal selected for the user. Until the user makes a choice of their own it follows the family card instead of staying behind it.
  const [automatic, setAutomatic] = useState(() => initial[0] === catalog?.default_config || initial[0] === presets[0]!.config)
  const [activeId, setActiveId] = useState(initial[0]!.preset_id)
  const config = configs[activeId] ?? initial[0]!
  const familyOf = (c: GeneratorConfig) => presets.find(p => p.preset_id === c.preset_id)?.family ?? (c.nr_test_model ? 'nr' : 'custom')
  const [generatorFamily, setFamily] = useState<GeneratorPreset['family']>(() => familyOf(config))
  const query = new URLSearchParams(search)
  const showReference = !matlink.active && query.get('family') === 'pa-standard'
  const family = showReference ? 'paStandard' : generatorFamily
  const datasetParam = query.get('dataset')
  const referenceDataset = datasetParam && /^sds-[a-f0-9]{64}$/.test(datasetParam) ? datasetParam : null
  const chooseFamily = (next: SignalFamily) => {
    if (next !== 'paStandard') {
      setFamily(next)
      const opening = initial[0]!, untouched = Object.values(configs).every(c => c === opening) && !tm.draftIds.length
      if (automatic && untouched) {
        const keep = next === familyOf(opening)
        setConfigs(keep ? { [opening.preset_id]: opening } : {})
        if (keep) { setActiveId(opening.preset_id); setPilotText((opening.pilot_indices ?? []).join(', ')) }
      }
    }
    const reference = next === 'paStandard'
    if (showReference === reference) return
    if (reference) query.set('family', 'pa-standard')
    else {
      query.delete('family')
      query.delete('dataset')
    }
    navigate({ pathname, search: query.toString() }, { replace: true })
  }
  // The preset matrix hides behind a button unless the selection already uses it (or there is no test-model catalogue).
  const [showMatrix, setShowMatrix] = useState(() => !catalog || initial.some(c => !c.nr_test_model && presets.some(p => p.preset_id === c.preset_id && p.family === 'nr')))
  // The numerology group of the matrix lives here, so that hiding the matrix does not forget it.
  const [matrixGroup, setMatrixGroup] = useState<string>()
  const [advanced, setAdvanced] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const [downloading, setDownloading] = useState(false)
  const [pilotText, setPilotText] = useState((config.pilot_indices ?? []).join(', '))
  const selected = Object.keys(configs)
  const selectedConfigs = Object.values(configs)
  const automaticName = datasetName(selectedConfigs)
  const [customName, setCustomName] = useState<string | null>(() => !imported && workflow.state.inputDatasetName && workflow.state.inputDatasetName !== datasetName(initial) ? workflow.state.inputDatasetName : null)
  const name = customName ?? automaticName
  const validName = validDatasetName(name, 'in')
  const [savedDataset, setSavedDataset] = useState(() => !imported && workflow.state.inputDatasetId?.startsWith('sds-') && workflow.state.inputDatasetName ? { id: workflow.state.inputDatasetId, name: workflow.state.inputDatasetName } : null)
  const [savedRequestedName, setSavedRequestedName] = useState(name)
  const [generatedIds, setGeneratedIds] = useState<Record<string, string>>(() => {
    const ids = imported ? [] : workflow.state.inputIds ?? (saved ? [saved.signal_id] : [])
    return Object.fromEntries(initial.flatMap((c, i) => ids[i] ? [[c.preset_id, ids[i]!]] : []))
  })
  const [generatedKey, setGeneratedKey] = useState(Object.keys(generatedIds).length ? JSON.stringify(initial) : '')
  const [previewPresetId, setPreviewPresetId] = useState(initial[0]!.preset_id)
  // Test-model entries: edits become draft recipes that the server resolves; the entry is then re-keyed to the preset_id derived from the recipe.
  const tm = useNrTmEditor({ catalog, configs, activeId,
    onResolved: (id: string, resolution: NrTmResolution) => {
      const next = resolution.config as GeneratorConfig
      setConfigs(old => rekey(old, id, next.preset_id, mergeEditable(next, old[id])))
      setActiveId(current => current === id ? next.preset_id : current)
    },
    onCreate: entry => { setConfigs(old => ({ ...old, [entry.preset_id]: entry })); setActiveId(entry.preset_id); setError(null) } })
  // Test-model chips are named after their recipe (with what sets two similar recipes apart); generated entries keep the name they had when they were generated.
  const recipeLabels = uniqueRecipeLabels(Object.entries(configs).flatMap(([id, c]) => { const recipe = recipeOf(c); return recipe ? [{ id, recipe }] : [] }))
  const configLabel = (c: GeneratorConfig) => recipeOf(c) ? recipeLabels[c.preset_id] ?? c.preset_id : presets.find(p => p.preset_id === c.preset_id)?.label ?? c.preset_id
  const [generatedLabels, setGeneratedLabels] = useState<Record<string, string>>(() => Object.fromEntries(initial.map(c => [c.preset_id, configLabel(c)])))
  const labelOf = (id: string) => configs[id] ? configLabel(configs[id]) : generatedLabels[id] ?? presets.find(p => p.preset_id === id)?.label ?? id
  const previewId = generatedIds[previewPresetId] ? previewPresetId : Object.keys(generatedIds)[0]
  const preview = useGeneratedSignal(previewId ? generatedIds[previewId]! : null)
  const result = preview.data ?? (saved?.config.preset_id === previewId ? saved : undefined)
  const stale = generatedKey !== JSON.stringify(selectedConfigs) || savedRequestedName !== name
  const shared = config.shared_channel_settings ?? [config.channel_subcarriers, config.channel_modulations, config.channel_power_db].every(values => new Set(values).size === 1)
  const ofdm = config.waveform === 'ofdm'
  // Geometry, rate and length of a test-model configuration follow its recipe; only levels and impairments stay editable.
  const tmConfig = !!config.nr_test_model
  const count = config.length_mode === 'samples' ? config.n_samples : Math.floor(config.sample_rate_hz * config.duration_ms / 1000 + .5)
  const duration = count / config.sample_rate_hz * 1000
  const spacing = config.sample_rate_hz / (config.fft_size * config.oversampling)
  const counts = selectedConfigs.map(c => c.length_mode === 'samples' ? c.n_samples : Math.floor(c.sample_rate_hz * c.duration_ms / 1000 + .5))
  const totalSamples = counts.reduce((sum, n) => sum+n, 0)
  // The server's batch refusals are explained with the numbers of this selection; any other error is shown as the server sent it.
  const failure = explainGenerateError(error || generate.error, { signals: selectedConfigs.length, samples: totalSamples })
  // A refusal that lists its fields (a loaded configuration, a recipe) is shown with them, named as the form names them.
  const failureLines = failure instanceof ApiError && failure.details.length ? describeNrTmError(failure) : undefined
  const validLengths = counts.every(n => Number.isInteger(n) && n >= (matlink.active ? 8192 : 256) && n <= 1_000_000)
  const validNumbers = selectedConfigs.every(c => Object.values(c).every(value => typeof value !== 'number' || Number.isFinite(value))
    && [...c.channel_subcarriers, ...c.channel_power_db, ...c.pilot_indices].every(Number.isFinite))
  const setConfig = (update: GeneratorConfig | ((old: GeneratorConfig) => GeneratorConfig)) => setConfigs(old => ({ ...old, [activeId]: typeof update === 'function' ? update(old[activeId] ?? config) : update }))
  const change = <K extends keyof GeneratorConfig>(key: K, value: GeneratorConfig[K]) => setConfig(old => ({ ...old, [key]: value }))
  const familySelected = selectedConfigs.some(c => familyOf(c) === generatorFamily)
  const canGenerate = !working && !tm.blocked && matlink.canGenerate && validName && validNumbers && validLengths && familySelected && totalSamples <= BATCH_SAMPLE_LIMIT
  const activate = (id: string) => { setActiveId(id); setPilotText((configs[id]?.pilot_indices ?? []).join(', ')) }
  const remove = (id: string) => {
    const next = { ...configs }; delete next[id]; setConfigs(next); tm.discard(id); setAutomatic(false)
    if (id === activeId) { const remaining = Object.keys(next)[0]; if (remaining) activate(remaining) }
  }
  const toggle = (entry: GeneratorPreset) => {
    if (configs[entry.preset_id]) remove(entry.preset_id)
    else if (selected.length < MAX_SELECTED) {
      setAutomatic(false)
      setConfigs(old => ({ ...old, [entry.preset_id]: entry.config as GeneratorConfig }))
      setActiveId(entry.preset_id); setPilotText((entry.config.pilot_indices ?? []).join(', '))
    }
    setError(null)
  }
  const numeric = (key: keyof GeneratorConfig, label: MessageKey, unit = '', scale = 1, help?: string) => <NumberField label={label} unit={unit} value={Number(config[key]) / scale} onChange={value => change(key, value * scale as never)} help={help} />
  const run = () => {
    setError(null); setAutomatic(false)
    generate.mutate({ configs: selectedConfigs, dataset_name: name }, { onSuccess: async entries => {
      const first = entries[0]
      const dataset = first?.dataset_id && first.dataset_name ? { id: first.dataset_id, name: first.dataset_name } : undefined
      setSavedDataset(dataset ?? null)
      setSavedRequestedName(name)
      setGeneratedIds(Object.fromEntries(entries.map(e => [e.name, e.signal_id])))
      setGeneratedLabels(Object.fromEntries(selectedConfigs.map(c => [c.preset_id, configLabel(c)])))
      setGeneratedKey(JSON.stringify(selectedConfigs))
      setPreviewPresetId(activeId)
      workflow.selectInputs(entries.map(e => e.signal_id), selectedConfigs, dataset)
      if (matlink.active) {
        try { await matlink.finish(entries.map(e => e.signal_id), name) } catch (cause) { setError(cause) }
      } else navigate('/signal-generator/preview')
    } })
  }
  // Entries with edits that are not applied (the server is still checking them, refused them, or they repeat another entry) and that are not on screen:
  // Generate is off because of them, so the page names them, with the reason.
  const hiddenDrafts = tm.draftIds.filter(id => id !== activeId || family !== 'nr' || !catalog)
  const hidden = hiddenDrafts[0] === undefined ? undefined : { id: hiddenDrafts[0], ...(tm.causes[hiddenDrafts[0]] ?? { cause: 'pending' as const }) }
  // "Show it" unmounts its own button, which would leave the keyboard on the document body: the panel's heading takes the focus once the panel is on screen.
  const panelHeading = useRef<HTMLHeadingElement>(null)
  const focusPanel = useRef(false)
  useEffect(() => { if (focusPanel.current) { focusPanel.current = false; panelHeading.current?.focus() } })
  const showEntry = (id: string) => { focusPanel.current = true; setFamily('nr'); activate(id) }
  // Saving writes the resolved configuration of the highlighted entry; while its edits are still a draft that would be another signal than the one on screen.
  const saveBlocked = tm.draftIds.includes(activeId)
  const exportConfig = () => {
    const blob = URL.createObjectURL(new Blob([JSON.stringify(config, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a'); link.href = blob; link.download = 'signal-config.json'; link.click(); window.setTimeout(() => URL.revokeObjectURL(blob), 1000)
  }
  const uploadConfig = async (file: File) => {
    try {
      if (file.size > 65536) throw new Error(t('generator.configTooLarge'))
      const checked = await api.post<GeneratorConfig>('/signal-generator/validate', JSON.parse(await file.text()))
      if (!configs[checked.preset_id] && selected.length >= MAX_SELECTED) throw new Error(selectionLimit())
      setConfigs(old => ({ ...old, [checked.preset_id]: checked })); setActiveId(checked.preset_id)
      setFamily(familyOf(checked)); setAutomatic(false)
      setPilotText(checked.pilot_indices.join(', ')); setAdvanced(true); setError(null)
    } catch (e) { setError(e) }
  }
  const download = (url: string) => { setDownloading(true); void downloadFile(url).catch(setError).finally(() => setDownloading(false)) }
  return <Stack spacing={2} sx={{ maxWidth: 1600, mx: 'auto' }} data-testid="generator-page" data-view={showPreview ? 'preview' : 'generate'}>
    <Stack direction="row" useFlexGap sx={{ alignItems: 'center', justifyContent: 'space-between', gap: 1.5, flexWrap: 'wrap' }}>
      <Box><Typography variant="h1">{t('generator.title')} · {t(showPreview ? 'generator.page.preview' : 'generator.page.generate')}</Typography>{!showReference && <Typography variant="body2" color="text.secondary" sx={{ mt: .75 }}>{t(showPreview ? 'generator.previewIntro' : 'generator.intro')}</Typography>}</Box>
      {showPreview ? <Button component={RouterLink} to={showReference ? "/signal-generator" + search : "/signal-generator"} variant="outlined">{t('generator.editSetup')}</Button> : !showReference && <Stack direction="row" useFlexGap sx={{ gap: 1, flexWrap: 'wrap' }}><Button component="label" variant="outlined" size="small" startIcon={<UploadFileIcon />} disabled={working}>{t('generator.importConfig')}<input type="file" hidden accept=".json,application/json" data-testid="generator-config-upload" onChange={e => { const file = e.target.files?.[0]; if (file) void uploadConfig(file); e.target.value = '' }} /></Button><Tooltip title={saveBlocked ? t('nrtm.saveBlocked') : ''}><span><Button size="small" onClick={exportConfig} startIcon={<DownloadIcon />} disabled={saveBlocked} aria-describedby={saveBlocked ? 'generator-save-blocked' : undefined}>{t('generator.exportConfig')}</Button>{saveBlocked && <Box component="span" id="generator-save-blocked" hidden>{t('nrtm.saveBlocked')}</Box>}</span></Tooltip>{!matlink.active && !!Object.keys(generatedIds).length && <Button component={RouterLink} to="/signal-generator/preview" variant="outlined">{t('generator.openPreview')}</Button>}</Stack>}
    </Stack>
    {matlink.panel}
    {!showPreview && <>
    {!showReference && importsAllowed && <SignalImport disabled={generate.isPending} />}
    <Box component="nav" aria-label={t('generator.choose')} sx={{ display: 'grid', gridTemplateColumns: { xs: 'repeat(2,minmax(0,1fr))', sm: `repeat(${matlink.active ? 4 : 3},minmax(0,1fr))`, md: `repeat(${matlink.active ? 4 : 5},minmax(0,1fr))` }, gap: 1 }}>
      {FAMILIES.filter(key => key !== 'paStandard' || !matlink.active).map((key, index) => <ButtonBase key={key} onClick={() => chooseFamily(key)} disabled={working} aria-pressed={family === key} sx={{ gridColumn: key === 'paStandard' ? { xs: '1 / -1', sm: 'auto' } : undefined, textAlign: 'left', display: 'block', p: 1.5, border: 1, borderColor: family === key ? 'primary.main' : 'divider', borderRadius: 1.5, bgcolor: family === key ? colors.selected : 'background.paper', '&:hover': { borderColor: 'primary.main' }, '&.Mui-focusVisible': { outline: '3px solid', outlineColor: 'primary.main', outlineOffset: 2 } }}>
        <Typography variant="caption" color="text.secondary">{key !== 'paStandard' && `0${index + 1} · `}{t(key === 'nr' && !catalog ? 'generator.familyHint.nrMatrix' : `generator.familyHint.${key}`)}</Typography>
        <Typography sx={{ fontWeight: 750, fontSize: 17 }}>{t(`generator.family.${key}`)}</Typography>
      </ButtonBase>)}
    </Box>
    </>}
    {showReference && <PAStandardSignals datasetId={referenceDataset} showPreview={showPreview} />}
    {!showReference && (!showPreview ? <>
    <Paper data-testid="generator-setup" sx={{ p: { xs: 1.5, md: 2 } }}><Stack spacing={1.5}>
      <Stack direction="row" useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap', gap: 1.5 }}>
        <Button variant="contained" size="large" startIcon={<PlayArrowIcon />} disabled={!canGenerate} aria-describedby={familySelected ? undefined : 'generator-family-empty'} onClick={run}>{t(working ? 'generator.generating' : matlink.active ? 'matlink.generateExperiment' : 'generator.generate')}</Button>
        <TextField label={t('generator.datasetName')} value={name} onChange={e => setCustomName(e.target.value)} disabled={working} error={!validName} helperText={t(validName ? 'generator.datasetNameHelp' : 'generator.datasetNameInvalid')} slotProps={{ htmlInput: { maxLength: 96 } }} sx={{ flex: '1 1 370px', minWidth: 0 }} />
        {customName !== null && <Button size="small" onClick={() => setCustomName(null)} disabled={working}>{t('generator.autoName')}</Button>}
        <Typography variant="body2" color="text.secondary">{t('generator.totalSamples', { count: formatNumber(totalSamples) })}</Typography>
      </Stack>
      {hidden && <Alert severity="warning" role="status" data-testid="generator-blocked-entry" data-cause={hidden.cause} action={<Button color="inherit" size="small" onClick={() => showEntry(hidden.id)}>{t('nrtm.blockedShow')}</Button>}>
        {t(`nrtm.blocked.${hidden.cause}`, { name: labelOf(hidden.id), other: hidden.of ? labelOf(hidden.of) : '' })}{hiddenDrafts.length > 1 ? ` (+${hiddenDrafts.length - 1})` : ''}
      </Alert>}
      {!familySelected && <Alert severity="info" role="status" id="generator-family-empty">{selected.length
        ? t('generator.familyUnselected', { family: t(`generator.family.${generatorFamily}`), names: selected.map(labelOf).join(', ') })
        : t('generator.familyChoose', { family: t(`generator.family.${generatorFamily}`) })}</Alert>}
      <Stack direction="row" sx={{ alignItems: 'center', justifyContent: 'space-between', gap: 1 }}><Typography variant="h2">{t('generator.setup')}</Typography><Chip size="small" label={t('generator.selectionCount', { count: selected.length })} /></Stack>
      {family === 'custom' ? <Stack direction="row" useFlexGap sx={{ gap: 1, flexWrap: 'wrap' }}>
        {presets.filter(p => p.family === 'custom').map(entry => <Button key={entry.preset_id} aria-pressed={selected.includes(entry.preset_id)} variant={selected.includes(entry.preset_id) ? 'contained' : 'outlined'} disabled={working} onClick={() => toggle(entry)}>{entry.label}</Button>)}
      </Stack> : family === 'nr' && catalog ? <>
        <NrTestModelPanel catalog={catalog} recipe={tm.recipe} status={tm.status} error={tm.error} resolution={tm.resolution} fresh={tm.fresh} loading={tm.loading} disabled={working}
          duplicateOf={tm.duplicateOf ? labelOf(tm.duplicateOf) : undefined}
          selectedModels={selectedConfigs.flatMap(c => c.nr_test_model ? [c.nr_test_model.model] : [])} canAdd={selected.length < MAX_SELECTED} headingRef={panelHeading} onChange={tm.edit} onAdd={tm.add} />
        <Stack spacing={1.25} sx={{ alignItems: 'flex-start' }}>
          <Button variant={showMatrix ? 'contained' : 'outlined'} size="small" aria-pressed={showMatrix} aria-controls="generator-matrix" disabled={working} onClick={() => setShowMatrix(value => !value)}>{t('nrtm.matrixToggle')}</Button>
          <Stack spacing={1} id="generator-matrix" hidden={!showMatrix} sx={{ alignSelf: 'stretch', minWidth: 0, ...(showMatrix ? {} : { display: 'none' }) }}>
            {showMatrix && <>
              <Alert severity="info" icon={false}>{t('nrtm.matrixNote')}</Alert>
              <PresetMatrix key={family} presets={presets.filter(p => p.family === family)} selected={selected} disabled={working} toggle={toggle} group={matrixGroup} onGroup={setMatrixGroup} />
            </>}
          </Stack>
        </Stack>
      </> : <>
        {family === 'nr' && catalogProblem && <Alert severity="warning" data-testid="nrtm-catalog-problem" role="status" action={<Button color="inherit" size="small" disabled={catalogProblem.fetching} onClick={catalogProblem.retry}>{t('state.error.retry')}</Button>}>{t('nrtm.catalogUnavailable')}</Alert>}
        <PresetMatrix key={family} presets={presets.filter(p => p.family === family)} selected={selected} disabled={working} toggle={toggle} />
      </>}
      <Typography variant="caption" color="text.secondary">{t((configs[activeId] ? tmConfig : family === 'nr' && !!catalog) ? 'nrtm.scopeHelp' : 'generator.scopeHelp')}</Typography>
      <Stack direction="row" useFlexGap role="group" sx={{ gap: .75, flexWrap: 'wrap' }} aria-label={t('generator.selectedPresets')}>
        {selected.map(id => <Chip key={id} label={labelOf(id)} color={activeId === id ? 'primary' : 'default'} variant={activeId === id ? 'filled' : 'outlined'} onClick={() => activate(id)} onDelete={() => remove(id)} data-testid={'selected-preset-' + id}
          {...(tm.causes[id] ? { icon: <WarningAmberIcon titleAccess={t(`nrtm.draftChip.${tm.causes[id].cause}`)} />, title: t(`nrtm.draftChip.${tm.causes[id].cause}`), 'data-draft': 'true', 'data-cause': tm.causes[id].cause } : {})}
          sx={{ height: 'auto', maxWidth: '100%', minHeight: 32, ...(tm.draftIds.includes(id) ? { borderStyle: 'dashed' } : {}), '& .MuiChip-label': { whiteSpace: 'normal', overflowWrap: 'anywhere', py: .25 } }}
          deleteIcon={<DeleteOutlineIcon data-testid={'remove-preset-' + id} titleAccess={t('generator.removePreset', { name: labelOf(id) })} />} disabled={working} />)}
      </Stack>
      {!!selected.length && <Box component="fieldset" disabled={working} sx={{ m: 0, p: 0, border: 0, minWidth: 0 }}><Stack spacing={1.25}>
        <Typography variant="caption" color="text.secondary">{t('generator.editSelected')} · {config.sample_rate_hz / 1e6} MS/s · {config.bandwidth_hz / 1e6} MHz {ofdm && ` · ${(spacing / 1000).toPrecision(4)} kHz SCS`}</Typography>
        <Grid container spacing={1.5} sx={{ alignItems: 'center' }}>
          {!tmConfig && <>
          <Grid size={{ xs: 12, md: 4 }}><ToggleButtonGroup exclusive value={config.length_mode} fullWidth size="small" aria-label={t('generator.lengthMode')} onChange={(_, value: 'samples' | 'duration' | null) => { if (value) change('length_mode', value) }}><ToggleButton value="samples">{t('generator.bySamples')}</ToggleButton><ToggleButton value="duration">{t('generator.byDuration')}</ToggleButton></ToggleButtonGroup></Grid>
          <Grid size={{ xs: 12, md: 4 }}>{config.length_mode === 'samples' ? numeric('n_samples', 'generator.samples') : numeric('duration_ms', 'generator.duration', 'ms')}</Grid>
          </>}
          <Grid size={{ xs: 12, md: 4 }}><Typography variant="body2" color="text.secondary" aria-live="polite" data-testid="generator-length">{Number.isFinite(count) ? formatNumber(count) : '—'} I/Q · {Number.isFinite(duration) ? duration.toPrecision(5) : '—'} ms</Typography></Grid>
        </Grid>
        <FormControlLabel label={t(tmConfig ? 'nrtm.filter' : 'generator.idealFilter')} control={<Checkbox checked={config.filter_enabled ?? true} onChange={(_, checked) => change('filter_enabled', checked)} />} />
        <Typography variant="caption" color="text.secondary">{t(tmConfig ? 'nrtm.filterHelp' : 'generator.filterHelp')}</Typography>
      </Stack></Box>}
      {!validLengths && <Alert severity="error">{t(matlink.active ? 'matlink.generatorLength' : 'generator.lengthLimit')}</Alert>}
      {totalSamples > BATCH_SAMPLE_LIMIT && <Alert severity="warning" data-testid="generator-batch-limit">{t('generator.batchTooLarge', { signals: selected.length, count: formatNumber(totalSamples), limit: formatNumber(BATCH_SAMPLE_LIMIT) })}</Alert>}
      {selected.length >= MAX_SELECTED && !(family === 'nr' && catalog && !tm.recipe) && <Alert severity="info">{selectionLimit()}</Alert>}
      {working && <LinearProgress aria-label={t('generator.generating')} />}
      <Reveal on={error || generate.error}>{(generate.isError || !!error) && <ErrorState error={failure} lines={failureLines} />}</Reveal>
    </Stack></Paper>
      <Box component="fieldset" disabled={working || !selected.length} sx={{ m: 0, p: 0, border: 0, minWidth: 0 }}>
        <Accordion expanded={advanced} onChange={(_, value) => setAdvanced(value)} disableGutters>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}><Typography sx={{ fontWeight: 650 }}>{t('generator.advanced')}</Typography></AccordionSummary>
          <AccordionDetails><Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0,1fr)', md: 'repeat(2,minmax(0,1fr))' }, gap: 2, alignItems: 'start', '& > .MuiTypography-root': { gridColumn: '1 / -1' }, '& > .MuiButton-root': { justifySelf: 'start' } }}>
            <Typography variant="body2" color="text.secondary">{t(tmConfig ? 'nrtm.advancedHelp' : 'generator.advancedHelp')}</Typography>
            {!tmConfig && numeric('sample_rate_hz', 'generator.fs', 'MS/s', 1e6)}
            {!tmConfig && numeric('bandwidth_hz', 'generator.bandwidth', 'MHz', 1e6)}
            {numeric('carrier_frequency_hz', 'generator.carrier', 'GHz', 1e9, t('generator.carrierHelp'))}
            {numeric('rms', 'generator.rms')}{numeric('seed', 'generator.seed')}
            {!tmConfig && ['ofdm', 'qam', 'psk', 'fsk', 'gfsk'].includes(config.waveform) && <>
              <TextField select label={t('generator.payload')} value={config.payload_mode} onChange={e => change('payload_mode', e.target.value as GeneratorConfig['payload_mode'])}>{(['random', 'prbs9', 'prbs15', 'bits'] as const).map(v => <MenuItem key={v} value={v}>{t(`generator.payload.${v}`)}</MenuItem>)}</TextField>
              {config.payload_mode === 'bits' && <TextField label={t('generator.payloadBits')} value={config.payload_bits} onChange={e => change('payload_bits', e.target.value)} helperText={t('generator.payloadHelp')} error={!/^[01]{1,4096}$/.test(config.payload_bits)} multiline minRows={2} />}
            </>}
            {ofdm && !tmConfig && <>
              <Typography variant="h3">OFDM / OFDMA</Typography>
              <FormControlLabel label={t('generator.dftSpreading')} control={<Switch checked={config.dft_spreading} onChange={(_, value) => setConfig(c => ({ ...c, dft_spreading: value, ...(value ? { pilot_mode: 'none' } : {}) }))} />} />
              {numeric('fft_size', 'generator.fft')}
              <NumberField label="generator.spacing" unit="kHz" value={spacing / 1000} onChange={value => change('sample_rate_hz', value * 1000 * config.fft_size * config.oversampling)} help={t('generator.spacingHelp')} />
              <TextField select label={t('generator.oversampling')} value={config.oversampling} onChange={e => change('oversampling', Number(e.target.value) as GeneratorConfig['oversampling'])} helperText={t('generator.oversamplingHelp')}>{[1, 2, 4, 8].map(n => <MenuItem key={n} value={n}>{n}×</MenuItem>)}</TextField>
              <TextField select label={t('generator.cpMode')} value={config.cp_mode} onChange={e => change('cp_mode', e.target.value as GeneratorConfig['cp_mode'])}>{(['fixed', 'nr_normal', 'nr_extended'] as const).map(mode => <MenuItem key={mode} value={mode}>{t(`generator.cp.${mode}`)}</MenuItem>)}</TextField>
              {config.cp_mode === 'fixed' && numeric('cp_samples', 'generator.cpSamples', '', 1, `${config.cp_samples * config.oversampling} ${t('generator.outputSamples')}`)}
              <FormControlLabel label={t('generator.dcNull')} control={<Switch checked={config.dc_null} onChange={(_, value) => change('dc_null', value)} />} />
              <Typography variant="h3">{t('generator.channels')} · {config.channel_subcarriers.length}</Typography>
              <Typography variant="caption" color="text.secondary">{t('generator.channelsHelp')}</Typography>
              <FormControlLabel label={t('generator.sharedChannels')} control={<Checkbox checked={shared} onChange={(_, checked) => setConfig(old => ({ ...old, shared_channel_settings: checked,
                ...(checked ? { channel_subcarriers: old.channel_subcarriers.map(() => old.channel_subcarriers[0]!), channel_modulations: old.channel_modulations.map(() => old.channel_modulations[0]!), channel_power_db: old.channel_power_db.map(() => old.channel_power_db[0]!) } : {}) }))} />} />
              {(shared ? config.channel_subcarriers.slice(0, 1) : config.channel_subcarriers).map((carrierCount, index) => <Paper variant="outlined" key={index} sx={{ p: 1.5 }}><Stack spacing={1.75}>
                <Stack direction="row" sx={{ alignItems: 'center', justifyContent: 'space-between' }}><Typography variant="subtitle2">{shared ? t('generator.allChannels') : `${t('generator.channel')} ${index + 1}`}</Typography><IconButton size="small" disabled={config.channel_subcarriers.length === 1} aria-label={`${t('generator.removeChannel')} ${index + 1}`} onClick={() => setConfig(old => ({ ...old, channel_subcarriers: old.channel_subcarriers.filter((_, i) => i !== (shared ? old.channel_subcarriers.length - 1 : index)), channel_modulations: old.channel_modulations.filter((_, i) => i !== (shared ? old.channel_modulations.length - 1 : index)), channel_power_db: old.channel_power_db.filter((_, i) => i !== (shared ? old.channel_power_db.length - 1 : index)) }))}><DeleteOutlineIcon fontSize="small" /></IconButton></Stack>
                <NumberField label="generator.subcarriers" value={carrierCount} onChange={value => change('channel_subcarriers', config.channel_subcarriers.map((v, i) => shared || i === index ? value : v))} />
                <TextField select label={t('generator.modulation')} value={config.channel_modulations[index]} onChange={e => change('channel_modulations', config.channel_modulations.map((v, i) => shared || i === index ? Number(e.target.value) : v))}>{ORDERS.map(m => <MenuItem key={m} value={m}>{modulation(m)}</MenuItem>)}</TextField>
                <NumberField label="generator.channelPower" unit="dB" value={config.channel_power_db[index]!} onChange={value => change('channel_power_db', config.channel_power_db.map((v, i) => shared || i === index ? value : v))} />
              </Stack></Paper>)}
              <Button startIcon={<AddIcon />} variant="outlined" disabled={config.channel_subcarriers.length >= 16} onClick={() => setConfig(old => ({ ...old, shared_channel_settings: shared, channel_subcarriers: [...old.channel_subcarriers, shared ? old.channel_subcarriers[0]! : 26], channel_modulations: [...old.channel_modulations, shared ? old.channel_modulations[0]! : 64], channel_power_db: [...old.channel_power_db, shared ? old.channel_power_db[0]! : 0] }))}>{t('generator.addChannel')}</Button>
              {numeric('channel_gap_bins', 'generator.channelGap')}
              <TextField select label={t('generator.pilotMode')} value={config.pilot_mode} onChange={e => change('pilot_mode', e.target.value as GeneratorConfig['pilot_mode'])}>{(['comb', 'explicit', 'none'] as const).map(mode => <MenuItem key={mode} value={mode}>{t(`generator.pilot.${mode}`)}</MenuItem>)}</TextField>
              {config.pilot_mode === 'comb' && numeric('pilot_spacing', 'generator.pilotSpacing')}
              {config.pilot_mode === 'explicit' && <TextField label={t('generator.pilotIndices')} value={pilotText} helperText={t('generator.pilotIndicesHelp')} onChange={e => { setPilotText(e.target.value); change('pilot_indices', e.target.value.trim() ? e.target.value.trim().split(/[\s,]+/).map(Number) : []) }} />}
              {config.pilot_mode !== 'none' && numeric('pilot_boost_db', 'generator.pilotBoost', 'dB')}
            </>}
            {['qam', 'psk'].includes(config.waveform) && <>
              {config.waveform === 'qam' ? <TextField select label={t('generator.modulation')} value={config.modulation_order} onChange={e => change('modulation_order', Number(e.target.value) as GeneratorConfig['modulation_order'])}>{ORDERS.map(m => <MenuItem key={m} value={m}>{modulation(m)}</MenuItem>)}</TextField> : <TextField select label={t('generator.modulation')} value={config.psk_order} onChange={e => change('psk_order', Number(e.target.value) as GeneratorConfig['psk_order'])}>{[2, 4, 8, 16, 32].map(v => <MenuItem key={v} value={v}>{v}-PSK</MenuItem>)}</TextField>}
              {numeric('samples_per_symbol', 'generator.samplesPerSymbol')}{numeric('rrc_rolloff', 'generator.rolloff')}{numeric('rrc_span_symbols', 'generator.rrcSpan')}
            </>}
            {['fsk', 'gfsk'].includes(config.waveform) && <>{numeric('samples_per_symbol', 'generator.samplesPerSymbol')}{numeric('fsk_deviation_hz', 'generator.fskDeviation', 'MHz', 1e6)}{config.waveform === 'gfsk' && numeric('gaussian_bt', 'generator.gaussianBt')}</>}
            {config.waveform === 'tone' && numeric('tone_frequency_hz', 'generator.toneFrequency', 'MHz', 1e6)}
            {config.waveform === 'multitone' && <>{numeric('tone_count', 'generator.tones')}<TextField select label={t('generator.tonePhase')} value={config.multitone_phase} onChange={e => change('multitone_phase', e.target.value as GeneratorConfig['multitone_phase'])}>{(['random', 'coherent', 'schroeder'] as const).map(v => <MenuItem key={v} value={v}>{t(`generator.tonePhase.${v}`)}</MenuItem>)}</TextField></>}
            <Typography variant="h3">{t('generator.burst')}</Typography>
            <FormControlLabel label={t('generator.burstEnable')} control={<Switch checked={config.burst_on_samples !== null} onChange={(_, value) => change('burst_on_samples', value ? 4096 : null)} />} />
            {config.burst_on_samples !== null && <>{numeric('burst_on_samples', 'generator.burstOn')}{numeric('burst_off_samples', 'generator.burstOff')}{numeric('burst_ramp_samples', 'generator.burstRamp')}<Typography variant="caption">{t('generator.burstHelp')}</Typography></>}
            <Typography variant="h3">{t('generator.impairments')}</Typography>
            {numeric('phase_offset_deg', 'generator.phaseOffset', '°')}{numeric('phase_noise_rms_deg', 'generator.phaseNoise', '°', 1, t('generator.phaseNoiseHelp'))}
            {numeric('frequency_offset_hz', 'generator.frequencyOffset', 'kHz', 1000)}
            <Grid container spacing={1.5}><Grid size={6}>{numeric('iq_gain_db', 'generator.iqGain', 'dB')}</Grid><Grid size={6}>{numeric('iq_phase_deg', 'generator.iqPhase', '°')}</Grid></Grid>
            <Grid container spacing={1.5}><Grid size={6}>{numeric('dc_i', 'generator.dcI')}</Grid><Grid size={6}>{numeric('dc_q', 'generator.dcQ')}</Grid></Grid>
            <FormControlLabel label={t('generator.awgn')} control={<Switch checked={config.snr_db !== null} onChange={(_, enabled) => change('snr_db', enabled ? 35 : null)} />} />
            {config.snr_db !== null && numeric('snr_db', 'generator.snr', 'dB')}
            <FormControlLabel label={t('generator.clipping')} control={<Switch checked={config.clip_db !== null} onChange={(_, enabled) => change('clip_db', enabled ? 8 : null)} />} />
            {config.clip_db !== null && numeric('clip_db', 'generator.clipLevel', 'dB')}
            <Button variant="contained" startIcon={<PlayArrowIcon />} disabled={!canGenerate} onClick={run}>{t(matlink.active ? 'matlink.generateExperiment' : 'generator.applyGenerate')}</Button>
          </Box></AccordionDetails>
        </Accordion>

      </Box>
    </> : <>
    <Paper data-testid="generator-preview-actions" sx={{ p: 2 }}><Stack spacing={1.25}>
      <Typography variant="h2" sx={{ overflowWrap: 'anywhere' }}>{savedDataset ? t('generator.useDataset', { name: savedDataset.name }) : t('generator.next')}</Typography>
      <Typography variant="body2" color="text.secondary">{t('generator.batchNext')}</Typography>
      <Stack direction="row" useFlexGap sx={{ gap: 1, flexWrap: 'wrap' }}>
        <Button variant="contained" endIcon={<ArrowForwardIcon />} disabled={stale || !result || !selected.length || working} component={RouterLink} to={'/pa-library?' + new URLSearchParams({ input: workflow.state.inputId ?? result?.signal_id ?? '', ...(savedDataset ? { dataset: savedDataset.id } : {}) })}>{t('paInput.next')}</Button>
        <Button variant="outlined" endIcon={<ArrowForwardIcon />} disabled={stale || !result || working} component={RouterLink} to={result ? analyzerLink('generated', result.signal_id, 'input', 'raw-v1', savedDataset?.id) : '#'}>{t('analyzer.open')}</Button>
        {savedDataset && <Button startIcon={<DownloadIcon />} disabled={stale || downloading || working} onClick={() => download('/api/v1/signal-generator/datasets/' + savedDataset.id + '/download')}>{t('generator.downloadDataset')}</Button>}
        <Button startIcon={<DownloadIcon />} disabled={stale || !result || downloading || working} onClick={() => result && download('/api/v1/signal-generator/signals/' + result.signal_id + '/input.csv')}>{t('paInput.csv')}</Button>
        <Button startIcon={<DownloadIcon />} disabled={stale || !result || downloading || working} onClick={() => result && download('/api/v1/signal-generator/signals/' + result.signal_id + '/metadata.json')}>{t('paInput.metadata')}</Button>
        <Button component={RouterLink} to="/datasets?guide=start">{t('generator.useMeasured')}</Button>
      </Stack>
      {stale && !!Object.keys(generatedIds).length && <Typography variant="caption" color="warning.main">{t('generator.stale')}</Typography>}
      {working && <LinearProgress aria-label={t('generator.generating')} />}
      {(generate.isError || !!error) && <ErrorState error={failure} lines={failureLines} />}
    </Stack></Paper>
    <Stack spacing={1.5} sx={{ minWidth: 0 }}>
      {!!previewId && <TextField select size="small" label={t('generator.previewSignal')} value={previewId} onChange={e => setPreviewPresetId(e.target.value)} sx={{ width: '100%', maxWidth: 640 }}>
        {Object.keys(generatedIds).map(id => <MenuItem key={id} value={id}>{labelOf(id)}</MenuItem>)}
      </TextField>}
      {preview.isError ? <ErrorState error={preview.error} onRetry={() => void preview.refetch()} /> : result ? <SignalGeneratorPlots result={result} stale={stale} name={previewId && isTestModel(result.config) ? labelOf(previewId) : undefined} /> : preview.isFetching ? <LoadingState /> : <Paper sx={{ p: 4, minHeight: 260, textAlign: 'center' }}><GraphicEqIcon sx={{ fontSize: 48, color: 'primary.main', mb: 2 }} /><Typography variant="h2">{t('generator.firstPreview')}</Typography><Button component={RouterLink} to="/signal-generator" variant="contained" sx={{ mt: 2 }}>{t('generator.editSetup')}</Button></Paper>}
    </Stack>
    </>)}
  </Stack>
}
