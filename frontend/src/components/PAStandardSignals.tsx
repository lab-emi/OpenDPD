import ArrowForwardIcon from '@mui/icons-material/ArrowForward'
import DownloadIcon from '@mui/icons-material/Download'
import Button from '@mui/material/Button'
import LinearProgress from '@mui/material/LinearProgress'
import Link from '@mui/material/Link'
import ListSubheader from '@mui/material/ListSubheader'
import MenuItem from '@mui/material/MenuItem'
import Paper from '@mui/material/Paper'
import Stack from '@mui/material/Stack'
import TextField from '@mui/material/TextField'
import Typography from '@mui/material/Typography'
import { useState } from 'react'
import { Link as RouterLink, useNavigate } from 'react-router'
import { downloadFile } from '@/api/client'
import { analyzerLink } from '@/api/signalAnalyzer'
import { useGeneratedSignal, useLoadPAStandardSignal, usePAStandardCatalog } from '@/api/signalGenerator'
import { formatNumber, t } from '@/i18n'
import { SignalGeneratorPlots } from './SignalGeneratorPlots'
import { ErrorState, LoadingState } from './StateBlock'

const GROUPS = { nr: '5G NR', wifi: 'Wi-Fi', qam: 'SC-QAM' } as const

export function PAStandardSignals({ active, showPreview }: { active: boolean; showPreview: boolean }) {
  const navigate = useNavigate()
  const catalog = usePAStandardCatalog(active)
  const load = useLoadPAStandardSignal()
  const [selected, setSelected] = useState('')
  const [rate, setRate] = useState('20')
  const [downloadError, setDownloadError] = useState<unknown>(null)
  const [downloading, setDownloading] = useState(false)
  const signal = catalog.data?.signals.find(entry => entry.signal_id === selected) ?? catalog.data?.signals[0]
  const samplesPerSymbol = signal?.samples_per_symbol
  const symbolRateHz = samplesPerSymbol ? Number(rate) * 1e6 : undefined
  const validRate = symbolRateHz === undefined || (Number.isFinite(symbolRateHz) && symbolRateHz >= 1 && symbolRateHz <= 500e6)
  const loaded = load.variables?.signal_id === signal?.signal_id && load.variables?.symbol_rate_hz === symbolRateHz ? load.data : undefined
  const preview = useGeneratedSignal(active && showPreview && loaded ? loaded.signal_id : null)

  if (!active) return null
  if (catalog.isError) return <ErrorState error={catalog.error} onRetry={() => void catalog.refetch()} />
  if (!catalog.data || !signal) return <LoadingState />

  const { repository_url, paper_url, dataset_url, signals } = catalog.data
  const sampleRateHz = symbolRateHz != null && samplesPerSymbol != null ? symbolRateHz * samplesPerSymbol : signal.sample_rate_hz
  const bandwidthHz = symbolRateHz != null && signal.rolloff != null ? symbolRateHz * (1 + signal.rolloff) : signal.bandwidth_hz
  const datasetId = loaded?.dataset_id
  const download = (id: string) => {
    setDownloadError(null)
    setDownloading(true)
    void downloadFile('/api/v1/signal-generator/datasets/' + id + '/download').catch(setDownloadError).finally(() => setDownloading(false))
  }

  return <Stack spacing={2} data-testid="pa-standard-signals">
    {!showPreview && <Paper sx={{ p: { xs: 1.5, md: 2 } }}><Stack spacing={2}>
      <Typography variant="body2">{t('paStandard.intro')}</Typography>
      <Stack direction="row" useFlexGap sx={{ gap: 2, flexWrap: 'wrap' }}>
        <Link href={repository_url} target="_blank" rel="noreferrer">{t('paStandard.repository')}</Link>
        <Link href={paper_url} target="_blank" rel="noreferrer">{t('paStandard.paper')}</Link>
        <Link href={dataset_url} target="_blank" rel="noreferrer">{t('paStandard.dataset')}</Link>
      </Stack>
      <Stack direction={{ xs: 'column', md: 'row' }} spacing={2} sx={{ alignItems: 'start' }}>
        <TextField select fullWidth label={t('paStandard.waveform')} value={signal.signal_id} disabled={load.isPending}
          onChange={event => { setSelected(event.target.value); load.reset(); setDownloadError(null) }}>
          {Object.entries(GROUPS).flatMap(([group, label]) => [
            <ListSubheader key={group}>{label}</ListSubheader>,
            ...signals.filter(entry => entry.family === group).map(entry => <MenuItem key={entry.signal_id} value={entry.signal_id} sx={{ whiteSpace: 'normal' }}>{entry.label}</MenuItem>),
          ])}
        </TextField>
        {samplesPerSymbol != null && <TextField fullWidth type="number" label={t('paStandard.symbolRate')} value={rate}
          disabled={load.isPending} error={!validRate} helperText={t('paStandard.symbolRateHelp')}
          slotProps={{ htmlInput: { min: .000001, max: 500, step: 'any' } }}
          sx={{ maxWidth: { md: 280 } }} onChange={event => { setRate(event.target.value); load.reset(); setDownloadError(null) }} />}
      </Stack>
      {validRate && sampleRateHz != null && bandwidthHz != null && <Typography variant="body2" color="text.secondary">
        {formatNumber(signal.n_samples)} I/Q · {formatNumber(sampleRateHz / 1e6)} MS/s · {formatNumber(bandwidthHz / 1e6)} MHz
        {' · '}{t('paStandard.publishedPapr', { value: formatNumber(signal.published_papr_db) })}
      </Typography>}
      <Button variant="contained" endIcon={<ArrowForwardIcon />} sx={{ alignSelf: 'start' }} disabled={load.isPending || !validRate}
        onClick={() => {
          setDownloadError(null)
          load.mutate({ signal_id: signal.signal_id, symbol_rate_hz: symbolRateHz })
          navigate('/signal-generator/preview?family=pa-standard')
        }}>
        {t('paStandard.load')}
      </Button>
    </Stack></Paper>}
    {showPreview && !loaded && !load.isPending && !load.isError && <Paper sx={{ p: 2 }}>
      <Typography variant="h2">{t('generator.firstPreview')}</Typography>
    </Paper>}
    {load.isPending && <LinearProgress aria-label={t('paStandard.load')} />}
    {load.isError && <ErrorState error={load.error} />}
    {preview.isError && <ErrorState error={preview.error} onRetry={() => void preview.refetch()} />}
    {loaded && preview.isFetching && !preview.data && <LoadingState />}
    {showPreview && loaded && preview.data && <>
      <Paper sx={{ p: { xs: 1.5, md: 2 } }}><Stack spacing={1.5}>
        <Typography variant="h2" sx={{ overflowWrap: 'anywhere' }}>{t('generator.useDataset', { name: loaded.dataset_name ?? loaded.name })}</Typography>
        <Stack direction="row" useFlexGap sx={{ gap: 1, flexWrap: 'wrap' }}>
          <Button variant="contained" endIcon={<ArrowForwardIcon />} component={RouterLink}
            to={'/pa-library?' + new URLSearchParams({ input: loaded.signal_id, ...(datasetId ? { dataset: datasetId } : {}) })}>{t('paInput.next')}</Button>
          <Button variant="outlined" component={RouterLink} to={analyzerLink('generated', loaded.signal_id, 'input', 'raw-v1', datasetId ?? undefined)}>{t('analyzer.open')}</Button>
          {datasetId && <Button startIcon={<DownloadIcon />} disabled={downloading} onClick={() => download(datasetId)}>{t('generator.downloadDataset')}</Button>}
        </Stack>
        {!!downloadError && <ErrorState error={downloadError} />}
      </Stack></Paper>
      <SignalGeneratorPlots result={preview.data} stale={false} name={signal.label} />
    </>}
  </Stack>
}
