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
import { useGeneratedSignal, useLoadPAStandardSignal, usePAStandardCatalog, useSignalDataset } from '@/api/signalGenerator'
import { formatNumber, t } from '@/i18n'
import { SignalGeneratorPlots } from './SignalGeneratorPlots'
import { ErrorState, LoadingState } from './StateBlock'

const GROUPS = { nr: '5G NR', wifi: 'Wi-Fi', qam: 'SC-QAM' } as const

export function PAStandardSignals({ datasetId, showPreview }: { datasetId: string | null; showPreview: boolean }) {
  const navigate = useNavigate()
  const catalog = usePAStandardCatalog()
  const load = useLoadPAStandardSignal()
  const saved = useSignalDataset(datasetId)
  const dataset = saved.data
  const source = dataset?.signals.length === 1 && dataset.signals[0]?.origin === 'reference' ? dataset.signals[0] : undefined
  const preview = useGeneratedSignal(source?.source.source_id ?? null)
  const [selected, setSelected] = useState<string>()
  const [rateInput, setRate] = useState<string>()
  const [downloadError, setDownloadError] = useState<unknown>(null)
  const [downloading, setDownloading] = useState(false)
  const previous = preview.data?.config
  const signal = catalog.data?.signals.find(entry => entry.signal_id === (selected ?? previous?.preset_id)) ?? catalog.data?.signals[0]
  const samplesPerSymbol = signal?.samples_per_symbol
  const savedRate = previous && previous.preset_id === signal?.signal_id && samplesPerSymbol
    ? String(previous.sample_rate_hz / samplesPerSymbol / 1e6) : '20'
  const rate = rateInput ?? savedRate
  const symbolRateHz = samplesPerSymbol ? Number(rate) * 1e6 : undefined
  const validRate = symbolRateHz === undefined || (Number.isFinite(symbolRateHz) && symbolRateHz >= 1 && symbolRateHz <= 500e6)

  if (catalog.isError) return <ErrorState error={catalog.error} onRetry={() => void catalog.refetch()} />
  if (!catalog.data || !signal) return <LoadingState />
  if (showPreview && saved.isError) return <ErrorState error={saved.error} onRetry={() => void saved.refetch()} />
  if ((datasetId && saved.isPending) || (source && preview.isPending)) return <LoadingState />

  const { repository_url, paper_url, dataset_url, signals } = catalog.data
  const sampleRateHz = symbolRateHz != null && samplesPerSymbol != null ? symbolRateHz * samplesPerSymbol : signal.sample_rate_hz
  const bandwidthHz = symbolRateHz != null && signal.rolloff != null ? symbolRateHz * (1 + signal.rolloff) : signal.bandwidth_hz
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
          load.mutate({ signal_id: signal.signal_id, symbol_rate_hz: symbolRateHz }, { onSuccess: result => {
            if (result.dataset_id) navigate('/signal-generator/preview?' + new URLSearchParams({ family: 'pa-standard', dataset: result.dataset_id }))
          } })
        }}>
        {t('paStandard.load')}
      </Button>
    </Stack></Paper>}
    {showPreview && !source && <Paper sx={{ p: 2 }}>
      <Typography>{t('paStandard.intro')}</Typography>
    </Paper>}
    {load.isPending && <LinearProgress aria-label={t('paStandard.load')} />}
    {load.isError && <ErrorState error={load.error} />}
    {showPreview && preview.isError && <ErrorState error={preview.error} onRetry={() => void preview.refetch()} />}
    {showPreview && dataset && source && preview.data && <>
      <Paper sx={{ p: { xs: 1.5, md: 2 } }}><Stack spacing={1.5}>
        <Typography variant="h2" sx={{ overflowWrap: 'anywhere' }}>{t('generator.useDataset', { name: dataset.name })}</Typography>
        <Stack direction="row" useFlexGap sx={{ gap: 1, flexWrap: 'wrap' }}>
          <Button variant="contained" endIcon={<ArrowForwardIcon />} component={RouterLink}
            to={'/pa-library?' + new URLSearchParams({ input: preview.data.signal_id, dataset: dataset.dataset_id })}>{t('paInput.next')}</Button>
          <Button variant="outlined" component={RouterLink} to={analyzerLink('generated', preview.data.signal_id, 'input', 'raw-v1', dataset.dataset_id)}>{t('analyzer.open')}</Button>
          <Button startIcon={<DownloadIcon />} disabled={downloading} onClick={() => download(dataset.dataset_id)}>{t('generator.downloadDataset')}</Button>
        </Stack>
        {!!downloadError && <ErrorState error={downloadError} />}
      </Stack></Paper>
      <SignalGeneratorPlots result={preview.data} stale={false} name={source.label} />
    </>}
  </Stack>
}
