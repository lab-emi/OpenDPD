import { WebComputeBudget } from '@/components/WebComputeBudget'
import { RunTable } from '@/components/RunTable'
import Alert from '@mui/material/Alert'
import Button from '@mui/material/Button'
import Link from '@mui/material/Link'
import Stack from '@mui/material/Stack'
import TablePagination from '@mui/material/TablePagination'
import TextField from '@mui/material/TextField'
import ToggleButton from '@mui/material/ToggleButton'
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup'
import Typography from '@mui/material/Typography'
import { useEffect, useEffectEvent, useState } from 'react'
import { Link as RouterLink, useSearchParams } from 'react-router'
import { useCustomDatasetImports, useDatasetName, useImportPackage, useRunCount, useRuns } from '@/api/hooks'
import { WEB_MODE } from '@/api/client'
import type { RunStatus } from '@/api/types'
import { message, t } from '@/i18n'
import { statusLabel } from '@/components/StatusChip'
import { EmptyState, ErrorState, LoadingState } from '@/components/StateBlock'
import { ExperimentTasks } from '@/components/ExperimentTasks'

const FILTERS: Array<RunStatus | 'all'> = ['all', 'running', 'queued', 'succeeded', 'failed', 'cancelled', 'interrupted']

/** Package import: a hidden file input behind a button; the report says what arrived and what is still missing. */
function ImportPackage() {
  const customDatasets = useCustomDatasetImports() && !WEB_MODE
  const importPackage = useImportPackage()
  const datasetName = useDatasetName()
  const report = importPackage.data
  const missing = report?.missing ?? []
  const imported = report?.imported_runs ?? []
  return (
    <Stack spacing={1} sx={{ alignItems: 'flex-start' }}>
      <Button component={customDatasets ? 'label' : 'button'} variant="outlined" disabled={!customDatasets || importPackage.isPending} title={t('experiments.import.help')}>
        {t('experiments.import')}{!customDatasets && ` · ${t('common.comingSoon')}`}
        {customDatasets && <input
          hidden
          type="file"
          accept="application/zip,.zip"
          data-testid="import-package"
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) importPackage.mutate(f)
            e.target.value = ''
          }}
        />}
      </Button>
      {importPackage.isError && <ErrorState error={importPackage.error} />}
      {report && (
        <Alert severity={missing.length > 0 ? 'warning' : 'success'} data-testid="import-report">
          {t('experiments.import.done', { runs: imported.join(', '), dataset: datasetName(report.dataset_id), status: message(report.dataset_status) })} {message(report.note)}
          {missing.length > 0 && (
            <Typography variant="body2" component="div" sx={{ mt: 1 }}>
              <strong>{t('experiments.import.missing')}:</strong>
              <ul style={{ margin: '4px 0 0', paddingLeft: 18 }}>
                {missing.map((line) => (
                  <li key={line}>{message(line)}</li>
                ))}
              </ul>
              <code>{report.evaluate_command}</code>
            </Typography>
          )}
          <Typography variant="body2" component="div" sx={{ mt: 1 }}>
            <Link component={RouterLink} to={`/runs/${encodeURIComponent(report.run_id)}`}>
              {t('experiments.import.open')}
            </Link>
          </Typography>
        </Alert>
      )}
    </Stack>
  )
}

const PAGE_SIZES = [25, 50, 100]

export function ExperimentsPage() {
  const [params, setParams] = useSearchParams()
  const raw = params.get('status')
  const filter: RunStatus | 'all' = FILTERS.includes(raw as RunStatus) ? (raw as RunStatus) : 'all'
  const q = params.get('q') ?? ''
  const page = Math.max(0, Number(params.get('page') ?? 0) || 0)
  const sizeParam = Number(params.get('size') ?? 50)
  const size = PAGE_SIZES.includes(sizeParam) ? sizeParam : 50
  const [search, setSearch] = useState({ query: q, draft: q })
  if (search.query !== q) setSearch({ query: q, draft: q })
  const { draft } = search
  const update = (patch: Record<string, string | null>) => {
    const next = new URLSearchParams(params)
    for (const [k, v] of Object.entries(patch)) {
      if (v === null || v === '' || (k === 'page' && v === '0') || (k === 'size' && v === '50') || (k === 'status' && v === 'all')) next.delete(k)
      else next.set(k, v)
    }
    setParams(next)
  }
  const updateSearch = useEffectEvent((value: string) => update({ q: value, page: null }))
  // the search is server side; typing is debounced so a 1000-run history is not queried per keystroke
  useEffect(() => {
    if (draft === q) return
    const timer = window.setTimeout(() => updateSearch(draft), 300)
    return () => window.clearTimeout(timer)
  }, [draft, q])
  const status = filter === 'all' ? undefined : filter
  const runs = useRuns(status, { q: q || undefined, limit: size, offset: page * size })
  const count = useRunCount(status, q || undefined)
  return (
    <Stack spacing={2}>
      <Stack sx={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }} direction="row" useFlexGap>
        <Typography variant="h1">{t('experiments.title')}</Typography>
      </Stack>
      {WEB_MODE && <WebComputeBudget />}
      <ExperimentTasks />
      {!WEB_MODE && <Button component={RouterLink} to="/sweeps" sx={{ alignSelf: 'flex-start' }}>{t('sweep.title')}</Button>}
      <ImportPackage />
      <Stack direction="row" spacing={2} useFlexGap sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
        <ToggleButtonGroup
          size="small"
          sx={{ flexWrap: 'wrap', gap: .5, '& .MuiToggleButtonGroup-grouped': { m: 0, border: '1px solid', borderColor: 'divider', borderRadius: 1 } }}
          exclusive
          value={filter}
          aria-label={t('experiments.columns.status')}
          onChange={(_, v: RunStatus | 'all' | null) => {
            if (v) update({ status: v, page: null })
          }}
        >
          {FILTERS.map((f) => (
            <ToggleButton key={f} value={f}>
              {f === 'all' ? t('experiments.filter.all') : statusLabel(f)}
            </ToggleButton>
          ))}
        </ToggleButtonGroup>
        <TextField size="small" label={t('experiments.search')} value={draft} onChange={(e) => setSearch({ query: q, draft: e.target.value })} slotProps={{ htmlInput: { 'aria-label': t('experiments.search') } }} sx={{ width: 260, maxWidth: '100%' }} />
      </Stack>
      {runs.isPending ? (
        <LoadingState />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 && page === 0 ? (
        q ? (
          <EmptyState body={t('experiments.noMatch', { q })} />
        ) : (
          <EmptyState body={t('experiments.empty')} />
        )
      ) : (
        <>
          <RunTable runs={runs.data} />
          <TablePagination
            component="div"
            sx={{ '& .MuiTablePagination-toolbar': { flexWrap: 'wrap', justifyContent: 'flex-end', px: 0 }, '& .MuiTablePagination-spacer': { display: 'none' }, '& .MuiTablePagination-actions': { ml: 1 } }}
            count={count.data?.count ?? -1}
            page={page}
            rowsPerPage={size}
            rowsPerPageOptions={PAGE_SIZES}
            onPageChange={(_, p) => update({ page: String(p) })}
            onRowsPerPageChange={(e) => update({ size: e.target.value, page: null })}
            getItemAriaLabel={(type) => t(`experiments.page.${type}` as 'experiments.page.next')}
          />
        </>
      )}
    </Stack>
  )
}
