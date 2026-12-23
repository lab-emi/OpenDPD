import Alert from '@mui/material/Alert'
import AlertTitle from '@mui/material/AlertTitle'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import CircularProgress from '@mui/material/CircularProgress'
import Paper from '@mui/material/Paper'
import Typography from '@mui/material/Typography'
import type { ReactNode } from 'react'
import { ApiConnectionError, ApiError, WEB_MODE } from '@/api/client'
import { formatTime, message as localize, t } from '@/i18n'

/** The four non-happy states every list/detail must render (UX spec §2). */

export function LoadingState({ label = t('state.loading') }: { label?: string }) {
  return (
    <Box role="status" aria-live="polite" sx={{ display: 'flex', alignItems: 'center', gap: 1.5, p: 3 }}>
      <CircularProgress size={20} aria-hidden />
      <Typography color="text.secondary">{label}</Typography>
    </Box>
  )
}

export function EmptyState({ title = t('state.empty.title'), body, action }: { title?: string; body?: string; action?: ReactNode }) {
  return (
    <Paper sx={{ p: 3, textAlign: 'center' }} data-state="empty">
      <Typography variant="h3" component="p" gutterBottom>
        {title}
      </Typography>
      {body && (
        <Typography color="text.secondary" sx={{ mb: action ? 2 : 0 }}>
          {body}
        </Typography>
      )}
      {action}
    </Paper>
  )
}

function describeError(error: unknown): { message: string; hint: string | null } {
  if (error instanceof ApiConnectionError) return { message: t('web.connection.body', { origin: error.origin }), hint: t('web.connection.hint') }
  if (error instanceof ApiError) return { message: `${localize(error.message)} (${error.code})`, hint: error.hint ? localize(error.hint) : null }
  if (error instanceof Error) return { message: localize(error.message), hint: null }
  return { message: localize(String(error)), hint: null }
}

/** `lines` replace the one-line message when the refusal itself carries the detail (one readable line per field). */
export function ErrorState({ error, onRetry, lines }: { error: unknown; onRetry?: () => void; lines?: string[] }) {
  const { message, hint } = describeError(error)
  return (
    <Alert
      severity="error"
      data-state="error"
      action={
        onRetry && (
          <Button color="inherit" size="small" onClick={onRetry}>
            {t('state.error.retry')}
          </Button>
        )
      }
    >
      <AlertTitle>{t(error instanceof ApiConnectionError ? 'web.connection.title' : 'state.error.title')}</AlertTitle>
      {lines?.length ? lines.map(line => <Typography key={line} variant="body2">{line}</Typography>) : message}
      {hint && <Typography variant="body2">{hint}</Typography>}
    </Alert>
  )
}

export function DisconnectedState({ lastUpdate, onRefresh }: { lastUpdate: Date | null; onRefresh: () => void }) {
  const time = lastUpdate ? formatTime(lastUpdate) : t('common.na')
  return (
    <Alert
      severity="warning"
      role="status"
      data-state="disconnected"
      action={
        <Button color="inherit" size="small" onClick={onRefresh}>
          {t('state.disconnected.refresh')}
        </Button>
      }
    >
      <AlertTitle>{t('state.disconnected.title')}</AlertTitle>
      {t(WEB_MODE ? 'state.disconnected.body' : 'state.disconnected.local', { time })}
    </Alert>
  )
}
