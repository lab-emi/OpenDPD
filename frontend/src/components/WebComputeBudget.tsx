import Alert from '@mui/material/Alert'
import { useSession } from '@/api/hooks'
import { formatDuration, t } from '@/i18n'

/** Admission and foreground activity refresh this snapshot without a keepalive. */
export function WebComputeBudget() {
  const budget = useSession(true).data?.compute_budget
  if (!budget) return null
  if (budget.remaining_runs === 0) return <Alert severity="warning">{t('web.runsSpent')}</Alert>
  return budget.remaining_seconds > 0
    ? <Alert severity="info">{t('web.computeBudget', {
      left: formatDuration(budget.remaining_seconds), limit: budget.remaining_runs,
      duration: formatDuration(budget.run_seconds),
    })}</Alert>
    : <Alert severity="warning">{t('web.computeSpent')}</Alert>
}
