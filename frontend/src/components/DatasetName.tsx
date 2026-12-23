import { useDatasetName } from '@/api/hooks'

/** The name of a dataset; its internal id stays available as the tooltip. */
export function DatasetName({ id }: { id: string | null | undefined }) {
  return <span title={id ?? undefined}>{useDatasetName()(id)}</span>
}
