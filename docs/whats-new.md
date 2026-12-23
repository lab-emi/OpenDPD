# Release history

## OpenDPD 2.5.0

Start with the [upgrade notes](releases/2.5.0.md#read-before-upgrading) and [installation instructions](install.md). Python 3.11 is the minimum supported version.

- **Repeated experiments.** Compare several DPD models against the same PA for each seed. The [six-model tutorial](tutorials/multi-seed.md) covers planning, resuming, checking for missing seeds and reporting variation.
- **Hosted Studio.** The [public service](guides/server-load.md) allows up to 36 ordinary submissions in a temporary workspace. Each can use up to an hour, within a four-hour total and the workspace expiry time.
- **Training and inference.** Check [device support](releases/support-matrix.md) and [Apple GPU recommendations](performance/apple-silicon.md). The run record identifies the device and PyTorch version. Review output power alongside DPD metrics to catch apparent gains from back-off.
- **Artifacts.** Scripts that read generated CSV files and plots need the [updated paths](visualization.md). See the [complete release notes](releases/2.5.0.md) before reusing earlier results.

## Earlier releases

Use these records to reproduce an older environment. Their commands, quotas and support statements describe the release shown.

| Series | Release notes, newest first |
| --- | --- |
| 2.4 | [2.4.3](releases/2.4.3.md) · [2.4.2](releases/2.4.2.md) · [2.4.1](releases/2.4.1.md) · [2.4.0](releases/2.4.0.md) |
| 2.3 | [2.3.1](releases/2.3.1.md) · [2.3.0](releases/2.3.0.md) |
| 2.2 | [2.2.18](releases/release-notes-2.2.18.md) · [2.2.17](releases/release-notes-2.2.17.md) · [2.2.16](releases/release-notes-2.2.16.md) · [2.2.15](releases/release-notes-2.2.15.md) · [2.2.14](releases/release-notes-2.2.14.md) · [2.2.13](releases/release-notes-2.2.13.md) · [2.2.12](releases/release-notes-2.2.12.md) |
| 2.2 | [2.2.11](releases/release-notes-2.2.11.md) · [2.2.10](releases/release-notes-2.2.10.md) · [2.2.9](releases/release-notes-2.2.9.md) · [2.2.8](releases/release-notes-2.2.8.md) · [2.2.7](releases/release-notes-2.2.7.md) · [2.2.6](releases/release-notes-2.2.6.md) |
| 2.2 | [2.2.5](releases/release-notes-2.2.5.md) · [2.2.4](releases/release-notes-2.2.4.md) · [2.2.3](releases/release-notes-2.2.3.md) · [2.2.2](releases/release-notes-2.2.2.md) · [2.2.1](releases/release-notes-2.2.1.md) · [2.2.0](releases/release-notes-2.2.0.md) |

For earlier tags and downloads, see [GitHub Releases](https://github.com/lab-emi/OpenDPD/releases). For the original paper environments and published configurations, see [Reproducing published results](reproducing.md).
