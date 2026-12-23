# Hosting OpenDPD Studio

[Studio](https://opendpd.com/studio/) runs a static client and a separate compute service. For session limits and practical examples, start with [Compute time and workspace cleanup](../guides/server-load.md).

## Request path

The `opendpd-site` Cloudflare Worker serves the homepage and Studio assets. GitHub Actions builds those files from the website repository and a reviewed OpenDPD revision. The documentation site at `lab-emi.github.io/OpenDPD/` has a separate deployment. Updating the documentation or the GitHub Pages build alone does not update the Worker.

The client calls `https://api.opendpd.com` through a named tunnel. Dataset analysis, preprocessing and CPU execution run in a dedicated QEMU VM. The VM owns every session. A private agent on the host pulls CUDA jobs from the VM and runs each in an isolated container.

```text
Browser ──HTTPS──> Cloudflare Worker: opendpd.com/studio/
   └──────HTTPS──> Cloudflare: api.opendpd.com/api/v1/…
                         │ named tunnel, outbound connection from host
                  cloudflared (opendpd-tunnel user)
                         │ 127.0.0.1:18765
                  QEMU (opendpd-sandbox user, restrict=on)
                         │ guest :8765
                  Public API boundary (worker user)
                         ├── random session A / private database / supervisor
                         └── random session B / private database / supervisor
                                   └── global FIFO compute slot
                  Private /_gpu API (not in Tunnel ingress)
                         ▲ authenticated pull via 127.0.0.1:18765
                  Host GPU agent (no listening socket)
                         └── one restricted CUDA container / one temporary job
```

## Sessions and deletion

**Use random session directories, never an IP address as a workspace identity.**
People behind a university, company, mobile network or VPN can share an IP.
An IP also changes and is not an authentication credential. Two visitors using
the same IP receive independent workspaces and cannot list or download each
other's files. A browser tab stores its random bearer token in `sessionStorage`;
tokens are sent only in the Authorization header, never in links or query strings.
The API normally retains only token hashes in memory. During admission it temporarily retains the new session capability for at most three minutes so that a lost response can be retried without creating another workspace; the first authenticated request immediately discards that plaintext copy. A token is not bound to an IP.

```text
/run/opendpd-web/                    # private 2 GiB tmpfs, no swap
  sessions/<random 48-hex id>/       # permissions 0700
    lease.json                      # fixed expiry, no raw IP or token
    workspace/                      # inputs, preprocessing, runs, exports, cache
  service-tmp/                      # shared library temporary files
```

### Admission

`POST /api/v1/web/sessions` accepts an empty JSON object. The web client generates a 256-bit ticket and stores it in tab-scoped sessionStorage before the first request, sending it as `Authorization: Queue <ticket>`. The server hashes it and bounds waiting tickets before creating any workspace. A client without a ticket receives one if queued. Responses use **201** for admission (session bearer and fixed expiry) or **202** for waiting (position, capacity/storage/cleanup reason, five-second retry delay). Credentials are excluded from React Query data, URLs, telemetry and logs.

Each live ticket preserves FIFO position, refreshes its three-minute lease and reserves no worker, dataset directory or CPU task. A dropped admission response can be replayed with the same ticket; after the first authenticated request, replay returns `queue_expired` rather than exposing an acknowledged session token. Expired tickets rejoin at the back; shutdown discards the in-memory queue. `POST /web/queue/cancel` requires the same queue credential and removes only that ticket or its still-unclaimed admission. A queue credential cannot access workspace routes or the private GPU bridge.

`POST /web/sessions/end` requires the normal session bearer. It marks that workspace closed immediately; expiry maintenance waits for in-flight operations before deleting it. The UI requires explicit confirmation before this destructive action. A later queue poll can reclaim the closed slot immediately after requests finish.

### Expiry

**Two hours without foreground activity expire every temporary workspace in the creation-IP group.** Groups use the existing ephemeral IP HMAC (IPv6 /48); they never grant access to another workspace. A valid session remains in its original group when its client changes network. Session creation and authenticated `POST /api/v1/web/activity` initialize or renew the group. Reads, waiting-room polling and running jobs do not renew it. An expired group is revoked before a new admission can initialize another lease, so later activity cannot revive old credentials. The browser coalesces foreground events to one report per minute and sends no periodic keepalive for untouched tabs.

All sessions also expire at the next **11:55 or 23:55 UTC** hard cutoff. New sessions pause until 12:00 or 00:00 UTC, respectively.
Every five seconds the API stops expired workspaces and deletes their files.
Independently, a systemd timer at **11:59 and 23:59 UTC** restarts the entire API cgroup:
it terminates remaining requests and workers, then discards its private tmpfs.
The stop timeout is 20 seconds with SIGKILL as the final fallback. This leaves
margin before any session data reaches 12 hours. Sessions do not get a fresh
12 hours when they are accessed or when new files are generated. Late visitors
therefore have a shorter session; the persistent top bar displays the earlier inactivity or scheduled cleanup start in UTC, with local time in its tooltip. Authenticated session responses include `server_time`, `idle_expires_at` and `inactivity_seconds`, while `expires_at` remains the hard deadline. At the client deadline, a session read checks whether another workspace renewed the shared group before discarding credentials. Active requests can delay individual deletions until the next sweep; the independent reset bounds that delay. Worker shutdown, database close and directory deletion run off the API event loop.

Refreshing a browser or reconnecting within the same tab resumes the existing
session, events and saved plots. Restarting the API or VM discards every session;
there is no recovery across a service restart, backup or persistent user database.

Swap and core dumps are disabled. Do not introduce VM memory snapshots,
hibernation, workspace backups or request-body logging: those would invalidate
the retention design. If the host is suspended across the deadline, the
persistent timer runs on resume; deletion cannot execute while the host is
asleep. Operate this host continuously and keep its clock synchronized.
User-downloaded files and Cloudflare/GitHub platform logs are outside this
server-side file deletion policy. Raw client IPs are not stored by the app;
Cloudflare necessarily processes them at the edge.

## Security and capacity

The public entrypoint is `python -m opendpd.web`, **not** `opendpd gui`.
An explicit route allowlist sits ahead of separate local-app instances; new
desktop routes are not automatically public. Because an id pattern such as
`/datasets/<id>` also matches a static sibling route, routes that must never be
published are listed by name in `policy.NEVER_PUBLIC`, and
`tests/unit/test_public_policy_surface.py` fails if a static route becomes
reachable without being listed. Each app has its own workspace,
SQLite database and supervisor. Read, download, event polling, cancel and retry
requests all resolve within the authenticated workspace.

The host listens for the API and administrative SSH only on loopback, at ports
18765 and 22224. QEMU uses `restrict=on`, no bridge and no guest-initiated Internet
or LAN connections. The guest service and its workers cannot modify source or
the runtime installation. Resource controls apply to the entire service cgroup;
workers inherit a small environment without tunnel credentials.

Cloudflared rewrites the HTTP Host to a private, random origin credential.
The API requires that Host, a trusted direct peer, HTTPS forwarding metadata,
one valid `CF-Connecting-IP`, and exactly the configured browser Origin.
Uvicorn proxy-header handling is disabled, and `X-Forwarded-For` is ignored.
The public hostname alone cannot reach the origin through a forged local
request. Keep the private Host and tunnel credential out of Git, browser builds
and logs. Trusted host administrators remain inside the trust boundary.

CORS uses one explicit origin and no cookies. API responses are `no-store` with
security headers. The frontend has a restrictive CSP; authenticated downloads
reject redirects and foreign origins. Add `frame-ancestors 'none'` as a
Cloudflare response header for `/studio/` because a meta CSP cannot enforce it.

### Resource limits

The table describes **opendpd.com**. For a private installation, check the deployed service settings and the defaults in [WebConfig](https://github.com/lab-emi/OpenDPD/blob/main/opendpd/web/policy.py).

| Limit | Public deployment |
|---|---|
| Live sessions | 256 globally; 64 created per network budget interval |
| Trial inactivity | 2 hours per creation-IP group; foreground activity only; hard scheduled expiry still applies |
| Waiting room | 1,024 pending tickets; 16/network; three-minute heartbeat lease; five-second browser polling |
| HTTP requests | 120/minute per session, 3,600/minute per IP; preflight has a separate 3,600/minute bucket; 32 concurrent globally, 3/session; Uvicorn connection ceiling 128 |
| JSON request body | 64 KiB, at most 512 nested levels, 10-second receive deadline; no multipart |
| Ordinary runs | Up to 36 submissions per workspace, 96 per network and 512 globally per budget interval. At most 2 outstanding jobs per workspace and 128 globally. |
| Heavy API work | 2 concurrent analyses/generations/exports globally; one workspace mutation at a time; cancellation is exempt |
| Concurrent training/inference | 1 globally across every session, oldest queued experiment first |
| Ordinary compute time | 4 hours in total per workspace, up to 1 hour per run. Cleanup can end a job sooner. |
| Public model/training parameters | bounded layers, widths, batches, frames, epochs and threads |
| Storage | 256 MiB/session with bounded route checks and rotating background scans (16 workspaces every five seconds, up to 80 seconds per full pass); **2 GiB hard limit globally**; heavy writers reserve capacity before receiving data, retaining 64 MiB free headroom |
| Files/processes | 64 MiB/file, 256 tasks, 4 CPU equivalents, 6 GiB API cgroup RAM |

IPv6 addresses share a /48 rate-limit bucket. IP quotas use an ephemeral HMAC
key and reset at the UTC day boundary or a service restart, including the twice-daily reset. Thus the production budget interval is at most 12 hours. They discourage abuse but do not identify
people or stop distributed clients. Global concurrency, memory, disk and job
budgets bound the effect of IP rotation. There is no Turnstile implementation;
do not describe this demo as bot-proof. Cloudflare edge controls and monitoring
remain useful for floods that exceed the local admission layer.

The VM has 4 vCPUs and 8 GiB RAM. The host's RTX 4090 Laptop GPU also drives
the desktop, so it is not passed through to QEMU. CUDA is advertised only while
the private agent is healthy and after its exact container image has executed a
real CUDA operation. CPU work continues inside the VM.

### Flexible compute time

The public site enables `OPENDPD_WEB_FLEXIBLE_RUNS=1` on both the VM API and the host GPU agent. The API accounts for submissions and occupied time. The GPU agent also caps container lifetime independently. A change to one side alone cannot safely enable longer CUDA jobs.

| Configuration | Ordinary submissions | Time per job | Shared resources |
| --- | --- | --- | --- |
| Standard defaults, flag unset | 8 | Up to 30 minutes | One compute slot and 256 MiB temporary storage per workspace |
| Flexible mode on the public site | 36 | Up to 60 minutes, capped by the remaining four-hour budget | Same shared slot and storage limits |

Flexible mode requires the standard serial scheduler and base limits. It applies to all temporary workspaces on the deployment. There is no IP exception or browser override. Enable or revert the setting only after [draining the service](#deployment).

For authenticated sessions, `GET /api/v1/session` and foreground activity responses include a `compute_budget` object when flexible mode is enabled. A fresh workspace reports:

```json
{
  "remaining_runs": 36,
  "run_seconds": 3600,
  "remaining_seconds": 14400
}
```

The counter starts when a job takes the slot. Failed and cancelled jobs consume the time they used. Retries take a new submission. Replaying a request with the same idempotency key and configuration returns the original job. If the preceding job spends the last available seconds, the scheduler marks an already queued job interrupted before launch.

[Hosted Arena](../guides/arena-hosted.md) uses its own admission calculation and runtime guard. Its charged units reduce `remaining_runs`. Expiry takes priority over both kinds of work. The [five-seed CLI workflow](../tutorials/headless-cli.md#compare-dpd-models-across-seeds) runs in a separate persistent workspace.

### Shared CUDA execution

OpenDPD 2.5.0 pins PyTorch 2.16.0 in both the CPU wheelhouse and the GPU image. Rebuild both together before activation.

`opendpd-gpu.service` pulls reviewed jobs from `/_gpu/` using a separate random
secret. That path is outside the Tunnel's `^/api/v1/.*$` ingress. The VM also
requires the host-local Host header and refuses Origin/Cloudflare headers on
private operations. It never initiates a network connection back to the host.
Neither a browser session token nor the tunnel Host grants GPU broker access.

Every job receives a fresh 0700 directory on the host agent's **2 GiB tmpfs**,
containing only that tenant's data and experiment dependencies. No credentials,
SQLite database, host home or container-engine socket enter the container.
Transfers enforce regular files, canonical relative paths, member counts and
size limits. Live-output reads use `openat` with `O_NOFOLLOW` for every path
component, including against a running container changing a parent directory.

Podman runs a pinned image as UID 65532 with a read-only root filesystem, all
capabilities dropped, no-new-privileges, no network, 6 GiB memory with no swap,
4 CPU equivalents, 128 processes and 64 MiB per file. The job lease enforces the applicable runtime and session deadline.
OCI logging is disabled: stdout goes only to the temporary workspace. The agent
streams logs, events and snapshots into the VM; final artifacts are copied back
before the supervisor records completion. Each completed, failed or cancelled
job is removed from the host immediately. Stop/restart removes labelled
containers and discards the service's tmpfs. Deadline checks and 30-second
leases stop work if the VM is unavailable or a session expires.

The global FIFO admits **one experiment at a time**, across browser sessions and
IPs. Opening another tab cannot acquire another GPU slot. Users see queued
status and can cancel their own queued or running job. The agent also refuses a
second GPU lease until the previous one finishes. This intentionally favors
predictable memory use over simultaneous kernels from different users.

The 50% PyTorch allocator ceiling and a 4 GiB free-memory admission check leave
headroom for the desktop; they are not hardware memory partitions. This GPU
has no MIG isolation in this deployment. Containers share the host NVIDIA
kernel driver, a weaker boundary than the CPU VM. Only reviewed application
code, built-in datasets and validated numeric CSV data are accepted; enabling arbitrary uploaded code would
require a new isolation design.

The GPU image retains GCC, libc development headers and matching Python development headers because Triton compiles its driver and kernel launchers on first use. A per-container 256 MiB tmpfs at `/run/opendpd-triton`, writable by the unprivileged worker with sticky mode 1777, is executable and supplies `TRITON_CACHE_DIR`. It contains generated libraries and disappears with the container. `/tmp` and `/workspace` remain `noexec`; containers retain disabled networking, a read-only root, no capabilities and the existing resource limits.

Before polling for jobs, the agent runs `python -m opendpd.web.gpu_probe` in the same sandbox with an empty cache. The probe requires Triton acceleration and finite DeltaGRU outputs, input gradients and weight gradients. A missing toolchain or unusable executable cache fails startup instead of advertising unusable GPU capacity. Allow up to 60 seconds for this cold probe. Deploy the agent with the matching release image.

Hosted Arena uses eager execution for the three compiler-heavy recurrent models. This keeps compilation within the isolated cache. Ordinary training retains its supported CUDA optimizations. See [Hosted Arena evaluation](../guides/arena-hosted.md) for the model list.

### Scheduling, telemetry and reconnection

Authenticated `GET /api/v1/system/status` exposes aggregate session/job counts and cached resource samples. A single background sampler per API process reads CPU/RAM every five seconds; the private GPU agent samples host CPU/RAM and GPU 0 and sends validated telemetry to `POST /_gpu/resources`. That endpoint requires the existing private bridge credential and refuses browser origins. Status reads neither run GPU commands nor disclose process names, IPs, workspace identifiers or dataset details. Job counts are cached across viewers; collection errors produce unknown counts instead of zero. Samples older than 20 seconds are stale.

Workspace POST/PUT operations serialize within a tenant; cancellation remains available. Heavy API work has a separate global admission limit, and temporary-space reservations prevent concurrent writers from spending the same free capacity. Cleanup scans run off the event loop and tolerate files atomically replaced by legitimate writers. Failed cleanup still disables new sessions.

One shared supervisor thread polls only workspaces with submitted jobs. The dispatcher reads pending runs once per iteration and chooses the oldest globally; empty workspaces run neither a supervisor loop nor the unavailable local sweep controller. A separate shared resource sampler remains. Admission builds routing tables off the event loop, reserves storage for workspace metadata and skips full quota scans. Maintenance checks expiry on every pass but spreads storage scans across 16 workspaces per pass. Existing heavy-operation limits and the one-job compute semaphore remain in force. See the [historical capacity validation](../performance/studio-2.2.7.md) for measured empty-workspace capacity and its limits.

Job-count snapshots query only the registered supervisors with submitted work, under the same lock as dispatch and retirement. Empty workspace counts are known to be zero; a SQLite failure for actual submitted work remains unknown. Admission acknowledgment uses a direct ticket lookup rather than scanning all waiting tickets for each authenticated request. See the [historical scheduling measurements](../performance/studio-2.2.8.md).

The web client bounds concurrent reads to two, leaving an API slot for Stop.
Reads time out after 30 seconds. Event polls resume from their last sequence,
replay backlog, honor rate-limit backoff and resume when the tab comes online.
A background request failure preserves the existing experiment view. Resync
invalidates the run's snapshots, history and artifacts without submitting a new
experiment; the terminal remains read-only and has a Stop experiment button.
The frontend gives a localized connection error and an explicit Retry action.
Waiting-room admission is the sole automatically retried POST: its capability makes lost-response retries idempotent during the admission lease. Other mutation requests are not automatically retried, and bearer tokens are never sent to an alternate origin. Browser fetch errors cannot by
themselves distinguish DNS, offline, TLS and CORS failures.

Routes load on demand and abandoned query reads are cancelled to release the two-read budget. Hosted idle run lists/counts poll every 30 seconds; active runs retain ten-second list updates and their existing event stream. The activity POST shares the read budget so it cannot consume Stop's reserved slot. It requires the same bearer, origin, trusted proxy and bounded empty JSON body as other authenticated routes, but does not take the dataset-mutation mutex. Activity is client-reported and is a resource-retention policy, not a bot detector.

## Data handling

CSV dataset uploads use a dedicated authenticated, rate-limited endpoint. Files must have a `.csv` suffix and contain UTF-8 comma-separated paired numeric samples: two complex columns or four real I/Q columns, with an optional header. Limits are 25 MiB, 1,000,000 sample rows and four accepted uploads per session. The server scans every row in a private quarantine folder before exposing any preview or import reference. Binary/control bytes, invalid encoding, oversized lines, broken CSV, non-finite samples and formulas/code in data cells are rejected; failed and interrupted partial uploads are deleted immediately. Successful uploads receive a random identifier and SHA-256 proof bound to their session. Import and preview routes only accept those validated sources, and imports reserve workspace capacity before materialisation. Users may correct their own dataset metadata; FFT size (65,536), subchannel count (32), rates and text lengths are bounded, and reference-waveform bindings are forbidden. This validates a restricted data format; it does not execute files or claim antivirus certification.

Dataset/code/package/checkpoint path imports, shell execution, RF control and executable deployment exports remain unavailable publicly. Downloading a generated checkpoint is allowed: the GPU agent sends a size-bounded, checksum-verified snapshot through the authenticated private bridge; browser downloads require the owning session. Downloads read a stable snapshot while newer best weights are saved atomically. After success the same control downloads the final selected model (best validation score). All generated and uploaded copies remain under the existing expiry policy.

Export GET routes share the heavy-work budget. JSON bodies are bounded and read before reserving compute/storage; CSV uploads retain a timeout and one heavy request per network. Each network has at most six in-flight requests and one heavy request. Export files are cached and workspace locks do not serialize different tenants. The 65,536-entry session-budget table refuses only new networks when full; IPv6 addresses share a /48 budget. A distributed attacker can still consume finite service capacity; edge rate limiting remains necessary.

GPU inputs accept only data/artifact layouts. Container entry points use Python safe-path mode from `/`; live reads and final output walks anchor every untrusted path component to directory descriptors. The container is removed before output collection. The host agent remains rootful, so this boundary still requires operational defense in depth.

### Signal inspection and generation

The explicit public allowlist includes signal-source listing, analysis and numeric CSV upload. Signal uploads use the same trusted-origin, bearer, body streaming, timeout and quarantine boundary as paired CSV uploads, with a separate validated array store. Every field is checked before publication; limit 25 MiB, eight columns, two million numeric fields and one million rows. Storage is reserved before upload, and each workspace retains at most 16 such signals.

Analysis uses at most one million selected samples, a 16,384-point PSD and a bounded 256 × 128 spectrogram display. Requests occupy the shared heavy-computation limit and workspace mutation mutex, with a per-network rate limit. They do not reserve disk because analysis itself writes no files. Source identifiers resolve only within the authenticated workspace; unavailable-source errors disclose no host paths. Status and cancellation remain usable while numeric capacity is full.

`POST /signal-generator/batches` accepts up to 16 distinct presets and four million total samples. `POST /pa-library/datasets` validates all sources before registering any datasets, simulates each at its own sample rate, and saves a collection. Captures use ordinary versioned dataset storage so existing training/evaluation operates on one selected capture with truthful frequency metadata. The first capture is the parent; other captures refer to its ID. The parent manifest records membership, sample counts and independent sample rates. Failed registration removes only datasets created by that operation.

Both operations have explicit public allowlist entries, schema validation, per-IP rates, shared numeric admission and aggregate disk estimates. Custom-dataset capability gating also covers the one-step endpoint. Authenticated `GET /datasets/{id}/download` returns a CSV or collection ZIP and shares heavy-read admission. `collection=false` selects a single capture/version. Export reads verify file membership and hashes; generated replay source is frozen and hash checked, never evaluated by the server. Response completion removes temporary export files. No user-supplied executable code is accepted.

The [reference waveform catalogue](../guides/signal-generator.md#jeffreys-test-signals) is available at `GET /api/v1/signal-generator/pa-standard-signals`. A POST to the same route loads a selected waveform into the authenticated workspace.

### NR test models { #nr-test-models-in-241 }

The **5G NR** tab starts with [NR FR1 standard test models](../guides/nr-test-models.md). The following authenticated routes are relative to `/api/v1`.

| Route | Purpose |
| --- | --- |
| `GET /signal-generator/nr-test-models` | Read model definitions, resource-block tables and defaults. |
| `POST /signal-generator/nr-test-models/resolve` | Validate a recipe and calculate the generator configuration and summary. |

`resolve` reads and writes no workspace data, so `policy.STATELESS_POSTS` exempts it from what other generator POSTs need: it sets no mutation flag, so it also runs while a workspace change is in progress, and it reserves no storage and takes no shared expensive-request slot. The web interface calls it 0.4 seconds after the last edit, so it stays inside every other boundary: the allowlist, the exact Origin, a valid session, the 120 requests per minute per session, 3 concurrent requests per session and 6 per network, a JSON-only body of at most 64 KiB with the ten-second receive deadline, and a mutation rule (`nr-test-model`) that allows 120 requests per minute per network. The catalogue GET is not a heavy request.

For `resolve`, `POST /signal-generator/batches` and `POST /signal-generator/signals`, the service charges the network quota before validating the request. Invalid requests count too. The limit is 120 requests per minute for `resolve`. Batch and single-signal generation share a counter with limits of 12 and 24 per minute respectively. These rules also apply to ordinary generator configurations.

Validation runs in a worker thread. It calculates the plan without synthesising a waveform and caches up to 256 recipes per process, including refusals. An invalid recipe returns HTTP 422 with field details from `resolve` or a generic hint from the generation routes. Rate-limited requests return HTTP 429. Other mutation rules validate before charging.

Generating a test-model signal uses the ordinary `POST /signal-generator/batches` and `/signals` routes with their existing limits: 16 configurations and 4,000,000 samples per batch, 1,000,000 per signal, the per-network `signal-generator` budget, one shared expensive-request slot and the workspace mutation flag. The server re-derives the structural fields from the recipe, so a stale or hand-edited configuration is a 422 that asks for the recipe to be edited.

Allow for both data and downloads when estimating free space. Creating an input, exporting its CSV and downloading its ZIP can retain all three files. The [storage policy](https://github.com/lab-emi/OpenDPD/blob/main/opendpd/web/mutation_policy.py) estimates the cost before creating a batch. For prior measurements, see the [archived capture example](https://github.com/lab-emi/OpenDPD/blob/v2.5.0/docs/architecture/public-studio.md#nr-test-models-in-241).

## Deployment

Deploy a tested revision to the API and GPU worker before publishing a client that depends on it. The source of the units and scripts is [deployment/web](https://github.com/lab-emi/OpenDPD/tree/main/deployment/web). Keep a record of the source commit, release wheel hash, container image ID, previous Worker version and previous `STUDIO_REF`.

1. **Stage the release.** Verify the published wheel against the release build and the tagged source. Build the offline CPU wheelhouse for the guest and the pinned CUDA image for the host. Keep them separate from the running versions.
2. **Drain existing work.** Wait for queued and running jobs and all temporary sessions to finish or expire. Check again after closing admission. Restarting the guest API discards every workspace. Allow time for health checks before the next scheduled reset.
3. **Switch compute.** Activate the reviewed GPU agent, image and guest runtime with consistent limits. Check the reset timer and local health endpoint. Verify the advertised CUDA device through authenticated capabilities as well as fresh resource samples. A telemetry reading alone cannot confirm job admission.
4. **Exercise the API.** Use disposable sessions to verify signal creation, isolation, PA training and evaluation, DPD training and application, downloads and explicit session cleanup.
5. **Publish the site.** Build and verify the site artifact, deploy it through the public Worker and check the version visitors receive. Record the successful revision in the website repository.
6. **Recover if necessary.** Restore the previous Worker version and website reference if frontend checks fail. For a compute rollback, drain sessions, restore the matching API, runtime, GPU agent and pinned image, then check health and CUDA registration before reopening ingress. Retain the reset timer while the API is offline.

### Publish the frontend

The [website workflow](https://github.com/lab-emi/opendpd-site/blob/main/.github/workflows/deploy.yml) uses `studio_ref` for a manual build or the repository variable `STUDIO_REF`. Use the full reviewed OpenDPD commit. The website build includes the homepage and `/studio/` together. The public frontend uses the following settings.

```dotenv
VITE_STUDIO_MODE=web
VITE_API_ORIGIN=https://api.opendpd.com
VITE_BASE_PATH=./
```

Verify the exact workflow artifact and its digest. Preserve the existing Worker code, asset binding, path handling, canonical HTTPS redirects and domain routes. Upload a separate Worker version and verify its configuration before directing traffic to it. Keep secrets out of the frontend build.

Check `https://opendpd.com/studio/build-info.json` against the API version and test a fresh browser session at the canonical origin. Verify the landing page’s install command as well as Studio. If Pages shows the new version and the public hostname serves an earlier one, check the active Worker revision and HTML asset references.

### Guest and tunnel setup

Provision a VM only for a new installation. Preserve existing DNS and verification records during DNS changes. Coordinate DNSSEC changes with the registrar. The existing [VM provisioner](https://github.com/lab-emi/OpenDPD/blob/main/deployment/web/provision-vm.sh) expects a prepared base image and refuses to replace a web disk. Stop the baseline VM before provisioning its web overlay.

`requirements-gpu.lock` fixes the Python additions to the digest-pinned CUDA image; installation requires hashes. `requirements-vm.lock` records the Python 3.14 Linux CPU environment, including its CPU tensor wheel. Build a wheelhouse on a connected staging host with those exact hashes, then install offline with `uv pip sync --python /opt/opendpd-venv/bin/python --no-index --find-links /opt/wheelhouse --require-hashes requirements-vm.lock`. The source package is installed separately with `--no-deps --no-build-isolation`. Record the source commit and final OCI image digest for each deployment. OS security updates must be rebuilt and tested separately.

The guest installer moves an existing `OPENDPD_GPU_TOKEN` value into `/etc/opendpd-web-gpu.token`, readable only by root and the worker group, and stores only `OPENDPD_GPU_TOKEN_FILE` in the environment file. New installations should use the file setting directly. Keep public dataset publication disabled unless a separately reviewed submission identity and approval process are configured.

The VM administrator has passwordless sudo solely inside the isolated disposable VM; the host administrator's SSH key is root-readable only. Provision the baseline from a reviewed clean image with no user captures, credentials or histories. The production installer refuses to replace an existing VM disk.

Create the guest’s root-only `/etc/opendpd-web.env`. The value below is a placeholder.

```dotenv
OPENDPD_WEB_ORIGIN=https://opendpd.com
OPENDPD_WEB_API_HOST=api.opendpd.com
OPENDPD_WEB_TUNNEL_HOST=REPLACE_WITH_RANDOM_48_HEX.internal
```

Set a private, random Host value matching the tunnel’s `httpHostHeader`. Run the guest installer from the reviewed source only on initial setup. The systemd units expect the worker UID and GID to be 1001 and require tmpfs and cgroup controls. Install the application into the guest environment as well as staging the source. Workers start in their own run directories.

Install `opendpd-tunnel-guard.service` and `/etc/opendpd-web/tunnel-guard.sh` before starting the dashboard-managed connector. The script needs nftables and the dedicated `opendpd-tunnel` identity. It atomically replaces only the `inet opendpd_tunnel` table. New loopback connections from that identity may reach TCP `127.0.0.1:18765`; SSH, metrics and other loopback services are refused. Internet tunnel connections and other host identities retain their existing firewall policy. Test the allowed API connection and refused SSH/metrics connections after installation.

Configure a named tunnel for the API hostname. Publish only `^/api/v1/.*$` to `http://127.0.0.1:18765` with the private Host header. Return 404 for unmatched paths. Keep SSH, health endpoints, metrics and the GPU bridge private. Use the dashboard-managed `cloudflared-opendpd-remote.service` with the tunnel identity’s 0600 token file or the locally managed connector and its own configuration. Run only one connector type. Keep API caching disabled and allow CORS preflight requests.

Run the health check on the host.

```bash
curl -f -H 'Host: 127.0.0.1' http://127.0.0.1:18765/healthz
```

A cleanup failure disables admission and returns 503. Check the VM, guest API, reset timer, GPU agent and connector separately. A healthy local check alone does not establish that DNS, the tunnel or the web client works.

### Installing the GPU agent

Install Podman and [NVIDIA Container Toolkit with CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) on the host. Build the reviewed source with
`podman build -f deployment/web/GpuContainerfile -t localhost/opendpd-gpu:studio .`.
Network access here is for dependency installation during the build; experiment
containers always use `--network=none`. Record the resulting local `sha256:`
image ID in `/etc/opendpd-web/gpu-agent.env` as `OPENDPD_GPU_IMAGE`.

Install the reviewed Python source at `/opt/opendpd-gpu`, owned by root and not
writable by the worker. Create a random 32-byte hex secret in a root-only file
and point `OPENDPD_GPU_TOKEN_FILE` at it in the host environment file. Point the guest’s `OPENDPD_GPU_TOKEN_FILE` at a separate protected file containing the identical value.
Never place this value in Git, frontend variables or deployment output.

Install `opendpd-gpu-cdi.service` and `opendpd-gpu.service`, and copy
`opendpd-gpu.tmpfiles.conf` to `/etc/tmpfiles.d/opendpd-gpu.conf` (then run
`systemd-tmpfiles --create /etc/tmpfiles.d/opendpd-gpu.conf`). Refresh systemd and
enable the GPU agent. Restart the guest API only after draining existing runs,
since that operation expires all sessions. The CDI service regenerates the
device specification on startup; rebuild or reprobe after driver/image changes.
Validate real CUDA training, queueing, cancellation, restored plots, lost-lease
termination and empty host temporary storage before publishing the frontend.

When the build network is unavailable, transfer an image built from the same reviewed inputs on a connected build host. Check the archive digest, image configuration and revision after import. Run the cold CUDA probe using the production sandbox before accepting jobs.

The GPU service retains rootful Podman on this installation, with an explicit capability set for OCI mounts, namespace setup and ownership changes. `NoNewPrivileges`, loopback-only IP access, restricted address families, protected kernel settings and inaccessible VM/tunnel secrets also apply to the agent. Containers retain their separate unprivileged UID, empty capability set, read-only root and disabled network. A startup check rejects writable source trees, symlinks and exposed GPU credentials. This reduces the rootful agent's reach; it does not equate to a rootless deployment.

### Host reboot recovery

The VM unit enables `virtio-balloon-pci,free-page-reporting=on`
and uses `cache=none` for its qcow2 disk. Linux reports unused guest pages
for host reclamation while retaining all 8 GiB of guest capacity; direct
I/O avoids duplicating the guest's disk cache on the host. There is no
balloon size controller and no forced cache flush. A guest kernel with
virtio balloon and free-page reporting support is required (the production
Ubuntu 6.8 kernel supports both). Restart the VM to apply the new unit after
draining all sessions and jobs; this expires temporary sessions. Measure RSS/PSS once per
QEMU process, not once per thread, and check cgroup file cache separately:
`sudo python3 deployment/web/measure-memory.py --output /tmp/vm-memory.json`.
The optional `--exercise-mib 1024` verifies allocation and release during a
maintenance window.

Everything restarts unattended after a host reboot; no login is needed.
`opendpd-web-vm.service`, `opendpd-tunnel-guard.service`, the connector and
`opendpd-gpu.service` are enabled system units, and the guest enables
`opendpd-web.service` and its reset timer. Temporary sessions do not survive,
by design. Three details keep that path reliable:

- `/run` is empty after a reboot. `opendpd-gpu.service` lists Podman and runc
  runtime directories in `ReadWritePaths=`, and systemd refuses to start a unit
  when one is missing (`status=226/NAMESPACE`), so
  `/etc/tmpfiles.d/opendpd-gpu.conf` creates them during early boot.
- The agent only `Wants=` the CDI refresh. A `Requires=` dependency on a
  one-shot fails the agent's start job permanently after a single failure.
  The refresh is re-run before every agent restart, and the agent's CUDA probe
  exits non-zero until the GPU is usable, so the pair retries every five seconds.
- `poweroff.py` waits for QEMU to exit. systemd terminates remaining processes as
  soon as `ExecStop=` returns, which would otherwise cut the guest's power during
  its shutdown on every host reboot.

After a reboot, check `systemctl is-active opendpd-web-vm opendpd-gpu
opendpd-tunnel-guard cloudflared-opendpd-remote` and the local health command
above. The guest API needs roughly a minute after the VM unit reports active.

### DNS migration and connection failures

Compare the configured resolver, authoritative records and public responses when diagnosing a connectivity issue. A cached negative answer at an upstream resolver can survive a local DNS flush. Test through the normal resolver after removing diagnostic overrides. Check the browser origin, HTTPS forwarding and CORS before blaming an unavailable compute device.

## Validation evidence

The [support matrix](../releases/support-matrix.md) separates verified paths from platform limitations. The [2.5.0 release](../releases/2.5.0.md) covers the allowance change. For deployment history and earlier measurements, see the [tagged operations notes](https://github.com/lab-emi/OpenDPD/blob/v2.5.0/docs/architecture/public-studio.md#validation-evidence).

Further reading includes [GitHub Pages custom workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages),
[Cloudflare domain onboarding](https://developers.cloudflare.com/fundamentals/manage-domains/add-site/),
[Tunnel routing](https://developers.cloudflare.com/tunnel/concepts/routing/),
[Tunnel origin parameters](https://developers.cloudflare.com/tunnel/reference/origin-parameters/).
