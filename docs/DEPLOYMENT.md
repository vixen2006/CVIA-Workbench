# CVIA Workbench: deployment guide

This guide covers installing and running the workbench on a workstation, on an air-gapped host, in Docker, and
as the public demo on Render's free plan. Every command here is meant to be copied exactly.

> **Status (2026-09-28)**
> * `requirements.lock` has been verified: all 28 pins exist as Linux x86_64 CPython 3.12 wheels, and it
>   installs into a fresh venv on Windows with `pip check` clean (see [Dependency lock](#1-dependency-lock)).
> * The Docker image has **not been built yet**, because Docker is not installed on the development machine.
>   `Dockerfile`, `.dockerignore` and `docker-compose.yml` are written but unbuilt.
> * The Render Blueprint (`render.yaml`) has **not been deployed**.
> * The resource envelope has **not been measured yet**, because it needs the API (`cvia/api`). The
>   [measured resource envelope](#9-measured-resource-envelope) table is a placeholder until
>   `scripts/measure_memory.py` has run.

Contents: 1 [Dependency lock](#1-dependency-lock) · 2 [Local install](#2-local-install) ·
3 [Air-gapped install](#3-air-gapped-install-wheelhouse) · 4 [Running](#4-running) · 5 [Docker](#5-docker) ·
6 [docker compose](#6-docker-compose) · 7 [Render](#7-render-public-demo) ·
8 [Public vs local mode](#8-public-vs-local-mode) · 9 [Measured resource envelope](#9-measured-resource-envelope) ·
10 [Pre-deployment checks](#10-pre-deployment-checks) · 11 [Troubleshooting](#11-troubleshooting)

---

## 1. Dependency lock

| File | Purpose |
|---|---|
| `requirements.txt` | Runtime dependency **ranges** (11 packages), matching `pyproject.toml`. Use this on Python 3.10. |
| `requirements.lock` | **Exact pins of the full runtime closure** (11 direct + 17 transitive = 28 packages). The Docker image, `scripts/smoke_venv.py` and wheelhouse installs all use it. Needs **CPython ≥ 3.11** and, on Linux, glibc ≥ 2.28. |
| `requirements-dev.txt` | Test and lint tools (pytest, httpx, jsonschema, ruff), on top of `requirements.txt`. |
| `requirements-torch.txt` | Optional and **local only**: trusted TorchScript adapter + training script. Never installed in the image. |

How the lock was produced and checked (2026-09-28):

* Versions are those installed in the development environment (CPython 3.12.10). The closure comes from walking
  `Requires-Dist` from the 11 roots, dropping extras and evaluating markers for Linux x86_64. There is no `torch`,
  `scipy`, `sympy` or `sniffio` in it: `onnxruntime` 1.29 needs `sympy` only for its `symbolic` extra, and
  `anyio` 4.14 no longer needs `sniffio`.
* Each pin was downloaded with `pip download --only-binary=:all: --platform manylinux2014_x86_64 --platform
  manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.12 --implementation cp --no-deps`.
  All 28 exist for Linux, so no pin had to change.
* An offline `pip install --dry-run --no-index` against that Linux wheel set resolves to exactly the 28 pins.
* A fresh venv on Windows installs it with `pip check` clean and no `torch` importable.
* Linux wheel set: **80,559,988 bytes (80.6 MB) to download, 228.9 MB unpacked**. The largest are onnxruntime
  (23.1 MB), onnx (19.1 MB), numpy (16.6 MB), pillow (7.6 MB), ml-dtypes (5.0 MB) and cryptography (4.7 MB).
  That approximates what the image adds on top of `python:3.12-slim`. The image itself has not been built.

`colorama` is deliberately not pinned: it is a Windows-only dependency of `click`. On Windows pip installs it
automatically (0.4.6 in the development environment). See §3 for cross-OS wheelhouses.

## 2. Local install

Python 3.12 is recommended (3.11 works with the lock; 3.10 only with `requirements.txt`).

Linux / macOS:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -r requirements-dev.txt          # optional: tests / lint
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install -r requirements-dev.txt          # optional: tests / lint
```

Optional, trusted local model adapter (never in public mode):

```bash
python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
# then run with CVIA_ALLOW_TORCH=1 (only models whose SHA-256 is in assets/models/trusted_models.json are loaded)
```

## 3. Air-gapped install (wheelhouse)

The runtime never touches the network. Only installation does, and a wheelhouse moves that step onto a
connected machine.

**On a connected machine** with the *same OS, CPU architecture and Python minor version as the target* (the
simplest case):

```bash
python -m pip download -r requirements.lock -d wheelhouse --only-binary=:all:
```

**For a Linux x86_64 / CPython 3.12 target, from any OS.** This exact command was run on 2026-09-28:

```bash
python -m pip download -r requirements.lock -d wheelhouse --only-binary=:all: \
  --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 \
  --python-version 3.12 --implementation cp
```

Run from Windows, this also fetches `colorama` (pip evaluates `click`'s Windows marker on the host). The extra
wheel is harmless.
**For a Windows target from a Linux machine**, add it explicitly:
`python -m pip download colorama==0.4.6 -d wheelhouse --only-binary=:all: --platform win_amd64 --python-version 3.12 --implementation cp`.

Record checksums, carry `wheelhouse/`, the repository and `SHA256SUMS` across, and verify on the target:

```bash
cd wheelhouse && sha256sum *.whl > SHA256SUMS            # connected side
cd wheelhouse && sha256sum -c SHA256SUMS                 # air-gapped side
# PowerShell equivalent: Get-FileHash wheelhouse\*.whl -Algorithm SHA256
```

**On the air-gapped target:**

```bash
python3.12 -m venv .venv
. .venv/bin/activate                                    # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --no-index --find-links wheelhouse -r requirements.lock
python -m cvia selfcheck                                # asset manifest + quick end-to-end smoke
```

To rehearse the whole procedure (fresh venv, offline install, server, attack scenario, bundle, selfcheck), run
`python scripts/smoke_venv.py --fresh --wheelhouse wheelhouse`.

## 4. Running

From the repository root (with the venv active):

```bash
python -m cvia serve                                    # UI + API on http://127.0.0.1:8000 ; --host / --port
python -m cvia scenario run attack --out out/           # full offline pipeline -> out/report.json, report.html, bundle.zip
python -m cvia selfcheck                                # installation / asset self-check
```

The default mode is `local`. Set `CVIA_MODE=public` to reproduce the public demo's limits locally.

Environment variables (`cvia/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `CVIA_MODE` | `local` | `local` (offline workbench) or `public` (internet demo); selects the limits in §8 |
| `CVIA_DATA_DIR` | local: `<repo>/var` · public: `$TMPDIR/cvia` (`/tmp/cvia`) | runtime state: signing key (local), results, artifacts, generated scenarios |
| `CVIA_SIGNING_KEY` | unset | Ed25519 private key: PEM `PRIVATE KEY` (`\n` escapes allowed), base64 PKCS#8 DER, or base64 raw 32-byte seed |
| `CVIA_ALLOW_TORCH` | `0` | local mode only: enables the trusted PyTorch/TorchScript adapter (needs `requirements-torch.txt`) |
| `CVIA_ALLOW_MODEL_UPLOAD` | `1` | allow `POST /api/models` |
| `CVIA_ASSETS_DIR` | `<repo>/assets` | bundled assets (models, battery, reference, scenarios, shift batches) |
| `CVIA_TRUSTED_MODELS` | `<assets>/models/trusted_models.json` | SHA-256 allowlist for the torch adapter |
| `CVIA_LOG_LEVEL` | `INFO` | log level |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | bind address used by the settings (Render sets `PORT`) |

## 5. Docker

The image (`Dockerfile`) is built in two stages. The builder creates `/opt/venv` from `requirements.lock`,
wheels only, followed by `pip check`; the build fails if `torch` is present. The runtime stage is
`python:3.12-slim` with that venv copied in plus `cvia/`, `web/`, `assets/`, `pyproject.toml` and `README.md`.
It runs as non-root uid/gid 10001; `/app` is root-owned and read-only to the service. It defaults to
`CVIA_MODE=public`, `CVIA_DATA_DIR=/tmp/cvia`, single-threaded BLAS/OpenMP and `MALLOC_ARENA_MAX=2`. Everything
listed in `.dockerignore` stays out of the build context: `.git`, `var/`, `runs/`, `eval/`, `tests/`,
`docs/dev/`, `samples/`, `scripts/`, caches, venvs and any `*.pem`/`*.key` outside `assets/`.
`assets/answer_keys` **is** included, because the UI's clearly labelled "reveal scenario ground truth" toggle
serves it. Detectors never read it.

Build and run the public-mode image:

```bash
docker build -t cvia-workbench .
docker run --rm -p 8000:8000 -e PORT=8000 cvia-workbench
curl -fsS http://127.0.0.1:8000/api/health
```

To fail the build when the installation self-check fails, add `--build-arg RUN_SELFCHECK=1`. The check runs as the
service user with a throwaway data directory. It is off by default, so Render builds are unaffected.

Local mode with a persistent signing key and results:

```bash
docker run -d --name cvia -p 127.0.0.1:8000:8000 \
  -e CVIA_MODE=local -e CVIA_DATA_DIR=/data -v cvia-data:/data cvia-workbench
docker exec cvia python -m cvia selfcheck
```

A *named* volume inherits the image's `/data` ownership (uid 10001). For a *bind* mount, make the host
directory writable by that uid first (`sudo chown 10001:10001 ./data`), or run with `--user "$(id -u):$(id -g)"`.

Optional hardening, since the image needs no write access outside the data directory:

```bash
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp:rw,size=256m,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges cvia-workbench
```

A tmpfs counts against container memory, so keep its size modest under a 512 MB limit.

**Offline transfer of the image.** Build on a connected machine, then carry the tarball across:

```bash
docker build -t cvia-workbench:1.0.0 .
docker save cvia-workbench:1.0.0 | gzip > cvia-workbench-1.0.0.tar.gz
sha256sum cvia-workbench-1.0.0.tar.gz > cvia-workbench-1.0.0.tar.gz.sha256
# air-gapped host:
sha256sum -c cvia-workbench-1.0.0.tar.gz.sha256
docker load -i cvia-workbench-1.0.0.tar.gz
docker run -d -p 127.0.0.1:8000:8000 -e CVIA_MODE=local -e CVIA_DATA_DIR=/data -v cvia-data:/data cvia-workbench:1.0.0
```

The image's `HEALTHCHECK` polls `http://127.0.0.1:${PORT:-8000}/api/health` (interval 30 s, timeout 5 s,
start period 20 s). On Render the platform's own probe of `healthCheckPath` (`/api/health`) is what counts.

## 6. docker compose

```bash
docker compose up --build -d                     # cvia-local: local mode, http://localhost:8000, volume cvia-data at /data
docker compose --profile public up --build -d    # also cvia-public: public mode, http://localhost:8001,
                                                 #   mem_limit 512m (no swap), cpus 0.1 (emulates Render free)
docker compose logs -f cvia-local
docker compose down                              # keeps the cvia-data volume (signing key + results)
docker compose down -v                           # deletes the volume, including the signing key
```

`docker-compose.yml` also contains a commented example of an internal-only network for fully offline runs.

## 7. Render (public demo)

`render.yaml` is a Blueprint for one **free** Docker web service named `cvia-workbench`, with health check path
`/api/health`, auto-deploy on push, `CVIA_MODE=public` and an optional secret `CVIA_SIGNING_KEY` (`sync: false`,
so its value lives only in Render). Render injects `PORT` (default 10000) and the image binds to it.

Steps marked **[credentials]** need the project owner's own GitHub or Render credentials. They cannot be done from this
repository or by the build tooling.

**Option A: Blueprint (recommended)**

1. **[credentials]** Push the repository to GitHub (a private repository works).
2. **[credentials]** Render Dashboard → **New** → **Blueprint** → connect the GitHub account if asked → select the repository.
3. Render reads `render.yaml` and shows the `cvia-workbench` service. **[credentials]** When it asks for `CVIA_SIGNING_KEY`,
   paste a key (see below) or leave it empty for an ephemeral key per boot.
4. **[credentials]** **Apply** / **Deploy Blueprint**. The first build downloads about 81 MB of wheels and builds the image.
5. Verify: `curl -fsS https://<service-name>.onrender.com/api/health`. Then open the site, run the attack
   scenario and download the report bundle.

**Option B: manual web service**

1. **[credentials]** Render Dashboard → **New** → **Web Service** → connect the GitHub repository.
2. Language/Runtime: **Docker**. Dockerfile path `./Dockerfile`, context `.`.
3. Instance type: **Free**.
4. Advanced → Health Check Path: **`/api/health`**.
5. Environment: `CVIA_MODE=public`; optionally a secret `CVIA_SIGNING_KEY`.
6. **[credentials]** **Create Web Service**.

**Stable signing key (recommended).** Without `CVIA_SIGNING_KEY`, public mode generates an in-memory Ed25519 key
per process. Records and reports from before a restart then verify only against the public key that boot
exported. Every bundle embeds its public key for this reason, but a stable identity is better. Generate a key
once, offline, and store it only as a Render secret. It is a single line, so it pastes cleanly:

```bash
python -c "from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey as K; from cryptography.hazmat.primitives import serialization as s; import base64; print(base64.b64encode(K.generate().private_bytes(s.Encoding.DER, s.PrivateFormat.PKCS8, s.NoEncryption())).decode())"
```

A PEM works too: `python -c "from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey as K; from cryptography.hazmat.primitives import serialization as s; print(K.generate().private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()).decode())"`.
Both formats were checked against the workbench's key loader. Never commit the key: `.gitignore` and
`.dockerignore` exclude `*.pem` and `*.key` outside `assets/`. Publish the key id and public key from
`GET /api/meta` (`public_key`) through a separate channel, so that verifiers can pin it.

**Render free caveats** (check Render's current free-plan page; these shape the design):

* **512 MB RAM** per instance. Going over it restarts the service. The public mode bounds every input
  (§8) and runs one heavy job at a time. `scripts/measure_memory.py` fails above 480 MB to keep a margin for
  container overhead that process RSS does not show.
* **About 0.1 CPU**, shared. Analyses that take seconds locally take roughly ten times longer there. The table
  in §9 reports CPU-seconds and the projected wall time (CPU-seconds ÷ 0.1). That projection is an estimate,
  not a measurement on Render.
* **Spin-down after about 15 minutes idle.** The next request triggers a cold start: container start plus
  Python imports, which are pre-compiled in the image. Expect the first page load after idle to be slow. Open
  the site a minute before a demo.
* **Ephemeral filesystem.** `/tmp/cvia` (results, artifacts, generated scenarios, and a generated key when
  `CVIA_SIGNING_KEY` is unset) vanishes on every restart, redeploy or spin-down. Download report bundles you
  want to keep. The app assumes no persistence across restarts.
* The public demo has no authentication. Do not upload sensitive data to it. Operational use belongs in local
  mode on an isolated host.

## 8. Public vs local mode

Both modes run identical analysis code. `CVIA_MODE` changes only limits and operational behaviour.

| Limit (`cvia/config.py`) | `public` (`PUBLIC_LIMITS`) | `local` (`LOCAL_LIMITS`) |
|---|---|---|
| Max upload size | 25 MiB | 1 GiB |
| Max archive members | 1,200 | 200,000 |
| Max uncompressed archive size | 80 MiB | 8 GiB |
| Max compression ratio (zip-bomb guard) | 60 | 200 |
| Max image pixels | 1,048,576 (1 MP) | 41,943,040 (40 MP) |
| Max image side | 1,024 px | 8,192 px |
| Max images per dataset | 500 | 50,000 |
| Max model file size | 12 MiB | 2 GiB |
| Max images per shift batch | 160 | 5,000 |
| Max records per verification | 2,000 | 1,000,000 |
| Job timeout | 240 s | 3,600 s |

| Behaviour | `public` | `local` |
|---|---|---|
| PyTorch / TorchScript execution | never. PyTorch files are not deserialised; ONNX only | opt-in: `CVIA_ALLOW_TORCH=1` + trusted SHA-256 allowlist + `requirements-torch.txt` |
| Signing key | `CVIA_SIGNING_KEY`, else ephemeral in-memory key per process (never written) | `CVIA_SIGNING_KEY`, else `<data_dir>/keys/signing_key.pem` (created once, mode 0600) |
| Data directory default | `$TMPDIR/cvia` (image: `/tmp/cvia`) | `<repo>/var` (compose: volume at `/data`) |
| Heavy jobs | 1 worker thread; a second heavy job gets `409 job_busy` | 2 worker threads |
| Results | in-memory, bounded LRU (downloadable) | in-memory LRU and also `<data_dir>/results/<kind>/<id>.json` |
| Model upload | ONNX only, ≤ 12 MiB; PyTorch rejected with a reason | ONNX; PyTorch files execute only through the trusted adapter (SHA-256 allowlist) |

## 9. Measured resource envelope

> **To be filled from `eval/memory_public_mode.json` by `scripts/measure_memory.py`.** No values have been
> measured yet: the script needs the API (`cvia/api`), which does not exist at the time of writing. Do not
> fill this table by hand from anything other than that file.

```bash
python scripts/measure_memory.py                        # writes eval/memory_public_mode.json, prints a table
```

The script launches the server in public mode with the image's environment. It drives the full demo over HTTP:
health, meta, the clean and attack scenarios, three model comparisons, provenance infer/verify/5 tampers/export,
shift batches a to g, report downloads and reset. It samples the server process tree's RSS every 100 ms and
also reads the OS high-water mark.
Exit codes: `0` complete and peak ≤ 480 MB · `1` peak > 480 MB · `2` server failed to start (no JSON written) ·
`3` incomplete (some operation failed; recorded in the JSON). For the figure that matters on Render, run it on
Linux, for example inside the image:
`docker run --rm -v "$PWD/eval:/app/eval" -v "$PWD/scripts:/app/scripts:ro" --user root cvia-workbench python scripts/measure_memory.py`
(run as root only so the script can write the mounted `eval/`).

| Quantity | Value | Field in `eval/memory_public_mode.json` |
|---|---|---|
| Peak RSS (MB) | _to be filled_ | `memory_mb.peak_rss` |
| Operation at peak | _to be filled_ | `memory_mb.peak_during_operation` |
| Idle RSS after start-up (MB) | _to be filled_ | `memory_mb.idle_after_startup_mb` |
| RSS after warm-up, after the clean scenario (MB) | _to be filled_ | `memory_mb.after_warmup_mb` |
| RSS after `POST /api/reset` (MB) | _to be filled_ | `memory_mb.after_reset_mb` |
| Within the 480 MB limit | _to be filled_ | `budget.within_limit` |
| Start-up: wall s / CPU s / projected Render cold start s | _to be filled_ | `wall_s.startup` / `cpu_s.startup` / `render_free_projection.cold_start_s` |
| Attack scenario: wall s / CPU s / projected Render s | _to be filled_ | `operations[name="scenario attack (job)"]` |
| Clean scenario: wall s / CPU s / projected Render s | _to be filled_ | `operations[name="scenario clean (job)"]` |
| Model comparison (white-box, vendor): wall s / CPU s / projected s | _to be filled_ | `operations[name^="compare"]` |
| Shift assessment (per batch, max): wall s / CPU s / projected s | _to be filled_ | `operations[name^="shift assess"]` |
| Total server CPU s for the full demo / projected Render s | _to be filled_ | `cpu_s.total_server` / `render_free_projection.total_s` |
| Measuring platform / host CPU busy % during run | _to be filled_ | `environment.platform` / `environment.host_cpu_busy_percent_mean` |

Measured so far (not dependent on the API): the Linux runtime wheel set is 80.6 MB to download and 228.9 MB
unpacked (§1). The image size is unmeasured.

## 10. Pre-deployment checks

* `python scripts/smoke_venv.py --fresh` is the **Docker-less stand-in for "build the image and launch it"**.
  It installs exactly `requirements.lock` into a fresh virtual environment (`var/smoke-venv`), which is what the
  image's builder stage does, and checks `pip check` and that `torch` is absent. It then starts the same uvicorn
  command in **public** mode with the image's environment variables and a temporary `CVIA_DATA_DIR`, and waits
  for `/api/health`. It checks that the UI loads no external resources, runs the attack scenario through
  `POST /api/scenarios/attack/run`, and downloads `bundle.zip`. The bundle must pass the zip CRC check, contain
  `report.json` for this run with matching `SHA256SUMS`, and verify its report signature with the bundle's own
  `verify_report.py`. Finally it stops the server and runs `python -m cvia selfcheck`, then prints a PASS/FAIL
  table (exit 0 only if everything passed). Network is used only for the pip install; add
  `--wheelhouse DIR` to make that offline too. What it does **not** cover is the Dockerfile itself: base image,
  non-root user, file layout and `HEALTHCHECK`. Those need a real `docker build` + `docker run`.
* `python scripts/measure_memory.py` checks the memory budget and writes the envelope (§9).
* After a Render deploy: `curl -fsS https://<service>.onrender.com/api/health`, then run the attack scenario in
  the UI and verify the downloaded bundle offline with `python verify_report.py report.json --pubkey public_key.pem`.

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `pip install -r requirements.lock` fails: `No matching distribution` for numpy/onnxruntime | Python < 3.11. Use 3.12, or `requirements.txt` on 3.10. |
| Linux: onnxruntime wheel not found | glibc < 2.28 (manylinux_2_28 wheel). Use a newer distribution, or the Docker image. |
| Render deploy restarts with an out-of-memory event | Peak memory above 512 MB. Re-run `scripts/measure_memory.py` on Linux and inspect `peak_during_operation`. |
| Render health check fails right after deploy | Cold start at 0.1 CPU. Check the service logs for import errors. `GET /api/health` must answer without heavy work. |
| Signatures from yesterday no longer verify against today's key | `CVIA_SIGNING_KEY` unset in public mode, so each boot has a new key. Set the secret (§7). |
| `PermissionError` under `/data` | Bind mount not writable by uid 10001. Use a named volume, or `chown 10001:10001` the host directory. |
| `docker compose` rejects `profiles` / top-level `name`, or ignores the limits | Legacy `docker-compose` v1. Use Docker Compose v2 (`docker compose`). |
