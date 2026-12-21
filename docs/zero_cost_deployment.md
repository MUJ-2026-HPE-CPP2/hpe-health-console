# Zero-cost deployment: single persistent VM

This is the recommended deployment shape when the application must retain uploaded
CSVs, date-partitioned history, SQLite agent checkpoints, and audit records without
depending on an ephemeral serverless filesystem.

## Target

Use an eligible Oracle Cloud Infrastructure Always Free Ampere A1 VM, subject to
regional capacity and account eligibility. Keep the VM, boot volume, and networking
within the currently published Always Free limits. Always Free capacity is not
guaranteed in every region. Do not enable paid resources.

The application remains the existing React + FastAPI service. It is not rewritten
in Streamlit. The Docker image builds both the original React operator app and the
separate daily-upload entry at `/daily.html`.

## Build

From the repository root:

```bash
docker build -t hpe-daily-console:latest .
```

The image expects the frozen model and Q3 replay bundle tracked by this repository.
The generated daily feature-reference directory and historical Backblaze files are
runtime data and should be placed on the persistent host volume after the VM is ready.

## Run with persistent application data

On the VM, create a persistent directory and start the container:

```bash
sudo mkdir -p /opt/hpe-console-data
sudo docker run -d \
  --name hpe-daily-console \
  --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -e PORT=8080 \
  -v /opt/hpe-console-data:/app/data \
  hpe-daily-console:latest
```

The mounted `/app/data` stores:
- `intake/` original uploads, mapped files, and scoring results
- `drive_history/` immutable daily history partitions
- `raw/backblaze/` optional pre-seeded historical daily CSVs
- `gold/feature_reference/` frozen fleet-wide feature reference files
- `agent/` SQLite LangGraph checkpoints
- `audit/` SQLite action ledger

The read-only Q3 replay bundle is copied to `/app/demo/q3_replay` inside the image,
so mounting `/app/data` does not hide it.

## Reverse proxy and HTTPS

Put Nginx in front of the container, proxying localhost port 8080. Configure a
domain or DNS record to the VM's public IP, then use Certbot/Let's Encrypt for HTTPS.
Expose only ports 80 and 443 publicly; keep SSH restricted to the operator's IP.

## Required data before real daily scoring

1. Build the feature references in the ML repository using its documented build steps.
2. Copy the full `data/gold/feature_reference/v1/` directory to
   `/opt/hpe-console-data/gold/feature_reference/v1/`.
3. Seed the preceding 30 calendar days under
   `/opt/hpe-console-data/raw/backblaze/YYYY-MM-DD.csv`, or upload them through the
   daily intake workflow.
4. Verify the model/config/reference fingerprints match before scoring.

## Important limitations

- The app's daily history lock is process-local. Run one application worker/container
  for this single-VM deployment; do not scale to multiple replicas without replacing
  that lock with transactional shared storage.
- Keep the SQLite agent checkpoint and audit files on the persistent local disk.
- The executor remains simulation-only. Do not connect it to real storage hardware.
- Oracle Always Free capacity and terms can change. Check the console's resource
  labels and billing estimate before creating resources. This guide does not promise
  that every account or region will receive an A1 VM.
- Test the image on the selected VM architecture. If a Python dependency lacks an
  ARM64 wheel, the image build may need a compatible package/build-tool adjustment.
