# SMART collector

The console takes one drive-log CSV per day (Drive log intake). Until now that file had to
come from Backblaze. The collector makes the same file from drives you own.

It reads each drive with `smartctl` (smartmontools), keeps the SMART counters the model
uses, and writes `YYYY-MM-DD.csv`. It only reads. It never changes a drive and it sends
nothing over the network.

```
drives --smartctl--> collect_smart.py --> smart_daily/2026-12-01.csv --> console: Drive log intake
```

## 1. Install smartmontools

| System | Command |
| --- | --- |
| macOS | `brew install smartmontools` |
| Debian / Ubuntu | `sudo apt install smartmontools` |
| RHEL / Fedora | `sudo dnf install smartmontools` |
| Windows | installer from smartmontools.org (the collector also looks in `C:\Program Files\smartmontools\bin`) |

Check it works: `smartctl --version`. The collector needs JSON output, which means
smartmontools 7.0 or newer.

## 2. Collect a day

Reading a drive needs administrator rights, so use `sudo` (Linux/macOS) or an
Administrator terminal (Windows). From the project folder:

```
sudo uv run python scripts/collect_smart.py collect
```

`sudo` may not find `uv`. If so, use the full path (`which uv` shows it) or run
`sudo .venv/bin/python scripts/collect_smart.py collect`.

The collector scans for drives, reads each one, prints what it found and what it skipped
(with the reason), and writes `smart_daily/<today>.csv`.

Useful options:

| Option | What it does |
| --- | --- |
| `--date 2026-12-01` | day of the readings (default: today) |
| `--out-dir DIR` or `-o FILE` | where to write (default `smart_daily/`) |
| `--device /dev/sda` | read only this drive; repeat for more; `/dev/sda:sat` adds a smartctl type |
| `--device-type sat` | smartctl `-d` type for every drive (USB cases usually need `sat`) |
| `--failed SERIAL` | write `failure = 1` for that serial number (repeat, or `--failed-file`) |
| `--datacenter`, `--cluster-id`, `--vault-id`, `--pod-id` | fill the site columns the console shows on its Sites page |
| `--dry-run` | show what would be written, write nothing |
| `--force` | replace a file that exists (a stored day should not change, so this is off by default) |
| `--include-nvme` | also write NVMe drives (only power-on hours and temperature) |

## 3. Upload to the console

Start the console (`make`), open **Drive log intake**, and upload the CSV.

The console scores a day only when the 30 days before it are already stored. So the
first 30 days of collecting are for building history: upload one file per day, oldest
first. Until then the console shows "not scored" and says which days are missing.

To check a file before uploading:

```
uv run python scripts/collect_smart.py check smart_daily/2026-12-01.csv
```

## 4. Every day (cron)

```
# every day at 02:10: read the drives and write today's file
10 2 * * * cd /path/to/hpe-health-console && /usr/local/bin/uv run python scripts/collect_smart.py collect --datacenter lab >> smart_daily/collect.log 2>&1
```

Put it in root's crontab (`sudo crontab -e`) so it can read the drives.

## 5. Several machines

Run `collect` on each machine for the same date, copy the CSVs to one place, then:

```
uv run python scripts/collect_smart.py merge host1.csv host2.csv -o 2026-12-01.csv
```

Repeated identical rows are dropped. The same serial number with different values, or
files for different dates, stop the merge with a message.

## 6. A machine that cannot run the collector

Save smartctl's output there and convert it somewhere else:

```
sudo smartctl --json --info --attributes --health /dev/sda > sda.json
uv run python scripts/collect_smart.py convert sda.json other.json --date 2026-12-01
```

`convert` also takes a folder of `.json` files.

## What goes into each row

- Each `smart_<id>_raw` is the raw value smartctl prints, unchanged. Backblaze publishes
  the same raw number (some Seagate drives pack several values into one large number,
  for example temperature in `smart_194_raw`; this is the same in both).
- An attribute the drive does not report stays empty. It is not written as 0.
- `model` has smartctl's ending removed (`ST8000NM0055-1RM112` becomes `ST8000NM0055`),
  because Backblaze model names do not have it and the model uses the name to group
  drives. `--keep-model-suffix` turns this off.
- `failure` is 0 unless you pass `--failed`. Backblaze marks `failure = 1` on the last day
  a drive reports.
- Columns come from `src/ingest/backblaze.py`, so the collector follows any change there.

## Limits

- ATA/SATA drives only by default. The model was trained on Backblaze ATA data. NVMe is
  skipped unless `--include-nvme`; SAS/SCSI drives have no ATA attribute table and are
  skipped with a message.
- Drives behind a USB case or a RAID controller may need a type: `--device-type sat`, or
  for HPE Smart Array `--device /dev/sda:cciss,0` (one entry per physical disk).
- The serial number is the drive identity and is written to the CSV as printed. Treat the
  file as you would any inventory list.
- Tested with smartctl JSON files written to match smartctl's layout (field names checked
  against the smartmontools source), a stand-in smartctl program, and real smartctl 7.4
  output for a missing device and an empty scan. It has not yet been run against a
  physical drive.
