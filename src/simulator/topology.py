"""Fleet topology for the replay demo, from Backblaze's own layout.

Backblaze's daily CSVs carry `datacenter`, `vault_id`, `pod_id` and `pod_slot_num`
(dropped at ingest, so read here from the raw files). A vault is 20 storage pods of 60
drives; a file is erasure-coded 17+3 across the 20 drives in the same slot of every pod
(a "tome"). That maps onto the simulator directly:

    node               = one pod (vault, pod_id), 60 drive slots
    failure domain     = the vault
    replication group  = the tome (vault, pod_slot_num): one drive per pod, 17 must stay healthy

A drive found in no topology file (new after the files read, or a legacy row without
one) is placed in synthetic 60-slot pods of an "unplaced" datacenter, and its group has
no quorum rule (`min_healthy_drives` 1).

`layout_drives` gives every drive a stable pixel (row, col) for the fleet map: datacenters
stacked top to bottom, vaults as 60x20 tiles left to right inside each, unplaced last.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import polars as pl

from src.simulator.fleet import Drive, FleetSimulator, Node, ReplicationGroup

TOPOLOGY_COLUMNS = ("serial_number", "model", "datacenter", "vault_id", "pod_id", "pod_slot_num")
UNPLACED_DC = "unplaced"
PODS_PER_VAULT = 20
SLOTS_PER_POD = 60
TOME_MIN_HEALTHY = 17
#: vault tiles per row of the fleet map, and the pixel gaps between tiles / datacenters
TILES_PER_ROW = 18  # vault tiles across: fewer makes the map narrower and taller
TILE_GAP = 2
DC_GAP = 14


def read_topology(paths: Iterable[Path]) -> pl.DataFrame:
    """`drive_id, raw_model, datacenter, vault, pod, slot` from raw daily CSVs. A drive in
    several files takes its first row that names a slot (a failed drive is often reported
    with the slot empty), else its first row; `slot` may be null. Missing files are skipped."""
    frames = []
    for order, path in enumerate(paths):
        if not Path(path).exists():
            continue
        frame = pl.read_csv(path, columns=list(TOPOLOGY_COLUMNS), infer_schema_length=0)
        frames.append(
            frame.select(
                pl.col("serial_number").alias("drive_id"),
                pl.col("model").str.strip_chars().alias("raw_model"),
                pl.col("datacenter").str.strip_chars(),
                pl.col("vault_id").str.strip_chars().alias("vault"),
                pl.col("pod_id").cast(pl.Int32, strict=False).alias("pod"),
                pl.col("pod_slot_num").cast(pl.Int32, strict=False).alias("slot"),
                pl.lit(order).alias("_order"),
            ).drop_nulls(["datacenter", "vault", "pod"])
        )
    if not frames:
        return pl.DataFrame(
            schema={
                "drive_id": pl.String,
                "raw_model": pl.String,
                "datacenter": pl.String,
                "vault": pl.String,
                "pod": pl.Int32,
                "slot": pl.Int32,
            }
        )
    return (
        pl.concat(frames)
        .sort([pl.col("slot").is_null(), "_order"])
        .unique("drive_id", keep="first", maintain_order=True)
        .drop("_order")
    )


def place_drives(drive_ids: Iterable[str], topology: pl.DataFrame) -> pl.DataFrame:
    """One row per drive in `drive_ids` with its datacenter / vault / pod / slot, unknown
    drives in synthetic unplaced pods. Sorted into map order with `drive_idx` 0..n-1."""
    fleet = pl.DataFrame({"drive_id": sorted(set(drive_ids))}, schema={"drive_id": pl.String})
    placed = fleet.join(topology, on="drive_id", how="left")
    known = placed.filter(pl.col("vault").is_not_null())
    # A slot holds one drive. A drive without a slot (reported empty), or the second of two
    # claiming one slot (a swap between the files read), takes a free slot of its own pod.
    # With none free (its replacement took the slot) it shares a slot of its pod, drawn on
    # top: it sorts after the seated drives, and the later drive wins a shared pixel.
    with_slot = known.filter(pl.col("slot").is_not_null())
    keyed = ["datacenter", "vault", "pod", "slot"]
    seated = with_slot.unique(keyed, keep="first", maintain_order=True)
    needs = pl.concat(
        [
            known.filter(pl.col("slot").is_null()),
            with_slot.join(seated.select("drive_id"), on="drive_id", how="anti"),
        ]
    )
    used: dict[tuple, set[int]] = {}
    for dc, vault, pod, slot in seated.select(keyed).iter_rows():
        used.setdefault((dc, vault, pod), set()).add(slot)
    reseated = []
    for n, row in enumerate(needs.sort("drive_id").iter_rows(named=True)):
        taken = used.setdefault((row["datacenter"], row["vault"], row["pod"]), set())
        free = next((k for k in range(SLOTS_PER_POD) if k not in taken), None)
        if free is None:
            free = (row["slot"] if row["slot"] is not None else n) % SLOTS_PER_POD
        taken.add(free)
        reseated.append({**row, "slot": free, "_shared": True})
    seated = seated.with_columns(pl.lit(False).alias("_shared"))
    schema = {**seated.schema}
    known = pl.concat([seated, pl.DataFrame(reseated, schema=schema)] if reseated else [seated])
    unknown = placed.filter(pl.col("vault").is_null()).select("drive_id", "raw_model")

    k = pl.int_range(pl.len())
    unplaced = unknown.sort("drive_id").with_columns(
        pl.lit(True).alias("_shared"),
        pl.lit(UNPLACED_DC).alias("datacenter"),
        (pl.lit("u") + (k // (PODS_PER_VAULT * SLOTS_PER_POD)).cast(pl.String)).alias("vault"),
        ((k // SLOTS_PER_POD) % PODS_PER_VAULT).cast(pl.Int32).alias("pod"),
        (k % SLOTS_PER_POD).cast(pl.Int32).alias("slot"),
    )
    out = pl.concat([known, unplaced], how="diagonal_relaxed")
    dc_order = (
        known.group_by("datacenter").len().sort("len", descending=True)["datacenter"].to_list()
    )
    rank = {dc: i for i, dc in enumerate([*dc_order, UNPLACED_DC])}
    out = out.with_columns(
        pl.col("datacenter").replace_strict(rank, return_dtype=pl.Int32).alias("_dc_rank")
    ).sort(["_dc_rank", "vault", "pod", "_shared", "slot"])
    return (
        out.drop("_dc_rank", "_shared")
        .with_row_index("drive_idx")
        .with_columns(pl.col("drive_idx").cast(pl.Int32))
    )


def layout_drives(
    placed: pl.DataFrame, tiles_per_row: int = TILES_PER_ROW
) -> tuple[pl.DataFrame, int, int, list[dict]]:
    """Adds `row, col` (pixels) to `place_drives` output, `tiles_per_row` vault tiles across.
    Returns the frame, the map's height and width, and one label per datacenter block
    (`name, row, drives`)."""
    rows = []
    labels: list[dict] = []
    top = 0
    width = tiles_per_row * (SLOTS_PER_POD + TILE_GAP)
    for dc_frame in placed.partition_by("datacenter", maintain_order=True):
        dc = dc_frame["datacenter"][0]
        vaults = dc_frame["vault"].unique(maintain_order=True).to_list()
        index = {v: i for i, v in enumerate(vaults)}
        labels.append({"name": dc, "row": top, "drives": dc_frame.height})
        tile_rows = (len(vaults) + tiles_per_row - 1) // tiles_per_row
        rows.append(
            dc_frame.with_columns(
                pl.col("vault").replace_strict(index, return_dtype=pl.Int32).alias("_v")
            )
            .with_columns(
                (
                    top
                    + (pl.col("_v") // tiles_per_row) * (PODS_PER_VAULT + TILE_GAP)
                    + pl.col("pod")
                )
                .cast(pl.Int32)
                .alias("row"),
                ((pl.col("_v") % tiles_per_row) * (SLOTS_PER_POD + TILE_GAP) + pl.col("slot"))
                .cast(pl.Int32)
                .alias("col"),
            )
            .drop("_v")
        )
        top += tile_rows * (PODS_PER_VAULT + TILE_GAP) + DC_GAP
    return pl.concat(rows), top, width, labels


def build_fleet_simulator(placed: pl.DataFrame) -> FleetSimulator:
    """The simulator over `place_drives` output: pods as nodes, vaults as failure
    domains, tomes as replication groups (17 of 20 must stay healthy)."""
    drives: list[Drive] = []
    nodes: dict[str, Node] = {}
    groups: dict[str, ReplicationGroup] = {}
    for drive_id, dc, vault, pod, slot in placed.select(
        "drive_id", "datacenter", "vault", "pod", "slot"
    ).iter_rows():
        node_id = f"{dc}/{vault}/pod{pod:02d}"
        group_id = f"{dc}/{vault}/tome{slot:02d}"
        drives.append(Drive(drive_id, node_id, group_id))
        node = nodes.get(node_id)
        if node is None:
            node = nodes[node_id] = Node(node_id, failure_domain=f"{dc}/{vault}")
        node.drive_ids.append(drive_id)
        group = groups.get(group_id)
        if group is None:
            min_healthy = 1 if dc == UNPLACED_DC else TOME_MIN_HEALTHY
            group = groups[group_id] = ReplicationGroup(group_id, [], min_healthy)
        group.drive_ids.append(drive_id)
    # A tome with fewer than 20 drives present (empty slots) keeps its 3-drive tolerance:
    # it needs all but 3 of its drives, so a half-populated tome is not blocked from the
    # start, and a drive alone in its tome (nothing to protect) can always be drained.
    for group in groups.values():
        if group.min_healthy_drives > 1 and len(group.drive_ids) < PODS_PER_VAULT:
            missing = PODS_PER_VAULT - len(group.drive_ids)
            group.min_healthy_drives = max(0, TOME_MIN_HEALTHY - missing)
    return FleetSimulator(drives, list(nodes.values()), list(groups.values()))
