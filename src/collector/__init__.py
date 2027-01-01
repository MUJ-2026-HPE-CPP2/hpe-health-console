"""Collect SMART data from real drives and write the daily drive-log file.

The operator console takes one Backblaze-format CSV per day. This package makes that
file from drives the operator owns: ``smartctl`` (smartmontools) reads each drive and
``dayfile`` writes the CSV. It only reads. Nothing here sends a command that changes a
drive, and nothing is sent over the network.
"""
