from pathlib import Path

import pytest
from scripts.make_miles_terminal_data import task_records


def make_task(root: Path, name="task"):
    task = root / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "instruction.md").write_text("Create the requested artifact.")
    (task / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    (task / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    return task


def test_harbor_records_are_sorted_portable_and_do_not_expose_tests(tmp_path):
    make_task(tmp_path, "b")
    make_task(tmp_path, "a")
    rows = task_records(tmp_path, dataset="tmax", split="train", limit=1)
    assert len(rows) == 1 and rows[0]["metadata"]["task_path"] == "a"
    assert rows[0]["prompt"] == "Create the requested artifact."
    assert rows[0]["metadata"]["agent_name"] == "mini-swe-agent"


def test_missing_task_and_instruction_fail(tmp_path):
    with pytest.raises(ValueError, match="No Harbor"):
        task_records(tmp_path, dataset="tmax", split="train")
    task = make_task(tmp_path)
    (task / "instruction.md").unlink()
    with pytest.raises(ValueError, match="instruction"):
        task_records(tmp_path, dataset="terminal-bench-2.1", split="test")


def test_agentpick_subset_selection_and_preparation(monkeypatch, tmp_path):
    import hashlib
    import tarfile
    import tomllib

    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import make_miles_agentpick_data as data

    base, updated = data._BASE_REVISION, data._REVISION
    snapshots = tmp_path / "snapshots"
    for revision in (base, updated):
        (snapshots / revision / "data").mkdir(parents=True)
    (snapshots / base / "metadata").mkdir()
    pymc = "pymc-devs__pymc-7637"
    repaired = "games_20260611_205750_001"
    dropped = "software-engineering_20260604_194036_025"
    rows = [(pymc, "TMAX", "clean"), (repaired, "TMAX", "calibforge_clean"), (dropped, "TMAX", "clean"),
            ("moved", "TMAX", "calibforge_clean"), ("moved2", "TMAX", "clean")]
    rows.extend((f"task-{i}", "TMAX", "clean") for i in range(542 - len(rows)))
    excluded = [("smith-task", "SMITH", "clean"), ("tw_14495", "TMAX", "clean"),
                ("tw_733601", "TMAX", "clean"), ("repair", "TMAX", "repair")]
    (snapshots / base / "metadata/split_assignment.tsv").write_text(
        "task_id\tcorpus\tsplit\n" + "".join("\t".join(row) + "\n" for row in rows + excluded)
    )
    monkeypatch.setattr(data, "hf_hub_download", lambda *a, **kw: pytest.fail("unexpected network access"))
    selected = data.selected_tasks(snapshots)
    assert [r["task_id"] for r in selected] == [r[0] for r in rows]
    monkeypatch.setattr(data, "selected_tasks", lambda archive_dir: selected[:5])

    splits = {
        base: {"clean": [pymc, dropped, "moved2"], "calibforge_clean": [repaired, "moved"]},
        updated: {"clean": [pymc], "calibforge_clean": [repaired], "repair": ["moved2"], "calibforge_repair": ["moved"]},
    }
    for revision, split_ids in splits.items():
        dest = snapshots / revision / "data"
        for split, ids in split_ids.items():
            settings = [
                dict(task_id=task_id, req_cpus=1 if revision == base else 3,
                     req_memory_mb=1024 if revision == base else 3072, est_disk_mb=2048 if revision == base else 8192,
                     protected_paths='["/input"]', protected_cmds="[]")
                for task_id in ids
            ]
            if revision == updated and split != "repair":
                for row in settings:
                    row["validated_test_timeout_s"] = {pymc: 1200, "moved": 1800}.get(row["task_id"])
            pq.write_table(pa.Table.from_pylist(settings), dest / f"{split}.parquet")
            if split in data._ARCHIVES:
                archive = dest / f"tasks-{split}.tar"
                with tarfile.open(archive, "w") as tar:
                    for task_id in ids:
                        task = make_task(tmp_path / revision / "tasks", task_id)
                        if task_id == repaired and revision == updated:
                            with (task / "environment/Dockerfile").open("a") as image:
                                image.write('WORKDIR /build\nWORKDIR /work\nENTRYPOINT ["/entrypoint.sh"]\n')
                        (task / "tests/test.sh").write_text(revision)
                        tar.add(task, arcname=f"tasks/{task_id}")
                digests = data._BASE_ARCHIVES if revision == base else data._ARCHIVES
                monkeypatch.setitem(digests, split, hashlib.sha256(archive.read_bytes()).hexdigest())

    data.prepare(tmp_path, snapshots)
    manifest = tmp_path / "agentpick-csk4gby2/train.jsonl"
    records = [json.loads(line)["metadata"] for line in manifest.read_text().splitlines()]
    assert [r["source_task_id"] for r in records] == [pymc, repaired, dropped, "moved", "moved2"]
    assert [r["agentpick_workdir"] for r in records] == ["/app", "/work", "/app", "/app", "/app"]
    assert records[1]["modal_task_entrypoint"] == "/entrypoint.sh"
    for record, timeout in zip(records, [1200, 600, 600, 1800, 600], strict=True):
        task = tmp_path / record["task_path"]
        assert record["protected_paths"] == ["/input"]
        expected_revision = updated if task.name in (pymc, repaired) else base
        assert (task / "tests/test.sh").read_text() == record["source_revision"] == expected_revision
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["agent"]["user"] == config["verifier"]["user"] == "root"
        assert (config["agent"]["timeout_sec"], config["verifier"]["timeout_sec"]) == (2400, timeout)
        expected = (1, 4096, 4096) if task.name == dropped else (3, 3072, 8192)
        assert tuple(config["environment"][key] for key in ("cpus", "memory_mb", "storage_mb")) == expected


def test_common_root_keeps_train_and_eval_paths_distinct(tmp_path):
    make_task(tmp_path / "train", "same-name")
    make_task(tmp_path / "eval", "same-name")
    train = task_records(tmp_path / "train", dataset="tmax", split="train", path_root=tmp_path)
    test = task_records(tmp_path / "eval", dataset="terminal-bench-2.1", split="test", path_root=tmp_path)
    assert train[0]["metadata"]["task_path"] == "train/same-name"
    assert test[0]["metadata"]["task_path"] == "eval/same-name"


from scripts.make_miles_terminal_data import training_records


def test_all_eligible_tasks_train_without_holdout():
    rows = [{"prompt": str(i), "metadata": {"task_id": str(i)}} for i in range(7)]
    audits = [
        {"task_id": str(i), "prompt_group": group, "fixture_hash": fixture, "fits_initial_action": True}
        for i, (group, fixture) in enumerate(
            [
                ("group1", "f1"),
                ("group1", "f2"),
                ("group2", "f3"),
                ("group3", "f4"),
                ("group4", "f4"),
                ("benchmark", "f5"),
                ("group5", "benchmark_fixture"),
            ]
        )
    ]
    benchmark = [{"prompt_group": "benchmark", "fixture_hash": "benchmark_fixture"}]
    training, excluded = training_records(rows, audits, benchmark)
    train = {r["metadata"]["task_id"] for r in training}
    assert train == {"0", "1", "2", "3"}
    assert all(r["metadata"]["split"] == "train" for r in training)
    assert {e["task_id"] for e in excluded} == {"4", "5", "6"}
    assert training_records(rows, audits, benchmark) == (training, excluded)
    assert all("split" not in row["metadata"] for row in rows)


import json
import sys

from scripts import make_miles_terminal_data as benchmark


def make_tasks(root, count):
    for i in range(count):
        task = root / "terminal-bench-2-1" / f"task-{i:03}"
        (task / "environment").mkdir(parents=True)
        (task / "tests").mkdir()
        (task / "task.toml").write_text('[environment]\ndocker_image = "registry.example/task:fixed"\n')
        (task / "environment/Dockerfile").write_text("FROM scratch\n")
        (task / "instruction.md").write_text(f"Task {i}")


def test_missing_dataset_downloads_pinned_version(monkeypatch, tmp_path):
    calls = []

    def download(argv, *, check):
        calls.append(argv)
        assert check
        make_tasks(tmp_path, 89)

    monkeypatch.setattr(benchmark.subprocess, "run", download)
    benchmark.prepare_tb21(tmp_path, tmp_path / "prepared")
    output = tmp_path / "prepared/tb21.eval.jsonl"
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(calls) == 1
    assert calls[0][:5] == [sys.executable, "-m", "harbor.cli.main", "datasets", "download"]
    assert "@sha256:" in calls[0][5]
    assert len(rows) == 89
    assert all(r["metadata"]["split"] == "test" for r in rows)
    assert all((tmp_path / r["metadata"]["task_path"] / "task.toml").is_file() for r in rows)
    for row in rows:
        task = tmp_path / row["metadata"]["task_path"]
        recipe = (task / "environment/Dockerfile").read_text()
        assert recipe.startswith("FROM registry.example/task:fixed\n")
        assert recipe.count("&& tmux -V") == 1
        assert "docker_image" not in (task / "task.toml").read_text()
        source = tmp_path / "terminal-bench-2-1" / task.name
        assert "docker_image" in (source / "task.toml").read_text()
        assert (source / "environment/Dockerfile").read_text() == "FROM scratch\n"
        assert row["metadata"]["task_id"].endswith(f"/terminal-bench-2-1/{task.name}")
    benchmark.prepare_tb21(tmp_path, tmp_path / "prepared")
    assert len(calls) == 1  # Reuse complete local tasks without network access.


def test_incomplete_dataset_is_not_a_full_validation(tmp_path):
    make_tasks(tmp_path, 2)
    with pytest.raises(ValueError, match="all 89 tasks"):
        benchmark.prepare_tb21(tmp_path, tmp_path / "prepared")
    assert not (tmp_path / "prepared/tb21.eval.jsonl").exists()
