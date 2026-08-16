"""Train or resume the no-memory BC-v0 diagnostic model."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from wrmbot.dataset import (
    DatasetLockError,
    REPLAY_VALIDATION,
    iter_locked_teacher_examples,
    load_dataset_lock,
)
from wrmbot.ml import (
    BCV0_MODEL_CONFIG_VERSION,
    LOSS_WEIGHTS,
    BCV0Model,
    BCBatch,
    TensorizationError,
    TrainingSampler,
    bcv0_loss,
    collate_examples,
    load_checkpoint,
    save_checkpoint,
    tensorize_record,
)


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ) + "\n").encode("utf-8")


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, value: object) -> None:
    _atomic_bytes(path, _json_bytes(value))


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}-", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        with open(temporary, "r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _training_config(
    *, seed: int, batch_size: int, learning_rate: float,
    steps_per_epoch: int | None, hidden: int, validation_batch_size: int,
) -> dict[str, object]:
    return {
        "model_config_version": BCV0_MODEL_CONFIG_VERSION,
        "seed": seed,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "steps_per_epoch": steps_per_epoch,
        "hidden": hidden,
        "validation_batch_size": validation_batch_size,
        "loss_weights": LOSS_WEIGHTS,
    }


def _generation_pointer(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid_generation_pointer") from exc
    if (
        value.get("schema") != 1
        or not isinstance(value.get("generation"), str)
        or not isinstance(value.get("best_generation"), str)
    ):
        raise ValueError("invalid_generation_pointer")
    return value


def _load_generation(
    output_dir: Path,
    generation_name: str,
    model: BCV0Model,
    optimizer_state: object,
) -> tuple[BCV0Model, object, dict, dict]:
    if Path(generation_name).name != generation_name:
        raise ValueError("invalid_generation_name")
    root = output_dir / "generations" / generation_name
    manifest_path = root / "generation-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        state = json.loads((root / "training-state.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("incomplete_checkpoint_generation") from exc
    if (
        manifest.get("schema") != 1
        or manifest.get("generation") != generation_name
        or manifest.get("state_sha256") != _sha(root / "training-state.json")
        or manifest.get("model_sha256") != _sha(root / "model.eqx")
        or manifest.get("optimizer_sha256") != _sha(root / "optimizer.eqx")
    ):
        raise ValueError("checkpoint_generation_hash_mismatch")
    restored_model = load_checkpoint(model, root / "model.eqx")
    restored_optimizer = eqx.tree_deserialise_leaves(
        str(root / "optimizer.eqx"), optimizer_state
    )
    return restored_model, restored_optimizer, state, manifest


def _write_generation(
    output_dir: Path,
    *,
    epoch: int,
    model: BCV0Model,
    optimizer_state: object,
    state: dict,
    best_generation: str | None,
    is_best: bool,
    interrupt_after: str | None = None,
) -> tuple[str, str]:
    allowed_interrupts = {None, "model", "optimizer", "state", "pointer"}
    if interrupt_after not in allowed_interrupts:
        raise ValueError("invalid_checkpoint_interrupt")
    generations = output_dir / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".generation-{epoch:04d}-", dir=generations))
    try:
        save_checkpoint(model, temporary / "model.eqx")
        if interrupt_after == "model":
            raise RuntimeError("checkpoint_interrupt_after_model")
        eqx.tree_serialise_leaves(str(temporary / "optimizer.eqx"), optimizer_state)
        if interrupt_after == "optimizer":
            raise RuntimeError("checkpoint_interrupt_after_optimizer")
        _atomic_json(temporary / "training-state.json", state)
        if interrupt_after == "state":
            raise RuntimeError("checkpoint_interrupt_after_state")
        content = {
            "schema": 1,
            "epoch": epoch,
            "model_sha256": _sha(temporary / "model.eqx"),
            "optimizer_sha256": _sha(temporary / "optimizer.eqx"),
            "state_sha256": _sha(temporary / "training-state.json"),
        }
        content_sha = sha256(_json_bytes(content)).hexdigest()
        generation_name = f"generation-{epoch:04d}-{content_sha[:16]}"
        content["generation"] = generation_name
        _atomic_json(temporary / "generation-manifest.json", content)
        destination = generations / generation_name
        if destination.exists():
            existing = json.loads(
                (destination / "generation-manifest.json").read_text(encoding="utf-8")
            )
            if existing != content:
                raise ValueError("checkpoint_generation_collision")
            shutil.rmtree(temporary)
        else:
            os.replace(temporary, destination)
        selected_best = generation_name if is_best else best_generation
        if not isinstance(selected_best, str):
            selected_best = generation_name
        if is_best:
            _atomic_json(output_dir / "best-generation.json", {
                "schema": 1,
                "generation": generation_name,
            })
        _atomic_json(output_dir / "latest-generation.json", {
            "schema": 1,
            "generation": generation_name,
            "best_generation": selected_best,
        })
        if interrupt_after == "pointer":
            raise RuntimeError("checkpoint_interrupt_after_pointer")
        return generation_name, selected_best
    except Exception:
        # Unreferenced temporary generations are intentionally harmless. Keep
        # them for interruption tests and post-mortem inspection.
        raise


def _load_frame_audit(
    labels: Path,
    dataset_lock: Path,
    frame_audit: Path | None,
) -> tuple[frozenset[tuple[str, int, str, int]], str | None]:
    if frame_audit is None:
        return frozenset(), None
    try:
        value = json.loads(frame_audit.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetLockError("invalid_frame_audit_file") from exc
    if value.get("schema") != 1:
        raise DatasetLockError("unsupported_frame_audit_schema")
    if value.get("dataset_lock_sha256") != _sha(dataset_lock):
        raise DatasetLockError("frame_audit_dataset_lock_mismatch")
    manifest = labels / "manifest.json"
    if value.get("labels_manifest_sha256") != _sha(manifest):
        raise DatasetLockError("frame_audit_manifest_mismatch")
    excluded: set[tuple[str, int, str, int]] = set()
    for slice_value in value.get("slices", {}).values():
        records = slice_value.get("excluded_records", [])
        if not isinstance(records, list):
            raise DatasetLockError("invalid_frame_audit_records")
        for record in records:
            if not isinstance(record, dict):
                raise DatasetLockError("invalid_frame_audit_record")
            key = (
                record.get("replay_id"),
                record.get("teacher_player_id"),
                record.get("teacher_role"),
                record.get("frame_index"),
            )
            if (
                not isinstance(key[0], str)
                or type(key[1]) is not int
                or not isinstance(key[2], str)
                or type(key[3]) is not int
                or key[3] < 0
            ):
                raise DatasetLockError("invalid_frame_audit_key")
            if key in excluded:
                raise DatasetLockError("duplicate_frame_audit_key")
            excluded.add(key)
    return frozenset(excluded), _sha(frame_audit)


def _fingerprint(root: Path) -> str:
    files = [
        root / "src" / "wrmbot" / "ml" / "bc.py",
        root / "src" / "wrmbot" / "ml" / "bcv0.py",
        root / "src" / "wrmbot" / "ml" / "data.py",
        root / "src" / "wrmbot" / "dataset.py",
        root / "tools" / "train_bc_v0.py",
    ]
    return sha256("\n".join(_sha(path) for path in files).encode()).hexdigest()


def _perspective_keys_sha256(keys: tuple[tuple[str, int, str], ...]) -> str:
    encoded = json.dumps(
        [list(key) for key in keys],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _batch(records: list[dict], batch_size: int):
    for index in range(0, len(records), batch_size):
        yield collate_examples(records[index:index + batch_size])


def _collate_checked(records: list[dict]) -> BCBatch:
    """Fail closed with a stable perspective/frame reason on bad labels."""

    try:
        return collate_examples(records)
    except TensorizationError as exc:
        for record in records:
            try:
                tensorize_record(record)
            except TensorizationError as item_exc:
                raise DatasetLockError(
                    "invalid_training_label:"
                    f"{record.get('replay_id')}:{record.get('teacher_player_id')}"
                    f":{record.get('teacher_role')}:{record.get('turn')}:{item_exc}"
                ) from item_exc
        raise DatasetLockError(f"invalid_training_batch:{exc}") from exc


def _probe_records(sampler: TrainingSampler, plan: object, limit: int) -> list[dict]:
    records: list[dict] = []
    for record in sampler.iter_epoch(plan):
        records.append(record)
        if len(records) >= limit:
            break
    return records


def _metrics(model: BCV0Model, records: list[dict], batch_size: int) -> dict:
    totals = []
    top1 = []
    free_correct = []
    value_losses = []
    for batch in _batch(records, batch_size):
        losses = bcv0_loss(model, batch)
        logits, action_logits, values = model(batch)
        masked = jnp.where(batch.candidate_mask > 0, logits, -1e9)
        chosen = jnp.argmax(masked, axis=-1)
        positive = jnp.take_along_axis(
            batch.positive_mask, chosen[:, None], axis=1
        ).squeeze(1)
        legal_action_logits = jnp.where(batch.action_mask > 0, action_logits, -1e9)
        action_pred = jnp.argmax(
            legal_action_logits.reshape(legal_action_logits.shape[0], -1), axis=-1
        )
        action_target = jnp.argmax(
            batch.action_target.reshape(batch.action_target.shape[0], -1), axis=-1
        )
        free_mask = batch.free_action_target > 0
        totals.append(float(losses.total))
        top1.extend(float(item) for item in positive)
        if int(jnp.sum(free_mask)):
            free_correct.extend(
                bool(item) for item in (action_pred == action_target)[free_mask]
            )
        value_losses.append(float(jnp.mean((values - batch.value_target) ** 2)))
    return {
        "loss": sum(totals) / max(len(totals), 1),
        "candidate_top1": sum(top1) / max(len(top1), 1),
        "free_action_accuracy": (
            sum(free_correct) / len(free_correct) if free_correct else None
        ),
        "value_mse": sum(value_losses) / max(len(value_losses), 1),
    }


@eqx.filter_jit
def _validation_step(model: BCV0Model, *arrays: object) -> tuple[object, ...]:
    batch = BCBatch(*arrays)
    losses = bcv0_loss(model, batch)
    logits, action_logits, values = model(batch)
    masked = jnp.where(batch.candidate_mask > 0, logits, -1e9)
    chosen = jnp.argmax(masked, axis=-1)
    positive = jnp.take_along_axis(
        batch.positive_mask, chosen[:, None], axis=1
    ).squeeze(1)
    legal_action_logits = jnp.where(
        batch.action_mask > 0, action_logits, -1e9
    )
    action_pred = jnp.argmax(
        legal_action_logits.reshape(legal_action_logits.shape[0], -1),
        axis=-1,
    )
    action_target = jnp.argmax(
        batch.action_target.reshape(batch.action_target.shape[0], -1),
        axis=-1,
    )
    free_mask = batch.free_action_target > 0
    return (
        losses.total,
        jnp.sum(positive),
        jnp.sum((action_pred == action_target) & free_mask),
        jnp.sum(free_mask),
        jnp.sum((values - batch.value_target) ** 2),
    )


def _make_train_step(optimizer: object):
    @eqx.filter_jit
    def step(model: BCV0Model, optimizer_state: object, *arrays: object):
        batch = BCBatch(*arrays)

        def objective(value: BCV0Model):
            return bcv0_loss(value, batch).total

        before, gradients = eqx.filter_value_and_grad(objective)(model)
        gradient_leaves = jax.tree_util.tree_leaves(
            eqx.filter(gradients, eqx.is_array)
        )
        gradients_finite = jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(item)) for item in gradient_leaves])
        )
        updates, next_state = optimizer.update(
            gradients, optimizer_state, eqx.filter(model, eqx.is_array)
        )
        updated = eqx.apply_updates(model, updates)
        parameter_leaves = jax.tree_util.tree_leaves(
            eqx.filter(updated, eqx.is_array)
        )
        parameters_finite = jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(item)) for item in parameter_leaves])
        )
        after = bcv0_loss(updated, batch)
        losses_finite = jnp.all(
            jnp.stack([
                jnp.isfinite(before),
                jnp.isfinite(after.total),
                jnp.isfinite(after.candidate),
                jnp.isfinite(after.free_action),
                jnp.isfinite(after.value),
            ])
        )
        return (
            updated,
            next_state,
            losses_finite,
            gradients_finite,
            parameters_finite,
        )

    return step


def _validation_metrics(
    labels: Path,
    lock: object,
    model: BCV0Model,
    batch_size: int,
) -> dict:
    totals = []
    candidate = []
    free_correct = []
    value_losses = []
    frames = 0
    free_count_total = 0
    records: list[dict] = []

    def consume() -> None:
        nonlocal frames, free_count_total
        if not records:
            return
        batch = _collate_checked(records)
        total_loss, positive, free_hits, free_count, value_loss = _validation_step(
            model,
            *(getattr(batch, field) for field in BCBatch.__dataclass_fields__),
        )
        totals.append(float(total_loss) * len(records))
        candidate.append(int(positive))
        free_correct.append(int(free_hits))
        value_losses.append(float(value_loss))
        free_count_total += int(free_count)
        frames += len(records)
        records.clear()

    for record, _assignment in iter_locked_teacher_examples(
        labels, lock, evaluation_slice=REPLAY_VALIDATION
    ):
        records.append(record)
        if len(records) >= batch_size:
            consume()
    consume()
    if not frames:
        raise DatasetLockError("empty_validation_slice")
    return {
        "frames": frames,
        "loss": sum(totals) / frames,
        "candidate_top1": sum(candidate) / frames,
        "free_action_accuracy": (
            sum(free_correct) / free_count_total
            if free_count_total else None
        ),
        "value_mse": sum(value_losses) / frames,
    }


def run_training(
    labels: Path,
    dataset_lock: Path,
    output_dir: Path,
    *,
    seed: int = 0,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    max_epochs: int = 20,
    steps_per_epoch: int | None = None,
    hidden: int = 32,
    validation_batch_size: int = 512,
    frame_audit: Path | None = None,
    resume: bool = False,
    checkpoint_interrupt_after: str | None = None,
) -> dict:
    if (
        batch_size < 1
        or validation_batch_size < 1
        or max_epochs < 1
        or hidden < 8
    ):
        raise ValueError("invalid_training_config")
    lock = load_dataset_lock(dataset_lock)
    excluded_frame_keys, frame_audit_sha = _load_frame_audit(
        labels, dataset_lock, frame_audit
    )
    sampler = TrainingSampler(
        labels,
        lock,
        seed=seed,
        excluded_frame_keys=excluded_frame_keys,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "bcv0.eqx"
    legacy_latest_checkpoint = output_dir / "bcv0-latest.eqx"
    legacy_best_checkpoint = output_dir / "bcv0-best.eqx"
    legacy_optimizer_path = output_dir / "optimizer.eqx"
    legacy_state_path = output_dir / "training-state.json"
    latest_pointer_path = output_dir / "latest-generation.json"
    config = _training_config(
        seed=seed,
        batch_size=batch_size,
        learning_rate=learning_rate,
        steps_per_epoch=steps_per_epoch,
        hidden=hidden,
        validation_batch_size=validation_batch_size,
    )
    model = BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed))
    optimizer = optax.adamw(learning_rate)
    train_step = _make_train_step(optimizer)
    optimizer_state = optimizer.init(model)
    start_epoch = 0
    global_step = 0
    best_validation_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    latest_generation = None
    best_generation = None
    finite = {"losses": True, "gradients": True, "parameters": True}
    if resume:
        if latest_pointer_path.is_file():
            pointer = _generation_pointer(latest_pointer_path)
            latest_generation = pointer["generation"]
            best_generation = pointer["best_generation"]
            model, optimizer_state, state, _manifest = _load_generation(
                output_dir, latest_generation, model, optimizer_state
            )
            # Validate the selected best generation even though training
            # resumes from latest.
            _load_generation(
                output_dir,
                best_generation,
                BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed)),
                optimizer.init(BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed))),
            )
            if state.get("schema") != 2:
                raise ValueError("unsupported_training_state_schema")
            if state.get("training_config") != config:
                raise ValueError("resume_training_config_mismatch")
        else:
            try:
                state = json.loads(legacy_state_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError("missing_resume_state") from exc
            if not (
                legacy_optimizer_path.is_file()
                and (legacy_latest_checkpoint.is_file() or checkpoint.is_file())
            ):
                raise ValueError("incomplete_legacy_resume_state")
            resume_path = (
                legacy_latest_checkpoint
                if legacy_latest_checkpoint.is_file() else checkpoint
            )
            model = load_checkpoint(model, resume_path)
            optimizer_state = eqx.tree_deserialise_leaves(
                str(legacy_optimizer_path), optimizer_state
            )
        if state.get("dataset_lock_sha256") != _sha(dataset_lock):
            raise ValueError("resume_dataset_lock_mismatch")
        if state.get("frame_audit_sha256") != frame_audit_sha:
            raise ValueError("resume_frame_audit_mismatch")
        start_epoch = int(state["next_epoch"])
        global_step = int(state["global_step"])
        best_validation_loss = float(state.get("best_validation_loss", float("inf")))
        best_epoch = int(state.get("best_epoch", -1))
        epochs_without_improvement = int(
            state.get("epochs_without_improvement", 0)
        )
        history = list(state.get("history", []))
        saved_finite = state.get("finite_checks")
        if isinstance(saved_finite, dict):
            finite = {
                key: bool(finite[key] and saved_finite.get(key) is True)
                for key in finite
            }
    for epoch in range(start_epoch, max_epochs):
        plan = sampler.plan_epoch(epoch)
        records = []
        epoch_steps = 0
        for record in sampler.iter_epoch(plan):
            records.append(record)
            if len(records) < batch_size:
                continue
            batch = _collate_checked(records)
            (
                model,
                optimizer_state,
                losses_finite,
                gradients_finite,
                parameters_finite,
            ) = train_step(
                model,
                optimizer_state,
                *(getattr(batch, field) for field in BCBatch.__dataclass_fields__),
            )
            finite["losses"] &= bool(losses_finite)
            finite["gradients"] &= bool(gradients_finite)
            finite["parameters"] &= bool(parameters_finite)
            records = []
            global_step += 1
            epoch_steps += 1
            if steps_per_epoch is not None and epoch_steps >= steps_per_epoch:
                break
        if records and (steps_per_epoch is None or epoch_steps < steps_per_epoch):
            batch = _collate_checked(records)
            (
                model,
                optimizer_state,
                losses_finite,
                gradients_finite,
                parameters_finite,
            ) = train_step(
                model,
                optimizer_state,
                *(getattr(batch, field) for field in BCBatch.__dataclass_fields__),
            )
            finite["losses"] &= bool(losses_finite)
            finite["gradients"] &= bool(gradients_finite)
            finite["parameters"] &= bool(parameters_finite)
            global_step += 1
            epoch_steps += 1
        validation = _validation_metrics(
            labels, lock, model, validation_batch_size
        )
        improved = validation["loss"] < best_validation_loss
        if improved:
            best_validation_loss = validation["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append({
            "epoch": epoch,
            "steps": epoch_steps,
            "sample_keys_sha256": plan.sample_keys_sha256,
            "train_probe": _metrics(
                model,
                _probe_records(sampler, plan, min(batch_size, 32)),
                batch_size,
            ),
            "validation": validation,
        })
        state = {
            "schema": 2,
            "next_epoch": epoch + 1,
            "global_step": global_step,
            "dataset_lock_sha256": _sha(dataset_lock),
            "frame_audit_sha256": frame_audit_sha,
            "training_config": config,
            "epoch_plan_sha256": plan.sample_keys_sha256,
            "best_validation_loss": best_validation_loss,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "finite_checks": finite,
            "history": history,
        }
        latest_generation, best_generation = _write_generation(
            output_dir,
            epoch=epoch,
            model=model,
            optimizer_state=optimizer_state,
            state=state,
            best_generation=best_generation,
            is_best=improved,
            interrupt_after=checkpoint_interrupt_after,
        )
        if epochs_without_improvement >= 3:
            break
    if best_generation is not None and latest_generation is not None:
        best_root = output_dir / "generations" / best_generation
        latest_root = output_dir / "generations" / latest_generation
        _atomic_copy(best_root / "model.eqx", checkpoint)
        selected_optimizer_path = best_root / "optimizer.eqx"
        latest_optimizer_path = latest_root / "optimizer.eqx"
        latest_checkpoint_path = latest_root / "model.eqx"
    elif legacy_best_checkpoint.is_file() or checkpoint.is_file():
        best_path = legacy_best_checkpoint if legacy_best_checkpoint.is_file() else checkpoint
        _atomic_copy(best_path, checkpoint)
        selected_optimizer_path = legacy_optimizer_path
        latest_optimizer_path = legacy_optimizer_path
        latest_checkpoint_path = (
            legacy_latest_checkpoint
            if legacy_latest_checkpoint.is_file() else checkpoint
        )
    else:
        raise ValueError("missing_completed_checkpoint_generation")
    selected_model = load_checkpoint(
        BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed)), checkpoint
    )
    restored = load_checkpoint(
        BCV0Model(hidden=hidden, key=jax.random.PRNGKey(seed)), checkpoint
    )
    probe_plan = sampler.plan_epoch(max(start_epoch, 0))
    probe_records = _probe_records(sampler, probe_plan, min(batch_size, 32))
    probe = collate_examples(probe_records)
    logits = selected_model(probe)
    restored_logits = restored(probe)
    reload_max_diff = max(
        float(jnp.max(jnp.abs(left - right)))
        for left, right in zip(logits, restored_logits)
    )
    manifest = {
        "schema": 1,
        "model": "BC-v0",
        "model_config_version": BCV0_MODEL_CONFIG_VERSION,
        "dataset_lock_sha256": _sha(dataset_lock),
        "frame_audit_sha256": frame_audit_sha,
        "excluded_frame_count": len(excluded_frame_keys),
        "excluded_perspective_count": len(sampler.excluded_perspective_keys),
        "excluded_perspective_keys_sha256": _perspective_keys_sha256(
            sampler.excluded_perspective_keys
        ),
        "checkpoint_sha256": _sha(checkpoint),
        "optimizer_sha256": _sha(selected_optimizer_path),
        "latest_optimizer_sha256": _sha(latest_optimizer_path),
        "code_fingerprint": _fingerprint(Path(__file__).resolve().parents[1]),
        "seed": seed,
        "batch_size": batch_size,
        "validation_batch_size": validation_batch_size,
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "hidden": hidden,
        "loss_weights": LOSS_WEIGHTS,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "stopped_early": epochs_without_improvement >= 3,
        "checkpoint_filename": checkpoint.name,
        "latest_checkpoint_filename": str(
            latest_checkpoint_path.relative_to(output_dir)
        ).replace("\\", "/"),
        "latest_checkpoint_sha256": _sha(latest_checkpoint_path),
        "latest_generation": latest_generation,
        "best_generation": best_generation,
        "generation_schema": 1,
        "finite_checks": finite,
        "reload_max_abs_diff": reload_max_diff,
        "history": history,
    }
    _atomic_json(output_dir / "checkpoint-manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("dataset_lock", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--validation-batch-size", type=int, default=512)
    parser.add_argument("--frame-audit", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = run_training(
            args.labels,
            args.dataset_lock,
            args.output_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_epochs=args.max_epochs,
            steps_per_epoch=args.steps_per_epoch,
            hidden=args.hidden,
            validation_batch_size=args.validation_batch_size,
            frame_audit=args.frame_audit,
            resume=args.resume,
        )
    except (DatasetLockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
