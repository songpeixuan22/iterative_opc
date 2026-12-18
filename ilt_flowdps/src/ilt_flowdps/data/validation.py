"""Portable selection of the exact saved SFT validation targets."""

import hashlib
import json

from .paired_png import _index_pngs, read_png


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select_validation_targets(record, target_dir, max_samples):
    if type(max_samples) is not int or max_samples < 0:
        raise ValueError("max_samples must be a non-negative integer")
    config = record["config"]
    train_ids, val_ids = record["contract"]["train_ids"], record["contract"]["validation_ids"]
    if not val_ids or len(set(train_ids + val_ids)) != len(train_ids) + len(val_ids):
        raise ValueError("Invalid/overlapping saved validation split")
    all_ids = sorted(train_ids + val_ids, key=int if config["pairing"] == "number" else str)
    targets = _index_pngs(target_dir, "", config["pairing"])
    if set(targets) != set(all_ids):
        raise ValueError("Local target IDs must exactly match the saved full dataset")
    positions = {sample_id: index for index, sample_id in enumerate(all_ids)}
    selected = val_ids[:max_samples] if max_samples else val_ids
    samples = []
    for sample_id in selected:
        read_png(targets[sample_id], config["image_size"], binary=True)
        samples.append(dict(sample_id=sample_id, dataset_index=positions[sample_id],
                            noise_seed=(config["seed"] + 1000000 + positions[sample_id]) % 2**63,
                            target_sha256=sha256(targets[sample_id])))
    return samples, targets


def selection_manifest(record, samples):
    train = record["contract"]["train_ids"]
    validation = record["contract"]["validation_ids"]
    ids = [item["sample_id"] for item in samples]
    if set(ids) & set(train) or not set(ids) <= set(validation):
        raise ValueError("Evaluation IDs must be held out from SFT optimizer updates")
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(samples=samples, selection_id=digest(samples), sampling="saved_validation_order_prefix",
                train_count=len(train), validation_count=len(validation),
                train_ids_sha256=digest(train), validation_ids_sha256=digest(validation),
                selected_training_overlap=[], role="validation_used_for_checkpoint_selection",
                prior_pretraining_exclusion="not established")
