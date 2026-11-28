"""Evaluate source retention and source top-1 on a complete stream after deployment."""
import numpy as np


def retention_metrics(source_logits, source_labels, offsets):
    """Offsets are ADDED to source logits. Supply initial state and all post-update states.

    The final update has no successor within the stream. 'ever' includes it; 'served'
    excludes it. Repeated states are weighted by their actual number of served batches.
    Returns a summary dict and a boolean per-image mask of any prediction disagreement.
    """
    logits = np.asarray(source_logits)
    labels = np.asarray(source_labels)
    offsets = np.asarray(offsets)
    assert logits.shape[0] == len(labels) and logits.shape[1] == offsets.shape[1]
    assert len(offsets) >= 2 and not np.any(offsets[0])
    frozen = logits.argmax(1)
    unique, ids = np.unique(offsets, axis=0, return_inverse=True)
    any_disagreement = np.zeros(len(labels), dtype=bool)
    served_disagreement = np.zeros_like(any_disagreement)
    changed = np.empty(len(unique))
    correct = np.empty(len(unique))
    served = set(ids[:-1])
    for j, offset in enumerate(unique):
        top = (logits + offset).argmax(1)
        mismatch = top != frozen
        any_disagreement |= mismatch
        if j in served:
            served_disagreement |= mismatch
        changed[j] = mismatch.mean()
        correct[j] = (top == labels).mean()
    return dict(source_examples=len(labels),
                ever_count=int(any_disagreement.sum()), ever_pct=100 * any_disagreement.mean(),
                ever_served_pct=100 * served_disagreement.mean(),
                max_state_pct=100 * changed.max(), mean_served_pct=100 * changed[ids[:-1]].mean(),
                frozen_source_top1=100 * (frozen == labels).mean(),
                mean_served_source_top1=100 * correct[ids[:-1]].mean(),
                worst_source_top1=100 * correct.min(), final_source_top1=100 * correct[ids[-1]]), any_disagreement
