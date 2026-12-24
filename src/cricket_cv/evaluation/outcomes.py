"""Outcome metrics and boundary aggregation, including explicit coverage."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from cricket_cv.activity.labels import ACTIVITIES


def scores(truth, predicted, classes=ACTIVITIES):
    labels = list(range(len(classes)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=labels, average='macro', zero_division=0)
    return {
        'n': len(truth), 'accuracy': float(accuracy_score(truth, predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(truth, predicted)),
        'macro_precision': float(precision), 'macro_recall': float(recall), 'macro_f1': float(f1),
        'per_class': classification_report(truth, predicted, labels=labels, target_names=classes,
                                           output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(truth, predicted, labels=labels).tolist(),
    }


def boundary_scores(truth, probabilities):
    truth = np.minimum(truth, 2)
    grouped = np.column_stack((probabilities[:, :2], probabilities[:, 2:].sum(axis=1)))
    return scores(truth, grouped.argmax(1), ['normal', 'wide', 'boundary'])


def selective_scores(truth, probabilities, threshold=.70):
    accepted = probabilities.max(1) >= threshold
    count = int(accepted.sum())
    return {
        'threshold': threshold, 'total': len(truth), 'accepted': count,
        'coverage': count / len(truth),
        'accuracy_on_accepted': float((truth[accepted] == probabilities[accepted].argmax(1)).mean())
        if count else None,
    }


def prediction_table(manifest, ids, probabilities):
    table = manifest.iloc[ids][['clip_id', 'label', 'match_id', 'fold', 'split', 'force_test']].copy()
    table['predicted'] = np.array(ACTIVITIES)[probabilities.argmax(1)]
    table['confidence'] = probabilities.max(1)
    for i, name in enumerate(ACTIVITIES):
        table['p_' + name] = probabilities[:, i]
    return table
