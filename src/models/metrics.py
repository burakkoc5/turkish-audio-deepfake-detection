"""Detection metrics. Label 1 = synthetic; a clip is called synthetic if score >= threshold."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def equal_error_rate(labels, scores):
    """EER where false alarms and misses cross, with linear interpolation."""
    false_alarm, hit, _ = roc_curve(labels, scores, drop_intermediate=False)
    miss = 1 - hit
    i = int(np.argmax(false_alarm >= miss))
    if i == 0:
        return float(false_alarm[0])
    before, after = miss[i - 1] - false_alarm[i - 1], miss[i] - false_alarm[i]
    weight = before / (before - after) if before != after else 0.0
    return float(false_alarm[i - 1] + weight * (false_alarm[i] - false_alarm[i - 1]))


def equal_error_threshold(labels, scores):
    """Midpoint between neighbouring scores with the smallest |FPR - FNR|; ties: lower total error, then lower value."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    values = np.unique(scores)
    candidates = (values[1:] + values[:-1]) / 2
    human, fake = np.sort(scores[labels == 0]), np.sort(scores[labels == 1])
    false_alarm = 1 - np.searchsorted(human, candidates, side="left") / len(human)
    miss = np.searchsorted(fake, candidates, side="left") / len(fake)
    gap = np.round(np.abs(false_alarm - miss), 12)
    return float(candidates[np.lexsort((candidates, np.round(false_alarm + miss, 12), gap))[0]])


def at_threshold(labels, scores, threshold):
    labels, guess = np.asarray(labels), np.asarray(scores) >= threshold
    tp, fp = int((guess & (labels == 1)).sum()), int((guess & (labels == 0)).sum())
    fn, tn = int((~guess & (labels == 1)).sum()), int((~guess & (labels == 0)).sum())
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn)
    return {"accuracy": (tp + tn) / len(labels), "balanced_accuracy": (recall + tn / (tn + fp)) / 2, "precision": precision,
            "recall": recall, "f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (tn + fp), "fnr": fn / (tp + fn),
            "true_human": tn, "false_alarm": fp, "miss": fn, "true_synthetic": tp}


class ClusterBootstrap:
    """Bootstrap of the AUC that draws whole clusters, separately for human and synthetic clips.

    One object keeps one set of draws, so differences between models scored on the same
    clips are paired. The cluster is the speaker or voice; a clip counts as its own
    cluster where only one voice exists, and the interval then says nothing about new voices.
    """

    def __init__(self, labels, clusters, draws, seed):
        self.labels, rng = np.asarray(labels), np.random.default_rng(seed)
        self.sides = []
        for label in (0, 1):
            names, codes = np.unique(np.asarray(clusters)[self.labels == label], return_inverse=True)
            weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws)
            self.sides.append((codes, np.bincount(codes), weights))

    def aucs(self, scores):
        human, fake = (np.asarray(scores)[self.labels == label] for label in (0, 1))
        wins = (fake[None] > human[:, None]) + 0.5 * (fake[None] == human[:, None])
        (rows, row_size, row_weight), (columns, column_size, column_weight) = self.sides
        table = np.zeros((len(row_size), wins.shape[1]))
        np.add.at(table, rows, wins)
        grouped = np.zeros((len(row_size), len(column_size)))
        np.add.at(grouped.T, columns, table.T)
        won = np.einsum("dr,rc,dc->d", row_weight, grouped, column_weight, optimize=True)
        return won / ((row_weight @ row_size) * (column_weight @ column_size))

    def rates(self, scores, threshold):
        """False positive and false negative rate at a fixed threshold in every draw."""
        guess, found = np.asarray(scores) >= threshold, []
        for label, (codes, size, weight) in enumerate(self.sides):
            wrong = np.bincount(codes, weights=guess[self.labels == label] != label, minlength=len(size))
            found.append((weight @ wrong) / (weight @ size))
        return found

    def interval(self, scores, reference=None):
        """95% interval of the AUC, or of the AUC difference scores - reference."""
        found = self.aucs(scores) - (0 if reference is None else self.aucs(reference))
        return tuple(float(v) for v in np.percentile(found, [2.5, 97.5]))


def auc(labels, scores):
    return float(roc_auc_score(labels, scores))
