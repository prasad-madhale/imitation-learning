"""TensorBoard scalar logging (replaces tf.summary.FileWriter) plus a CSV copy."""
import csv
import os

from torch.utils.tensorboard import SummaryWriter


class ScalarLogger:
    def __init__(self, logdir, csv_path=None):
        self.writer = SummaryWriter(logdir)
        self.csv_path = csv_path
        self.rows = []

    def log(self, tag, value, step):
        self.writer.add_scalar(tag, value, step)
        self.rows.append((tag, step, value))

    def close(self):
        self.writer.close()
        if self.csv_path:
            os.makedirs(os.path.dirname(self.csv_path) or ".", exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["tag", "step", "value"])
                w.writerows(self.rows)
