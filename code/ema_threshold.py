"""Exponential moving averages for pixel selection thresholds."""

import torch


class EMAThreshold:
    def __init__(self, num_classes, n_sigma=2, momentum=0.999):

        self.num_classes = num_classes
        self.n_sigma = n_sigma
        self.m = momentum

        self.prob_max_mu_t = torch.tensor(0.9)
        self.count_gaps_mu_t = torch.tensor(1.0 / self.num_classes)
        self.consistency_count_mu_t = torch.tensor(0.9)

        self.count_gap_mu_t = None

    def update(self, max_probs, count_gaps, consistency_count):

        prob_max_mu_t = torch.mean(max_probs)
        self.prob_max_mu_t = self.m * self.prob_max_mu_t + (1 - self.m) * prob_max_mu_t.item()
        count_gaps_mu_t = torch.mean(count_gaps)
        self.count_gaps_mu_t = (
            self.m * self.count_gaps_mu_t + (1 - self.m) * count_gaps_mu_t.item()
        )
        consistency_count_mu_t = torch.mean(consistency_count)
        self.consistency_count_mu_t = (
            self.m * self.consistency_count_mu_t + (1 - self.m) * consistency_count_mu_t.item()
        )
