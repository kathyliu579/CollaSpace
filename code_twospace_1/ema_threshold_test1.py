import torch

class EMAThreshold:
    def __init__(self, num_classes, n_sigma=2, momentum=0.999):
        
        self.num_classes = num_classes
        self.n_sigma = n_sigma
        self.m = momentum

        # initialize Gaussian mean and variance
        self.prob_max_mu_t = torch.tensor(0.9)
        # self.prob_max_mu_t = torch.tensor(1.0 / self.num_classes)
        #self.prob_max_var_t = torch.tensor(1.0)
        self.count_gaps_mu_t = torch.tensor(1.0 / self.num_classes)
        #self.count_gaps_var_t = torch.tensor(1.0)
        # self.consistency_count_mu_t = torch.tensor(1.0 / 100)
        # self.consistency_count_mu_t = torch.tensor(1.0 / self.num_classes)
        self.consistency_count_mu_t = torch.tensor(0.9)
        #self.prob_max_var_t = torch.tensor(1.0)

        self.count_gap_mu_t = None
    
    def update(self, max_probs, count_gaps, consistency_count):
        
        prob_max_mu_t = torch.mean(max_probs)
        # prob_max_var_t = torch.var(max_probs, unbiased=True)
        self.prob_max_mu_t = self.m * self.prob_max_mu_t + (1 - self.m) * prob_max_mu_t.item()
        # self.prob_max_var_t = self.m * self.prob_max_var_t + (1 - self.m) * prob_max_var_t.item()
        count_gaps_mu_t = torch.mean(count_gaps)
        # count_gaps_var_t = torch.var(max_probs, unbiased=True)
        self.count_gaps_mu_t = self.m * self.count_gaps_mu_t + (1 - self.m) * count_gaps_mu_t.item()
        # self.count_gaps_var_t = self.m * self.count_gaps_var_t + (1 - self.m) * count_gaps_var_t.item()
        consistency_count_mu_t = torch.mean(consistency_count)
        # print('mean(consistency_count)', consistency_count_mu_t.item())
        # consistency_count_var_t = torch.var(max_probs, unbiased=True)
        self.consistency_count_mu_t = self.m * self.consistency_count_mu_t + (1 - self.m) * consistency_count_mu_t.item()
        # self.consistency_count_var_t = self.m * self.consistency_count_var_t + (1 - self.m) * consistency_count_var_t.item()
        