import math
import torch


def bernoulli_entropy(prob, eps=1e-6):
    prob = prob.clamp(eps, 1.0 - eps)
    entropy = -(prob * torch.log(prob) + (1.0 - prob) * torch.log(1.0 - prob))
    return entropy / math.log(2.0)


def categorical_entropy_from_logits(logits, dim=1, eps=1e-6):
    probs = torch.softmax(logits, dim=dim).clamp(eps, 1.0)
    entropy = -(probs * torch.log(probs)).sum(dim=dim, keepdim=True)
    return entropy / math.log(float(logits.size(dim)))


def calvin_uncertainty_maps(available_actions, q_values):
    aa_entropy = bernoulli_entropy(available_actions)
    availability_uncertainty = aa_entropy.mean(dim=1, keepdim=True)
    planner_uncertainty = categorical_entropy_from_logits(q_values, dim=1)

    uncertainty_heatmap = 0.5 * availability_uncertainty + 0.5 * planner_uncertainty
    action_uncertainty = 0.5 * aa_entropy + 0.5 * planner_uncertainty.expand_as(aa_entropy)

    return {
        "aa_uncertainty": availability_uncertainty,
        "planner_uncertainty": planner_uncertainty,
        "uncertainty_heatmap": uncertainty_heatmap,
        "action_uncertainty": action_uncertainty,
    }
