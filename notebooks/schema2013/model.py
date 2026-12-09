"""McClelland (2013): explicit online squared-error BP and competitive learning.

Float64, no autograd/optimizer defaults. Each gradient uses pre-update weights.
Published equations are the defaults; diagnostic alternatives are named explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pattern:
    name: str
    item: int
    relation: int
    target: np.ndarray
    mask: np.ndarray
    critical: int = -1
    novel: bool = False


class Rumelhart:
    """Item -> 8 representation -> 15 hidden -> 36 sigmoid outputs.

    Relation has a separate 4 x 15 projection. Output biases are fixed -2.
    Input units are localist, so only the active item's row has a gradient.
    """
    keys = ('item_rep', 'rep_bias', 'rep_hidden', 'rel_hidden', 'hidden_bias',
            'hidden_output', 'output_bias')

    def __init__(self, n_items: int, rng: np.random.Generator):
        self.n_items = n_items
        self.item_rep = rng.uniform(-.45, .45, (n_items, 8))
        self.rep_bias = rng.uniform(-.45, .45, 8)
        self.rep_hidden = rng.uniform(-.45, .45, (8, 15))
        self.rel_hidden = rng.uniform(-.45, .45, (4, 15))
        self.hidden_bias = rng.uniform(-.45, .45, 15)
        self.hidden_output = rng.uniform(-.45, .45, (15, 36))
        self.output_bias = np.full(36, -2.)

    def state(self):
        return {k: getattr(self, k).copy() for k in self.keys}

    @classmethod
    def from_state(cls, state):
        obj = cls.__new__(cls)
        for k in cls.keys:
            setattr(obj, k, np.array(state[k], dtype=np.float64, copy=True))
        obj.n_items = len(obj.item_rep)
        return obj

    def clone(self):
        return self.from_state(self.state())

    @staticmethod
    def sigmoid(x):
        return 1. / (1. + np.exp(-x))

    def forward(self, item, relation):
        rep = self.sigmoid(self.item_rep[item] + self.rep_bias)
        hidden = self.sigmoid(rep @ self.rep_hidden + self.rel_hidden[relation] + self.hidden_bias)
        out = self.sigmoid(hidden @ self.hidden_output + self.output_bias)
        return rep, hidden, out

    def predict(self, patterns):
        items = np.array([p.item for p in patterns])
        rels = np.array([p.relation for p in patterns])
        rep = self.sigmoid(self.item_rep[items] + self.rep_bias)
        hidden = self.sigmoid(rep @ self.rep_hidden + self.rel_hidden[rels] + self.hidden_bias)
        return self.sigmoid(hidden @ self.hidden_output + self.output_bias)

    def loss(self, p):
        error = (self.forward(p.item, p.relation)[2] - p.target) * p.mask
        return .5 * np.dot(error, error)

    def step(self, p, lr=.1, freeze_except_item=None, track=False):
        rep, hidden, out = self.forward(p.item, p.relation)
        # PDPTool SSE delta: (target-output)*output*(1-output), no /N scaling.
        do = (p.target - out) * p.mask * out * (1. - out)
        dh = (self.hidden_output @ do) * hidden * (1. - hidden)
        dr = (self.rep_hidden @ dh) * rep * (1. - rep)
        delta_rep = lr * dr
        if freeze_except_item is not None:
            if p.item != freeze_except_item:
                raise ValueError('Frozen experiment may update only its new input row')
            self.item_rep[p.item] += delta_rep
        else:
            self.item_rep[p.item] += delta_rep
            self.rep_bias += delta_rep
            self.rep_hidden += lr * np.outer(rep, dh)
            self.rel_hidden[p.relation] += lr * dh
            self.hidden_bias += lr * dh
            self.hidden_output += lr * np.outer(hidden, do)
        if track:
            # EI in the paper concerns connections INCOMING TO REPRESENTATION,
            # not all weights. Return both with/without the shared bias.
            l1 = float(np.abs(delta_rep).sum())
            return {'item_l1': l1, 'rep_incoming_l1': l1 * (1 if freeze_except_item is not None else 2)}
        return None

    def epoch(self, patterns, rng, lr=.1, freeze_except_item=None, track=False):
        totals = {'item_l1': 0., 'rep_incoming_l1': 0.}
        for i in rng.permutation(len(patterns)):
            update = self.step(patterns[i], lr, freeze_except_item, track)
            if track:
                for k in totals:
                    totals[k] += update[k]
        return totals

    def new_units(self, rng):
        """Simulation 2': preserve internal projection and both internal biases."""
        obj = self.clone()
        for k in ('item_rep', 'rel_hidden', 'hidden_output'):
            a = getattr(obj, k)
            a[:] = rng.uniform(-.45, .45, a.shape)
        return obj


def layer_changes(before, after):
    groups = {
        'representation': ('item_rep', 'rep_bias'),
        'hidden': ('rep_hidden', 'rel_hidden', 'hidden_bias'),
        'output': ('hidden_output', 'output_bias'),
    }
    result = {}
    for name, keys in groups.items():
        d = np.concatenate([(after[k] - before[k]).ravel() for k in keys])
        result[name] = {'mean_square': float(np.mean(d*d)),
                        'sum_square': float(d @ d), 'n_parameters': int(d.size),
                        'l1': float(np.abs(d).sum())}
    # Fixed output biases count in the main denominator, per method wording.
    d = after['hidden_output'] - before['hidden_output']
    result['output']['mean_square_excluding_fixed_bias'] = float(np.mean(d*d))
    return result


class Competitive:
    """25 inputs -> 5 competitors with hedged softmax and conscience biases.

    target_mode='normalized': literal published a_j/n update (main result).
    'pdptool': diagnostic using public cl_run.m's a_j (no /n), with the
    article's activity multiplier and bias additions retained. NOT original code.
    """
    def __init__(self, rng, target_mode='normalized', bias_timing='start'):
        if target_mode not in ('normalized', 'pdptool'):
            raise ValueError(target_mode)
        if bias_timing not in ('start', 'end'):
            raise ValueError(bias_timing)
        self.w = rng.uniform(0., 1., (5, 25))
        self.w /= self.w.sum(axis=1, keepdims=True)
        self.bias = np.zeros(5)
        self.gamma, self.C, self.lr = 1.7, 4., .1
        self.target_mode, self.bias_timing = target_mode, bias_timing

    def net_input(self, x):
        return self.w @ x + self.bias

    def activations(self, x):
        logits = self.gamma * self.net_input(x)
        shift = max(float(logits.max()), self.C)
        exp = np.exp(logits - shift)
        return exp / (exp.sum() + np.exp(self.C - shift))

    def step(self, x):
        winner = int(np.argmax(self.net_input(x)))
        activation = self.activations(x)
        target = x / x.sum() if self.target_mode == 'normalized' else x
        self.w[winner] += self.lr * activation[winner] * (target - self.w[winner])
        self.bias[winner] -= self.lr
        return winner, float(activation[winner])

    def epoch(self, patterns, rng):
        before = self.w.copy()
        if self.bias_timing == 'start':
            self.bias += self.lr
        for index in rng.permutation(len(patterns)):
            self.step(patterns[index])
        if self.bias_timing == 'end':
            self.bias += self.lr
        return float(np.abs(self.w-before).sum())


def grid_patterns():
    rows = np.array([np.repeat(np.eye(5)[i], 5) for i in range(5)])
    columns = np.array([np.tile(np.eye(5)[i], 5) for i in range(5)])
    return rows, columns
