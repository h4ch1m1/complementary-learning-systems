"""Auditable patterns and the article's test measures."""
from pathlib import Path
import json
import numpy as np
from model import Pattern

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'schema2013'
BASE = json.loads((DATA / 'base_patterns.json').read_text(encoding='utf-8'))
ATTRIBUTES, ITEMS, RELATIONS = BASE['attributes'], BASE['items'], BASE['relations']
AI = {a: i for i, a in enumerate(ATTRIBUTES)}
II = {a: i for i, a in enumerate(ITEMS)}
RI = {a: i for i, a in enumerate(RELATIONS)}
CRITICAL = [AI[a] for a in ('fish', 'bird', 'fly', 'swim')]
SIM2_CRITICAL_BY_RELATION = {
    'isa': ('tree', 'flower', 'bird', 'fish'),
    'can': ('swim', 'fly', 'sing'),
}
SIM2_CRITICAL = [AI[a] for a in SIM2_CRITICAL_BY_RELATION['isa'] + SIM2_CRITICAL_BY_RELATION['can']]
NEW = {
    'trout': {
        'isa': (('living_thing', 'animal', 'fish'), 'fish'),
        'can': (('grow', 'move', 'swim'), 'swim'),
    },
    'cardinal': {
        'isa': (('living_thing', 'animal', 'bird'), 'bird'),
        'can': (('grow', 'move', 'fly'), 'fly'),
    },
    'penguin': {
        'isa': (('living_thing', 'animal', 'bird'), 'bird'),
        'can': (('grow', 'move', 'swim'), 'swim'),
    },
    'xyzzx': {
        'isa': (('living_thing', 'plant', 'fish'), 'fish'),
        'can': (('grow', 'move', 'sing'), 'sing'),
    },
    'yzxxy': {
        'isa': (('living_thing', 'animal', 'tree'), 'tree'),
        'can': (('grow', 'fly'), 'fly'),
    },
    'zxyyz': {
        'isa': (('living_thing', 'plant', 'flower'), 'flower'),
        'can': (('grow', 'move', 'swim'), 'swim'),
    },
}


def make_pattern(name, item, relation, attributes, novel=False, critical_attr=None):
    if relation not in RI:
        raise ValueError(f'Unknown relation: {relation!r}')
    if not attributes:
        raise ValueError(f'Pattern {name!r} must specify at least one positive attribute')
    target = np.zeros(36)
    target[[AI[a] for a in attributes]] = 1
    mask = np.ones(36)
    if novel:
        if critical_attr is None:
            raise ValueError(f'Novel pattern {name!r} must explicitly specify critical_attr')
        if critical_attr not in attributes:
            raise ValueError(f'Critical attribute {critical_attr!r} not in attributes of {name!r}')
        if critical_attr not in SIM2_CRITICAL_BY_RELATION[relation]:
            raise ValueError(f'Critical attribute {critical_attr!r} is invalid for relation {relation!r}')
        mask[[AI[a] for a in ITEMS]] = 0
        critical = AI[critical_attr]
    else:
        if critical_attr is not None:
            raise ValueError(f'Known pattern {name!r} must not set novel critical_attr')
        critical = -1
    return Pattern(name, item, RI[relation], target, mask, critical, novel)


def base_patterns():
    return [make_pattern(p['name'], II[p['item']], p['relation'], p['positive_attributes'])
            for p in BASE['examples']]


def new_patterns(name, slot=8):
    spec = NEW[name]
    return [make_pattern(f'{name}_{rel}', slot, rel, spec[rel][0], novel=True, critical_attr=spec[rel][1])
            for rel in ('isa', 'can')]


def known_patterns(names):
    wanted = {II[n] for n in names}
    return [p for p in base_patterns() if p.item in wanted and p.relation in (RI['isa'], RI['can'])]


def fig3_errors(model, patterns):
    output = model.predict(patterns)
    target = np.array([p.target for p in patterns])
    abs_error = np.abs(output-target)
    # Main measure follows the prose: SUM four critical outputs, MEAN patterns.
    main = abs_error[:, CRITICAL].sum(axis=1).mean()
    # Explicit alternate scales permit auditing prose-versus-axis differences.
    relevant = [abs_error[i, [AI['bird'], AI['fish']] if p.relation == RI['isa']
                          else [AI['fly'], AI['swim']]].mean() for i, p in enumerate(patterns)]
    return {'critical_sum': float(main), 'critical_unit_mean': float(main/4),
            'relation_relevant_mean': float(np.mean(relevant)),
            'all_masked_sse': float(np.mean(np.sum((output-target)**2*np.array([p.mask for p in patterns]), axis=1)))}


def sim2_error(model, patterns):
    out = model.predict(patterns)
    values=[]
    for i,p in enumerate(patterns):
        if p.novel:
            values.append(abs(out[i,p.critical]-p.target[p.critical]))
        else:
            values.append(np.max(np.abs(out[i,SIM2_CRITICAL]-p.target[SIM2_CRITICAL])))
    return float(np.mean(values))
