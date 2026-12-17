"""Evaluate explicit time qualifiers against permanent IDs in the current experiment."""
from ..memory.relations import reference_frame, relation_at


def observation_times(predicate):
    if predicate.terms:
        return set().union(*(observation_times(term) for term in predicate.terms))
    return {predicate.at}


def check_selection(database, predicate, subject, refs, initial, current):
    facts = []

    def evaluate(term):
        if term.op == 'true':
            return True
        if term.terms:
            values = [evaluate(child) for child in term.terms]
            if term.op == 'not':
                return None if values[0] is None else not values[0]
            decisive = term.op == 'or'
            if decisive in values:
                return decisive
            return None if None in values else not decisive

        reference = refs.get(term.ref)
        frame = reference_frame(database, term.at, reference, initial, current)
        value = relation_at(database, frame, subject, term.op, reference) if frame else None
        facts.append({'subject_id': subject, 'relation': term.op, 'reference_id': reference,
                      'at': term.at, 'observation_id': frame, 'value': value})
        return value

    return {'target_id': subject, 'value': evaluate(predicate), 'facts': facts}


def check_initial_selection(database, selectors, roles, refs, initial, current):
    """Veto a proposed identity that fails its original description before freezing it."""
    checks = []
    for selector in selectors:
        predicate = selector.selection.predicate
        times = observation_times(predicate)
        if 'initial' not in times or times & {'before_move', 'after_move'}:
            continue
        proposed = roles['identifiers'].get(selector.ref)
        if proposed is None:
            continue
        for subject in proposed if isinstance(proposed, list) else [proposed]:
            proof = check_selection(database, predicate, subject, refs, initial, current)
            checks.append(proof)
            if proof['value'] is not True:
                roles['unresolved_proposals'].append({'proposal': {'ref': selector.ref},
                    'reason': 'historical_selection_conflict' if proof['value'] is False else 'historical_selection_unknown',
                    'evidence': proof})
                roles['identifiers'].pop(selector.ref)
                break
    return checks
