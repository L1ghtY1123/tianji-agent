"""Task selectors that need dated evidence."""


def uses_history(predicate):
    return predicate.op == 'history' or any(uses_history(term) for term in predicate.terms)
