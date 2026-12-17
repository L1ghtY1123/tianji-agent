"""Tianji Base RAG encoder counts. Commands and observations are separate."""

CLOSED_TARGET = 0
OPEN_TARGET = 10050
ENDPOINT_TOLERANCE_COUNTS = 50
CLOSED_BELOW = 300
# An open command accepts the inclusive ±50 endpoint tolerance. Post-lift
# verification has its own historical threshold (10000 still means held).
OPEN_ENDPOINT_ABOVE = OPEN_TARGET - ENDPOINT_TOLERANCE_COUNTS - 1
OPEN_ABOVE = 10000


def measured_counts(sample):
    counts = sample.get('position_counts')
    if type(counts) is int and 0 <= counts <= OPEN_TARGET:
        return counts
    return None


def position_state(counts, *, open_above=OPEN_ENDPOINT_ABOVE):
    if type(counts) is not int or not 0 <= counts <= OPEN_TARGET:
        return None
    if counts < CLOSED_BELOW:
        return 'fully_closed'
    if counts > open_above:
        return 'fully_open'
    return 'partially_closed'
