"""Tianji Base RAG encoder counts. Commands and observations are separate."""
CLOSED_TARGET = 0
OPEN_TARGET = 10050
CLOSE_COMMAND_TOLERANCE_COUNTS = 99
CLOSED_BELOW = 300
OPEN_ABOVE = 10000


def measured_counts(sample):
    counts = sample.get('position_counts')
    if type(counts) is int and 0 <= counts <= OPEN_TARGET:
        return counts
    return None


def position_state(counts):
    if type(counts) is not int or not 0 <= counts <= OPEN_TARGET:
        return None
    if counts < CLOSED_BELOW:
        return 'fully_closed'
    if counts > OPEN_ABOVE:
        return 'fully_open'
    return 'partially_closed'
