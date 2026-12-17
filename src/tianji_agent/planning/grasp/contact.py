"""Per-arm collision links for the fixed-open grasp model."""


def gripping_pad_links(arm):
    if arm not in {'A', 'B'}:
        raise ValueError('grasp contact requires one selected arm')
    prefix = 'gripL' if arm == 'A' else 'gripR'
    return {prefix + '_Link3_L', prefix + '_Link3_R'}


def grasp_contact_links(arm):
    contacts = gripping_pad_links(arm)
    prefix = 'gripL' if arm == 'A' else 'gripR'
    return contacts | {prefix + '_Link4_L', prefix + '_Link4_R'}
