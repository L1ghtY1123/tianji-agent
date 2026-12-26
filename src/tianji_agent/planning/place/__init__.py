"""Release targets bound to the measured object frame or the task1 transfer."""

OBJECT_POLICY = 'responses_object_6d'
TASK1_POLICY = 'pink_left_bin_to_a'
HEIGHT_OFFSETS_M = tuple(mm / 1000 for mm in range(0, 36, 5))
