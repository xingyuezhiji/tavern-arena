"""Shared turn limit for the pinned observe2 protocol (4017 features)."""

# obs2 g2 starts immediately after the 3227 observation-v1 floats.
ACTION_COUNT_FEATURE = 3227
MAX_TURN_ACTIONS = 95


def limit_action_mask(features, mask):
    """Match bot.rs: end after >95 actions unless a choice is pending.

    Threshold raised from 60 -> 95: the 60 cap taught the policy to end turns
    early (action collapse, board stuck at 4). The server's hard limit is 100,
    so 95 leaves a 5-action safety margin while letting the policy operate freely.
    """
    if features[ACTION_COUNT_FEATURE] > MAX_TURN_ACTIONS and mask[0]:
        mask = mask.copy()
        mask[:] = False
        mask[0] = True
    return mask
