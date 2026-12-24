"""Shared labels and limits for the assessed Combined IVIVC's initialization."""

DEFAULT_RANDOM_STARTS = 25
MAX_RANDOM_STARTS = 200


def initialization_description(settings):
    # Older retained settings used the fixed 25-start policy.
    count = settings.get('ivivc_random_starts', DEFAULT_RANDOM_STARTS)
    if count == 0:
        return 'Model-derived starts only'
    return f'Model-derived starts plus {count} additional random starts per fitted model'
