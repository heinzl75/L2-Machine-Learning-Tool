import os
import sys

# Ensure we can import from the same directory
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(__file__))

try:
    from .hilomot_regressor import HilomotRegressor
except ImportError:
    from hilomot_regressor import HilomotRegressor


class Lolimot(HilomotRegressor):
    """LOLIMOT regressor using axis-aligned partitioning."""

    def __init__(self, max_leafs=8, smoothness=1.0, min_samples_per_leaf=10,
                 demanded_membership_value=0.8, oblique=False):
        super().__init__(
            max_leafs=max_leafs,
            smoothness=smoothness,
            min_samples_per_leaf=min_samples_per_leaf,
            demanded_membership_value=demanded_membership_value,
            oblique=False,
        )
