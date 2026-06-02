import os
import sys

# Ensure we can import from the same directory
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(__file__))

try:
    from .hilomot_regressor import HilomotRegressor
except ImportError:
    from hilomot_regressor import HilomotRegressor

class Hilomot(HilomotRegressor):
    pass
