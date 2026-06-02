import numpy as np
from globalmodel import GlobalModel

class SigmoidGlobalModel(GlobalModel):
    def __init__(self):
        super().__init__()
        self.smoothness = 1
        self.demanded_membership_value = 0.8

    @property
    def smoothness(self):
        return self._smoothness

    @smoothness.setter
    def smoothness(self, value):
        if not np.isscalar(value):
            raise ValueError('smoothness must be a scalar')
        self._smoothness = value

    @property
    def demanded_membership_value(self):
        return self._demanded_membership_value

    @demanded_membership_value.setter
    def demanded_membership_value(self, value):
        if np.isscalar(value):
            if value <= 0.5 or value >= 1:
                raise ValueError('demandedMembershipValue has to be greater than 0.5 and smaller than 1.')
        elif value is not None:
            raise ValueError('demandedMembershipValue must be a scalar or None.')
        self._demanded_membership_value = value