import numpy as np

class SigmoidLocalModel:
    def __init__(self, parent=None, splitting_parameter=None, center=None, parameter=None, kappa=None, accurate_number_of_lm_parameters=None):
        self.center = center
        self.parameter = parameter
        self.local_loss_function_value = None
        self.parent = parent
        self.children = []
        self.splitting_parameter = splitting_parameter
        self.kappa = kappa
        self.accurate_number_of_lm_parameters = accurate_number_of_lm_parameters

    @property
    def splitting_parameter(self):
        return self._splitting_parameter

    @splitting_parameter.setter
    def splitting_parameter(self, value):
        if value is None or len(value) == 0:
            self._splitting_parameter = value
        else:
            self._splitting_parameter = value / np.linalg.norm(value)