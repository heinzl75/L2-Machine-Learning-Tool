import numpy as np

class Regressor:
    def __init__(self):
        self.polynomial_degree = 1
        self.input_delays = 0
        self.output_delays = 0

    def data2x_regressor(self, input_data, output_data=None, center_local_model=None):
        N, p = input_data.shape
        regressor = np.column_stack([np.ones(N), input_data])
        if output_data is not None:
            regressor = np.column_stack([regressor, output_data])
        if center_local_model is not None:
            regressor = regressor - center_local_model
        return regressor

class LossFunction:
    pass

class EstimateLocalModels:
    def __init__(self):
        self.estimation_procedure = 'LS'
        self.lambda_ = None

class TerminationCriterions:
    pass

class CenteredLocalModels:
    def __init__(self):
        self.use_centered_local_models = False

class ModelHistory:
    def __init__(self):
        self.display_mode = True
        self.global_loss_function = []

class GlobalModel(Regressor, LossFunction, EstimateLocalModels, TerminationCriterions, CenteredLocalModels):
    def __init__(self):
        Regressor.__init__(self)
        EstimateLocalModels.__init__(self)
        CenteredLocalModels.__init__(self)
        self.history = ModelHistory()
        self.k_step_prediction = 0
        self.leaf_models = []
        self.idx_allowed_lm = []
        self.idx_allowed_lm_iter = []
        self.local_models = []
        self.points_per_lm_factor = 1
        self.output_model = None
        self.x_regressor = None
        self.z_regressor = None
        self.data_weighting = None
        self.msf_value = None
        self.tested4_non_unique_data = False

    @property
    def suggested_net(self):
        return None

    @property
    def x_regressor(self):
        return self._x_regressor

    @x_regressor.setter
    def x_regressor(self, value):
        if self.use_centered_local_models and value is not None:
            raise ValueError('Centered local models are used. The use of an uncentered global xRegressor is wrong!')
        self._x_regressor = value

    def estimate_parameters_global(self, estimation_procedure=None):
        if estimation_procedure is None:
            estimation_procedure = self.estimation_procedure
        x_regressor = self.x_regressor
        output = self.output
        data_weighting = self.data_weighting
        if data_weighting is None:
            data_weighting = np.ones((x_regressor.shape[0], 1))
        if hasattr(self, 'phi'):
            validity = self.phi[:, self.leaf_models]
        else:
            validity = self.calculate_vfv(self.msf_value, self.leaf_models)
        number_of_samples, number_of_x_regressors = x_regressor.shape
        M = sum(self.leaf_models)
        global_regressor = []
        global_output = []
        for i in range(M):
            weighted_validity = validity[:, i] * data_weighting.flatten()
            global_regressor.append(x_regressor * weighted_validity[:, np.newaxis])
            global_output.append(output * weighted_validity[:, np.newaxis])
        global_regressor = np.concatenate(global_regressor, axis=1)
        global_output = np.concatenate(global_output, axis=0)
        theta_all, _, _, _ = np.linalg.lstsq(global_regressor, global_output, rcond=None)
        idx = 0
        for i in range(len(self.local_models)):
            if self.leaf_models[i]:
                num_params = number_of_x_regressors
                self.local_models[i].parameter = theta_all[idx:idx+num_params]
                idx += num_params
        return self, theta_all

    def calculate_model_output(self):
        if hasattr(self, 'phi'):
            validity = self.phi
        else:
            validity = self.calculate_vfv()
        output = np.zeros_like(self.output)
        for i, lm in enumerate(self.local_models):
            if self.leaf_models[i]:
                y_hat = self.x_regressor @ lm.parameter
                output += validity[:, i:i+1] * y_hat
        self.output_model = output
        return output

    def calculate_vfv(self, msf_value=None, leaf_models=None):
        # stub for gaussian
        return np.ones((self.z_regressor.shape[0], sum(leaf_models)))

    def initialize_training(self):
        if self.input is None or self.input.size == 0:
            raise ValueError('Input is empty')
        if self.output is None or self.output.size == 0:
            raise ValueError('Output is empty')
        self.x_regressor = self.data2x_regressor(self.input, self.output)
        self.z_regressor = self.data2x_regressor(self.input)
        return self