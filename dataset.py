import numpy as np

class DataSetInfo:
    def __init__(self, ds_name=None):
        self.data_set_description = ds_name or 'No Description'
        self.input_description = None
        self.output_description = None
        self.sampling_time = None
        self.number_of_inputs = None
        self.number_of_outputs = None

class DataSet:
    def __init__(self, input_data=None, output_data=None, data_weighting=None, info=None):
        self.input = input_data
        self.output = output_data
        self.validation_input = None
        self.validation_output = None
        self.test_input = None
        self.test_output = None
        self.scale_para_input = None
        self.scale_para_output = None
        self.data_weighting = data_weighting
        self.output_weighting = None
        self.info = info or DataSetInfo()
        self.scaling_method = 'zeroOne'
        self.input_scaling_complete = False
        self.output_scaling_complete = False

    @property
    def unscaled_input(self):
        if self.input is not None and self.scale_para_input is not None:
            return self.unscale_data(self.input, self.scale_para_input)
        return self.input

    @property
    def unscaled_output(self):
        if self.output is not None and self.scale_para_output is not None:
            return self.unscale_data(self.output, self.scale_para_output)
        return self.output

    def scale_data(self, data, parameter=None):
        if data is None or data.size == 0:
            return data, parameter
        if np.any(np.isnan(data)):
            print("Warning: There are NaN values in the given data samples!")
        if np.any(np.isinf(data)):
            print("Warning: There are INF values in the given data samples!")
        if parameter is None:
            data_ranges = np.max(data, axis=0) - np.min(data, axis=0)
            parameter = {}
            if self.scaling_method.lower() == 'unitvariance':
                parameter['para1'] = np.mean(data, axis=0)
                parameter['para2'] = np.std(data, axis=0)
            elif self.scaling_method.lower() == 'none':
                parameter['para1'] = np.zeros(data.shape[1])
                parameter['para2'] = np.ones(data.shape[1])
            else:  # zeroOne
                parameter['para1'] = np.min(data, axis=0)
                parameter['para2'] = data_ranges
            idx_zero = data_ranges == 0
            parameter['para1'][idx_zero] = 0
            parameter['para2'][idx_zero] = 1
            if np.any(idx_zero):
                print("Warning: All rows of an input column are equal")
        scaled_data = (data - parameter['para1']) / parameter['para2']
        if np.any(np.isnan(scaled_data)):
            print("Warning: There are NaN values in the transformed data samples!")
        if np.any(np.isinf(scaled_data)):
            print("Warning: There are INF values in the transformed data samples!")
        return scaled_data, parameter

    def unscale_data(self, data, parameter):
        if data is None or parameter is None:
            return data
        return data * parameter['para2'] + parameter['para1']

    def scale_input(self):
        if not self.input_scaling_complete and self.input is not None:
            self.input, self.scale_para_input = self.scale_data(self.input, self.scale_para_input)
            self.input_scaling_complete = True

    def scale_output(self):
        if not self.output_scaling_complete and self.output is not None:
            self.output, self.scale_para_output = self.scale_data(self.output, self.scale_para_output)
            self.output_scaling_complete = True