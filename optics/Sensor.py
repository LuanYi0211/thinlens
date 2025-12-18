import torch
import torch.nn as nn
from optics.sensor_parameter import SRF_MAP

class Sensor(nn.Module):
    def __init__(self, srf_type, sensor_responce_curve):
        super(Sensor, self).__init__()
        self.srf_type = srf_type
        self.sensor_responce_curve = sensor_responce_curve
        self.srf = SRF_MAP[srf_type]
        assert self.srf is not None, "Sensor SRF type must be given." \
                                     "Supported mode: gray, rgb, rggb1, and rggb4."
        
    def forward(self, input):
        sensor_image = self.srf(input, self.sensor_responce_curve)
        return sensor_image

