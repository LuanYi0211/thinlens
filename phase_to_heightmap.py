import numpy as np
from constants_parameter import wave_length_list_400_700nm, MATERIAL_REFRACTIVE_INDEX_FUNCS

def phase_to_height_with_material_refractive_idx_func(_phase, _wavelength, _refractive_index_function):
    return _phase / (2 * np.pi / _wavelength) / (_refractive_index_function(_wavelength) - 1)

phase = 2 * np.pi * 1.5
wave_length_list_400_700nm = np.array([700]) * 1e-9
doe_refractive_index_func = MATERIAL_REFRACTIVE_INDEX_FUNCS['SK1300']

a = phase_to_height_with_material_refractive_idx_func(phase, wave_length_list_400_700nm,doe_refractive_index_func )
print(a)
print(700 * 1e-9 / (doe_refractive_index_func(700 * 1e-9) - 1))