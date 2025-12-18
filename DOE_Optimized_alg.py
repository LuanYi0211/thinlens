import torch
import numpy as np
import matplotlib.pyplot as plt
from optics.Sensor import Sensor
from tqdm import tqdm
from optics.Camera_for_doe_optimeze import Camera
from constants_parameter import wave_length_list_400_700nm, MATERIAL_REFRACTIVE_INDEX_FUNCS, \
    SRF_SAPPHIRE_S25A30CL_GRAY_31_CHANNEL_400_700NM

from optics.diffractive_optical_element import SymmetricFixedDOELayer
import scipy

def multi_level_dbs_optimizer(
        objective_func,
        vector_length,
        value_range=(0, 7),
        max_iter=1000,
        tolerance=1e-6,
        init_vector=None,
        verbose=True,
        plot_convergence=False
):
    """
    多级离散值优化器（类似DBS，支持0-7整数）

    参数:
        objective_func (callable): 目标函数，接受一个整数向量并返回标量损失
        vector_length (int): 优化向量的长度
        value_range (tuple): 值范围 (min, max)
        max_iter (int): 最大迭代次数
        tolerance (float): 收敛容忍度
        init_vector (torch.Tensor): 初始向量（可选）
        verbose (bool): 是否打印优化过程
        plot_convergence (bool): 是否绘制收敛曲线

    返回:
        torch.Tensor: 优化后的整数向量（值在0-7之间）
        float: 最终损失值
        list: 损失历史记录
    """
    # 设备选择（优先使用GPU）
    flag = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 提取值范围
    min_val, max_val = value_range
    num_values = max_val - min_val + 1

    # 初始化向量
    if init_vector is None:
        # 随机初始化（0-7的整数）
        current_vector = torch.randint(min_val, max_val + 1, (vector_length,),
                                       device=device, dtype=torch.int32)
    else:
        # 确保初始向量符合要求
        assert init_vector.shape == (vector_length,), "初始向量长度不匹配"
        assert torch.all((init_vector >= min_val) & (init_vector <= max_val)), \
            f"初始向量值必须在{min_val}-{max_val}范围内"
        current_vector = init_vector.to(device).int()

    # 计算初始损失
    current_loss = objective_func(current_vector)
    loss_history = [current_loss.item()]

    if verbose:
        print(f"初始损失: {current_loss.item():.6f}")
        print(f"初始向量: {current_vector.cpu().numpy()}")
        print(f"值范围: {min_val} 到 {max_val} ({num_values}种可能值)")

    # 优化主循环
    converged = False
    progress_bar = tqdm(total=max_iter, desc="优化进度", disable=not verbose)

    for iter in range(max_iter):
        prev_loss = current_loss.item()
        improved = False

        # 随机顺序访问向量元素
        indices = torch.randperm(vector_length, device=device)

        for i in indices:
            original_value = current_vector[i].item()
            best_value = original_value
            best_loss = current_loss.item()

            # 尝试所有可能值（0-7）
            for candidate in range(min_val, max_val + 1):
                # 跳过当前值
                if candidate == original_value:
                    continue

                # 尝试候选值
                current_vector[i] = candidate
                candidate_loss = objective_func(current_vector).item()

                # 如果候选值更好，更新最佳值
                if candidate_loss < best_loss:
                    best_value = candidate
                    best_loss = candidate_loss
                    improved = True

            # 恢复最佳值
            current_vector[i] = best_value
            current_loss = torch.tensor(best_loss, device=device)

        # 记录损失历史
        loss_history.append(current_loss.item())

        if verbose:
            progress_bar.set_postfix({
                'loss': current_loss.item(),
                'improved': improved
            })
            progress_bar.update(1)

        # 检查收敛条件
        loss_change = abs(prev_loss - current_loss.item())
        if not improved or loss_change < tolerance:
            converged = True
            flag = flag + 1
            if verbose:
                print(f"\n在迭代 {iter} 收敛: {'无改进' if not improved else f'损失变化 < {tolerance}'}")
            if flag > 5:
                break

    progress_bar.close()

    if not converged and verbose:
        print(f"\n达到最大迭代次数 {max_iter}")

    if verbose:
        print(f"最终损失: {current_loss.item():.6f}")
        print(f"优化后向量: {current_vector.cpu().numpy()}")


    return current_vector, current_loss.item(), loss_history




if __name__ == "__main__":
    # 设置随机种子以确保可重现性
    torch.manual_seed(41)

    # 优化参数
    VECTOR_LENGTH = 179
    VALUE_RANGE = (0, 7)  # 值范围改为0-7
    MAX_ITER = 1000
    TOLERANCE = 1e-5

    print("=" * 50)
    print("多级离散值优化 (类似DBS) - 0-7值范围")
    print(f"向量长度: {VECTOR_LENGTH}, 值范围: {VALUE_RANGE}")
    print(f"最大迭代: {MAX_ITER}, 容差: {TOLERANCE}")
    print("=" * 50)
    sensor = Sensor(srf_type='gray',sensor_responce_curve=SRF_SAPPHIRE_S25A30CL_GRAY_31_CHANNEL_400_700NM)
    doe_layer = SymmetricFixedDOELayer(doe_level=8,doe_resolution=358,ps=1e-6,
                                       wave_length_list=wave_length_list_400_700nm,
                                       wavelength_to_refractive_index_func=MATERIAL_REFRACTIVE_INDEX_FUNCS['SK1300'],
                                       quantization_height_base_phase= np.pi * 2,
                                       quantization_height_base_wavelength=700e-9,
                                       up_sample_rate=1
                                       )
    FOM = Camera(doe_resolution=(358, 358),
                 sensor_resolution=(256, 256),
                 input_wave_list=wave_length_list_400_700nm,
                 sensor_distance=50e-3,
                 sensor=sensor,
                 doe_pixel_size=4e-6,
                 doe_layer=doe_layer,
                 scene_depth_list=None,
                 should_use_planar_incidence=True,
                 should_depth_dependent=False,
                 noise_sigma=0,
                 sensor_pixel_size=5e-6,
                 up_sample_rate=1,
                 )
    # 运行优化器
    optimized_vector, final_loss, loss_history = multi_level_dbs_optimizer(
        objective_func=FOM,
        vector_length=VECTOR_LENGTH,
        value_range=VALUE_RANGE,  # 指定值范围
        max_iter=MAX_ITER,
        tolerance=TOLERANCE,
        verbose=True,
        plot_convergence=True
    )
    height_map = doe_layer.preprocess_height_map(optimized_vector).detach().cpu().numpy()
    psf = FOM.get_psf(optimized_vector).detach().cpu().numpy()
    scipy.io.savemat('./opt_doe.mat', {'psf': psf, 'height_map': height_map})
    # 打印最终结果
    print("\n优化结果:")
    print(f"最终损失: {final_loss:.6f}")
    print(f"优化向量: {optimized_vector.cpu().numpy()}")

    # 分析优化过程
    print("\n优化过程分析:")
    print(f"初始损失: {loss_history[0]:.6f}")
    print(f"最终损失: {loss_history[-1]:.6f}")
    print(f"迭代次数: {len(loss_history) - 1}")
    print(
        f"损失减少: {loss_history[0] - loss_history[-1]:.6f} ({100 * (loss_history[0] - loss_history[-1]) / loss_history[0]:.2f}%)")