import numpy as np
import matplotlib.pyplot as plt
import pywt

# 设置支持的长度和采样点
max_range = 8
num_points = 1000

# 创建一个图形，包含多个子图
wavelets = [('Haar', 'haar'),
            ('Daubechies 2', 'db2'),
            ('Daubechies 4', 'db4'),
            ('Daubechies 8', 'db8'),
            ('Symlets 4', 'sym4'),
            ('Coiflets 1', 'coif1'),
            ('Morlet (Real Part)', 'morl'),
            ('Mexican Hat', 'mexh')]

fig, axes = plt.subplots(2, 4, figsize=(10, 10))
axes = axes.flatten()  # 将二维轴数组展平为一维，方便循环

for i, (name, wavelet) in enumerate(wavelets):
    # 获取小波函数
    if wavelet in ['morl', 'mexh']:
        # 对于连续小波，我们手动在区间上计算
        t = np.linspace(-max_range, max_range, num_points)
        if wavelet == 'morl':
            # PyWT的Morlet定义: pi**(-0.25) * exp(1j * omega * x) * exp(-x**2 / 2)
            # 这里我们取实部
            psi = pywt.ContinuousWavelet(wavelet).wavefun(length=num_points)[0]
            # 由于pywt.ContinuousWavelet的输出可能长度不一致，我们直接使用公式更简单
            omega0 = 5.0  # 常用默认值
            psi = np.pi**(-0.25) * np.exp(1j * omega0 * t) * np.exp(-t**2 / 2)
            y = np.real(psi) # 绘制实部
        elif wavelet == 'mexh':
            # Mexican Hat是高斯函数的二阶导数
            psi = pywt.ContinuousWavelet(wavelet).wavefun(length=num_points)[0]
            # 使用公式: (2/(sqrt(3)*pi**0.25)) * (1 - t**2) * exp(-t**2 / 2)
            y = (2 / (np.sqrt(3) * np.pi**0.25)) * (1 - t**2) * np.exp(-t**2 / 2)
    else:
        # 对于离散小波，使用pywt.Wavelet对象
        wavelet_obj = pywt.Wavelet(wavelet)
        # 获取小波函数 (psi) 的离散滤波器
        # wavefun(level=10) 返回近似函数和x轴坐标
        phi, psi, x= wavelet_obj.wavefun(level=10)
        y = psi
        t = x

    ax = axes[i]
    ax.plot(t, y, 'b-', linewidth=2)
    ax.set_title(f'{name} ({wavelet})', fontsize=14, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.set_xlim(min(t), max(t))

plt.tight_layout()
plt.savefig('wavelet_functions.png', dpi=300)
plt.show()
