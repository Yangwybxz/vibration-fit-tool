# ===================== STREAMLIT 网页版：受迫振动实验数据处理 =====================
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import warnings
import streamlit as st

warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 理论公式 =====================
def amplitude(r, beta, A0):
    return A0 / np.sqrt((1 - r**2)**2 + (2 * beta * r)**2)

def phase(r, beta):
    phi_rad = np.arctan2(2 * beta * r, 1 - r**2)
    return np.degrees(phi_rad)

# ===================== 逐差法计算β =====================
def calculate_beta(theta_list, T0):
    beta_list = []
    for i in range(5):
        ratio = theta_list[i] / theta_list[i+5]
        beta = np.log(ratio) / (5 * T0)
        beta_list.append(beta)
    return np.mean(beta_list)

# ===================== 核心计算 =====================
def process_data(theta_decay, T0_list, theta_forced, T10_list, phi_list):
    T0 = np.mean(T0_list)
    T = np.array(T10_list) / 10.0
    r = T0 / T

    beta_guess = calculate_beta(theta_decay, T0)

    popt_amp, _ = curve_fit(
        lambda x, b, a: amplitude(x, b, a),
        r, np.array(theta_forced),
        p0=[beta_guess, max(theta_forced)],
        bounds=([0, 0], [0.1, 200])
    )
    beta_fit, A0_fit = popt_amp

    r_fit = np.linspace(0.96, 1.06, 200)
    amp_fit = amplitude(r_fit, beta_fit, A0_fit)
    phi_fit = phase(r_fit, beta_fit)

    amp_model = amplitude(r, beta_fit, A0_fit)
    ss_res = np.sum((np.array(theta_forced) - amp_model)**2)
    ss_tot = np.sum((np.array(theta_forced) - np.mean(theta_forced))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    rmse_amp = np.sqrt(np.mean((np.array(theta_forced) - amp_model)**2))
    phi_model = phase(r, beta_fit)
    rmse_phi = np.sqrt(np.mean((np.array(phi_list) - phi_model)**2))

    return r, r_fit, beta_fit, A0_fit, amp_fit, phi_fit, r2, rmse_amp, rmse_phi, T0

# ===================== 绘图 =====================
def plot_results(r, r_fit, theta_forced, phi_list, amp_fit, phi_fit, beta, r2):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.scatter(r, theta_forced, c='black', marker='o', s=30, label='实验数据')
    ax1.plot(r_fit, amp_fit, 'black', linewidth=1.2, label=f'拟合曲线\nβ={beta:.6f}\nR²={r2:.6f}')
    ax1.set_xlabel('$\\omega/\\omega_0 = T_0/T$', fontsize=12)
    ax1.set_ylabel('振幅 $\\theta$ (°)', fontsize=12)
    ax1.set_title('幅频特性曲线', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.set_xlim(0.96, 1.06)
    ax1.set_ylim(30, 160)

    ax2.scatter(r, phi_list, c='black', marker='o', s=30, label='实验数据')
    ax2.plot(r_fit, phi_fit, 'black', linewidth=1.2, label='理论曲线')
    ax2.set_xlabel('$\\omega/\\omega_0 = T_0/T$', fontsize=12)
    ax2.set_ylabel('相位差 $\\phi$ (°)', fontsize=12)
    ax2.set_title('相频特性曲线', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.set_xlim(0.96, 1.06)
    ax2.set_ylim(20, 180)

    plt.tight_layout()
    return fig

# ===================== 网页界面 =====================
st.set_page_config(page_title="自动化数据处理", layout="wide")
st.title("📊 Python自动化数据处理与曲线拟合")

st.subheader("输入实验数据（空格分隔）")
col1, col2 = st.columns(2)

with col1:
    theta_decay = st.text_area("自由振动振幅θ（10个）")
    T0_list = st.text_area("固有周期 T₀")
    gear = st.text_input("阻尼挡位", "1")

with col2:
    theta_forced = st.text_area("受迫振动振幅θ")
    T10_list = st.text_area("受迫振动 10T 周期")
    phi_list = st.text_area("相位差 φ（°）")

if st.button("✅ 开始计算 & 绘图"):
    try:
        th_d = list(map(float, theta_decay.strip().split()))
        t0_l = list(map(float, T0_list.strip().split()))
        th_f = list(map(float, theta_forced.strip().split()))
        t10_l = list(map(float, T10_list.strip().split()))
        phi_l = list(map(float, phi_list.strip().split()))

        r, r_fit, beta, A0, amp_fit, phi_fit, r2, ra, rp, T0 = process_data(th_d, t0_l, th_f, t10_l, phi_l)

        st.success("计算完成！")
        st.markdown(f"""
        **阻尼挡位：** {gear}  
        **平均固有周期 T₀：** {T0:.4f} s  
        **阻尼系数 β：** {beta:.6f} s⁻¹  
        **拟合优度 R²：** {r2:.6f}  
        **振幅 RMSE：** {ra:.4f} °  
        **相位差 RMSE：** {rp:.4f} °  
        """)

        fig = plot_results(r, r_fit, th_f, phi_l, amp_fit, phi_fit, beta, r2)
        st.pyplot(fig)

    except Exception as e:
        st.error(f"输入格式错误：{str(e)}")