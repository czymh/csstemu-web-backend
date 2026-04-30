# app.py
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import time
import traceback
from CEmulator.Emulator import Pkmm_CEmulator, HMF_CEmulator

app = Flask(__name__)
CORS(app)

# 线程安全的 Emulator 缓存
_emulator_cache = {}


def get_cached_emulator(emu_type, **kwargs):
    """获取缓存的 Emulator 实例，避免重复创建"""
    cache_key = f"{emu_type}_{hash(frozenset(kwargs.items()))}"
    if cache_key not in _emulator_cache:
        if emu_type == 'pk':
            _emulator_cache[cache_key] = Pkmm_CEmulator(verbose=False, **kwargs)
        elif emu_type == 'hmf':
            _emulator_cache[cache_key] = HMF_CEmulator(verbose=False, **kwargs)
    return _emulator_cache[cache_key]

# ---------- 参数验证规则 ----------
PARAM_RULES = {
    'Omega_b': (0.04, 0.06),
    'Omega_cb': (0.24, 0.40),
    'H0': (60, 80),
    'n_s': (0.92, 1.00),
    'A_s': (1.7e-9, 2.5e-9),
    'w0': (-1.3, -0.7),
    'wa': (-0.5, 0.5),
    'm_nu': (0.0, 0.3),
}

DEFAULT_PARAMS = {
    'Omega_b': 0.04875,
    'Omega_cb': 0.3111,
    'H0': 66.67,
    'n_s': 0.9665,
    'A_s': 2.15e-9,
    'w0': -1.0,
    'wa': 0.0,
    'm_nu': 0.0600,
}

# 内置预设模型 (Planck, WMAP 等)
PRESET_MODELS = {
    'Planck 2018': {
        'Omega_b': 0.04897,
        'Omega_cb': 0.3111,
        'H0': 67.32,
        'n_s': 0.9659,
        'A_s': 2.105e-9,
        'w0': -1.0,
        'wa': 0.0,
        'm_nu': 0.06,
    },
    'Planck 2015': {
        'Omega_b': 0.0486,
        'Omega_cb': 0.3089,
        'H0': 67.81,
        'n_s': 0.9652,
        'A_s': 2.139e-9,
        'w0': -1.0,
        'wa': 0.0,
        'm_nu': 0.06,
    },
    'WMAP 9': {
        'Omega_b': 0.0463,
        'Omega_cb': 0.2790,
        'H0': 70.0,
        'n_s': 0.972,
        'A_s': 2.41e-9,
        'w0': -1.0,
        'wa': 0.0,
        'm_nu': 0.0,
    },
    'WMAP 7': {
        'Omega_b': 0.0455,
        'Omega_cb': 0.2720,
        'H0': 70.4,
        'n_s': 0.967,
        'A_s': 2.43e-9,
        'w0': -1.0,
        'wa': 0.0,
        'm_nu': 0.0,
    },
    'DESI DR1': {
        'Omega_b': 0.0486,
        'Omega_cb': 0.3090,
        'H0': 67.4,
        'n_s': 0.965,
        'A_s': 2.14e-9,
        'w0': -0.95,
        'wa': 0.0,
        'm_nu': 0.06,
    },
    'CDM (无中微子)': {
        'Omega_b': 0.04875,
        'Omega_cb': 0.3111,
        'H0': 66.67,
        'n_s': 0.9665,
        'A_s': 2.15e-9,
        'w0': -1.0,
        'wa': 0.0,
        'm_nu': 0.0,
    },
}


def validate_params(params):
    """检查参数是否完整且在范围内"""
    errors = []
    for name, (lo, hi) in PARAM_RULES.items():
        if name not in params:
            errors.append(f'缺少参数: {name}')
        else:
            try:
                val = float(params[name])
                if not (lo <= val <= hi):
                    errors.append(f'{name} 超出范围 [{lo}, {hi}]')
            except (TypeError, ValueError):
                errors.append(f'{name} 不是有效数字')
    return errors


def parse_cosmology_params(user_params):
    """解析并转换宇宙学参数"""
    return {
        'Omegab': float(user_params['Omega_b']),
        'Omegac': float(user_params['Omega_cb']) - float(user_params['Omega_b']),
        'H0': float(user_params['H0']),
        'ns': float(user_params['n_s']),
        'As': float(user_params['A_s']),
        'w': float(user_params['w0']),
        'wa': float(user_params['wa']),
        'mnu': float(user_params['m_nu']),
    }


def compute_power_spectrum(cosmos, z_arr, k_arr, linear=True):
    """
    通用功率谱计算函数
    :param linear: True 计算线性功率谱，False 计算非线性功率谱
    :return: 形状为 (len(z), len(k)) 的功率谱数组
    """
    emu_pk = get_cached_emulator('pk', neutrino_mass_split='single')
    emu_pk.set_cosmos(**cosmos)

    if linear:
        return emu_pk.get_pklin(z=z_arr, k=k_arr, Pcb=False)
    else:
        return emu_pk.get_pknl(z=z_arr, k=k_arr, Pcb=False,
                               lintype='Emulator', nltype='hmcode2020')


def get_k_bins(data):
    """从请求中获取 k bin 设置，使用默认值或自定义值"""
    k_min = data.get('k_min', 0.0063)
    k_max = data.get('k_max', 10)
    k_bins = data.get('k_bins', 200)

    # 验证参数
    try:
        k_min = float(k_min)
        k_max = float(k_max)
        k_bins = int(k_bins)
    except (TypeError, ValueError):
        k_min, k_max, k_bins = 0.0063, 10, 200

    # 确保范围合理
    if k_min <= 0 or k_max <= k_min or k_bins < 10 or k_bins > 1000:
        k_min, k_max, k_bins = 0.0063, 10, 200

    return k_min, k_max, k_bins


def get_m_bins(data):
    """从请求中获取 M bin 设置（质量 bin，用于 HMF），使用默认值或自定义值"""
    m_min  = data.get('m_min', 12)      # log10(M_min)
    m_max  = data.get('m_max', 16)      # log10(M_max)
    m_bins = data.get('m_bins', 41)    # bin 数量

    # 验证参数
    try:
        m_min  = float(m_min)
        m_max  = float(m_max)
        m_bins = int(m_bins)
    except (TypeError, ValueError):
        m_min, m_max, m_bins = 12, 16, 41

    # 确保范围合理 (质量范围通常在 10^10 到 10^16 太阳质量之间)
    if m_min < 8 or m_max > 18 or m_max <= m_min or m_bins < 10 or m_bins > 1000:
        m_min, m_max, m_bins = 12, 16, 41 

    return m_min, m_max, m_bins


def format_pk_results(pk_data, redshifts, k_arr):
    """格式化功率谱结果为前端所需格式"""
    results = {}
    for i, z in enumerate(redshifts):
        results[f'z={z}'] = {
            'k': k_arr.tolist(),
            'pk': pk_data[i, :].tolist()
        }
    return results


@app.route('/api/defaults', methods=['GET'])
def get_defaults():
    return jsonify({'params': DEFAULT_PARAMS})


@app.route('/api/presets', methods=['GET'])
def get_presets():
    """获取所有内置预设模型"""
    return jsonify({
        'presets': PRESET_MODELS,
        'default_key': 'Planck 2018'
    })


@app.route('/api/calculate', methods=['POST'])
def calculate():
    start_time = time.time()
    data = request.get_json(force=True)
    user_params = data.get('params', {})
    errors = validate_params(user_params)
    if errors:
        return jsonify({'status': 'error', 'errors': errors}), 400

    redshifts = data.get('redshifts', [0.0])
    outputs = data.get('outputs', ['nonlinear_pk'])
    # 当前模拟器不支持 halo mass definition 选择，忽略此选项

    # 解析宇宙学参数
    cosmos = parse_cosmology_params(user_params)

    results = {}

    # 获取 k bin 和 M bin 设置
    k_min, k_max, k_bins = get_k_bins(data)
    m_min, m_max, m_bins = get_m_bins(data)

    try:
        # ========== 线性物质功率谱 ==========
        if 'linear_pk' in outputs:
            k_arr = np.logspace(np.log10(k_min), np.log10(k_max), k_bins)
            z_arr = np.array(redshifts)
            pk_lin = compute_power_spectrum(cosmos, z_arr, k_arr, linear=True)
            results['linear_pk'] = format_pk_results(pk_lin, redshifts, k_arr)

        # ========== 非线性物质功率谱 ==========
        if 'nonlinear_pk' in outputs:
            k_arr = np.logspace(np.log10(k_min), np.log10(k_max), k_bins)
            z_arr = np.array(redshifts)
            pk_nl = compute_power_spectrum(cosmos, z_arr, k_arr, linear=False)
            results['nonlinear_pk'] = format_pk_results(pk_nl, redshifts, k_arr)

        # ========== 暗晕质量函数 ==========
        if 'hmf' in outputs:
            # 质量范围和 bins 数 (使用自定义参数)
            m_edges = np.logspace(m_min, m_max, m_bins + 1)
            mcen = 10 ** ((np.log10(m_edges[1:]) + np.log10(m_edges[:-1])) / 2)
            z_arr = np.array(redshifts)

            emu_hmf = get_cached_emulator('hmf')
            emu_hmf.set_cosmos(**cosmos)
            dndlnM = emu_hmf.get_dndlnM(z=z_arr, M=mcen)  # 形状 (len(z), len(mcen))
            # 转换为 dn/dlog10M
            dndlog10M = dndlnM * np.log(10)

            hmf_results = {}
            for i, z in enumerate(redshifts):
                hmf_results[f'z={z}'] = {
                    'M': mcen.tolist(),
                    'dn_dlogM': dndlog10M[i, :].tolist()
                }
            results['hmf'] = hmf_results

        # 计算总耗时
        compute_time_ms = int((time.time() - start_time) * 1000)

        return jsonify({
            'status': 'success',
            'data': results,
            'compute_time_ms': compute_time_ms
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': f'计算失败: {str(e)}'}), 500


@app.route('/')
def index():
    return render_template('index.html')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8318, debug=True)

