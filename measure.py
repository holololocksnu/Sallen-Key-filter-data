import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pydwf import DwfLibrary, DwfAnalogOutNode, DwfAnalogOutFunction, DwfAcquisitionMode, DwfState, DwfAnalogCoupling, DwfAnalogIO
from scipy.optimize import curve_fit
import time
import csv # <--- CSV 모듈 임포트

# --- 한글 폰트 설정 ---
try:
    plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)
except:
    pass

# ------------------------------------------------------------------
# 1. 헬퍼 함수
# ------------------------------------------------------------------

def format_value_for_filename(value):
    """소자 값을 파일 이름에 적합한 문자열로 변환 (예: 1.9e3 -> 1p9k)"""
    if value >= 1e6:
        return f"{value/1e6:.1f}".replace('.', 'p').replace('p0', '') + "M"
    if value >= 1e3:
        return f"{value/1e3:.1f}".replace('.', 'p').replace('p0', '') + "k"
    if value >= 1:
        return f"{value:.1f}".replace('.', 'p').replace('p0', '') + "R"
    if value >= 1e-3:
        return f"{value*1e3:.1f}".replace('.', 'p').replace('p0', '') + "m"
    if value >= 1e-6:
        return f"{value*1e6:.1f}".replace('.', 'p').replace('p0', '') + "u"
    if value >= 1e-9:
        return f"{value*1e9:.1f}".replace('.', 'p').replace('p0', '') + "n"
    if value >= 1e-12:
        return f"{value*1e12:.1f}".replace('.', 'p').replace('p0', '') + "p"
    return f"{value:.1e}"

def sine_func(t, amplitude, phase, offset):
    """피팅에 사용될 사인 함수 모델"""
    global current_freq # 전역 변수로 현재 주파수 참조
    return amplitude * np.sin(2 * np.pi * current_freq * t + phase) + offset

def fit_sine(t_data, y_data, freq):
    """
    [수정]
    주어진 데이터(t, y)와 주파수(freq)를 기반으로
    사인파 피팅을 수행하여 진폭(amplitude), 위상(phase), 오프셋(offset), 피팅오차(rmse)를 반환합니다.
    180도 위상 오류(local minimum)에 빠지는 것을 방지하기 위해 두 가지 해를 모두 비교합니다.
    """
    global current_freq
    current_freq = freq
    
    # 초기 추정값: [진폭, 위상, DC오프셋]
    # 진폭은 (max-min)/2, 오프셋은 mean으로 추정
    amplitude_guess = (np.max(y_data) - np.min(y_data)) / 2.0
    if amplitude_guess == 0: # 진폭이 0이면 피팅 실패 방지
        amplitude_guess = 1e-6 
    offset_guess = np.mean(y_data)
    initial_guess = [amplitude_guess, 0.0, offset_guess]
    
    try:
        # --- 해 1: 일반 피팅 ---
        popt1, pcov1 = curve_fit(sine_func, t_data, y_data, p0=initial_guess)
        y_fit1 = sine_func(t_data, *popt1)
        rmse1 = np.sqrt(np.mean((y_data - y_fit1)**2))

        # --- 해 2: 180도 위상 반전 (진폭을 음수로) ---
        # A * sin(wt + phi) = -A * sin(wt + phi + pi)
        # 진폭 추정치를 음수로 바꾸어 180도 다른 해를 찾도록 유도
        initial_guess_flipped = [-amplitude_guess, 0.0, offset_guess]
        popt2, pcov2 = curve_fit(sine_func, t_data, y_data, p0=initial_guess_flipped)
        y_fit2 = sine_func(t_data, *popt2)
        rmse2 = np.sqrt(np.mean((y_data - y_fit2)**2))

        # --- 더 나은 해 선택 ---
        if rmse1 <= rmse2:
            popt = popt1
            rmse = rmse1
            # print(f"  [Debug] {freq:.1f} Hz - Fit 1 selected (RMSE: {rmse1:.4f} < {rmse2:.4f})")
        else:
            popt = popt2
            rmse = rmse2
            # print(f"  [Debug] {freq:.1f} Hz - Fit 2 (flipped) selected (RMSE: {rmse2:.4f} < {rmse1:.4f})")

        amplitude, phase, offset = popt
        
        # 진폭은 항상 양수로, 위상은 -pi ~ +pi 범위로 정규화
        if amplitude < 0:
            amplitude = -amplitude
            phase = (phase + np.pi) % (2 * np.pi)
            if phase > np.pi:
                phase -= 2 * np.pi
        
        return amplitude, phase, offset, rmse
        
    except RuntimeError as e:
        print(f"  [경고] {freq:.0f} Hz에서 사인 피팅 실패: {e}")
        # 피팅 실패 시, 단순 최대값 기반으로 근사
        amplitude = (np.max(y_data) - np.min(y_data)) / 2.0
        return amplitude, 0.0, offset_guess, 0.0 # <--- [수정] 추정 offset 반환


# ------------------------------------------------------------------
# 2. 사용자 설정
# ------------------------------------------------------------------
# 회로 파라미터
R1 = 100e3     # 옴 (1k)
R2 = 100e3     # 옴 (1k)
C1 = 104e-9  # 104nF
C2 = 104e-9  # 104nF
Rf = 1.9e3   # 1.5kOhm
Rin = 1e3    # 1kOhm

# AD3 설정
Vpk = 0.15               # W1 출력 신호 피크 전압 (V)
# sample_rate 는 루프 내에서 동적으로 설정
num_cycles_to_capture = 15 # 캡처할 파형 주기 수 (안정적인 피팅을 위해 넉넉하게)
num_cycles_to_discard = 2  # 앞/뒤에서 버릴 주기 수

# 주파수 스윕 설정
# (이론 f_c = 1 / (2*pi*1k*104nF) ≈ 1.53 kHz)
start_freq = 5     # 시작 주파수 (1 kHz)
end_freq = 100     # 종료 주파수 (4 kHz)
num_steps = 100      # 측정할 주파수 포인트 개수

# ------------------------------------------------------------------
# 3. 이론값 계산
# ------------------------------------------------------------------
K_theory = 1 + (Rf / Rin)
f0_theory = 1 / (2 * np.pi * np.sqrt(R1 * R2 * C1 * C2))
Q_theory = (np.sqrt(R1 * R2 * C1 * C2)) / (R2*(C1 + C2) + R1*C1*(1 - K_theory))

# Equal component (R1=R2, C1=C2) 단순식
if R1==R2 and C1==C2:
    f0_theory_simple = 1 / (2 * np.pi * R1 * C1)
    Q_theory_simple = 1 / (3 - K_theory)
    f0_theory, Q_theory = f0_theory_simple, Q_theory_simple

f_theory_sweep = np.logspace(np.log10(start_freq), np.log10(end_freq), 500)
w_theory = 2 * np.pi * f_theory_sweep
s = 1j * w_theory
# HPF 전달 함수: H(s) = K * (s/w0)^2 / (1 + (s/(w0*Q)) + (s/w0)^2)
w0_theory = 2 * np.pi * f0_theory
H_theory = K_theory * (s/w0_theory)**2 / (1 + (s/(w0_theory*Q_theory)) + (s/w0_theory)**2)

gain_theory_db = 20 * np.log10(np.abs(H_theory))
phase_theory_deg = np.degrees(np.angle(H_theory))

print("--- Sallen-Key HPF (K-Gain) 파라미터 ---")
print(f"R1={R1/1e3:.1f}kΩ, R2={R2/1e3:.1f}kΩ, C1={C1*1e9:.0f}nF, C2={C2*1e9:.0f}nF, Rin={Rin/1e3:.1f}kΩ, Rf={Rf/1e3:.1f}kΩ")
print(f"이론 K = {K_theory:.3f}")
print(f"이론 f_0 = {f0_theory:.2f} Hz")
print(f"이론 Q = {Q_theory:.3f}")
print("------------------------------------------")
if R1 <= 100 or R2 <= 100:
    print(f"[!!] 경고: R1/R2 저항값({R1}Ω)이 매우 낮습니다.")
    print("   Op-amp/AD3 출력 한계로 인해 이론과 큰 차이가 날 수 있습니다.")
print("------------------------------------------")


# ------------------------------------------------------------------
# 4. AD3 연결 및 주파수 스윕
# ------------------------------------------------------------------
measured_freqs, measured_gains, measured_phases = [], [], []
measured_vin_fit_errors, measured_vout_fit_errors = [], [] # <--- 피팅 오차 저장 리스트
freq_steps = np.logspace(np.log10(start_freq), np.log10(end_freq), num=num_steps)
dwf = DwfLibrary()
current_freq = start_freq # 헬퍼 함수용 전역 변수

try:
    with dwf.deviceControl.open(-1) as device:
        wavegen, osc, supplies = device.analogOut, device.analogIn, device.analogIO
        
        # --- V+ / V- 전원 공급 설정 (+5V, -5V) ---
        print("\nOp-amp 전원을 켭니다 (+5V, -5V)...")
        # V+ (Positive Supply) 활성화
        supplies.channelNodeSet(0, 0, True) # 0 = V+ channel, 0 = Enable node
        supplies.channelNodeSet(0, 1, 5.0)  # 0 = V+ channel, 1 = Voltage node, 5.0V
        
        # V- (Negative Supply) 활성화
        supplies.channelNodeSet(1, 0, True) # 1 = V- channel, 0 = Enable node
        supplies.channelNodeSet(1, 1, -5.0) # 1 = V- channel, 1 = Voltage node, -5.0V
        
        # 전원 공급 시작
        supplies.enableSet(True)
        time.sleep(1) # 전원 안정화 대기
        print("전원 공급 안정화 완료.")
        # --- 전원 설정 끝 ---

        # Wavegen (W1) 기본 설정
        node = DwfAnalogOutNode.Carrier
        wavegen.nodeEnableSet(0, node, True)
        wavegen.nodeFunctionSet(0, node, DwfAnalogOutFunction.Sine)
        wavegen.nodeAmplitudeSet(0, node, Vpk)
        wavegen.nodeOffsetSet(0, node, 0.0)

        # Oscilloscope 기본 설정
        osc.channelEnableSet(0, True) # Ch1 (Vin)
        osc.channelEnableSet(1, True) # Ch2 (Vout)
        osc.channelCouplingSet(0, DwfAnalogCoupling.DC) # DC
        osc.channelCouplingSet(1, DwfAnalogCoupling.DC) # DC
        # 범위를 넉넉하게 Vpk*1.2 (Vin) / Vpk*K_theory*1.5 (Vout)
        osc.channelRangeSet(0, 20) 
        osc.channelRangeSet(1, 20) # 피크 고려
        osc.acquisitionModeSet(DwfAcquisitionMode.Record)
        
        # 샘플링 속도 범위 확인
        min_fs, max_fs = osc.frequencyInfo()
        # [삭제] max_record_duration = osc.recordLengthGet()


        # -------------------------
        # 주파수 스윕 루프
        # -------------------------
        for freq in freq_steps:
            print(f"\n===== 현재 주파수: {freq:.2f} Hz 측정 중... =====")
            
            # W1 주파수 설정 및 시작
            wavegen.nodeFrequencySet(0, node, freq)
            wavegen.configure(0, True)
            time.sleep(0.001) # 파형 안정화 대기

            # --- 동적 샘플링 속도 설정 ---
            # 주기당 최소 200개의 샘플을 확보하도록 샘플링 속도 계산
            min_samples_per_cycle = 200
            sample_rate_ideal = freq * min_samples_per_cycle
            # AD3의 최소/최대 샘플링 속도 범위 내로 제한
            sample_rate = sample_rate_ideal
            osc.frequencySet(sample_rate)
            print(f"  샘플링 속도 설정: {sample_rate/1e3:.1f} kHz ({int(sample_rate/freq)} S/cycle)")
            # ---

            # Osc 레코드 시간 설정
            period = 1.0 / freq
            # 버릴 주기(앞/뒤 2*N)를 포함하여 총 레코드 시간 설정
            total_cycles_to_capture = num_cycles_to_capture + (num_cycles_to_discard * 2)
            record_duration = total_cycles_to_capture * period

            # [삭제] AD3의 실제 최대 레코드 시간을 기준으로 제한하는 if 블록
            # if record_duration > max_record_duration:
            #     ...

            osc.recordLengthSet(record_duration)
            osc.configure(False, True) # 측정 시작
            
            all_data_ch1, all_data_ch2 = [], []
            total_samples_to_acquire = int(record_duration * sample_rate)
            time.sleep(0.001) # 파형 안정화 대기
            # 데이터 수집 루프 (스트리밍)
            while True:
                device_state = osc.status(True)
                cAvailable, cLost, cCorrupted = osc.statusRecord()

                if cAvailable > 0:
                    all_data_ch1.append(np.array(osc.statusData(0, cAvailable)))
                    all_data_ch2.append(np.array(osc.statusData(1, cAvailable)))
                
                # 수집해야 할 샘플 수를 초과했거나 완료되면 종료
                current_samples = len(np.concatenate(all_data_ch1 if all_data_ch1 else [[]]))
                if current_samples >= total_samples_to_acquire or device_state == DwfState.Done:
                    break
                
                if cLost > 0 or cCorrupted > 0:
                    print(f"  [경고] {freq:.2f} Hz: 샘플 손실/오염 발생!")
                
                time.sleep(0.001) # [수정] sleep 시간을 1ms로 단축

            if not all_data_ch1 or not all_data_ch2:
                print(f"  [경고] {freq:.2f} Hz: 데이터 수집 실패. 건너뜁니다.")
                continue

            v_in_raw = np.concatenate(all_data_ch1)
            v_out_raw = np.concatenate(all_data_ch2)
            
            if len(v_in_raw) == 0 or len(v_out_raw) == 0:
                print(f"  [경고] {freq:.2f} Hz: 데이터가 비어있음. 건너뜁니다.")
                continue
                
            t = np.arange(len(v_in_raw)) / sample_rate

            # --- 과도 응답 제거 (앞/뒤 N주기) ---
            samples_per_cycle = int(sample_rate / freq)
            start_sample = samples_per_cycle * num_cycles_to_discard
            end_sample = len(v_in_raw) - (samples_per_cycle * num_cycles_to_discard)
            
            # [수정] 피팅에 필요한 최소 샘플 수 정의 (최소 2주기)
            min_fit_samples = samples_per_cycle * 2 

            # [수정] 유효 데이터가 최소 샘플 수보다 적은지 확인
            if (end_sample - start_sample) < min_fit_samples:
                print(f"  [경고] {freq:.2f} Hz: 피팅을 위한 유효 데이터 부족. (총 {len(v_in_raw)} 샘플 수집)")
                # 전체 데이터를 다시 확인
                if len(v_in_raw) >= min_fit_samples:
                    print("  [경고] 전체 데이터를 사용하여 피팅 시도.")
                    start_sample, end_sample = 0, len(v_in_raw)
                else:
                    print("  [경고] 전체 데이터도 부족하여 스텝을 건너뜁니다.")
                    continue # 다음 freq로
                
            t_fit = t[start_sample:end_sample]
            v_in_fit = v_in_raw[start_sample:end_sample]
            v_out_fit = v_out_raw[start_sample:end_sample]
            
            # --- 사인파 피팅 ---
            print(f"  {len(v_in_fit)}개 샘플로 사인 피팅 수행...")
            # <--- [수정] offset_in, offset_out 수신
            amp_in, phase_in, offset_in, vin_rmse = fit_sine(t_fit, v_in_fit, freq)
            amp_out, phase_out, offset_out, vout_rmse = fit_sine(t_fit, v_out_fit, freq)

            # --- 결과 계산 ---
            gain = amp_out / amp_in
            phase_diff_rad = phase_out - phase_in
            # 위상차를 -180 ~ +180 범위로 정규화
            phase_diff_deg = np.degrees(np.arctan2(np.sin(phase_diff_rad), np.cos(phase_diff_rad)))
            phase_diff_deg=np.mod(phase_diff_deg,180) # <--- 0~180도 범위로 MOD
            
            # <--- 측정 완료 로그에 RMSE 추가
            print(f"  측정 완료: V_in={amp_in:.3f}V (err:{vin_rmse:.4f}), V_out={amp_out:.3f}V (err:{vout_rmse:.4f})")
            print(f"  Gain={gain:.3f} ({20*np.log10(gain):.2f} dB), Phase={phase_diff_deg:.2f}°")

            measured_freqs.append(freq)
            measured_gains.append(gain)
            measured_phases.append(phase_diff_deg)
            measured_vin_fit_errors.append(vin_rmse) # <--- vin 오차 저장
            measured_vout_fit_errors.append(vout_rmse) # <--- vout 오차 저장

finally:
    # --- 5. 장비 리셋 ---
    with dwf.deviceControl.open(-1) as device:
        print("\n실험 완료. 장비(W1, Scope, Power)를 리셋합니다.")
        device.analogOut.reset(0)
        device.analogIn.reset()
        # 전원 공급 중지 및 리셋
        device.analogIO.enableSet(False)
        device.analogIO.reset()


# ------------------------------------------------------------------
# 6. 결과 분석 및 시각화
# ------------------------------------------------------------------
if measured_freqs:
    measured_freqs = np.array(measured_freqs)
    measured_gains = np.array(measured_gains)
    measured_phases = np.array(measured_phases)
    measured_gain_db = 20 * np.log10(measured_gains)
    
    # --- 측정된 f_0 와 Q 계산 ---
    
    # 1. 패스밴드 이득(K) 측정
    #    (가장 높은 주파수 대역의 평균 이득)
    pass_band_gains = measured_gains[measured_freqs > f0_theory * 2]
    K_measured = np.mean(pass_band_gains) if len(pass_band_gains) > 0 else measured_gains[-1]
    K_measured_db = 20 * np.log10(K_measured)

    # 2. 피크 주파수(f_0) 및 피크 이득 측정
    peak_gain_db = np.max(measured_gain_db)
    f0_measured = measured_freqs[np.argmax(measured_gain_db)]
    
    # 3. Q-factor 계산 (f_0 에서의 BW(-3dB) 기준)
    #    (피크 이득에서 -3dB 되는 지점)
    gain_3db_down_db = peak_gain_db - 3.0
    
    try:
        # 피크 좌측(-3dB 지점, f_low) 찾기
        f_low_indices = np.where(measured_gain_db[:np.argmax(measured_gain_db)] >= gain_3db_down_db)[0]
        if len(f_low_indices) > 0:
            f_low = np.interp(gain_3db_down_db, 
                              measured_gain_db[f_low_indices[0]:np.argmax(measured_gain_db)+1], 
                              measured_freqs[f_low_indices[0]:np.argmax(measured_gain_db)+1])
        else:
            f_low = f0_measured # 좌측 -3dB 지점을 찾지 못한 경우
        
        # 피크 우측(-3dB 지점, f_high) 찾기
        f_high_indices = np.where(measured_gain_db[np.argmax(measured_gain_db):] <= gain_3db_down_db)[0]
        if len(f_high_indices) > 0:
            f_high_index_start = np.argmax(measured_gain_db)
            f_high_index_end = f_high_index_start + f_high_indices[0] + 1
            f_high = np.interp(gain_3db_down_db, 
                               np.flip(measured_gain_db[f_high_index_start:f_high_index_end]), 
                               np.flip(measured_freqs[f_high_index_start:f_high_index_end]))
        else:
            f_high = f0_measured # 우측 -3dB 지점을 찾지 못한 경우

        
        BW_measured = f_high - f_low
        Q_measured = f0_measured / BW_measured if BW_measured > 0 else 0
        
    except Exception as e:
        print(f"Q-factor 계산 중 오류: {e}")
        f_low, f_high, BW_measured, Q_measured = f0_measured, f0_measured, 0, 0

    print("\n--- 측정 결과 분석 ---")
    print(f"측정된 Pass-band K = {K_measured:.3f} ({K_measured_db:.2f} dB)")
    print(f"측정된 피크 이득 = {peak_gain_db:.2f} dB @ {f0_measured:.2f} Hz")
    print(f"측정된 f_low (-3dB) = {f_low:.2f} Hz")
    print(f"측정된 f_high (-3dB) = {f_high:.2f} Hz")
    print(f"측정된 BW = {BW_measured:.2f} Hz")
    print(f"측정된 Q-factor = {Q_measured:.3f}")

    # ------------------------------------------------------------------
    # 7. CSV 파일로 결과 저장 (파일명 수정됨)
    # ------------------------------------------------------------------
    # 파일명 포매팅
    csv_filename = (
        f"R1_{format_value_for_filename(R1)}_"
        f"R2_{format_value_for_filename(R2)}_"
        f"C1_{format_value_for_filename(C1)}_"
        f"C2_{format_value_for_filename(C2)}_"
        f"Rf_{format_value_for_filename(Rf)}_"
        f"Rin_{format_value_for_filename(Rin)}.csv"
    )
    
    print(f"\n--- 결과를 {csv_filename} 파일로 저장 중... ---")
    try:
        with open(csv_filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            
            # Line 1: 소자값 및 측정된 파라미터
            writer.writerow([
                'R1 (Ohm)', R1, 'R2 (Ohm)', R2, 'C1 (F)', C1, 'C2 (F)', C2,
                'Rf (Ohm)', Rf, 'Rin (Ohm)', Rin
            ])
            writer.writerow([
                'Measured K', K_measured, 'Measured f0 (Hz)', f0_measured,
                'Measured Q', Q_measured, 'f_low (Hz)', f_low, 'f_high (Hz)', f_high
            ])
            
            # Line 2: 데이터 헤더
            writer.writerow([]) # 빈 줄
            writer.writerow([
                '주파수 (Hz)', 'Gain (dB)', '위상차 (deg)', 'Vin Fit RMSE (V)', 'Vout Fit RMSE (V)'
            ])
            
            # Line 3 onwards: 데이터
            for i in range(len(measured_freqs)):
                writer.writerow([
                    measured_freqs[i],
                    measured_gain_db[i],
                    measured_phases[i],
                    measured_vin_fit_errors[i],
                    measured_vout_fit_errors[i]
                ])
        print(f"저장 완료: {csv_filename}")
    except Exception as e:
        print(f"[오류] CSV 파일 저장 실패: {e}")
    # --- 저장 섹션 끝 ---


    # --- 그래프 시각화 ---
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # --- Plot 1: 이득 (Gain) ---
    ax1 = axs[0]
    ax1.plot(f_theory_sweep, gain_theory_db, '-', label=f'이론 (K={K_theory:.2f}, Q={Q_theory:.2f})', color='orange')
    ax1.plot(measured_freqs, measured_gain_db, 'o-', label=f'측정 (K={K_measured:.2f}, Q={Q_measured:.2f})', color='blue')
    
    # f_0 (피크) 지점 표시
    ax1.axvline(f0_measured, color='red', linestyle='--', label=f'측정 f_0 ({f0_measured:.2f} Hz)')
    ax1.axhline(peak_gain_db, color='gray', linestyle=':')
    
    # -3dB BW 지점 표시
    if BW_measured > 0:
        ax1.axhline(gain_3db_down_db, color='green', linestyle=':', label=f'Peak -3dB BW ({BW_measured:.2f} Hz)')
        ax1.axvline(f_low, color='green', linestyle=':')
        ax1.axvline(f_high, color='green', linestyle=':')
    
    ax1.set_xscale('log')
    ax1.set_title('Sallen-Key HPF - 이득 (Gain) 응답')
    ax1.set_ylabel('이득 [dB]')
    ax1.legend()
    ax1.grid(True, which="both", ls="-")

    # --- Plot 2: 위상 (Phase) ---
    ax2 = axs[1]
    ax2.plot(f_theory_sweep, phase_theory_deg, '-', label='이론', color='orange')
    ax2.plot(measured_freqs, measured_phases, 'o-', label=f'측정', color='blue')
    ax2.axvline(f0_measured, color='red', linestyle='--', label=f'측정 f_0 ({f0_measured:.2f} Hz)')
    ax2.set_xscale('log')
    ax2.set_title('Sallen-Key HPF - 위상 (Phase) 응답')
    ax2.set_xlabel('주파수 [Hz]')
    ax2.set_ylabel('위상 [°]')
    ax2.legend()
    ax2.grid(True, which="both", ls="-")
    ax2.set_yticks(np.arange(0, 181, 45)) # 0, 45, 90, 135, 180

    plt.tight_layout()
    plt.show()

else:
    print("측정된 데이터가 없어 그래프를 그릴 수 없습니다.")

