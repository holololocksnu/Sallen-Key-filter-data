import os
import glob
import csv
import re
import numpy as np
import matplotlib.pyplot as plt # <--- 디버그 플롯용 임포트
# [삭제] scipy.optimize.curve_fit 임포트

# ------------------------------------------------------------------
# 0. 디버그 플래그
# ------------------------------------------------------------------
# True로 설정하면 각 CSV 파일마다 피팅 결과를 그래프로 보여줍니다.
DEBUG_PLOT = True

# ------------------------------------------------------------------
# 1. 헬퍼 함수
# ------------------------------------------------------------------

# --- 한글 폰트 설정 ---
try:
    plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)
except:
    pass

def parse_value_string(val_str):
    """ '4p7k', '10n' 같은 문자열을 float 값으로 변환 (예: 4700.0, 10e-9) """
    val_str = val_str.lower().replace('p', '.')
    if 'k' in val_str:
        return float(val_str.replace('k', '')) * 1e3
    if 'm' in val_str: # Meg-ohm
        return float(val_str.replace('m', '')) * 1e6
    if 'n' in val_str:
        return float(val_str.replace('n', '')) * 1e-9
    if 'u' in val_str:
        return float(val_str.replace('u', '')) * 1e-6
    if 'r' in val_str:
        return float(val_str.replace('r', ''))
    try:
        return float(val_str)
    except ValueError:
        return 0.0

def parse_folder_name(folder_name):
    """ 폴더 이름에서 R1, C1 값을 파싱하여 float으로 반환 """
    r1_val, c1_val = 0.0, 0.0
    r1_match = re.search(r"R(?:1)?_([a-zA-Z0-9p\.]+)", folder_name)
    c1_match = re.search(r"C(?:1)?_([a-zA-Z0-9p\.]+)", folder_name)
    
    if r1_match:
        r1_val = parse_value_string(r1_match.group(1))
    if c1_match:
        c1_val = parse_value_string(c1_match.group(1))
    return r1_val, c1_val

def analyze_folders_f0_q_lpf(folder_list):
    """
    [LPF 버전] 지정된 폴더들에서 CSV 파일들을 읽어 R/C/K 값에 따른 f0와 Q값을
    '그래프 특징점 분석' (포물선 피팅 + K-Gain)으로 재계산하여 분석하고 출력합니다.
    [LPF 버전] 모든 이론값을 LPF 공식으로 계산하여 비교합니다.
    """
    
    all_analysis_results = [] # CSV 저장용 마스터 리스트
    
    for folder_name in folder_list:
        if not os.path.isdir(folder_name):
            print(f"오류: '{folder_name}' 폴더를 찾을 수 없습니다. 건너뜁니다.")
            continue
        
        # ------------------------------------------------------------------
        # 2. CSV 파일 검색 및 데이터 파싱
        # ------------------------------------------------------------------
        
        search_path = os.path.join(folder_name, "R1_*_Rf_*.csv")
        csv_files = glob.glob(search_path)
        
        if not csv_files:
            print(f"\n--- '{folder_name}' ---")
            print("  [오류] R1_*_Rf_*.csv 패턴의 파일을 찾을 수 없습니다.")
            continue

        folder_results = []
        r1_folder, c1_folder = 0.0, 0.0 # 폴더의 R1, C1 (대표값)
        is_equal_component_folder = True

        measured_fp_values_for_sort = [] # 정렬 키(fp)를 모으는 리스트

        for csv_file in csv_files:
            try:
                freqs, gains_db = [], []
                r1_val, c1_val, r2_val, c2_val, rf_val, rin_val = 0,0,0,0,0,0
                
                with open(csv_file, 'r', encoding='utf-8-sig') as f:
                    reader = csv.reader(f)
                    
                    # --- 헤더 파싱 (소자 값만 읽기) ---
                    header_row1 = next(reader)
                    r1_val = float(header_row1[header_row1.index('R1 (Ohm)') + 1])
                    r2_val = float(header_row1[header_row1.index('R2 (Ohm)') + 1])
                    c1_val = float(header_row1[header_row1.index('C1 (F)') + 1])
                    c2_val = float(header_row1[header_row1.index('C2 (F)') + 1])
                    rf_val = float(header_row1[header_row1.index('Rf (Ohm)') + 1])
                    rin_val = float(header_row1[header_row1.index('Rin (Ohm)') + 1])
                    
                    r1_folder, c1_folder = r1_val, c1_val # 대표값 저장
                    is_equal_component = np.isclose(r1_val, r2_val) and np.isclose(c1_val, c2_val)
                    if not is_equal_component:
                        is_equal_component_folder = False # 폴더 전체 경고 플래그
                    
                    # --- 데이터 영역 파싱 ---
                    data_header = []
                    while not data_header:
                        line = next(reader)
                        if line and line[0] == '주파수 (Hz)':
                            data_header = line
                            break
                    
                    freq_idx = data_header.index('주파수 (Hz)')
                    gain_idx = data_header.index('Gain (dB)')
                    
                    for row in reader:
                        if not row: continue
                        try:
                            freqs.append(float(row[freq_idx]))
                            gains_db.append(float(row[gain_idx]))
                        except (ValueError, IndexError):
                            pass
                
                if not freqs or len(freqs) < 10: # 최소 10개 데이터 포인트
                    print(f"  [경고] {csv_file} 파일에 데이터가 부족합니다.")
                    continue
                    
                # --- f0, K, Q, fc를 '그래프 특징점'에서 재계산 ---
                freqs = np.array(freqs)
                gains_db = np.array(gains_db)
                
                # 1. K (Pass-band Gain) 계산 [LPF 수정]
                #    저주파수 대역 (앞 5%)의 평균 게인
                pass_band_end_index = max(1, int(len(gains_db) * 0.05)) # 최소 1개
                k_measured_db = np.mean(gains_db[:pass_band_end_index])
                k_measured_lin = 10**(k_measured_db / 20.0)
                
                # 2. f_c (Cutoff Frequency) 계산 (K - 3dB 지점) [LPF 수정]
                fc_measured = 0.0
                try:
                    cutoff_gain_db = k_measured_db - 3.0
                    # gain이 cutoff_gain_db를 '위에서 아래로' 통과하는 지점을 찾음
                    # (np.interp는 x가 증가하는 순서여야 함)
                    # 고주파수 영역(마지막 90%)에서 거꾸로 검색
                    search_start_index = int(len(gains_db) * 0.1)
                    search_freqs = freqs[search_start_index:]
                    search_gains = gains_db[search_start_index:]
                    
                    # np.interp는 Y(gains)가 단조 증가/감소해야 함.
                    # 거꾸로(flip) 검색하여 단조 증가하도록 만듦
                    fc_measured = np.interp(cutoff_gain_db, 
                                            np.flip(search_gains), 
                                            np.flip(search_freqs))
                except Exception as e_fc:
                    print(f"  [경고] {csv_file} fc 계산 실패: {e_fc}")

                # 3. fp (Peak Frequency) 및 Peak Gain 계산 (포물선 피팅)
                #    (HPF와 동일)
                peak_index_guess = np.argmax(gains_db)
                
                fit_window_size = 1 # 피크 좌우 5개 포인트 (총 11개)
                start_idx = max(0, peak_index_guess - fit_window_size)
                end_idx = min(len(freqs), peak_index_guess + fit_window_size + 1)
                
                fp_measured = 0.0
                peak_gain_db = 0.0
                peak_measured_lin = 0.0
                
                log_fp_measured = 0.0
                coeffs = []
                x_fit_log = []
                
                if (end_idx - start_idx) < 3: 
                    peak_gain_db = gains_db[peak_index_guess]
                    fp_measured = freqs[peak_index_guess]
                else:
                    x_fit_log = np.log10(freqs[start_idx:end_idx])
                    y_fit = gains_db[start_idx:end_idx]
                    coeffs = np.polyfit(x_fit_log, y_fit, 2)
                    a, b, c = coeffs
                    
                    if a >= 0: # 피크 없음
                        peak_gain_db = gains_db[peak_index_guess] 
                        fp_measured = freqs[peak_index_guess]
                    else:
                        log_fp_measured = -b / (2 * a)
                        fp_measured = 10**log_fp_measured
                        peak_gain_db = np.polyval(coeffs, log_fp_measured)
                
                peak_measured_lin = 10**(peak_gain_db / 20.0)
                
                
                # 4. Q-factor 계산 (하이브리드 방식)
                q_measured = 0.0
                R=peak_measured_lin/k_measured_lin
                if peak_measured_lin > (k_measured_lin + 0.01): # 0.01 정도의 여유
                    q_measured = peak_measured_lin / k_measured_lin
                elif is_equal_component:
                    if (3 - k_measured_lin) > 0.01: # 0으로 나누기 방지
                        q_measured = 1.0 / (3.0 - k_measured_lin)
                    else:
                        q_measured = np.inf # K=3, 발진


                q_measured=np.sqrt((R**2 + R*np.sqrt(R**2-1))/2)
                
                # 5. [LPF 수정] 정확한 LPF 이론값 계산
                k_theory = 1 + (rf_val / rin_val)
                f0_theory = 1 / (2 * np.pi * np.sqrt(r1_val * r2_val * c1_val * c2_val))
                
                # [LPF 수정] LPF Q 이론식
                denominator_q_theory = c2_val*(r1_val + r2_val) + c1_val*r2_val*(1 - k_theory)
                q_theory = 0.0
                if denominator_q_theory != 0:
                     q_theory = (np.sqrt(r1_val * r2_val * c1_val * c2_val)) / denominator_q_theory
                
                # [LPF 수정] LPF fp 이론식
                fp_theory = np.nan
                if q_theory > (1/np.sqrt(2)): # 피크가 존재하는 조건
                    try:
                        fp_theory = f0_theory * np.sqrt(1.0 - 1.0 / (2.0 * q_theory**2))
                    except (ValueError, ZeroDivisionError):
                        fp_theory = np.inf
                else:
                    fp_theory = f0_theory # 피크 없음 (f0에서 최대값)

                # LPF Peak Gain 이론식 (HPF와 동일)
                peak_theory_lin = k_theory # Q가 0.707 이하면 피크는 K
                if q_theory > (1/np.sqrt(2)):
                    try:
                        peak_theory_lin = (k_theory * q_theory) / np.sqrt(1.0 - 1.0 / (4.0 * q_theory**2))
                    except (ValueError, ZeroDivisionError):
                        peak_theory_lin = np.inf

                # [LPF 수정] LPF fc 이론식
                fc_theory = np.nan
                try:
                    # x^2 + (1/Q^2 - 2)x - 1 = 0 (x = (w/w0)^2)
                    B_lpf = (1.0 / q_theory**2) - 2.0
                    x_lpf = (-B_lpf + np.sqrt(B_lpf**2 + 4.0)) / 2.0
                    fc_theory = f0_theory * np.sqrt(x_lpf)
                except (ValueError, ZeroDivisionError):
                    fc_theory = np.nan
                
                
                folder_results.append({
                    'rf': rf_val,
                    'k_measured': k_measured_lin, 'k_theory': k_theory,
                    'peak_measured': peak_measured_lin, 'peak_theory': peak_theory_lin,
                    'fc_measured': fc_measured, 'fc_theory': fc_theory,
                    'fp_measured': fp_measured, 'fp_theory': fp_theory,
                    'q_measured': q_measured, 'q_theory': q_theory
                })
                
                measured_fp_values_for_sort.append(fp_measured) # 정렬 키 수집
                    
            except Exception as e:
                print(f"  [경고] {csv_file} 파일 처리 중 오류 발생: {e}")

        # ------------------------------------------------------------------
        # 3. 결과 출력 (및 저장용 데이터 준비)
        # ------------------------------------------------------------------
        
        # C값 보정 (범례 표시용)
        if np.isclose(c1_folder, 100e-9):
            c1_display_val = "104nF"
        elif np.isclose(c1_folder, 10e-9):
            c1_display_val = "10.3nF"
        else:
            c1_display_val = f"{c1_folder*1e9:.1f}nF"
            
        folder_header = f"--- [LPF] 재분석 결과 (포물선 피팅): {folder_name} (R={r1_folder/1e3:.1f}kΩ, C={c1_display_val}) ---"
        
        folder_warning = ""
        if not is_equal_component_folder:
            folder_warning = "[경고] R1!=R2 또는 C1!=C2 입니다. Q(K-inv) 계산이 부정확할 수 있습니다."
            
        # Rf 값 기준으로 오름차순 정렬 (테이블 내용용)
        folder_results.sort(key=lambda d: d['rf'])
        
        table_header = [
            'Rf (Ohm)', 'K (lin)', 'Peak (lin)', 'fc (Hz, K-3dB)', 'fp (Peak, Hz)', 'Q (Peak/K)'
        ]
        table_rows = []
        
        for res in folder_results:
            k_str = f"{res['k_measured']:.3f} ({res['k_theory']:.3f})"
            peak_str = f"{res['peak_measured']:.3f} ({res['peak_theory']:.3f})"
            fc_str = f"{res['fc_measured']:.2f} ({res['fc_theory']:.2f})" 
            fp_str = f"{res['fp_measured']:.2f} ({res['fp_theory']:.2f})"
            q_str = f"{res['q_measured']:.3f} ({res['q_theory']:.3f})"
            
            table_rows.append([
                res['rf'], k_str, peak_str, fc_str, fp_str, q_str
            ])
            
        all_analysis_results.append({
            "header": folder_header,
            "warning": folder_warning,
            "table_header": table_header,
            "table_rows": table_rows,
            "sort_key_fp": np.mean(measured_fp_values_for_sort) if measured_fp_values_for_sort else 0
        })
        
    return all_analysis_results

# ------------------------------------------------------------------
# 4. CSV 파일로 총 결과 저장
# ------------------------------------------------------------------
def save_analysis_to_csv(all_results, filename="analysis_summary_all_LPF.csv"):
    """
    분석된 모든 결과를 하나의 CSV 파일로 저장합니다.
    """
    
    # '실제 측정된 fp' (sort_key_fp) 기준으로 오름차순 정렬
    all_results.sort(key=lambda d: d['sort_key_fp'])
    
    print(f"\n--- 모든 분석 결과를 {filename} 파일로 정렬하여 저장 중... ---")
    try:
        with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            
            for i, folder_data in enumerate(all_results):
                if i > 0:
                    writer.writerow([]) # 폴더 사이에 빈 줄 추가
                    writer.writerow([])
                
                print(f"\n{folder_data['header']}")
                writer.writerow([folder_data["header"]])
                
                if folder_data["warning"]:
                    print(folder_data["warning"])
                    writer.writerow([folder_data["warning"]])
                
                header_str = f"{'Rf (Ohm)':<10} | {'K (lin)':<17} | {'Peak (lin)':<17} | {'fc (Hz, K-3dB)':<20} | {'fp (Peak, Hz)':<20} | {'Q (Peak/K)':<17}"
                print(header_str)
                print("-" * 107)
                writer.writerow(folder_data["table_header"])
                
                for row_list in folder_data["table_rows"]:
                    rf_val, k_str, peak_str, fc_str, fp_str, q_str = row_list
                    print(f"{rf_val:<10.0f} | {k_str:<17} | {peak_str:<17} | {fc_str:<20} | {fp_str:<20} | {q_str:<17}")
                    writer.writerow(row_list)
                
        print(f"\n저장 완료: {filename}")
        
    except Exception as e:
        print(f"[오류] CSV 파일 저장 실패: {e}")


# ------------------------------------------------------------------
# 5. 메인 실행 블록
# ------------------------------------------------------------------
if __name__ == "__main__":
    folder_names_input = input("분석할 LPF 폴더 이름을 쉼표(,)로 구분하여 입력하세요 (여러 개 가능):\n")
    folder_list = [name.strip() for name in folder_names_input.split(',')]
    
    if len(folder_list) < 1:
        print("오류: 최소 하나 이상의 폴더 이름을 입력해야 합니다.")
    else:
        # 1. 분석 수행
        all_results = analyze_folders_f0_q_lpf(folder_list)
        
        # 2. CSV 파일로 저장 (저장 함수가 정렬 및 콘솔 출력도 담당)
        if all_results:
            save_analysis_to_csv(all_results)
