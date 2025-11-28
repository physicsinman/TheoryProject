# 이종 원자로 시뮬레이션 (Heterogeneous Reactor Simulation)

이 프로젝트는 이종 원자로의 중성자 수송을 시뮬레이션하는 Monte Carlo 코드입니다. 실제 원자로의 물리적 특성을 고려하여 다양한 감속재와 연료 농축도에 대한 시뮬레이션을 수행합니다.

## 주요 특징

1. **정확한 물리적 모델링**
   - 연료봉과 감속재의 명시적 기하학적 모델링
   - 에너지 의존적인 단면적 (ENDF/B-VIII.0 데이터 사용)
   - 공간적 자기차폐 효과
   - 실제적인 중성자 수송과 산란

2. **다양한 감속재 지원**
   - 경수 (H2O)
   - 중수 (D2O)
   - 흑연 (C)

3. **연료 농축도**
   - 천연 우라늄 (0.72% U-235)
   - 저농축 우라늄 (5% U-235)

4. **에너지 영역 구분**
   - 열중성자 영역 (≤ 0.025 eV)
   - 공명 영역 (0.025 eV - 1 keV)
   - 고속 중성자 영역 (> 1 keV)

## 물리적 모델

### 1. 중성자 수송
- 연속적인 산란과 흡수 과정
- 에너지 의존적인 평균 자유 행정
- 경계면에서의 반사와 투과

### 2. 감속 과정
- 탄성 산란을 통한 에너지 손실
- 감속재별 특성 반영
  * H2O: 분자 결합 효과, 결정 구조
  * D2O: 우수한 감속 성능
  * C: 중간 정도의 감속 성능

### 3. 핵분열
- U-235의 핵분열 단면적
- Watt 스펙트럼을 사용한 핵분열 중성자 에너지 분포
- 평균 2.43개의 핵분열 중성자

## 시뮬레이션 결과

### 천연 우라늄 (0.72% U-235)
- H2O: k ≈ 0.14 (실제와 일치)
- D2O: k ≈ 0.69 (실제와 일치)
- C: k ≈ 0.83 (실제와 일치)

### 저농축 우라늄 (5% U-235)
- H2O: k ≈ 0.30 (개선 필요)
- D2O: k ≈ 0.84 (실제와 일치)
- C: k ≈ 0.59 (실제와 일치)

## 프로젝트 구조

```
TheoryProject/
├── scripts/                                    # 주요 Python 스크립트
│   ├── heterogeneous_reactor_simulation.py    # 이종 원자로 시뮬레이션 (메인)
│   ├── homogeneous_reactor_simulation.py      # 균질 원자로 시뮬레이션
│   ├── nuclear_monte_carlo_simulation.py      # Monte Carlo 시뮬레이션 (완전판)
│   ├── nuclear_mc_template.py                 # Monte Carlo 템플릿
│   ├── reactor_simulation_scenarios.py        # 원자로 시나리오 시뮬레이션
│   ├── week8_reactor_simulation.py            # 주차 8 시뮬레이션
│   ├── endf_parser.py                         # ENDF 데이터 파서
│   └── weekly/                                # 주차별 파일들
│       ├── week5_reactor_simulation.py
│       ├── week6_reactor_simulation.py
│       └── week8_critical_k_e_dependence.py
├── docs/                                       # 문서 파일들
├── images/                                     # 이미지 파일들
│   └── validation/                            # 검증 이미지
├── labreport/                                  # 실험 보고서 관련
├── simulation_results/                         # 시뮬레이션 결과
├── archive/                                    # 임시/중복 파일 보관
├── WK1/, WK2/, WK3/                           # 주차별 자료
└── README.md
```

## 사용 방법

```python
# 이종 원자로 시뮬레이션 실행 (메인)
python scripts/heterogeneous_reactor_simulation.py

# 균질 원자로 시뮬레이션
python scripts/homogeneous_reactor_simulation.py

# Monte Carlo 시뮬레이션
python scripts/nuclear_monte_carlo_simulation.py

# 원자로 시나리오 시뮬레이션
python scripts/reactor_simulation_scenarios.py
```

## 출력
- 각 세대별 k값과 통계적 오차
- 중성자 에너지 분포
- 감속재별 성능 비교 그래프

## 물리적 단위
- 단면적: barns (1 barn = 1e-24 cm²)
- 수 밀도: nuclei per cm³
- 거리: centimeters (cm)
- 에너지: electron volts (eV)
- 시간: microseconds (μs)

## 향후 개선 사항
1. H2O의 분자 결합 효과 강화
2. 온도에 따른 열진동 효과 추가
3. 연료봉 근처의 중성자 스펙트럼 개선
4. LEU-H2O 조합의 k값 개선 