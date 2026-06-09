# ER-AI Assistant

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 소개

이 프로젝트는 경험이 적은 의사들이 응급실(ER) 환경에서 환자의 중증도를 빠르게 판단할 수 있도록 돕는 AI 기반 임상 보조 도구입니다.

환자의 바이탈 사인(Vital Sign), 검사 결과(Lab), ICD 코드, 약물 사용 정보 등을 활용하여 다음과 같은 항목을 예측합니다.

* 24시간 내 사망 위험도 예측
* 응급 질환(패혈증, 쇼크, DKA 등) 가능성 예측
* 중환자실(ICU) 전원 필요 여부 예측
* ICU 전원 예상 시간 예측

모델은 Multi-gate Mixture-of-Experts(MMoE) 기반의 멀티태스크 학습 구조를 사용하여 여러 임상 예측 작업을 동시에 수행합니다.

---

## 주요 기능

* 응급실 환자의 중증도 예측
* ICU 전원 필요 여부 분류
* 패혈증(Sepsis), 패혈성 쇼크(Septic Shock), DKA 등 응급 질환 예측
* 바이탈 변화량 기반 환자 상태 악화 탐지
* 다중 질환 멀티라벨(Multi-label) 예측
* Attention 기반 특징 중요도 반영
* 임상 가이드라인 기반 근거 출력 기능 제공

---

## 사용 방법

### 1. 프로젝트 다운로드

```bash
git clone https://github.com/minmeanmin/mmoe-for-mimic.git
cd mmoe-for-mimic
```

### 2. 필요한 라이브러리 설치

```bash
pip install tensorflow keras pandas numpy scikit-learn iterative-stratification
```

### 3. 데이터 준비

프로젝트 루트 경로에 아래 파일을 배치합니다.

```bash
medi_data.csv
```

### 4. 모델 실행

```bash
python MMoE.py
```

---

## 모델 구조

* Multi-gate Mixture-of-Experts (MMoE)
* Multi-task Learning
* Attention Layer
* Binary Classification + Regression Hybrid Structure

---

## 개발 목적

응급실에서는 짧은 시간 안에 환자의 상태를 빠르게 판단해야 하지만 경험이 부족한 의료진은 중증 환자를 조기에 식별하는 데 어려움을 겪을 수 있습니다.

본 프로젝트는 AI 기반 임상 의사결정 보조 시스템을 통해:

* 중증 환자 조기 선별
* ICU 전원 판단 보조
* 응급 질환 위험 예측
* 의료진의 의사결정 지원

을 목표로 개발되었습니다.

---

## Team

- 강주성
- 김민주
- 김지우
- 서지민
- 이석영

---

## Acknowledgements

This project is based on the Keras-MMoE implementation developed by Drawbridge, Inc. and Alvin Deng.

Original repository:
https://github.com/drawbridge/keras-mmoe

---

## 라이선스

MIT License

Copyright (c) 2018 Drawbridge, Inc
Copyright (c) 2026 Team 죽을만큼 아픈
