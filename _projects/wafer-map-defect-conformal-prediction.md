---
title: "웨이퍼 맵 불량 패턴 분류와 Conformal Prediction"
excerpt: "WM-811K 웨이퍼 맵 데이터로 CNN 기반 불량 패턴 분류 모델을 만들고, lot 단위로 분리한 calibration/evaluation 세트에서 conformal prediction으로 예측 집합의 커버리지를 보장한 반도체 제조 데이터 프로젝트."
date: 2026-10-01
collection: projects
layout: single
order: 0
period: "2026.10"
tags:
  - Semiconductor
  - Wafer Map
  - Defect Classification
  - CNN
  - Conformal Prediction
  - Uncertainty Quantification
---

## 프로젝트 요약

- 개요: 반도체 웨이퍼 맵의 불량 패턴을 CNN으로 분류하고, conformal prediction으로 예측의 불확실성을 정량화한 프로젝트
- 기간: 2026.10
- 데이터: WM-811K 웨이퍼 맵 데이터셋 (총 811,457개 레코드)
- 기술 스택: Python, CNN, Conformal Prediction
- 성과(성능): 불량 8개 클래스(None 제외) 기준 3,648장 테스트 웨이퍼에서 Accuracy 92.0%, Macro-F1 0.886, 희소 불량 Scratch F1 0.746

## 문제 정의

반도체 공정에서 웨이퍼 맵의 불량 패턴은 공정 이상의 원인을 추적하는 중요한 단서입니다. Center, Edge-Ring, Scratch 같은 패턴은 각각 다른 공정 문제와 연결될 수 있기 때문에, 패턴을 자동으로 분류하면 엔지니어가 원인 분석에 집중할 수 있습니다.

하지만 실제 제조 현장에서는 분류 정확도만으로는 충분하지 않습니다. 클래스 간 데이터 불균형이 크고, 일부 불량 패턴은 드물게 나타나며, 모델이 확신하지 못하는 웨이퍼를 사람이 다시 확인해야 합니다. 그래서 이 프로젝트는 두 가지 질문에 답하는 것을 목표로 했습니다.

1. 정상 패턴과 불량 패턴, 그리고 불량 유형을 얼마나 정확하게 구분할 수 있는가?
2. 모델의 예측을 얼마나 믿을 수 있는지, 통계적으로 보장된 형태로 제시할 수 있는가?

## 접근 방법

### 1. CNN 기반 불량 패턴 분류

WM-811K 웨이퍼 맵을 입력으로 정상 및 불량 패턴을 구분하는 CNN 모델을 학습했습니다. 불량 유형 분류는 non-defect 클래스(None)를 제외한 8개 불량 클래스 설정에서 평가했습니다.

### 2. 클래스별 성능 분석

전체 정확도는 다수 클래스에 의해 높게 나올 수 있기 때문에, 클래스별 precision, recall, F1을 따로 확인했습니다. 특히 데이터가 적은 희소 불량 클래스의 성능을 중점적으로 점검했습니다.

### 3. Lot 단위 분리와 Conformal Prediction

같은 lot의 웨이퍼는 공정 조건을 공유하기 때문에, 웨이퍼 단위로 무작위 분할하면 calibration과 평가 사이에 정보가 새어 커버리지가 실제보다 좋게 보일 수 있습니다. 이를 막기 위해 calibration 세트와 evaluation 세트를 **lot 단위로 분리**했고(각 612 lots), 90% 목표 커버리지에서 conformal prediction을 적용해 예측 집합을 구성했습니다.

예측 집합의 크기가 1이면 모델이 확신하는 웨이퍼, 크기가 크면 엔지니어의 확인이 필요한 웨이퍼로 해석할 수 있어, 검사 우선순위를 정하는 데 활용할 수 있습니다.

## 결과

| 지표 | 값 |
|---|---|
| 테스트 웨이퍼 수 (8개 불량 클래스) | 3,648 |
| Accuracy | 92.0% |
| Macro-F1 | 0.886 |
| Scratch F1 (희소 불량) | 0.746 |
| Conformal 목표 커버리지 | 90% |
| Calibration / Evaluation lots | 612 / 612 |

## 배운 점

- 제조 데이터에서는 무작위 분할보다 **lot 같은 공정 단위의 분리**가 일반화 성능과 커버리지를 정직하게 평가하는 데 중요합니다.
- Macro-F1과 클래스별 F1을 함께 보면, 전체 정확도 뒤에 가려진 희소 불량 클래스의 약점을 확인할 수 있습니다.
- Conformal prediction은 모델 구조를 바꾸지 않고도 예측에 통계적 보장을 더할 수 있어, 사람이 개입해야 할 웨이퍼를 고르는 실무 흐름과 잘 맞습니다.
