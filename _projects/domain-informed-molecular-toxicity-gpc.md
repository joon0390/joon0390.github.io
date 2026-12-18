---
title: "도메인 지식을 반영한 합성 커널 가우시안 프로세스 분류기를 이용한 분자 독성 예측과 원리 기반 불확실성 정량화"
excerpt: "분자 구조 정보와 도메인 지식을 반영한 합성 커널로 독성 분류와 불확실성 추정을 수행한 연구."
date: 2026-05-21
collection: projects
layout: single
order: 6
period: "2025.10–2026.06"
header:
  teaser: /assets/img/projects/domain-informed-molecular-toxicity-gpc/arch.png
teaser_alt: "합성 커널 가우시안 프로세스 분류기 구조"
classes:
  - wide
tags:
  - Gaussian Process
  - Kernel Methods
  - Molecular Toxicity
  - Uncertainty Quantification
  - Bayesian ML
---
## 프로젝트 요약

- 개요: SMILES 기반 분자 구조와 화학 도메인 특징을 합성 커널로 결합해 독성 확률과 불확실성을 함께 예측한 연구
- 기간: 2025.10-2026.06
- 데이터: SMILES, Morgan fingerprint, RDKit descriptor, PCA 기반 연속 특징, 독성 라벨
- 기술 스택: RDKit, Gaussian Process Classifier, Tanimoto/RBF/Matern Kernel, Composite Kernel, Calibration Analysis
- 성과(성능): scaffold 분할 테스트 837개에서 `AUC 0.8878`, `F1 0.8022`, `Brier 0.1350`, 비교 모델 중 Accuracy·F1 최고

## 문제 정의

분자 독성 예측은 단순히 독성 여부를 맞히는 문제로 끝나지 않습니다. 실제 후보 물질 선별에서는 모델이 얼마나 확신하는지, 학습 데이터와 구조적으로 먼 분자에서 예측이 불안정한지, 화학적 직관과 어긋나는 판단이 있는지를 함께 봐야 합니다.

이 프로젝트는 블랙박스 분류기 하나로 독성 라벨을 맞히는 대신, 분자 구조 유사도와 도메인 기반 연속 특징을 커널 수준에서 결합했습니다. 이를 Gaussian Process Classifier에 연결해 독성 확률뿐 아니라 예측 불확실성까지 함께 제공하는 구조로 설계했습니다.

<figure class="project-figure project-figure--medium">
  <img src="/assets/img/projects/domain-informed-molecular-toxicity-gpc/arch.png" alt="도메인 지식 기반 분자 독성 예측 합성 커널 아키텍처">
  <figcaption>SMILES에서 Morgan fingerprint와 RDKit descriptor를 추출하고, 구조 유사도와 연속 특징 커널을 합성해 Gaussian Process Classifier에 입력하는 전체 구조입니다.</figcaption>
</figure>

## 데이터와 EDA

데이터는 분자의 SMILES 표현과 독성 라벨을 기본 단위로 두고, 구조 기반 이진 fingerprint와 연속 descriptor를 함께 사용했습니다. EDA에서는 독성/비독성 클래스 분포, Morgan fingerprint 기반 구조 유사도, RDKit descriptor의 스케일과 상관 구조, PCA 이후 연속 특징 공간에서의 분리 가능성을 중심으로 확인했습니다.

특히 독성 예측에서는 학습 데이터와 구조적으로 멀리 떨어진 분자에 대해 모델이 과도하게 확신하면 위험합니다. 따라서 모델 성능은 F1이나 AUC만으로 보지 않고, Brier score와 커널 조합별 calibration 흐름까지 같이 보도록 구성했습니다.

## 접근 방법

핵심 접근은 하나의 범용 커널에 의존하지 않고, 서로 다른 관점의 유사도를 합성하는 것입니다. Tanimoto kernel은 Morgan fingerprint 기반 구조 유사도를 반영하고, RBF/Matern kernel은 RDKit descriptor와 PCA 기반 연속 특징 공간의 거리 구조를 반영합니다.

1. SMILES에서 Morgan fingerprint를 추출해 분자 구조의 부분 구조 유사도를 표현합니다.
2. RDKit descriptor를 계산하고 PCA로 압축해 연속적인 물성 기반 특징 공간을 구성합니다.
3. Tanimoto, RBF, Matern kernel을 조합해 구조 유사도와 도메인 특징을 동시에 반영합니다.
4. 합성 커널을 Gaussian Process Classifier에 연결해 독성 확률과 posterior uncertainty를 함께 추정합니다.

<figure class="project-figure project-figure--medium">
  <img src="/assets/img/projects/domain-informed-molecular-toxicity-gpc/kernels.png" alt="분자 독성 예측 합성 커널 조합별 F1, Brier, AUC 비교">
  <figcaption>커널 조합별 F1과 Brier score 비교. 연구 중간 단계의 실험 결과라 최종 논문 값과 소수점 셋째 자리에서 차이가 있지만, Tanimoto + RBF + Matern 조합이 F1과 Brier 모두 가장 좋다는 결론은 같습니다.</figcaption>
</figure>

## 성과(성능)

scaffold 분할로 학습에 없던 뼈대의 분자만 모은 테스트 세트(837개)에서 평가했습니다.

| 모델 | AUC | Accuracy | F1 | Brier ↓ |
| --- | ---: | ---: | ---: | ---: |
| **합성 커널 GP (제안)** | 0.8878 | **0.8292** | **0.8022** | 0.1350 |
| GP (Tanimoto) | **0.8882** | 0.8184 | 0.7829 | 0.1413 |
| GP (RBF) | 0.8443 | 0.7766 | 0.7581 | 0.2142 |
| LDA | 0.8857 | 0.8053 | 0.7847 | **0.1348** |
| QDA | 0.8579 | 0.8065 | 0.7737 | 0.2208 |
| Naive Bayes | 0.8302 | 0.7790 | 0.7455 | 0.2062 |

- 제안한 합성 커널 GP는 `AUC 0.8878`, `F1 0.8022`, `Brier 0.1350`을 기록했고, Accuracy와 F1은 비교 모델 중 가장 높았습니다.
- AUC는 Tanimoto 단일 커널 GP(`0.8882`)가 근소하게 높았습니다. 순위를 매기는 데는 구조 정보만으로 충분했고, descriptor 커널은 결정 경계 근처의 분자를 가르는 데 기여해 F1을 `0.7829`에서 `0.8022`로 끌어올렸습니다.
- Brier는 LDA(`0.1348`)가 가장 낮았지만 제안 모델(`0.1350`)과 사실상 같은 수준입니다.
- 같은 T3DB 데이터를 쓴 MolToxPred(층화 5-fold, `AUC 0.8776`, `F1 0.7643`)보다, 더 엄격한 scaffold 분할에서도 AUC와 F1이 모두 높았습니다.
- 결정 임계값 0.488은 테스트 세트에서 F1이 최대가 되도록 정한 값이라, Accuracy와 F1은 그만큼 낙관적일 수 있습니다. AUC와 Brier는 임계값과 무관합니다.

## 느낀점

이 프로젝트를 하면서 가장 크게 느낀 점은, 분자 독성 예측에서는 모델의 종류보다 `분자를 어떤 관점에서 비슷하다고 볼 것인가`가 훨씬 중요하다는 점이었습니다. 처음에는 Gaussian Process Classifier라는 모델 자체에 더 관심이 갔지만, 실험을 진행할수록 성능 차이는 커널을 어떻게 설계하고 어떤 분자 표현을 결합하느냐에서 크게 갈렸습니다.

특히 Tanimoto kernel은 분자 fingerprint의 구조적 유사성을 잘 반영했지만, 그것만으로는 설명되지 않는 연속적인 물성 정보도 분명히 있었습니다. 그래서 RDKit descriptor와 PCA 기반 특징을 RBF, Matern kernel로 함께 다루는 방식이 필요했고, 이 조합이 단일 커널보다 더 나은 결과를 만들었습니다.

또 하나 배운 점은 독성 예측처럼 실제 의사결정과 연결될 수 있는 문제에서는 정확도만 높아도 충분하지 않다는 점입니다. 모델이 어떤 샘플에서 확신하는지, 어떤 샘플에서 불확실한지, 그리고 그 확률이 얼마나 잘 보정되어 있는지를 같이 봐야 했습니다. 이 과정에서 성능 지표와 calibration, 불확실성 해석을 함께 놓고 모델을 평가하는 습관이 중요하다는 것을 다시 느꼈습니다.

## 논문/자료

- 원문 PDF: [Domain-informed Molecular Toxicity GPC PDF 열기](/assets/papers/domain-informed-molecular-toxicity-gpc.pdf)
