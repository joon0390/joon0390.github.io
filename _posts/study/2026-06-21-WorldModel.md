---
layout: single  
title: "World Model이 뭐지?"  
date: 2026-06-21 
permalink: /world-model/  
categories:  
  - Deep Learning
  - Applied Topics
  - Statistics
tags:
  - World Model
  - Model-Based RL
  - State Space Model
  - Video Generation

toc: true  
toc_sticky: true  
comments: true
---
> 이 포스팅은 최근 많이 언급되는 World Model이 무엇인지, 어떤 갈래로 연구되고 있는지를
> 상태공간모형(state space model)의 관점에서 간단히 정리한 글입니다.

---

# 1. World Model이란?

사람은 컵을 밀기 전에 컵이 어떻게 움직일지 머릿속으로 그려볼 수 있습니다. 실제로 해보지 않고도 **"이렇게 하면 이렇게 되겠지"**를 예측하는 능력입니다. World Model은 이 능력을 모델로 만든 것입니다.

가장 간단하게 정의하면, World Model은 **현재 상태와 행동이 주어졌을 때 다음 상태를 예측하는 모델**입니다.

$$
p_\theta(s_{t+1} \mid s_t, a_t)
$$

- $s_t$: 시점 $t$의 환경 상태
- $a_t$: 에이전트가 취한 행동
- $s_{t+1}$: 그 결과로 바뀐 다음 상태

이런 모델이 있으면 실제 환경과 상호작용하지 않고도 **머릿속에서(in imagination) 시뮬레이션**할 수 있습니다. 그래서 World Model은 다음과 같은 곳에 쓰입니다.

- **계획(planning)**: 여러 행동 시퀀스를 시뮬레이션해보고 가장 좋은 것을 고르기
- **정책 학습**: 실제 환경 대신 모델 안에서 강화학습하기 (실제 상호작용 비용 절감)
- **데이터 생성**: 로봇, 자율주행처럼 실제 데이터 수집이 비싼 분야의 학습 데이터 만들기
- **평가**: 정책을 실제로 배포하기 전에 시뮬레이션으로 검증하기

---

# 2. 통계학 관점: 행동이 있는 상태공간모형

## 2.1 관측은 상태의 일부일 뿐이다

현실에서 에이전트는 상태 $s_t$를 직접 보지 못하고, 카메라 이미지 같은 **관측 $o_t$**만 봅니다. 그래서 World Model은 보통 다음과 같은 구조를 가집니다.

<figure style="text-align:center; margin: 1.8rem 0;">
  <img src="{{ '/assets/img/world-model/01_state_space_world_model.png' | relative_url }}"
       alt="World model as a state space model"
       style="width:86%; max-width:900px; display:block; margin: 0 auto;">

<figcaption style="font-size:0.9rem; color:#666; margin-top:0.4rem;">World model의 그래프 구조. 잠재 상태 $s_t$가 행동 $a_t$에 따라 전이되고, 각 시점에서 관측 $o_t$와 보상 $r_t$를 생성합니다.</figcaption>
</figure>

$$
\begin{aligned}
\text{전이 (transition)}: &\quad s_t \sim p_\theta(s_t \mid s_{t-1}, a_{t-1}) \\
\text{관측 (observation)}: &\quad o_t \sim p_\theta(o_t \mid s_t) \\
\text{보상 (reward)}: &\quad r_t \sim p_\theta(r_t \mid s_t)
\end{aligned}
$$

이 구조는 [이전 글에서 다룬 상태공간모형(State Space Model)](/filtering/)과 같습니다. 차이는 전이에 **행동 $a_t$가 들어간다**는 점 하나입니다. 강화학습에서는 이것을 부분관측 마르코프 결정과정(POMDP)이라고 부릅니다.

## 2.2 학습 = 필터링 + 변분추론

그러면 World Model을 학습하는 문제도 통계학 언어로 쓸 수 있습니다.

- 지금까지의 관측과 행동으로 현재 잠재 상태를 추정하는 것: $p(s_t \mid o_{1:t}, a_{1:t-1})$ → **필터링**
- 전이, 관측 모형의 파라미터 $\theta$를 학습하는 것 → **잠재변수 모형의 최대우도**

선형-Gaussian이면 칼만 필터로 정확히 풀 수 있고, 비선형이면 [파티클 필터](/particle-filter/) 같은 근사가 필요합니다. 딥러닝 기반 World Model은 보통 필터링 분포를 신경망 encoder $q_\phi(s_t \mid s_{t-1}, a_{t-1}, o_t)$로 근사하고, **ELBO를 최대화**해서 학습합니다. 즉 시간 축으로 펼쳐진 VAE(sequential VAE)이고, [변분추론](/variational-inference/)이 그대로 쓰입니다.

> 이름은 새롭지만, World Model의 뼈대는 "행동이 들어간 비선형 상태공간모형을 변분추론으로 학습하는 것"이라고 이해할 수 있습니다.

---

# 3. 짧은 역사

## 3.1 Dyna (Sutton, 1991)

모델을 배워서 상상 속 경험을 만들고, 그것으로 정책을 학습한다는 아이디어 자체는 오래되었습니다. Dyna는 실제 경험으로 환경 모델을 학습하고, 그 모델에서 생성한 가상 경험을 함께 사용해 가치 함수를 갱신하는 구조를 제안했습니다.

## 3.2 World Models (Ha & Schmidhuber, 2018)

"World Model"이라는 이름을 널리 알린 논문입니다. 세 부분으로 나뉩니다.

- **V (Vision)**: VAE로 화면 이미지를 작은 잠재벡터 $z_t$로 압축
- **M (Memory)**: MDN-RNN으로 다음 잠재벡터의 분포 $p(z_{t+1} \mid z_t, a_t, h_t)$를 예측
- **C (Controller)**: $z_t$와 $h_t$를 받아 행동을 내는 아주 작은 선형 정책

인상적인 실험은 VizDoom에서 **정책을 World Model이 만든 "꿈" 속에서만 학습한 뒤 실제 환경에 옮긴** 것입니다. 이때 정책이 모델의 허점을 악용하지 못하도록, 꿈의 불확실성(temperature)을 일부러 높여 더 어렵게 만들었다는 점도 흥미롭습니다. 이 문제는 6절에서 다시 다룹니다.

---

# 4. 세 가지 갈래

최근의 World Model 연구는 **무엇을 예측하는지**, **무엇에 쓰는지**에 따라 대략 세 갈래로 나눌 수 있습니다.

## 4.1 강화학습을 위한 잠재 동역학 모델

목적은 **좋은 행동을 찾는 것**입니다. 예측이 사람 눈에 그럴듯할 필요는 없고, 의사결정에 필요한 정보만 담으면 됩니다.

- **PlaNet**(Hafner et al., 2019): 결정적 경로와 확률적 경로를 함께 가진 순환 상태공간모형(RSSM)을 제안하고, 잠재 공간에서 계획을 세웠습니다.
- **Dreamer** 시리즈(Hafner et al., 2020; 2021; 2025): 같은 RSSM 위에서 **상상한 궤적으로 actor-critic을 학습**합니다. DreamerV3는 하나의 하이퍼파라미터 설정으로 다양한 도메인을 다루었고, 사람 데이터 없이 Minecraft에서 다이아몬드를 수집한 첫 알고리즘으로 소개되었습니다.
- **MuZero**(Schrittwieser et al., 2020): 관측을 복원하지 않고 **보상, 가치, 정책만 예측**하는 잠재 모델을 학습해 트리 탐색에 사용했습니다. 바둑, 체스, 쇼기, Atari를 하나의 알고리즘으로 다루었습니다. "세상을 다 재현할 필요 없이, 결정에 필요한 것만 예측하면 된다"는 관점입니다.

## 4.2 표현 공간에서 예측하는 모델 (JEPA)

LeCun(2022)은 픽셀 단위로 미래를 생성하는 것은 낭비라고 주장하며, **표현(embedding) 공간에서 미래를 예측**하는 JEPA(Joint-Embedding Predictive Architecture)를 제안했습니다. 나뭇잎이 정확히 어떻게 흔들릴지는 예측할 수 없고 예측할 필요도 없으니, 예측 가능한 추상적인 정보만 예측하자는 것입니다.

- **V-JEPA**(Bardes et al., 2024): 비디오의 가려진 부분의 표현을 예측하는 방식으로 자기지도학습을 합니다.
- **V-JEPA 2**(Assran et al., 2025): 100만 시간 이상의 인터넷 영상으로 사전학습한 뒤, 소량의 라벨 없는 로봇 영상으로 **행동 조건부(action-conditioned)** 예측 모델을 추가 학습했습니다. 이 모델로 표현 공간에서 계획을 세워, 새 환경의 로봇 팔이 물체를 집어 옮기는 과제를 별도 보상 학습 없이 수행했습니다.

## 4.3 생성형 비디오 World Model

세 번째 갈래는 **영상을 직접 생성**하는 모델입니다. 최근 가장 눈에 띄는 흐름이고, 대부분 [diffusion model](/diffusion-bayesian/)이나 Transformer 기반 생성 모델 위에 만들어집니다.

- **Sora**(OpenAI, 2024): 대규모 비디오 생성 모델을 "세상의 시뮬레이터"로 볼 수 있다는 관점을 기술 보고서로 제시했습니다.
- **Genie**(Bruce et al., 2024): **행동 라벨이 없는** 인터넷 게임 영상으로부터, 프레임 사이의 변화를 설명하는 잠재 행동(latent action)을 스스로 학습했습니다. 그 결과 이미지 한 장으로부터 사용자가 조작할 수 있는 2D 환경을 만들어냅니다. 이후 Genie 3(2025)는 실시간으로 상호작용 가능한 3D 환경을 몇 분 동안 일관되게 생성하는 수준까지 발전했습니다.
- **GameNGen**(Valevski et al., 2024), **DIAMOND**(Alonso et al., 2024): diffusion model로 게임 화면을 다음 프레임 단위로 생성합니다. GameNGen은 DOOM을 실시간으로 시뮬레이션했고, DIAMOND는 diffusion World Model 안에서 Atari 에이전트를 학습했습니다.
- **GAIA-1**(Hu et al., 2023), **Cosmos**(NVIDIA, 2025): 자율주행, 로봇 같은 물리 세계(physical AI)를 위한 대규모 World Model입니다. Cosmos는 사전학습된 모델을 공개하고 각 응용에 맞게 미세조정하는 "World Foundation Model" 형태를 제안했습니다.

## 4.4 정리

| 갈래             | 예측 대상             | 주된 용도                              | 대표 예                       |
| ---------------- | --------------------- | -------------------------------------- | ----------------------------- |
| 잠재 동역학 + RL | 잠재 상태, 보상, 가치 | 정책 학습, 계획                        | PlaNet, Dreamer, MuZero       |
| 표현 공간 예측   | 미래의 embedding      | 표현 학습, 계획                        | V-JEPA, V-JEPA 2              |
| 생성형 비디오    | 미래의 픽셀(영상)     | 시뮬레이션, 데이터 생성, 상호작용 환경 | Sora, Genie, GameNGen, Cosmos |

갈래를 나누는 가장 큰 질문은 **"픽셀까지 다 예측해야 하는가?"**입니다. 4.1과 4.2는 "결정에 필요한 것만 예측하면 된다"는 쪽이고, 4.3은 "다 예측할 수 있다면 범용 시뮬레이터가 된다"는 쪽입니다.

---

# 5. 한 걸음 예측은 쉬운데, 왜 어려운가?

## 5.1 오차의 누적 (Compounding Error)

World Model은 보통 **한 step 예측 오차**를 줄이도록 학습합니다. 그런데 계획이나 정책 학습에서는 모델의 예측을 다시 입력으로 넣어 **여러 step을 연달아(rollout)** 예측합니다. 이때 작은 오차가 다음 예측의 입력이 되면서 누적됩니다.

<figure style="text-align:center; margin: 1.8rem 0;">
  <img src="{{ '/assets/img/world-model/02_compounding_error.png' | relative_url }}"
       alt="Compounding error in world model rollouts"
       style="width:96%; max-width:1050px; display:block; margin: 0 auto;">

<figcaption style="font-size:0.9rem; color:#666; margin-top:0.4rem;">진자 운동에서 파라미터가 조금씩 틀린 모델 5개의 rollout. 한 step 오차는 작게 유지되지만, 여러 step 오차는 시간에 따라 천 배 가까이 커집니다.</figcaption>
</figure>

위 예시에서 각 모델은 중력과 마찰 계수를 조금씩 틀리게 알고 있습니다. 한 step 예측 오차는 내내 작지만, 예측을 이어 붙이면 궤적이 점점 벌어집니다. 통계학에서 AR 모형의 다단계 예측 구간이 시차가 늘수록 넓어지는 것과 같은 현상입니다.

## 5.2 모델의 허점을 악용하는 정책

더 까다로운 문제는 **정책이 모델의 오류를 찾아서 악용**한다는 것입니다. 정책은 모델 안에서 보상을 최대화하도록 학습되는데, 모델이 틀리게 예측해서 보상이 높게 나오는 영역이 있다면 정책은 그곳으로 갑니다. 실제 환경에서는 당연히 실패합니다.

이를 막기 위한 대표적인 방법은 **모델의 불확실성을 함께 다루는 것**입니다.

- **앙상블**: 여러 모델을 학습해 예측이 서로 다른 영역(= 데이터가 부족한 영역)을 피하거나 불확실성을 반영합니다(PETS; Chua et al., 2018). 위 그림의 5개 모델이 벌어지는 정도가 바로 이 불확실성입니다.
- **짧은 rollout**: 모델을 너무 멀리까지 믿지 않고, 실제 데이터에서 출발해 짧게만 상상합니다(MBPO; Janner et al., 2019).
- **불확실성 주입**: Ha & Schmidhuber가 꿈의 temperature를 높였던 것도 같은 맥락입니다.

결국 데이터가 부족한 곳에서 모델이 얼마나 모르는지(epistemic uncertainty)를 아는 것이 중요하다는, 베이지안 통계에서 익숙한 이야기로 돌아옵니다.

## 5.3 그럴듯함 ≠ 물리적으로 옳음

생성형 비디오 World Model에는 또 다른 질문이 있습니다. **보기에 그럴듯한 영상이 물리적으로도 옳은가?** Motamed et al.(2025)은 물체의 낙하, 충돌, 유체 같은 물리 현상의 다음 장면을 예측하는 벤치마크(Physics-IQ)로 여러 비디오 생성 모델을 평가했고, 물리적 이해 수준이 아직 낮으며 **시각적 사실감과 물리적 정확성이 별개**라는 결과를 보고했습니다.

이는 평가의 문제이기도 합니다. 생성 품질 지표(얼마나 진짜 같은가)만으로는 World Model로서의 가치(얼마나 정확히 예측하고, 그것으로 좋은 결정을 내릴 수 있는가)를 알 수 없습니다.

---

# 6. 정리

## 1. World Model은 새로운 이름의 상태공간모형입니다

잠재 상태, 전이, 관측이라는 구조는 칼만 필터 시절부터 있던 것이고, 학습은 필터링과 변분추론입니다. 달라진 것은 전이와 관측을 표현하는 함수가 대규모 신경망이 되었고, 데이터가 인터넷 규모의 영상이 되었다는 점입니다.

## 2. 핵심 쟁점은 "무엇을 예측할 것인가"입니다

픽셀을 다 예측하는 생성형 모델과, 결정에 필요한 것만 예측하는 잠재/표현 모델 사이의 선택이 이 분야의 가장 큰 축이라고 느꼈습니다. 통계적으로는 충분통계량(sufficient statistic)을 무엇으로 볼 것인가의 문제와 닮아 있습니다.

## 3. 모델을 얼마나 믿을지가 성능을 결정합니다

한 step 예측이 정확해도 rollout은 틀릴 수 있고, 정책은 그 틈을 파고듭니다. 그래서 World Model에서도 결국 불확실성 추정이 중요하다는 점이 흥미로웠습니다.

---

# 7. 마무리

World Model은 강화학습의 모델 기반 방법론에서 출발해, 지금은 비디오 생성, 로보틱스, 자율주행을 잇는 큰 연구 흐름이 되었습니다. 이 글에서는 깊이 들어가기보다 전체 지형을 정리하는 데 집중했습니다.

통계학을 공부하는 입장에서는, 이 분야가 상태공간모형, 필터링, 변분추론, 불확실성 추정 같은 익숙한 도구 위에 서 있다는 점이 반가웠습니다. 다음에는 Dreamer의 RSSM이나 V-JEPA 2처럼 구체적인 모델 하나를 골라 자세히 정리해보려고 합니다.

---

# References

- Sutton, R. S. (1991). Dyna, an Integrated Architecture for Learning, Planning, and Reacting. *ACM SIGART Bulletin*, 2(4), 160–163.
- Ha, D., & Schmidhuber, J. (2018). [World Models](https://arxiv.org/abs/1803.10122). *arXiv* (NeurIPS 2018: Recurrent World Models Facilitate Policy Evolution).
- Hafner, D. et al. (2019). [Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551). *ICML*.
- Hafner, D., Lillicrap, T., Ba, J., & Norouzi, M. (2020). [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603). *ICLR*.
- Hafner, D., Lillicrap, T., Norouzi, M., & Ba, J. (2021). [Mastering Atari with Discrete World Models](https://arxiv.org/abs/2010.02193). *ICLR*.
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2025). [Mastering Diverse Control Tasks through World Models](https://arxiv.org/abs/2301.04104). *Nature*.
- Schrittwieser, J. et al. (2020). [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265). *Nature*.
- LeCun, Y. (2022). [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf). *OpenReview*.
- Bardes, A. et al. (2024). [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471). *arXiv*.
- Assran, M. et al. (2025). [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985). *arXiv*.
- Brooks, T. et al. (2024). [Video Generation Models as World Simulators](https://openai.com/index/video-generation-models-as-world-simulators/). *OpenAI Technical Report*.
- Bruce, J. et al. (2024). [Genie: Generative Interactive Environments](https://arxiv.org/abs/2402.15391). *ICML*.
- Valevski, D., Leviathan, Y., Arar, M., & Fruchter, S. (2024). [Diffusion Models Are Real-Time Game Engines](https://arxiv.org/abs/2408.14837). *arXiv*.
- Alonso, E. et al. (2024). [Diffusion for World Modeling: Visual Details Matter in Atari](https://arxiv.org/abs/2405.12399). *NeurIPS*.
- Hu, A. et al. (2023). [GAIA-1: A Generative World Model for Autonomous Driving](https://arxiv.org/abs/2309.17080). *arXiv*.
- NVIDIA (2025). [Cosmos World Foundation Model Platform for Physical AI](https://arxiv.org/abs/2501.03575). *arXiv*.
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://arxiv.org/abs/1805.12114). *NeurIPS*.
- Janner, M., Fu, J., Zhang, M., & Levine, S. (2019). [When to Trust Your Model: Model-Based Policy Optimization](https://arxiv.org/abs/1906.08253). *NeurIPS*.
- Motamed, S. et al. (2025). [Do Generative Video Models Understand Physical Principles?](https://arxiv.org/abs/2501.09038). *arXiv*.
