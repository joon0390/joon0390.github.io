---
layout: single  
title: "Diffusion Model from Bayesian View"  
date: 2026-06-07 
permalink: /diffusion-bayesian/  
categories:  
  - Deep Learning
  - Bayesian
  - Statistics
tags:
  - Diffusion Model
  - Generative Model
  - Empirical Bayes
  - Tweedie's Formula

toc: true  
toc_sticky: true  
comments: true
---
> 이 포스팅은 Diffusion model을 베이지안 통계의 언어(잠재변수 모형, 켤레 사후분포, 경험적 베이즈, 베이즈 정리)로
> 다시 읽어보며 정리한 글입니다.

---

# 1. Introduction

[이전 글(DiT)](/dit/)에서는 diffusion model의 구조와 학습 방식을 정리했습니다. 정리하면서 계속 들었던 생각은, diffusion model이 **딥러닝 모델처럼 보이지만 그 안의 계산은 거의 다 베이지안 통계의 계산**이라는 것이었습니다.

- forward process는 정해진 **잠재변수 모형**이고
- 학습 목적함수는 **ELBO**이며
- 한 step 뒤로 가는 분포는 **켤레(conjugate) 사후분포**이고
- noise를 예측하는 신경망은 사실 **사후평균(posterior mean)**을 추정하고 있고
- 조건부 생성(guidance)은 **베이즈 정리**를 score에 적용한 것입니다

이 글에서는 이 다섯 가지를 차례로 연결해 보겠습니다. 표기는 DDPM(Ho et al., 2020)을 따릅니다.

$$
\alpha_t = 1-\beta_t, \qquad \bar\alpha_t = \prod_{s=1}^{t}\alpha_s
$$

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big(\sqrt{\alpha_t}\,x_{t-1},\; \beta_t I\big), \qquad
q(x_t \mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t}\,x_0,\; (1-\bar\alpha_t) I\big)
$$

---

# 2. 잠재변수 모형과 ELBO

## 2.1 계층적 잠재변수 모형

Diffusion model의 생성 모형은 다음과 같은 **계층적 잠재변수 모형**입니다.

$$
p_\theta(x_{0:T}) = p(x_T)\prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t), \qquad p(x_T) = \mathcal{N}(0, I)
$$

관측 데이터는 $x_0$ 하나이고, $x_1, \dots, x_T$는 모두 잠재변수입니다. 우리가 원하는 것은 주변 likelihood $p_\theta(x_0)$를 최대화하는 것인데, 잠재변수를 적분하기 어렵기 때문에 [변분추론](/variational-inference/)에서처럼 하한(ELBO)을 최대화합니다.

$$
\log p_\theta(x_0) \ge \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\right]
$$

## 2.2 VAE와의 차이: 변분분포가 고정되어 있다

VAE와 비교하면 diffusion model의 특징이 분명해집니다.

|                    | VAE                         | Diffusion model                        |
| ------------------ | --------------------------- | -------------------------------------- |
| 변분분포 (encoder) | 학습함 $q_\phi(z \mid x)$ | **고정** $q(x_{1:T} \mid x_0)$ |
| 잠재변수 차원      | 보통 데이터보다 작음        | 데이터와 같음                          |
| 잠재변수 층 수     | 보통 1개                    | $T$개 (수백~수천)                    |
| 학습하는 것        | encoder와 decoder           | decoder(역방향)만                      |

변분추론에서 가장 어려운 부분은 좋은 변분분포를 찾는 것인데, diffusion model은 이 부분을 **"Gaussian noise를 조금씩 더한다"는 단순한 분포로 고정**해 버립니다. 그 대신 그 분포를 거꾸로 되돌리는 역방향 모형만 학습합니다.

## 2.3 ELBO의 분해

ELBO를 정리하면 다음과 같이 step별 KL divergence의 합으로 분해됩니다(Ho et al., 2020).

$$
-\text{ELBO} = \underbrace{D_{KL}\big(q(x_T \mid x_0)\,\|\,p(x_T)\big)}_{L_T}
+ \sum_{t=2}^{T} \underbrace{\mathbb{E}_q\, D_{KL}\big(q(x_{t-1} \mid x_t, x_0)\,\|\,p_\theta(x_{t-1} \mid x_t)\big)}_{L_{t-1}}
\;\underbrace{-\;\mathbb{E}_q \log p_\theta(x_0 \mid x_1)}_{L_0}
$$

$L_T$는 학습할 파라미터가 없고, $L_0$는 마지막 복원 항입니다. 학습의 핵심은 가운데 $L_{t-1}$입니다. 여기에 등장하는 $q(x_{t-1} \mid x_t, x_0)$가 다음 절의 주인공입니다.

---

# 3. 한 step 뒤로: 켤레 사후분포

$q(x_{t-1} \mid x_t, x_0)$는 "원본 $x_0$와 현재 상태 $x_t$를 알 때, 한 step 전의 상태는 어떤 분포인가"입니다. 이것은 정확히 **Gaussian-Gaussian 켤레 갱신**입니다.

- **사전분포** 역할: $q(x_{t-1} \mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_{t-1}}\,x_0,\; (1-\bar\alpha_{t-1}) I\big)$
- **likelihood** 역할: $q(x_t \mid x_{t-1}) = \mathcal{N}\big(\sqrt{\alpha_t}\,x_{t-1},\; \beta_t I\big)$

Gaussian 켤레 갱신에서는 **정밀도(precision, 분산의 역수)가 더해집니다.**

$$
\frac{1}{\tilde\beta_t} = \frac{1}{1-\bar\alpha_{t-1}} + \frac{\alpha_t}{\beta_t} = \frac{1-\bar\alpha_t}{(1-\bar\alpha_{t-1})\,\beta_t}
$$

(마지막 등호는 $\beta_t + \alpha_t(1-\bar\alpha_{t-1}) = 1-\bar\alpha_t$를 이용했습니다.) 사후평균은 두 정보원의 정밀도 가중평균입니다.

$$
\tilde\mu_t(x_t, x_0) = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t,
\qquad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t
$$

DDPM 논문에 나오는 이 식은 외워야 할 공식이 아니라, **정규분포 평균의 사후분포를 구하는 학부 베이즈 통계 계산**과 같은 것입니다.

---

# 4. 역방향 모형: $x_0$를 모르니 추정해서 넣는다

## 4.1 문제

생성할 때는 $x_0$를 모릅니다. 그래서 역방향 모형 $p_\theta(x_{t-1} \mid x_t)$는 $x_0$ 자리에 **추정값을 넣은** 같은 형태의 Gaussian으로 둡니다.

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big(\tilde\mu_t(x_t, \hat x_\theta(x_t, t)),\; \sigma_t^2 I\big)
$$

신경망이 noise $\epsilon$을 예측하도록 만들었다면, $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$에서 거꾸로

$$
\hat x_\theta(x_t, t) = \frac{x_t - \sqrt{1-\bar\alpha_t}\;\epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}
$$

로 $x_0$의 추정값을 얻습니다.

## 4.2 ELBO는 가중 회귀 문제가 된다

두 Gaussian의 분산이 고정되어 있으면 KL divergence는 평균 차이의 제곱에 비례합니다. 그리고 $\tilde\mu_t$는 $x_0$에 대해 **선형**이므로,

$$
L_{t-1} = \frac{1}{2\sigma_t^2}\,\big\|\tilde\mu_t(x_t, x_0) - \tilde\mu_t(x_t, \hat x_\theta)\big\|^2 + C
= \frac{c_t^2}{2\sigma_t^2}\,\big\|x_0 - \hat x_\theta(x_t, t)\big\|^2 + C,
\qquad c_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}
$$

가 됩니다. 즉, ELBO 최대화는 **노이즈 수준별로 가중치가 다른 회귀 문제(제곱오차)들의 합**입니다. Ho et al.(2020)이 쓴 $\lVert \epsilon - \epsilon_\theta \rVert^2$ 손실은 이 가중치를 떼어낸 버전입니다.

참고로 Kingma et al.(2021)은 연속시간 극한에서 ELBO가 노이즈 스케줄의 **양 끝 SNR 값에만 의존하고 중간 모양에는 의존하지 않는다**는 것을 보였습니다. 스케줄을 바꾸는 것은 목적함수 자체보다는 추정의 분산(학습 효율)에 영향을 준다는 뜻입니다.

---

# 5. 신경망은 사후평균을 배운다: Tweedie 공식

## 5.1 제곱오차의 최소화 = 조건부 기댓값

통계학의 기본 결과 하나를 떠올려 보겠습니다. 제곱오차를 최소화하는 함수는 조건부 기댓값입니다.

$$
\arg\min_g\; \mathbb{E}\,\|x_0 - g(x_t)\|^2 = \mathbb{E}[x_0 \mid x_t]
$$

따라서 4.2의 회귀 문제를 충분히 잘 풀면, 신경망은

$$
\hat x_\theta(x_t, t) \approx \mathbb{E}[x_0 \mid x_t], \qquad \epsilon_\theta(x_t, t) \approx \mathbb{E}[\epsilon \mid x_t]
$$

즉 **노이즈 섞인 관측 $x_t$가 주어졌을 때 원본의 사후평균**을 배우게 됩니다. denoiser는 사후평균 추정량입니다.

## 5.2 Tweedie 공식

이 사후평균은 놀랍게도 사전분포 $p(x_0)$를 몰라도, **관측의 주변분포 $p_t(x_t)$만으로** 쓸 수 있습니다. 이것이 Tweedie 공식입니다(Robbins, 1956; Efron, 2011).

$$
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + (1-\bar\alpha_t)\,\nabla_{x_t}\log p_t(x_t)}{\sqrt{\bar\alpha_t}}
$$

유도는 짧습니다. $a = \sqrt{\bar\alpha_t}$, $s^2 = 1-\bar\alpha_t$라 두면 $p_t(x_t) = \int \mathcal{N}(x_t;\, a x_0,\, s^2 I)\,p(x_0)\,dx_0$이고, 적분 안의 정규밀도를 $x_t$로 미분하면 $-(x_t - a x_0)/s^2$가 곱해집니다. 따라서

$$
\nabla_{x_t}\log p_t(x_t) = \frac{a\,\mathbb{E}[x_0 \mid x_t] - x_t}{s^2}
$$

이고, 이를 정리하면 위 식이 됩니다. 같은 식을 noise로 쓰면

$$
\nabla_{x_t}\log p_t(x_t) = -\frac{\mathbb{E}[\epsilon \mid x_t]}{\sqrt{1-\bar\alpha_t}} \approx -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1-\bar\alpha_t}}
$$

입니다. **noise를 예측하는 신경망은 곧 score(로그밀도의 gradient)를 추정하는 신경망**입니다. 이 연결은 denoising score matching(Vincent, 2011)과 score 기반 SDE 관점(Song et al., 2021)의 출발점이기도 합니다.

## 5.3 경험적 베이즈(Empirical Bayes)

이 구조는 정확히 **경험적 베이즈**입니다. Robbins가 제안한 경험적 베이즈는, 사전분포를 직접 지정하지 않고 데이터의 주변분포에서 추정해 사후평균을 계산합니다. Diffusion model은 이것을 고차원에서, 모든 노이즈 수준에 대해 동시에 하는 셈입니다.

아래 그림은 두 봉우리를 가진 1차원 데이터 분포에서 계산한 예시입니다.

<figure style="text-align:center; margin: 1.8rem 0;">
  <img src="{{ '/assets/img/diffusion-bayes/01_tweedie_shrinkage.png' | relative_url }}"
       alt="Tweedie posterior mean shrinkage"
       style="width:96%; max-width:1050px; display:block; margin: 0 auto;">

<figcaption style="font-size:0.9rem; color:#666; margin-top:0.4rem;">왼쪽: 노이즈 수준별 주변분포. 오른쪽: Tweedie 공식으로 계산한 사후평균. 노이즈가 클수록 사후평균은 데이터의 고밀도 영역(±2) 쪽으로 강하게 끌려갑니다.</figcaption>
</figure>

노이즈가 작을 때($\bar\alpha_t = 0.99$)는 사후평균이 거의 $x_t$ 그대로이지만, 노이즈가 커질수록 사후평균은 **데이터가 많은 곳(±2)으로 수축(shrinkage)**됩니다. 제임스-스타인 추정량이나 계층 모형에서 보던 shrinkage가 denoising의 본질이라는 것을 보여줍니다.

---

# 6. 추정값을 넣으면 잃는 것: 사후분산

앞에서 역방향 모형은 $x_0$ 자리에 사후평균을 **plug-in**했습니다. 그렇다면 진짜 역방향 분포 $q(x_{t-1} \mid x_t)$와는 무엇이 다를까요?

$$
q(x_{t-1} \mid x_t) = \int q(x_{t-1} \mid x_t, x_0)\; q(x_0 \mid x_t)\, dx_0
$$

- **평균**: $\tilde\mu_t$가 $x_0$에 대해 선형이므로, 평균은 정확히 $\tilde\mu_t(x_t, \mathbb{E}[x_0 \mid x_t])$입니다. plug-in이 평균에서는 손해가 없습니다.
- **분산**: 전분산 법칙(law of total variance)에 의해

$$
\text{Cov}(x_{t-1} \mid x_t) = \tilde\beta_t I + c_t^2\,\text{Cov}(x_0 \mid x_t)
$$

입니다. 두 번째 항, 즉 **$x_0$에 대한 사후 불확실성**이 plug-in에서는 빠져 있습니다.

이는 통계학에서 익숙한 이야기입니다. 파라미터 추정값을 그대로 넣은 plug-in 예측분포는 추정의 불확실성을 무시하기 때문에 실제보다 좁아지고, 사후예측분포는 그것까지 반영합니다. DDPM은 $\sigma_t^2$를 $\beta_t$ 또는 $\tilde\beta_t$로 고정했지만, 이후 연구들은 이 분산을 학습하거나(Nichol & Dhariwal, 2021) score로부터 최적값을 닫힌 형태로 계산해(Bao et al., 2022) 적은 step에서의 샘플 품질과 likelihood를 개선했습니다.

---

# 7. 조건부 생성은 베이즈 정리다: Guidance

## 7.1 Classifier Guidance

조건 $y$(예: 클래스 라벨)가 주어졌을 때 $p(x \mid y)$에서 샘플링하고 싶다고 하겠습니다. 베이즈 정리를 로그 밀도의 gradient로 쓰면 정규화 상수가 사라집니다.

$$
\nabla_{x_t}\log p_t(x_t \mid y) = \underbrace{\nabla_{x_t}\log p_t(x_t)}_{\text{prior score}} + \underbrace{\nabla_{x_t}\log p_t(y \mid x_t)}_{\text{likelihood gradient}}
$$

**사후분포의 score = 사전분포의 score + likelihood의 gradient.** Dhariwal & Nichol(2021)은 노이즈 섞인 $x_t$에서 학습한 분류기로 두 번째 항을 계산했고, 여기에 가중치 $s$를 곱했습니다. 이는 $p(x)\,p(y \mid x)^{s}$, 즉 **likelihood를 $s$제곱한 분포**를 겨냥하는 것입니다.

## 7.2 Classifier-Free Guidance (CFG)

Ho & Salimans(2022)는 별도 분류기 없이, 조건부 모델과 무조건부 모델을 하나의 신경망으로 함께 학습한 뒤 다음처럼 섞습니다.

$$
\tilde\epsilon = (1+w)\,\epsilon_\theta(x_t, y) - w\,\epsilon_\theta(x_t)
$$

이를 score로 바꿔 정리하면

$$
\tilde s = \nabla\log p_t(x_t) + (1+w)\,\nabla\log p_t(y \mid x_t)
$$

가 됩니다. 결국 CFG도 **likelihood를 $\gamma = 1+w$ 제곱한 tempered posterior** $p(x)\,p(y \mid x)^{\gamma}$를 겨냥합니다. (구현에 따라 $\tilde\epsilon = \epsilon_u + s(\epsilon_c - \epsilon_u)$로 쓰기도 하는데, 이때는 $\gamma = s$입니다.)

<figure style="text-align:center; margin: 1.8rem 0;">
  <img src="{{ '/assets/img/diffusion-bayes/02_guidance_tempered.png' | relative_url }}"
       alt="Guidance as tempered posterior"
       style="width:82%; max-width:860px; display:block; margin: 0 auto;">

<figcaption style="font-size:0.9rem; color:#666; margin-top:0.4rem;">$\gamma$를 키울수록 분포는 likelihood가 높은 쪽 봉우리로 몰리고 나머지 봉우리는 사라집니다. 조건에 더 충실해지는 대신 다양성을 잃습니다.</figcaption>
</figure>

$\gamma = 1$이면 정확한 사후분포입니다. 실제로는 $\gamma > 1$(guidance scale을 크게)을 써야 이미지가 조건에 잘 맞고 선명해지는데, 이는 **사후분포를 일부러 날카롭게 만드는 것**입니다. 그 대가로 그림처럼 다양성이 줄어듭니다. likelihood에 거듭제곱을 거는 것은 [Gibbs posterior](/gibbs-posteriors/)나 power posterior에서 보던 tempering과 같은 아이디어입니다.

## 7.3 하나의 주의점

엄밀히 말하면, 각 노이즈 수준 $t$에서 score를 tempering하는 것과, 최종 분포 $p(x_0)\,p(y \mid x_0)^{\gamma}$에서 샘플링하는 것은 **같지 않습니다.** tempering한 분포에 노이즈를 더한 것과, 노이즈를 더한 분포를 tempering한 것이 다르기 때문입니다. Bradley & Nakkiran(2024)은 CFG가 실제로 tempered 분포에서 샘플링하지 않는다는 점을 보이고, 이를 predictor-corrector 관점으로 다시 해석했습니다. 그래서 "CFG = tempered posterior"는 정확한 등식이라기보다 **직관을 주는 근사**로 이해하는 것이 맞습니다.

---

# 8. Diffusion prior로 역문제 풀기

베이지안 관점의 장점은 학습된 diffusion model을 **사전분포로 재사용**할 수 있다는 것입니다. 흐린 사진 복원, 초해상화, 의료영상 재구성처럼 $y = A x_0 + n$ 형태의 관측에서 $x_0$를 복원하는 역문제(inverse problem)를 생각해 보겠습니다.

$$
p(x_0 \mid y) \propto p(y \mid x_0)\; p_{\text{diffusion}}(x_0)
$$

7절과 같은 원리로, 샘플링 중 score에 likelihood gradient $\nabla\log p_t(y \mid x_t)$를 더하면 됩니다. 문제는 $p_t(y \mid x_t)$가 $x_0$에 대한 적분이라 계산하기 어렵다는 것입니다. Diffusion Posterior Sampling(DPS; Chung et al., 2023)은 여기서도 **Tweedie 사후평균을 plug-in**합니다.

$$
p_t(y \mid x_t) \approx p\big(y \mid \hat x_0(x_t)\big), \qquad \hat x_0(x_t) = \mathbb{E}[x_0 \mid x_t]
$$

6절에서 본 것과 같은 plug-in 근사이고, 같은 한계(사후 불확실성 무시)를 가집니다. 그럼에도 별도 학습 없이 하나의 diffusion model로 여러 역문제를 풀 수 있다는 점에서 널리 쓰이는 출발점이 되었습니다.

---

# 9. 그렇다면 diffusion model은 베이지안 모델인가?

여기까지 보면 diffusion model이 완전히 베이지안 모델처럼 보이지만, 구분해야 할 점이 있습니다.

- 위에서 본 베이지안 계산은 모두 **잠재변수 $x_{1:T}$와 $x_0$에 대한 추론**입니다.
- 신경망 파라미터 $\theta$는 ELBO를 최대화하는 **점추정**입니다. $\theta$에 대한 사후분포는 다루지 않습니다.

즉 diffusion model은 "고정된 사전분포(학습된 $p_\theta$) 아래에서 잠재변수를 추론하는 모형"이지, 모델 자체의 불확실성(epistemic uncertainty)을 표현하는 모형은 아닙니다. 데이터가 적은 영역에서 score 추정이 얼마나 부정확한지는 모델이 알려주지 않습니다. 이를 보완하기 위해 사전학습된 diffusion model에 Laplace 근사 같은 [사후 근사 기법](/abnn/)을 붙여 픽셀 단위 불확실성을 추정하려는 연구(예: BayesDiff; Kou et al., 2024)도 나오고 있습니다.

---

# 10. 한눈에 정리

| Diffusion model의 구성 요소                     | 베이지안 통계의 개념                          |
| ----------------------------------------------- | --------------------------------------------- |
| forward process $q(x_{1:T} \mid x_0)$         | 고정된 변분분포                               |
| 학습 목적함수                                   | ELBO (노이즈 수준별 가중 회귀)                |
| $q(x_{t-1} \mid x_t, x_0)$                    | Gaussian 켤레 사후분포 (정밀도의 합)          |
| denoiser $\hat x_\theta$, $\epsilon_\theta$ | 사후평균 = Tweedie 공식 = 경험적 베이즈       |
| 역방향 분산 $\sigma_t^2$                      | plug-in이 놓친 사후분산                       |
| guidance                                        | 베이즈 정리 (score의 합), tempered posterior  |
| 역문제 (DPS)                                    | diffusion model을 사전분포로 쓰는 사후 샘플링 |
| $\theta$                                      | 점추정 (베이지안이 아닌 부분)                 |

---

# 11. 개인 정리 (Insight)

## 1. denoising은 shrinkage입니다

노이즈를 제거한다는 것은 결국 관측을 사전분포의 고밀도 영역 쪽으로 끌어당기는 것입니다. Tweedie 공식은 그 끌어당기는 방향과 크기가 **score**라는 것을 알려줍니다.

## 2. 많은 근사가 "평균을 넣는" 근사입니다

역방향 모형의 평균, DPS의 likelihood 근사 모두 $x_0$ 자리에 사후평균을 넣습니다. 평균은 맞추지만 분산을 잃는다는 점, 그래서 적은 step이나 어려운 역문제에서 이 근사가 약해진다는 점을 기억해두려고 합니다.

## 3. guidance scale은 사후분포의 온도입니다

이미지를 "더 조건에 맞게" 만드는 손잡이가, 통계적으로는 likelihood의 온도를 낮추는 손잡이라는 점이 흥미로웠습니다. 정확한 사후분포($\gamma = 1$)가 사람이 보기에 가장 좋은 샘플을 주지는 않는다는 점도요.

---

# 12. 마무리

Diffusion model은 이미지, 비디오, 오디오, 분자 생성까지 널리 쓰이는 생성 모델이 되었지만, 그 계산의 뼈대는 잠재변수 모형, 켤레 사후분포, 경험적 베이즈, 베이즈 정리라는 아주 고전적인 통계 개념들로 이루어져 있습니다.

이 관점은 diffusion model을 "이해하기 쉽게" 만들어줄 뿐 아니라, 어디가 근사이고 무엇을 잃고 있는지(사후분산, 파라미터 불확실성)를 짚어볼 수 있게 해준다는 점에서 의미가 있다고 생각합니다.

---

# References

- Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585). *ICML*.
- Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). *NeurIPS*.
- Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456). *ICLR*.
- Kingma, D. P., Salimans, T., Poole, B., & Ho, J. (2021). [Variational Diffusion Models](https://arxiv.org/abs/2107.00630). *NeurIPS*.
- Vincent, P. (2011). A Connection Between Score Matching and Denoising Autoencoders. *Neural Computation*, 23(7), 1661–1674.
- Robbins, H. (1956). An Empirical Bayes Approach to Statistics. *Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability*, 1, 157–163.
- Efron, B. (2011). Tweedie's Formula and Selection Bias. *Journal of the American Statistical Association*, 106(496), 1602–1614.
- Nichol, A., & Dhariwal, P. (2021). [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672). *ICML*.
- Bao, F., Li, C., Zhu, J., & Zhang, B. (2022). [Analytic-DPM: an Analytic Estimate of the Optimal Reverse Variance in Diffusion Probabilistic Models](https://arxiv.org/abs/2201.06503). *ICLR*.
- Dhariwal, P., & Nichol, A. (2021). [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233). *NeurIPS*.
- Ho, J., & Salimans, T. (2022). [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598). *arXiv*.
- Bradley, A., & Nakkiran, P. (2024). [Classifier-Free Guidance is a Predictor-Corrector](https://arxiv.org/abs/2408.09000). *arXiv*.
- Chung, H., Kim, J., Mccann, M. T., Klasky, M. L., & Ye, J. C. (2023). [Diffusion Posterior Sampling for General Noisy Inverse Problems](https://arxiv.org/abs/2209.14687). *ICLR*.
- Kou, S. et al. (2024). BayesDiff: Estimating Pixel-wise Uncertainty in Diffusion via Bayesian Inference. *ICLR*.
