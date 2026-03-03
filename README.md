# ACFPO
# Adaptive Coarse-to-Fine Parameter Optimization for Incremental Hyperspectral Target Detection (ACFPO)

This repository contains the official implementation of the paper **"Adaptive Coarse-to-Fine Parameter Optimization for Incremental Hyperspectral Target Detection"**.

**ACFPO** is a novel framework designed to address catastrophic forgetting in Incremental Hyperspectral Target Detection (HTD). By formulating the task as a dual-stage process—**Coarse-Grained Matching** and **Fine-Grained Detection**—the proposed method enables stable continual learning via structural adaptation and parameter sensitivity-aware refinement.

## 📖 Abstract

Hyperspectral target detection (HTD) often suffers from catastrophic forgetting when detecting multiple targets of interest sequentially within the same scene. Traditional data replay strategies may exacerbate training instability due to mislabeled samples. To address these limitations, we propose:

1.  **Adaptive Spectral Prior-Guided Coarse Matching (AS-PCM):** Hierarchically organizes detection tasks into semantic domains to adaptively select optimal submodels based on spectral priors.
2.  **Distance-Aware Localized Fine-Grained Parameter Optimization (DA-LFPO):** Identifies layer-wise sensitive parameters by measuring spectral-spatial discrepancy using Mahalanobis Distance (MD).

By dynamically freezing non-sensitive parameters and optimizing critical modules, ACFPO mitigates inherent model drift and gradient conflicts, achieving a balanced trade-off between the stability of existing targets and the adaptability of incremental targets.

## 🚀 Methodology

The framework operates in two main stages. Below is the theoretical formulation of the core components.

### 1. Adaptive Spectral Prior-Guided Coarse Matching (AS-PCM)

This module performs coarse-level target matching to select the optimal submodel $\mathcal{M}^*$ from the model pool.

* **Regional Prototypes:** We generate $N$ superpixels $\{\mathcal{S}_k\}_{k=1}^N$ using spectral-spatial constraints to form discriminative prototypes $p_k$.
* **Attention-Guided Matching:** We construct an augmented prototype matrix $E$ combining historical prototypes and the new target spectrum $Y_{t+1}$. The matching is driven by a cross-prototype attention mechanism:
    $$Q = \sigma(E W_q + b_q), \quad K = \sigma(E W_k + b_k)$$
    $$A = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)$$
    The optimal submodel is selected via:
    $$\mathcal{M}^* = \arg\max A[t+1, 1:N]$$

### 2. Distance-Aware Localized Fine-Grained Parameter Optimization (DA-LFPO)

To balance plasticity (learning new targets) and stability (remembering old targets), we employ a parameter sensitivity analysis based on the **Mahalanobis Distance (MD)**.

#### Spectral Pair Construction
We construct two sets of spectral pairs to quantify model response patterns:
* **Intra-Class Spectral Pairs (ISP):** Encode semantic consistency.
    $$\mathcal{P}_{ISP} = \{(\mu_i, \mu_{\mathcal{M}^*}) | \mu_i \in \mathcal{P}\} \cup \{(Y_{t+1}, \mu_{\mathcal{M}^*})\}$$
* **Inter-Class Spectral Pairs (ICP):** Capture cross-category discriminative features.
    $$\mathcal{P}_{ICP} = \{(\mu_{\mathcal{M}^*}, \mu_j) | \mu_j \in \mathcal{P}_{\setminus i}\}$$

#### Sensitivity Discrimination
For each layer $l$, we compute the discriminability metrics using the Layer-wise Mahalanobis Distance $D_M^{(l)}$:

1.  **New Class Sensitivity:** $\mathcal{S}_{ISP}^{(l)} = \mathbb{E}_{Y_{t+1} \sim \mathcal{P}_{ISP}}[D_M^{(l)}(Y_{t+1}, x_i)]$
2.  **Inter-Class Separability:** $\mathcal{S}_{ICP}^{(l)} = \mathbb{E}_{(x_p, x_q) \sim \mathcal{P}_{ICP}}[D_M^{(l)}(x_p, x_q)]$
3.  **Old Class Stability:** $\mathcal{S}_{Legacy}^{(l)} = \mathbb{E}_{Y_t \sim \mathcal{P}}[D_M^{(l)}(Y_t, \mu_{\mathcal{M}^*})]$

**Optimization Strategy:**
Parameters are categorized into **Key Parameters** ($\Theta_{key}$) and **Frozen Parameters** ($\Theta_{frozen}$) based on the following sensitivity constraint:
$$\mathcal{S}_{ICP}^{(l)} > \mathcal{S}_{ISP}^{(l)} > \mathcal{S}_{Legacy}^{(l)}$$
* **$\Theta_{key}$:** Retrained to adapt to new targets.
* **$\Theta_{frozen}$:** Kept unchanged to preserve old knowledge.

The gradient update rule is strictly controlled:
$$\nabla_{\theta}\mathcal{L} = \begin{cases} \nabla_{\theta}\mathcal{L}_{CE} & \text{if } \theta \in \Theta_{key} \\ 0 & \text{otherwise} \end{cases}$$

