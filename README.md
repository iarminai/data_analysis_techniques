# Latent Market Cohesion and Fragility in Technology Equities
## Spectral Graph Discovery, Surrogate Validation, and Uncertainty-Aware Risk Signalling

<p align="center">
  <img alt="Project: Latent Market Cohesion" src="https://img.shields.io/badge/Project-Latent%20Market%20Cohesion-0F172A?style=flat-square&labelColor=020617" />
  <img alt="Module: Advanced Data Analysis Techniques" src="https://img.shields.io/badge/Module-Advanced%20Data%20Analysis%20Techniques-1E3A8A?style=flat-square&labelColor=020617" />
  <img alt="Research Area: Financial AI and Temporal Graph Analytics" src="https://img.shields.io/badge/Research%20Area-Financial%20AI%20%7C%20Temporal%20Graph%20Analytics-1E40AF?style=flat-square&labelColor=020617" />
  <img alt="Domain: Technology Equity Market Fragility" src="https://img.shields.io/badge/Domain-Technology%20Equity%20Market%20Fragility-B91C1C?style=flat-square&labelColor=020617" />
  <img alt="Data: Weekly Tech Equity Prices 2018-2019" src="https://img.shields.io/badge/Data-Weekly%20Tech%20Equity%20Prices%202018--2019-1D4ED8?style=flat-square&labelColor=020617" />
  <img alt="Methods: Spectral Graph Discovery, Surrogate Validation, Bootstrap" src="https://img.shields.io/badge/Methods-Spectral%20Graph%20Discovery%20%7C%20Surrogate%20Validation%20%7C%20Bootstrap-172554?style=flat-square&labelColor=020617" />
  <img alt="Focus: Uncertainty-Aware Market-Cohesion Signalling" src="https://img.shields.io/badge/Focus-Uncertainty--Aware%20Market--Cohesion%20Signalling-991B1B?style=flat-square&labelColor=020617" />
</p>

**Academic Context:** Artificial Intelligence and Data Science  
**Module:** Data Analysis Techniques  
**Empirical Context:** real technology-equity co-movement analysis using spectral graph discovery and uncertainty-aware risk signalling  
**Research Type:** reproducible empirical research report with notebook-generated evidence  
**Status:** submission-ready Markdown manuscript / academic repository report  

---

## Abstract

This report develops and validates a compact financial AI framework for detecting latent market cohesion and fragility in large technology equities. Using weekly normalised closing prices for six major technology stocks over 2018--2019, the study transforms price indices into log returns, estimates a shrinkage-regularised correlation matrix, extracts the leading spectral component, validates the observed eigenstructure against randomised null panels, and interprets the resulting signal through graph topology, rolling regime analysis, and block-bootstrap uncertainty quantification.

The empirical evidence supports a statistically robust market-cohesion signal. The leading correlation eigenvalue is **3.4038**, corresponding to a market-mode share of **56.7%** of total correlation energy across the six-asset panel. This value is substantially above both the Marchenko--Pastur-style upper edge (**1.5381**) and the shuffled-surrogate 99% quantile (**1.3821**), with a surrogate p-value of **0.0010**. Circular block-bootstrap resampling gives a 95% confidence interval of **44.9%--67.9%** for $\lambda_1/N$, indicating that the finding is not an artefact of a single sample partition. The graph and regime diagnostics further show that cohesion is interpretable as a system-level co-movement structure rather than as a stock-specific anomaly.

The contribution is methodological and diagnostic: the proposed pipeline should be understood as an uncertainty-aware market-cohesion monitoring framework, not as a trading rule. It demonstrates how spectral inference, financial-network representation, surrogate validation, and temporal regime modelling can be combined into a rigorous and reproducible empirical analysis.

**Keywords:** financial AI; spectral graph analysis; correlation networks; market cohesion; Ledoit--Wolf shrinkage; random matrix benchmarking; surrogate testing; block bootstrap; Gaussian mixture regimes; technology equities.

---

## 1. Research question and contribution

> **Do large technology equities contain a statistically robust latent market-cohesion signal that can be recovered from returns, interpreted through graph topology, and monitored as a dynamic financial AI risk indicator?**

The analysis is framed as **signal discovery under uncertainty**, not speculative return forecasting. A market-cohesion claim is accepted only if the same phenomenon is supported by robust covariance estimation, spectral separation, shuffled-surrogate validation, graph topology, rolling temporal diagnostics, and bootstrap uncertainty quantification.

### 1.1 Principal contributions

| Contribution | Technical implementation | Empirical role |
|---|---|---|
| Latent co-movement extraction | Ledoit--Wolf shrinkage correlation followed by eigenvalue decomposition | Identifies whether a dominant market mode exists in the technology-equity panel |
| Null-validated signal testing | Marchenko--Pastur-style benchmark and shuffled-surrogate eigenvalue distribution | Distinguishes genuine cross-asset alignment from random dependence induced by finite samples |
| Graph-theoretic interpretation | Correlation-distance network and minimum spanning tree | Translates the spectral factor into an interpretable financial-market backbone |
| Dynamic regime monitoring | Rolling spectral features and Gaussian mixture modelling | Detects transitions between low-, transitional-, and high-cohesion states |
| Uncertainty-aware reporting | Circular block bootstrap and exploratory future-return diagnostic | Quantifies sampling variability and tests whether the signal has behavioural relevance |

The report is intentionally compact, but it follows the structure expected in a high-quality empirical manuscript: clear problem statement, reproducible data construction, mathematical specification, validation design, results, interpretation, limitations, and reproducibility notes.

---

## 2. Data and empirical setting

The notebook uses the standard `plotly.express.data.stocks()` dataset, which contains weekly normalised closing prices for six technology stocks during 2018--2019. The dataset is appropriate for a reproducible academic repository because it is accessible through a standard Python package and does not require API keys, private credentials, or fragile external data downloads.

| Empirical property | Value |
|---|---:|
| Date range | 2018-01-01 to 2019-12-30 |
| Weekly price observations | 105 |
| Return observations | 104 |
| Number of assets | 6 |
| Frequency | Weekly |
| Asset class | Large-cap technology equities |
| Data type | Normalised closing price index |

### 2.1 Asset universe

| Ticker | Company | First price index | Last price index | Cumulative return | Annualised volatility |
|---|---|---:|---:|---:|---:|
| GOOG | Alphabet | 1.000 | 1.213 | 21.301% | 23.738% |
| AAPL | Apple | 1.000 | 1.678 | 67.800% | 26.911% |
| AMZN | Amazon | 1.000 | 1.503 | 50.336% | 27.405% |
| FB | Meta/Facebook | 1.000 | 1.098 | 9.847% | 31.760% |
| NFLX | Netflix | 1.000 | 1.541 | 54.088% | 42.143% |
| MSFT | Microsoft | 1.000 | 1.788 | 78.818% | 19.277% |

The asset panel is deliberately small. This makes the project unsuitable for claims about universal market structure, but suitable for a transparent methodological case study where every modelling choice can be audited. The target of inference is the presence, validation, and interpretation of a latent co-movement mode in a controlled technology-equity panel.

---

## 3. Methodological design

The workflow is organised as a five-layer validation architecture. Each layer addresses a distinct risk of false interpretation: noisy financial returns, unstable covariance estimation, spurious spectral concentration, visually appealing but statistically weak graph structure, and overconfident conclusions from a single historical sample.

### 3.1 Data ingestion and return engineering

The analysis starts from weekly normalised prices and immediately converts them into weekly log returns. This is essential because covariance, correlation, eigenvalue, and graph calculations are meaningful on return increments rather than on non-stationary price levels. For asset $i$ at week $t$, the return is defined as

$$r_{i,t}=\log P_{i,t}-\log P_{i,t-1}.$$

This transformation removes scale dependence across stocks, provides additive aggregation over time, and ensures that the downstream covariance matrix is estimated from return behaviour rather than price levels.

### 3.2 Robust covariance and shrinkage correlation estimation

The empirical covariance matrix is regularised using the Ledoit--Wolf shrinkage estimator. This is important because financial covariance estimates can be unstable even in moderate samples, and instability in covariance estimation is amplified in eigenvalue-based procedures. The estimator blends the empirical covariance matrix $S$ with a structured target $F$:

$$\widehat{\Sigma}_{\mathrm{LW}}=(1-\delta)S+\delta F,$$

where $\delta$ is selected analytically by the Ledoit--Wolf procedure. The corresponding shrinkage correlation matrix is computed as

$$\widehat{C}_{ij}=\frac{\widehat{\Sigma}_{ij}}{\sqrt{\widehat{\Sigma}_{ii}\widehat{\Sigma}_{jj}}}.$$

The resulting matrix is the core empirical object. All spectral, graph, rolling-regime, surrogate, and bootstrap diagnostics are derived from this shrinkage correlation representation.

### 3.3 Spectral market-mode extraction

The shrinkage correlation matrix is decomposed into eigenvalues and eigenvectors. The leading eigenvalue captures the largest axis of common variation in the cross-asset correlation structure. The normalised leading eigenvalue is used as the market-cohesion statistic:

$$\mathrm{MarketMode}=\frac{\lambda_1(\widehat{C})}{N},$$

where $N$ is the number of equities. A high value means that a large fraction of total correlation energy is concentrated in a single eigenmode. Spectral concentration is also summarised using normalised entropy:

$$H(\lambda)=-\frac{1}{\log N}\sum_{k=1}^{N}p_k\log(p_k),\qquad p_k=\frac{\lambda_k}{\sum_j\lambda_j},$$

where lower entropy indicates stronger spectral concentration and higher entropy indicates a more diffuse correlation structure.

### 3.4 Null validation and uncertainty quantification

Two complementary validation procedures are used. First, the observed leading eigenvalue is compared with a Marchenko--Pastur-style upper edge for random correlation structure under the same asset-observation dimensions. Second, the analysis constructs shuffled-surrogate panels by independently permuting each asset return series. This destroys true cross-asset temporal alignment while preserving the marginal return distribution of each equity. The largest eigenvalue is recomputed for each surrogate panel, producing an empirical null distribution for $\lambda_1$.

The block-bootstrap stage addresses a different question: whether the observed market-mode share is stable under temporal resampling. Circular block resampling preserves local time dependence more appropriately than independent row resampling, which would be too aggressive for financial time series.

### 3.5 Graph representation and temporal regime modelling

The validated correlation structure is converted into a financial network using the standard correlation-distance transformation:

$$d_{ij}=\sqrt{2(1-\rho_{ij})},$$

where $\rho_{ij}$ is the shrinkage correlation between assets $i$ and $j$. A minimum spanning tree is extracted from this distance graph to identify the sparse backbone that maintains full connectivity with the strongest correlation-distance links. Node size is mapped to the first-eigenvector loading, aligning the graph representation with the spectral market-mode interpretation.

For temporal analysis, the notebook recomputes spectral and graph-related features over a 16-week rolling window. These features are standardised and clustered using a three-component Gaussian mixture model, producing interpretable low-, transitional-, and high-cohesion states.

---

## 4. Reproducible computational implementation

The notebook implements the complete workflow with a small number of auditable functions. The core computational logic is summarised below.

```python
raw = px.data.stocks(indexed=False)
raw["date"] = pd.to_datetime(raw["date"])

prices = raw.set_index("date").sort_index()
prices = prices[list(TICKER_NAMES.keys())]

returns = np.log(prices).diff().dropna()
```

```python
def ledoit_correlation(return_frame: pd.DataFrame):
    X = return_frame.values
    X = X - X.mean(axis=0, keepdims=True)

    lw = LedoitWolf().fit(X)
    cov = lw.covariance_

    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)

    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]

    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    first_loading = eigvecs[:, 0]
    if first_loading.sum() < 0:
        first_loading = -first_loading
        eigvecs[:, 0] = first_loading

    return cov, corr, eigvals, eigvecs
```

The implementation is deliberately transparent. No black-box forecasting model is introduced; the analysis instead focuses on interpretable statistical structure, reproducible diagnostics, and uncertainty-aware reporting.

---

## 5. Empirical results

### 5.1 Observed price and return dynamics

![Price and return dynamics](figures/01_price_and_return_dynamics.png)

**Figure 1. Price and return dynamics.** The price panel shows broad common movement across technology equities, while the return panel reveals heterogeneous volatility and stock-specific variation. This combination motivates a multivariate spectral and graph approach rather than a univariate market-index analysis.

### 5.2 Robust correlation structure

![Clustered shrinkage correlation](figures/02_clustered_shrinkage_correlation.png)

**Figure 2. Ledoit--Wolf shrinkage correlation matrix.** The average off-diagonal shrinkage correlation is **0.4758**. The strongest minimum-spanning-tree link is **AMZN--MSFT**, with shrinkage correlation approximately **0.6176**, followed closely by **GOOG--MSFT** at approximately **0.6133**. The matrix supports the presence of coherent cross-asset structure while still retaining enough heterogeneity to justify graph-based interpretation.

### 5.3 Spectral validation of the market mode

![Spectral validation](figures/03_spectral_validation.png)

**Figure 3. Spectral separation and surrogate validation.** The leading eigenvalue is **3.4038**, meaning that the first eigenmode explains **56.7%** of total correlation energy in the six-equity panel. This exceeds both the Marchenko--Pastur-style upper edge of **1.5381** and the shuffled-surrogate 99% quantile of **1.3821**. The surrogate p-value is **0.0010**, indicating that the observed market mode is very unlikely under independently permuted cross-asset alignment.

| Diagnostic | Value | Interpretation |
|---|---:|---|
| Leading eigenvalue $\lambda_1$ | 3.4038 | Dominant cross-asset eigenmode |
| Market-mode share $\lambda_1/N$ | 56.7% | Majority of correlation energy concentrated in first mode |
| Marchenko--Pastur-style upper edge | 1.5381 | Random-correlation benchmark |
| Shuffled-surrogate 99% quantile | 1.3821 | Empirical null threshold |
| Shuffled-surrogate p-value | 0.0010 | Strong evidence against random cross-asset alignment |
| Spectral entropy | 0.7613 | Moderate concentration rather than full single-factor collapse |

### 5.4 Graph interpretation of co-movement topology

![Market graph topology](figures/04_market_graph_topology.png)

**Figure 4. Minimum spanning tree of technology-equity co-movement.** The graph backbone connects the panel through the strongest correlation-distance links. The minimum spanning tree contains the following edges:

| Edge | Shrinkage correlation | Correlation distance |
|---|---:|---:|
| AMZN--MSFT | 0.6176 | 0.8745 |
| GOOG--MSFT | 0.6133 | 0.8795 |
| AMZN--NFLX | 0.5885 | 0.9072 |
| AMZN--FB | 0.5131 | 0.9869 |
| AAPL--MSFT | 0.4703 | 1.0292 |

The backbone is not dominated by a single equity. Microsoft and Amazon act as central connectors, but the first-eigenvector loading structure remains broad enough to support a system-level interpretation.

### 5.5 Dynamic market regimes

![Dynamic regime diagnostics](figures/05_dynamic_regime_diagnostics.png)

**Figure 5. Rolling spectral-regime diagnostics.** Rolling 16-week features reveal three distinct market states. The high-cohesion / fragile state is characterised by high market-mode share, lower spectral entropy, higher mean correlation, and elevated realised volatility. The low-cohesion state has weaker average correlation and higher entropy, implying stronger within-panel diversification.

| Regime | Observations | Share |
|---|---:|---:|
| Low cohesion | 30 | 33.7% |
| Transitional | 39 | 43.8% |
| High cohesion / fragile | 20 | 22.5% |

| Regime | Lambda1 share | Spectral entropy | Mean correlation | Realised volatility | Cross-sectional dispersion | Cohesion stress score |
|---|---:|---:|---:|---:|---:|---:|
| Low cohesion | 0.271 | 0.971 | 0.107 | 0.155 | 0.192 | -3.978 |
| Transitional | 0.443 | 0.869 | 0.324 | 0.194 | 0.166 | 0.052 |
| High cohesion / fragile | 0.617 | 0.699 | 0.536 | 0.315 | 0.198 | 5.866 |

### 5.6 Market-state manifold

![Market state manifold](figures/06_market_state_manifold.png)

**Figure 6. Low-dimensional market-state manifold.** The first two principal components of the rolling feature matrix explain approximately **97.8%** of feature variation. Regime labels occupy coherent regions of the manifold, which supports the interpretation that the Gaussian mixture model is capturing structured temporal states rather than arbitrary labels.

### 5.7 Uncertainty and behavioural relevance

![Uncertainty and predictive probe](figures/07_uncertainty_and_predictive_probe.png)

**Figure 7. Bootstrap uncertainty and exploratory behavioural diagnostic.** Circular block bootstrap resampling yields a 95% confidence interval of **44.9%--67.9%** for the market-mode share. The exploratory next-week diagnostic shows a positive association between the cohesion stress score and subsequent equal-weight return in this sample. The Spearman correlation is **0.2128** with p-value **0.0465**, while the rebound-event AUC is **0.6703** and average precision is **0.8346**.

| Stress bucket | Observations | Mean next-week return | Bootstrap median | Bootstrap 95% interval |
|---|---:|---:|---:|---:|
| Low | 30 | -0.165% | -0.175% | -1.033% to 0.713% |
| Medium | 28 | 0.311% | 0.308% | -0.578% to 1.284% |
| High | 30 | 0.829% | 0.837% | -0.396% to 1.982% |

This diagnostic is reported as behavioural evidence that the cohesion signal contains information about market state. It is **not** presented as a trading strategy, and it does not include transaction costs, portfolio construction constraints, hyperparameter searches, or out-of-sample deployment.

---

## 6. Consolidated findings

| Result category | Evidence | Research implication |
|---|---|---|
| Spectral concentration | $\lambda_1=3.4038$ and $\lambda_1/N=56.7\%$ | The technology-equity panel contains a dominant co-movement component |
| Random-structure rejection | $\lambda_1$ exceeds the MP-style edge and surrogate 99% quantile | The leading eigenmode is not explained by shuffled cross-asset alignment |
| Bootstrap stability | 95% CI for $\lambda_1/N$ is 44.9%--67.9% | The signal is stable under temporal resampling |
| Network interpretability | MST backbone links AMZN, MSFT, GOOG, NFLX, FB, and AAPL through strong correlation-distance edges | The latent eigenmode has a meaningful graph topology |
| Dynamic fragility | High-cohesion windows show higher mean correlation, lower entropy, and higher realised volatility | Market cohesion behaves as a time-varying fragility indicator |
| Predictive probe | Stress score has positive exploratory association with next-week equal-weight return | The signal has behavioural relevance, but not sufficient evidence for trading claims |

---

## 7. Discussion

The evidence supports the existence of a genuine latent market-cohesion signal among large technology equities in the 2018--2019 sample. The strongest result is not the visual similarity of price paths, but the convergence of multiple independent diagnostics: shrinkage-regularised spectral concentration, random-matrix-style separation, shuffled-surrogate rejection, block-bootstrap stability, graph-backbone coherence, and rolling regime structure.

The financial interpretation is straightforward. When correlation energy concentrates into the leading eigenmode, assets become more synchronised and within-panel diversification weakens. This is a form of market fragility because portfolio behaviour becomes increasingly governed by one common factor. Conversely, when the spectrum becomes more diffuse and entropy rises, the panel offers greater cross-sectional differentiation.

This makes the framework useful as a monitoring instrument. It is more defensible to describe the output as a **market-state and fragility signal** than as a predictive trading signal. The exploratory future-return probe is informative, but it is deliberately secondary to the core structural result.

---

## 8. Validity, limitations, and scope

| Limitation | Why it matters | Appropriate interpretation |
|---|---|---|
| Small asset universe | Six stocks cannot represent the entire technology sector or broader equity market | Treat the study as a transparent methodological case study |
| Short sample period | 2018--2019 excludes major later regimes such as the pandemic, inflation shock, and AI-led concentration episode | Avoid claiming temporal universality |
| Normalised package dataset | The data are reproducible but not a production-grade market-data feed | Use for academic demonstration and methodological validation |
| Exploratory predictive probe | No transaction costs, portfolio rules, or out-of-sample trading design are implemented | Do not treat the result as a trading recommendation |
| GMM regime labels | Unsupervised labels can depend on feature scaling and sample design | Interpret regimes as diagnostic states, not fixed economic laws |

A production extension would expand the stock universe, use survivorship-bias-aware security selection, test multiple market cycles, compare alternative covariance estimators, evaluate out-of-sample regime stability, and implement transaction-cost-aware portfolio experiments. These extensions are outside the scope of the current academic demonstration.

---

## 9. Reproducibility and repository readiness

The analysis is reproducible from the notebook and standard Python scientific libraries. The intended repository structure is minimal:

| Path | Purpose |
|---|---|
| `README.md` | Submission-ready research report |
| `notebook.ipynb` | Full computational workflow and figure generation |
| `figures/` | Notebook-generated publication-quality figures |
| `LICENSE` | Software license for code and notebooks |
| `LICENSE-DOCS` | Documentation and figure license |

Recommended execution pattern:

```bash
python -m pip install numpy pandas matplotlib plotly scipy scikit-learn networkx
jupyter notebook notebook.ipynb
```

The figures referenced in this report are generated by the notebook and saved under `figures/`. The dataset is loaded directly from Plotly Express, avoiding external credentials and improving reproducibility.

---

## 10. Academic conclusion

This report demonstrates that a compact, reproducible financial AI pipeline can recover a statistically robust latent market-cohesion signal from technology-equity returns. The leading eigenmode explains **56.7%** of total correlation energy, exceeds both theoretical and empirical null benchmarks, and remains stable under circular block-bootstrap uncertainty analysis. The same structure is visible as a financial-network backbone and as a dynamic regime process.

The central conclusion is not that the method produces a trading rule. The stronger and more academically defensible conclusion is that **spectral graph discovery, surrogate validation, and uncertainty-aware temporal diagnostics provide a rigorous framework for monitoring market cohesion and fragility**. This makes the project suitable as a professional research artifact in financial AI, temporal graph analytics, and advanced data analysis.

---

## References

Campbell, J. Y., Lo, A. W., & MacKinlay, A. C. (1997). *The econometrics of financial markets*. Princeton University Press.

Good, P. I. (2005). *Permutation, parametric, and bootstrap tests of hypotheses* (3rd ed.). Springer. https://doi.org/10.1007/b138696

Jolliffe, I. T. (2002). *Principal component analysis* (2nd ed.). Springer. https://doi.org/10.1007/b98835

Laloux, L., Cizeau, P., Bouchaud, J.-P., & Potters, M. (1999). Noise dressing of financial correlation matrices. *Physical Review Letters, 83*(7), 1467–1470. https://doi.org/10.1103/PhysRevLett.83.1467

Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis, 88*(2), 365–411. https://doi.org/10.1016/S0047-259X(03)00096-4

Mantegna, R. N. (1999). Hierarchical structure in financial markets. *The European Physical Journal B, 11*(1), 193–197. https://doi.org/10.1007/s100510050929

Marchenko, V. A., & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mathematics of the USSR-Sbornik, 1*(4), 457–483. https://doi.org/10.1070/SM1967v001n04ABEH001994

McLachlan, G. J., & Peel, D. (2000). *Finite mixture models*. Wiley. https://doi.org/10.1002/0471721182

Plerou, V., Gopikrishnan, P., Rosenow, B., Amaral, L. A. N., & Stanley, H. E. (2002). Random matrix approach to cross correlations in financial data. *Physical Review E, 65*(6), Article 066126. https://doi.org/10.1103/PhysRevE.65.066126

Plotly Technologies Inc. (n.d.). *plotly.express.data package*. Plotly Python API Reference. Retrieved May 15, 2026, from https://plotly.com/python-api-reference/generated/plotly.express.data.html

Politis, D. N., & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In R. LePage & L. Billard (Eds.), *Exploring the limits of bootstrap* (pp. 263–270). Wiley.

---

## Licence

This repository uses a dual-licence structure:

- Code, notebooks, scripts, configuration files, executable components, and original software materials are licensed under the MIT Licence. See `LICENSE.md`.
- README text, documentation, research explanations, methodological descriptions, diagrams, tables, figures, and other written or visual materials are licensed under the Creative Commons Attribution-NonCommercial 4.0 International Licence (CC BY-NC 4.0). See `LICENSE.md`.

External datasets, APIs, third-party libraries, package dependencies, academic papers, badges, images, trademarks, and source materials remain subject to their own licences and terms of use. This repository does not relicense third-party materials.