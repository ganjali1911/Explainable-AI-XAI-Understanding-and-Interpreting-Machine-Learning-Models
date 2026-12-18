# Ethics and Limitations of Explainable AI

## 1. Bias and Discrimination
Models trained on historical records can learn proxies for protected attributes (e.g., postal code, historical socioeconomic access, or 1912 survival norms on the Titanic). XAI helps *surface* these patterns, but uncovering bias requires human domain judgment—an explanation tool does not automatically remove unfairness.

## 2. Explanation vs Proof of Fairness
**Crucial distinction:** Passing a SHAP or LIME inspection does **not** prove a model is fair or unbiased. Research on adversarial "fairwashing" demonstrates that models can be constructed to display benign post-hoc feature attributions while still making discriminatory decisions on real inputs.

## 3. Misleading Explanations & Model Approximation
Post-hoc methods such as LIME and KernelSHAP approximate the underlying model rather than reading exact decision code. If the local linear surrogate has low local fidelity ($R^2$), trusting its feature weights can mislead decision-makers.

## 4. Correlated Features & Extrapolation
- **SHAP:** When features are strongly correlated (e.g., `mean radius`, `mean perimeter`, `mean area`), credit splits among correlated variables, potentially understating the importance of a clinical concept.
- **PDP & ICE:** Varying one feature independently can synthesize unrealistic feature combinations (extrapolation outside the data manifold).

## 5. Explanation Instability
Stochastic perturbation methods like LIME can yield slightly different feature weights across runs unless random seeds and sample counts are carefully controlled.

## 6. Privacy Risks
Detailed local explanations (or exposing training-distribution-backed attribution services) can leak sensitive information about training records or enable model-extraction attacks if exposed carelessly in public APIs.

## 7. High-Stakes Decision Limitations & Human Oversight
In healthcare, criminal justice, lending, and hiring, XAI should **augment** qualified human oversight—never replace clinical, legal, or ethical accountability. Grad-CAM heat maps show spatial gradient sensitivity, not causal proof of diagnosis.
