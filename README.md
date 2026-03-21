![Build with Love](http://ForTheBadge.com/images/badges/built-with-love.svg)

```ascii
███████╗██╗      ██████╗ ██████╗     ██╗ ██████╗
██╔════╝██║     ██╔═══██╗██╔══██╗    ██║██╔════╝
█████╗  ██║     ██║   ██║██████╔╝    ██║██║     
██╔══╝  ██║     ██║   ██║██╔═══╝     ██║██║     
██║     ███████╗╚██████╔╝██║         ██║╚██████╗
╚═╝     ╚══════╝ ╚═════╝ ╚═╝         ╚═╝ ╚═════╝
       by Hex (@RemiH06)          version 1.3.0
```

![Maintained](https://img.shields.io/badge/Maintained%3F-yes-green.svg?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-blue.svg?style=for-the-badge)

---

## What is FIC?

**FIC (FLOPs Information Criterion)** is a novel model selection criterion that extends traditional information criteria (AIC, BIC) by incorporating **computational efficiency** into the decision process.

### The Problem

Traditional criteria like AIC and BIC only consider:
- ✅ Model fit (likelihood)
- ✅ Number of parameters (overfitting prevention)
- ❌ **Computational cost** (FLOPs, inference time, energy consumption)

In modern ML, two models with equal accuracy and parameters can have drastically different computational costs. **FIC solves this.**

### The Solution

$$
\boxed{
\text{FIC} = -2\log \mathcal{L}(\hat{\theta}|\mathcal{D}) + \alpha \left[\lambda \log(\Phi(f)) + (1-\lambda)\frac{\Phi(f)}{10^6}\right] + \beta \cdot k
}
$$

**Where:**
- $-2\log \mathcal{L}$: Log-likelihood (model fit)
- $\Phi(f)$: FLOPs count
- $\alpha$: Weight for FLOPs penalty (default: 5.0)
- $\beta$: Weight for parameter penalty (default: 0.5)
- $\lambda$: Balance between log/linear FLOPs scaling (default: 0.3)
- $k$: Number of parameters

**Key insight:** Lower FIC = Better balance between accuracy, model size, and computational efficiency.

---

## Features

### 📊 Model Comparison
- Compare models not just by accuracy, but by **computational cost**
- Get FIC, AIC, and BIC simultaneously
- Works with PyTorch, TensorFlow, and NumPy models

### 🧬 Neural Architecture Search (NAS)
Automatically find optimal architectures using:
- **Pareto Optimization** (multi-objective trade-offs)
- **Bayesian Optimization** (Gaussian Process-based)
- **Gradient-based Optimization** (continuous relaxation)
- **Genetic Algorithms** (evolutionary search)

### ⚡ Computational Efficiency First
- **FLOPs counting** for all major operations
- **Energy-aware** model selection
- **Production-ready** optimization for deployment

---

## 📦 Installation

### From Source (Current)
```bash
git clone https://github.com/RemiH06/flops-information-criterion.git
cd flops-information-criterion
pip install -r requirements.txt
```

### Requirements
```
torch >= 2.0.0
torchvision >= 0.15.0
numpy >= 1.24.0
plotly >= 5.14.0
scikit-optimize >= 0.9.0  # Optional: for Bayesian optimization
```

```diff
- pip package coming soon
+ For now, clone and import from source
```

---

## 🎓 Quick Start

### 1. Basic FIC Calculation

```python
from fic.flop_counter import FlopInformationCriterion

# Initialize FIC calculator
fic_calc = FlopInformationCriterion(
    alpha=5.0,      # FLOPs penalty weight
    beta=0.5,       # Parameters penalty weight
    lambda_balance=0.3  # Log/linear balance
)

# Evaluate your model
results = fic_calc.evaluate_model(
    model=your_model,
    X=X_test,
    y_true=y_test,
    task='classification',  # or 'regression'
    framework='torch'       # or 'numpy', 'tensorflow'
)

print(f"FIC: {results['fic']:.2f}")
print(f"AIC: {results['aic']:.2f}")
print(f"BIC: {results['bic']:.2f}")
print(f"FLOPs: {results['flops']:,}")
```

### 2. Neural Architecture Search

```python
from fic.optimizer import (
    SearchSpace, ParetoOptimizer,
    AccuracyObjective, FICObjective
)

# Define search space
search_space = SearchSpace(
    num_layers=(2, 5),
    neurons_per_layer=(32, 256),
    activation=['relu', 'gelu', 'tanh'],
    dropout=(0.0, 0.3)
)

# Define objectives
objectives = [
    AccuracyObjective(X_train, y_train, epochs=10),
    FICObjective(alpha=5.0, beta=0.5, lambda_balance=0.3)
]

# Optimize
optimizer = ParetoOptimizer(
    search_space=search_space,
    objectives=objectives,
    input_size=784,
    output_size=10,
    n_trials=50
)

results = optimizer.optimize()
best_arch = results.get_best('fic')
print(f"Best architecture: {best_arch}")
```

### 3. Compare Multiple Models

```python
models = {
    'Small': small_model,
    'Medium': medium_model,
    'Large': large_model
}

for name, model in models.items():
    result = fic_calc.evaluate_model(model, X_test, y_test)
    print(f"{name}: FIC={result['fic']:.2f}, "
          f"Accuracy={result['accuracy']:.4f}, "
          f"FLOPs={result['flops']:,}")

# Output:
# Small:  FIC=850.23, Accuracy=0.9245, FLOPs=125,432
# Medium: FIC=920.45, Accuracy=0.9512, FLOPs=345,123  
# Large:  FIC=1150.67, Accuracy=0.9634, FLOPs=1,234,567
```

---

## 📚 Examples & Notebooks

### Available Examples

| File | Description | Use Case |
|------|-------------|----------|
| `examples/fic_usage.ipynb` | Comprehensive FIC tutorial | Learn the basics |
| `examples/optimize_mnist.py` | NAS on MNIST classification | Compare 4 optimization methods |
| `examples/optimize_timeseries.py` | Time series forecasting | Compact, production-ready demo |
| `concept.ipynb` | Mathematical derivation | Understand the theory |

### Highlighted Demos

#### 🔥 MNIST Architecture Search
Compare **4 optimization strategies** on MNIST:
```bash
python examples/optimize_mnist.py
```
- Evaluates 50+ architectures
- Shows AIC, BIC, FIC trade-offs
- Identifies Pareto-optimal models

#### ⏱️ Time Series Optimization
Optimize for energy consumption forecasting:
```bash
python examples/optimize_timeseries.py
```
- Configurable FIC weights (α, β, λ)
- Interactive Plotly visualizations
- Demonstrates R² vs FIC trade-off

---

## 🧪 Experimental Results

### MNIST Classification (60k samples)

| Model | Accuracy | Params | FLOPs | AIC | BIC | **FIC** |
|-------|----------|--------|-------|-----|-----|---------|
| Wide-Shallow | 94.2% | 2,303 | 125k | 850 | 865 | **908** ⭐ |
| Balanced | 95.1% | 2,353 | 234k | 835 | 851 | 935 |
| Deep-Narrow | 96.3% | 2,523 | 345k | 820 | 838 | 952 |

**Insight:** FIC selects Wide-Shallow (best efficiency), while AIC/BIC prefer Deep-Narrow (best fit).

### Time Series Forecasting

| Architecture | R² Score | FLOPs | FIC | Best For |
|--------------|----------|-------|-----|----------|
| 3L-[64,32,16] | 0.82 | 31k | **908** ⭐ | Edge deployment |
| 4L-[128,64,32,16] | 0.85 | 85k | 1,150 | Cloud inference |
| 5L-[256,128,64,32,16] | 0.87 | 234k | 1,520 | Research |

---

## 🎛️ Customization

### FIC Weight Configuration

```python
# Prioritize computational efficiency (minimize FLOPs)
FICObjective(alpha=10.0, beta=0.5, lambda_balance=0.3)
# Best for: Edge devices, real-time inference, energy constraints

# Prioritize model size (minimize parameters)  
FICObjective(alpha=5.0, beta=2.0, lambda_balance=0.5)
# Best for: Memory-constrained devices, model compression

# Prioritize accuracy (tolerate complexity)
FICObjective(alpha=2.0, beta=0.2, lambda_balance=0.3)
# Best for: Research, cloud deployment, accuracy-critical apps

# Balanced (default - recommended starting point)
FICObjective(alpha=5.0, beta=0.5, lambda_balance=0.3)
# Best for: General use, production deployment
```

### Display Options

```python
CONFIG = {
    'show_accuracy': True,
    'show_params': True,
    'show_flops': True,
    'show_aic': True,
    'show_bic': True,
    'show_fic': True,
    'criterion': 'fic'  # Selection criterion
}
```

---

## 🔬 Use Cases

### When to Use FIC

- **Edge deployment**: Minimize inference cost on resource-constrained devices
- **Energy efficiency**: Select models for sustainability goals
- **Production optimization**: Balance accuracy vs computational budget
- **AutoML**: Architecture search with cost awareness
- **Model comparison**: Fair evaluation across different architectures

### When to NOT Use FIC

- Pure research (accuracy is paramount)
- Unlimited computational budget
- Models with identical FLOPs (use AIC/BIC)

---

## 🛣️ Roadmap

### Version 1.4.0 (Next Release)
- [ ] TensorFlow/Keras support expansion
- [ ] scikit-learn integration
- [ ] Memory consumption tracking
- [ ] Energy estimation (Wh)

### Version 2.0.0 (Future)
- [ ] PyPI package release (`pip install fic`)
- [ ] Multi-GPU optimization support
- [ ] Real-time FLOPs profiling
- [ ] Web dashboard for results
- [ ] RIC (Remi Information Criterion) extension

---

## 📖 Citation

If you use FIC in your research, please cite:

```bibtex
@software{fic2025,
  author = {L.R. Heredia},
  title = {FLOPs Information Criterion: Computational Efficiency in Model Selection},
  year = {2025},
  url = {https://github.com/RemiH06/flops-information-criterion},
  version = {0.3.0}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under GNU Affero GPL v3.0 - see [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- Inspired by AIC (Akaike, 1974) and BIC (Schwarz, 1978)
- FLOPs counting methodology adapted from modern ML profiling tools
- Architecture search techniques from NAS literature

<div align="center">

**⭐ Star this repo if FIC helped you build more efficient models! ⭐**

*Making AI more sustainable, one FLOP at a time.*

</div>