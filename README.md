
# GPT-2 Sentiment Head Patching

This project identifies which GPT-2 attention heads causally affect a simple sentiment-style completion by activation patching.

## What it does
- Runs GPT-2 on contrastive prompt pairs (positive vs negative).
- Caches activations from the positive prompt.
- Patches one attention head at a time into the negative run (`hook_z`).
- Measures how much the sentiment metric changes.
- Averages effects across many valid prompt pairs (same token length).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install transformer-lens torch einops fancy_einsum circuitsvis matplotlib seaborn
````

## Run

```bash
python main.py
```

The script prints the top heads by average effect and shows a heatmap.

## Output

Figure 1 shows the mean patching effect per head (layer x head).

![Figure 1](Figure_1.png)

