import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformer_lens import HookedTransformer

torch.set_grad_enabled(False)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = HookedTransformer.from_pretrained("gpt2-small", device=device)
model.eval()

POS_LABEL = " positive"
NEG_LABEL = " negative"
pos_token = model.to_single_token(POS_LABEL)
neg_token = model.to_single_token(NEG_LABEL)

def sentiment_metric(logits):
    """Positive if model prefers ' positive' over ' negative' at final position."""
    return logits[0, -1, pos_token] - logits[0, -1, neg_token]

def tok_len(prompt: str) -> int:
    return model.to_tokens(prompt).shape[-1]

# -------------------------
# Prompt generation (auto-filter to ensure equal token length)
# -------------------------
TEMPLATE = "Review: This movie was{adj}.\nSentiment:"

# Use leading spaces to match GPT-2 tokenization conventions
pos_adjs = [
    " great", " amazing", " fantastic", " excellent", " wonderful", " brilliant",
    " enjoyable", " perfect", " impressive", " outstanding"
]

neg_adjs = [
    " bad", " awful", " terrible", " horrible", " boring", " poor",
    " frustrating", " useless", " disappointing", " dreadful"
]

pairs = []
for a_pos in pos_adjs:
    for a_neg in neg_adjs:
        POS = TEMPLATE.format(adj=a_pos)
        NEG = TEMPLATE.format(adj=a_neg)
        if tok_len(POS) == tok_len(NEG):
            pairs.append((POS, NEG))


MAX_PAIRS = 100
pairs = pairs[:MAX_PAIRS]
print(f"Running on {len(pairs)} pairs (MAX_PAIRS={MAX_PAIRS}).")

n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads

results_sum = np.zeros((n_layers, n_heads), dtype=np.float32)
results_sq_sum = np.zeros((n_layers, n_heads), dtype=np.float32)

for pi, (POS, NEG) in enumerate(pairs, 1):
    pos_toks = model.to_tokens(POS)
    neg_toks = model.to_tokens(NEG)

    # Baseline on NEG
    neg_base = sentiment_metric(model(neg_toks)).item()

    # Cache POS activations
    _, pos_cache = model.run_with_cache(pos_toks)

    pair_results = np.zeros((n_layers, n_heads), dtype=np.float32)

    for layer in range(n_layers):
        hook_name = f"blocks.{layer}.attn.hook_z"

        for head in range(n_heads):
            def patch_head(z, hook, head_idx=head):
                # z: [batch, seq, n_heads, d_head]
                z = z.clone()
                z[:, :, head_idx, :] = pos_cache[hook.name][:, :, head_idx, :]
                return z

            patched_logits = model.run_with_hooks(
                neg_toks,
                fwd_hooks=[(hook_name, patch_head)]
            )

            effect = sentiment_metric(patched_logits).item() - neg_base
            pair_results[layer, head] = effect

    results_sum += pair_results
    results_sq_sum += pair_results ** 2

    print(f"Finished pair {pi}/{len(pairs)}")

results_mean = results_sum / len(pairs)
results_std = np.sqrt(results_sq_sum / len(pairs) - results_mean ** 2)

plt.figure(figsize=(12, 7))
sns.heatmap(
    results_mean,
    cmap="RdBu_r",
    center=0,
    xticklabels=[f"H{h}" for h in range(n_heads)],
    yticklabels=[f"L{l}" for l in range(n_layers)],
)
plt.title("Mean head patching effect across prompt pairs (Δ metric)")
plt.xlabel("Head")
plt.ylabel("Layer")
plt.tight_layout()
plt.show()

flat_idx = np.argsort(np.abs(results_mean).ravel())[::-1]
topk = 10

print("\nTop heads by |mean effect|:")
for i in range(topk):
    idx = flat_idx[i]
    layer = idx // n_heads
    head = idx % n_heads
    print(
        f"{i+1:2d}. L{layer} H{head}: mean={results_mean[layer, head]:+.4f}, "
        f"std={results_std[layer, head]:.4f}"
    )

DO_ABLATION = True
ABLATE_TOPK = 5

if DO_ABLATION:
    test_POS, test_NEG = pairs[0]
    test_neg_toks = model.to_tokens(test_NEG)
    base = sentiment_metric(model(test_neg_toks)).item()

    top_heads = []
    for i in range(ABLATE_TOPK):
        idx = flat_idx[i]
        layer = idx // n_heads
        head = idx % n_heads
        top_heads.append((layer, head))

    print(f"\nAblation on NEG prompt: {test_NEG!r}")
    print(f"Baseline metric: {base:+.4f}")
    print("Ablating heads:", top_heads)

    # Ablate multiple heads by zeroing their z
    fwd_hooks = []
    for layer, head in top_heads:
        hook_name = f"blocks.{layer}.attn.hook_z"

        def ablate_head(z, hook, head_idx=head):
            z = z.clone()
            z[:, :, head_idx, :] = 0.0
            return z

        fwd_hooks.append((hook_name, ablate_head))

    ablated_logits = model.run_with_hooks(test_neg_toks, fwd_hooks=fwd_hooks)
    ablated = sentiment_metric(ablated_logits).item()

    print(f"After ablation metric: {ablated:+.4f}")
    print(f"Δ metric (ablated - baseline): {ablated - base:+.4f}")
