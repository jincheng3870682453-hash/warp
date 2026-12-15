# WARP: don't predict the next token. Predict what changes after an action.

I gave this idea a name: WARP.

LLMs predict the next token. I wanted to try something else: don't predict tokens, don't reconstruct pixels — just predict how the latent state changes after you take an action.

One equation:

ẑ'ᵢ = zᵢ + φᵢ(zᵢ, a)

One loss: prediction error + anti-collapse Cov(z)≈I + group sparsity on the action weights. No attention. No tokenizer.

I ran a tiny test: two factors, two binary actions, 36 possible (state, action) pairs. Trained on 16, held out 12 combinations it had never seen. After 500 steps, it got all 12 held-out cases right. The latent didn't collapse (effective rank 3.95/4), and the learned action gates came out exactly diagonal — it figured out on its own that action 0 only affects factor 0.

Obviously this is a toy. Not AGI, and I'm not claiming JEPA is solved. But it runs, it has unit tests, and it's reproducible: [repo link]
