Which ball turns back, A or B?

Here’s the catch: cover the first column and the two clips are identical, pixel for pixel.

---

B.

It moved 0.95 pixels to the right, then just 0.54. A started at 0.13 and sped up to 0.54.

They’re in the same place, moving the same way. Eight frames later they’re nearly 30 pixels apart horizontally.

---

We trained JEPA Engine on simulated video of three balls in motion. It had to predict what came next from the pixels alone.

At test time we made 1,024 pairs of clips like these. Given two predictions and two real endings, which ending goes with which clip?

---

Eight frames out, the three-frame linear predictor matched 82.7% of pairs. JEPA Engine matched 90.6%.

At four frames it got 99.1%.

Try it with your own model. Video generator, scoring code and weights:

https://github.com/jincheng3870682453-hash/warp/tree/wide-key-head
