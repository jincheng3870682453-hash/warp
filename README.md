# JEPA Engine

A PyTorch model that predicts motion from three frames of video. [中文](README.zh-CN.md)

Both balls are moving right. One is about to turn back.

Put your thumb over the first column. You’ve just covered every clue.

![Two three-frame clips, A and B, enlarged around the white ball. Only the first column differs. Which ball turns back?](assets/social-preview.png)

<details>
<summary><strong>Play the next eight frames</strong></summary>

![The simulator plays both endings. A speeds up to the right. B slows, turns and travels left.](assets/turnback.gif)

**B turns back.** The yellow marks stay put. Watch how far each ball moves to the right between frames:

| Clip | First move | Second move |
| :--- | ---: | ---: |
| A | 0.13 px | 0.54 px |
| B | 0.95 px | 0.54 px |

A is picking up speed. B is braking. In the first frame their horizontal positions differ by **0.83 pixels**. Eight frames past the last input, the gap is **29.74 pixels**.

These are [simulator frames](scripts/generate_logo.py), cropped around the brightest ball. The model gets the full 64 × 64 scene.

</details>

## How well can a model call it?

**JEPA Engine matched 90.6% of the pairs eight frames ahead.** A linear predictor with the same three frame embeddings scored 82.7%.

We made 1,024 pairs of simulated three-ball clips. Within each pair, the last two frames are identical down to the pixel. Only the first frame gives away the difference in acceleration.

The model watches each clip separately and predicts a future embedding. Then we give the scorer two real endings. It tries both assignments and picks the one with the lower total squared error. A tie earns half a point.

| Pair matching | 4 frames ahead | 8 frames ahead |
| :--- | ---: | ---: |
| Copy the last frame | 50.0% | 50.0% |
| Linear predictor, three frames | 98.1% | 82.7% |
| **JEPA Engine · WideMJEPA** | **99.1%** | **90.6%** |

How far off was the forecast? At eight frames, the error in the group’s brightness-weighted center fell from **6.39 px** for a frozen frame to **4.24 px** for WideMJEPA. We report per-axis RMSE. Both metrics are averages over three model seeds.

[Raw scores](results/solve_v2/scores.json) · [Scoring code](mjepa/forks.py) · [Model weights](results/solve_v2)

## Check the numbers

Python 3.10+ is enough to read the archived scores. Find the pair scores under `h4` and `h8` → `mean_of_seeds` → `match`.

```bash
git clone --single-branch --branch wide-key-head https://github.com/jincheng3870682453-hash/warp.git
cd warp
python -m mjepa.frozen_archive results/solve_v2/scores.json
```

To work with the PyTorch model and run the motion tests:

```bash
python -m pip install -e .
python -m unittest test_mjepa_solve test_mjepa_frozen test_mjepa_frozen_readout
```

## Inside the predictor

During [training](mjepa/scratch.py), the model sees ordinary videos. The paired clips come out at test time. The predictor learns from pixels. We use coordinates and motion parameters to make the videos and measure the results.

[WideMJEPA](mjepa/core.py) keeps all three frame embeddings available to the prediction head alongside its motion features. We freeze the encoder and [fit a separate head](mjepa/solve.py) for each horizon: 1, 2, 4 and 8 frames. The eight-frame forecast takes one pass.

## More experiments

- [Weak signals in noise](docs/benchmarks.md) · At β = 0.05, a linear probe identified the hidden mode with **97.5%** accuracy across three simulated worlds and four seeds per world.
- [WARP](warp.py) · Learn which action changes which part of a system. Start with the [two-switch experiment](test_warp.py).
- [Multimodal training](warpjepa/) · Vision, text, audio and video encoders, with a [sample configuration](configs/omni_smoke.json).

[Reproduction guide](docs/reproduction.md) · [Research notes](technical-report.md) · [Data release](https://github.com/jincheng3870682453-hash/warp/releases/tag/v0.5.0) · [Changelog](CHANGELOG.md) · [License: MITNC-1.0](LICENSE)
