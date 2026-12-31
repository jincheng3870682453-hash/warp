# JEPA 状态实验 · 原件与产物读回

相对 G:\JPEA。二进制为首行前 12 字节十六进制。完整首行长度与哈希见 verification.jsonl。清单和记录自身以最终回执为准。

|角色|文件|字节|SHA-256|首行|
|---|---|---:|---|---|
|源|[core.py](../../mjepa/core.py)|12052|6d8871240293907e9566ec6462b6f0d8b1da1589113e2bba8361f379b87f86c1|# -*- coding: utf-8 -*-|
|源|[world.py](../../mjepa/world.py)|5781|b19eb7754acc21b919bec0897e0a6d348ab91057bf315a51093c5bd523f521ad|# -*- coding: utf-8 -*-|
|源|[wide_s0.pt](../../results/solve_v2/wide_s0.pt)|5081289|0b159beded3ea34a0d8c74717531763fda5ee4ce90c4e2313d03ddfdfcfb169e|504b03040000080800000000|
|源|[wide_s1.pt](../../results/solve_v2/wide_s1.pt)|5081289|380a739d0e10b2480559ff1f92d27242735470eaf3986cb74e1c77bc8d722f87|504b03040000080800000000|
|源|[wide_s2.pt](../../results/solve_v2/wide_s2.pt)|5081289|088d239e3b644558d85fd16d9b98ce9f629628c385508650db4842ea96814d87|504b03040000080800000000|
|新增|[ablation.json](../../research/jepa_state_bridge/ablation.json)|1696|b0f0da61b475b0cce3c9de3ab310c41bb8bb6532dd0aedbeb2abf230ee38f386|{|
|新增|[ablation.py](../../research/jepa_state_bridge/ablation.py)|4468|a323ef68cf07e737ff6d8d30a71f8a70f0464b310a17b48b1cac0b4614093126|"""On new worlds, separate hardwired differencing from fitting and fixed-window history access."""|
|新增|[ablation_lock.json](../../research/jepa_state_bridge/ablation_lock.json)|1040|fb722d3fefd919db75700b0627505fa2f0482d99406e1ccb8181e6802cd43e77|{|
|新增|[ablation_rows.npz](../../research/jepa_state_bridge/ablation_rows.npz)|154921|12fd191712b823f22891951cd80cc5cbdd004227d750f7283c7f0080678bdada|504b03042d00000008000000|
|新增|[audit.py](../../research/jepa_state_bridge/audit.py)|4271|aa12e8f5c351366d6d27dd61748535584b938f4aeed897ef44908affeed852e7|"""Append command outcomes, source and artifact receipts; never change live weights."""|
|新增|[bridge.py](../../research/jepa_state_bridge/bridge.py)|3486|59a4dd50009f95baebfa197879daf7ad5eaa7a9929e5f58e1a79d15a058cc58f|"""Opt-in temporal adapter for a frozen WideMJEPA. No target, labels or pair index at inference."""|
|新增|[bridge_s0.pt](../../research/jepa_state_bridge/bridge_s0.pt)|269880|c1a7b7fc6329100335192404dab874526d44736aae094022aba5849b2dbaa50c|504b03040000080800000000|
|新增|[bridge_s1.pt](../../research/jepa_state_bridge/bridge_s1.pt)|269880|4a07dc00706d92a56f2d4eb52fe436a4fa82b96a078f1a645c885e52c73fa45c|504b03040000080800000000|
|新增|[bridge_s2.pt](../../research/jepa_state_bridge/bridge_s2.pt)|269880|0a823f68e3897ea7a4c32e9da2674ce9f3177b964684fa23678e763d5bdd3227|504b03040000080800000000|
|新增|[challenge.json](../../research/jepa_state_bridge/challenge.json)|6476|fd276b88f2fa27591ea0e9c0b2f209cd14f467138dde87b0a3f9660e6856ed96|{|
|新增|[challenge.py](../../research/jepa_state_bridge/challenge.py)|5374|c56e9fa8353f243e871f10c3fc536c141fba4b8a383bfd98a2dc23709144f120|"""Independent follow-up on World.step: does a causal reset decision help after reappearance?"""|
|新增|[challenge_lock.json](../../research/jepa_state_bridge/challenge_lock.json)|1488|1dc70e64ecb598d96957255b7db7f1fe6d08e7ccfc7ccebee796a0d649aaac99|{|
|新增|[challenge_rows.npz](../../research/jepa_state_bridge/challenge_rows.npz)|712420|f49aa2b7d338baae22df8bbb75b7506d360d96b066b9c0fd819d5a881b530e9c|504b03042d00000008000000|
|新增|[changes.diff](../../research/jepa_state_bridge/changes.diff)|84018|139c7427e9c92a91778bdbf95733b873db5bab679c9971faf06b74cf24893dbb|diff --git a/research/jepa_state_bridge/ablation.py b/research/jepa_state_bridge/ablation.py|
|新增|[demo.py](../../research/jepa_state_bridge/demo.py)|2332|01e0502673058a6f03665320ba54bff650ce47f658fb3419980af838ced05ca4|"""CPU demo: replay one actual pair through two separate streams, no pairing at inference."""|
|新增|[eval_s0.json](../../research/jepa_state_bridge/eval_s0.json)|1201|9cc5398f93235df80687f38d7de82d6d9c35a3592151792b7c91ca4ab064bdb6|{|
|新增|[eval_s1.json](../../research/jepa_state_bridge/eval_s1.json)|1201|2478c673c45dd9155a7e2fd2be67b2c8fa30e1a888ea1977778cdc1bcad653dc|{|
|新增|[eval_s2.json](../../research/jepa_state_bridge/eval_s2.json)|1201|e4648744d34ebd166591bd67194d4ec19338008d093bfdf39128c81cbd281d53|{|
|新增|[evaluate.py](../../research/jepa_state_bridge/evaluate.py)|992|49bfd17bea9cb86ecf04bd445bb03eba7b946bf4ce6e5185cf17603dfec421b2|"""Repair the missing target-encoder import in locked experiment.evaluate; do not re-fit."""|
|新增|[evidence.png](../../research/jepa_state_bridge/evidence.png)|162253|114f7ebc23cf176f82cab8e0d343834c9138d3475c788e3e31d5c942f87e9f39|89504e470d|
|新增|[example.json](../../research/jepa_state_bridge/example.json)|243|78f115d8d70a0ed2c9ad2e19b3a345e532952332ac0dbc36f4756909b72abfa3|{|
|新增|[example_s0.pt](../../research/jepa_state_bridge/example_s0.pt)|5346292|c6c85a8c2dac7dc4e72c9c046583ae0451a7a50f66b792644685ad1b1def0b31|504b03040000080800000000|
|新增|[experiment.py](../../research/jepa_state_bridge/experiment.py)|6619|abf2ab72bbd57e02522438a6d49dcec3a8d7475873ddfc6eb4ce29096e7e8c85|"""Forward interventions. Outcomes are evaluated only after all forecasts have been made."""|
|新增|[figure.py](../../research/jepa_state_bridge/figure.py)|4289|1a71f4fd99a722762f30cf0609b248b4802f771cf48051200654e6b43304e04e|"""Render the first locked pair and measured statistics without inventing predicted video."""|
|新增|[fit_s0.json](../../research/jepa_state_bridge/fit_s0.json)|2536|7b5c1b52827c3fc1711265f700d18e15824f311f68b0cf5296addca6b21adcea|{|
|新增|[fit_s1.json](../../research/jepa_state_bridge/fit_s1.json)|2538|77cba0c5d1c6dd2e2ebcfa41959b2dbf336e223536bf25b73d59ee7c4adcbc1c|{|
|新增|[fit_s2.json](../../research/jepa_state_bridge/fit_s2.json)|2548|99d24ff33cabefa8d69d8bfc3c7aa0aee6b1898cf9896a7b8b167c09ad91c30b|{|
|新增|[gate.py](../../research/jepa_state_bridge/gate.py)|1332|7fa4cc75e0ddecd8b4c8d085413c7977fe7442a14cde18ecab320da6d4b1f6ec|"""Optional first-reappearance gate. Needs one extra old z only while blind."""|
|新增|[independent.json](../../research/jepa_state_bridge/independent.json)|410|54f6f3e6e601421b23dee3debb10e79c7632696f926f82ce88e448aee52bee1e|{|
|新增|[independent.py](../../research/jepa_state_bridge/independent.py)|6242|8e44968f550d06c5a99422871f47d716f1bb6bde8495b175044e174b7c4444d8|"""Independent checks: rebuild streaming predictions, compute error distances via NumPy, check summaries."""|
|新增|[lock.json](../../research/jepa_state_bridge/lock.json)|2749|d8a9b40773d451c38a64b50e9f8528909550ab4a777f743664204072d8e46dfc|{|
|新增|[README.md](../../research/jepa_state_bridge/README.md)|10885|b001778b21b365b3c7d21cbf2728269e44b1d35e8ae7edef004f2e39b5ecba02|# JEPA：最后三帧完全一样，历史还会改变预测吗？|
|新增|[repair.json](../../research/jepa_state_bridge/repair.json)|413|e7962d6d406ac9e85083affae00a78897eed5abf68718c5789a4b4e896d86500|{|
|新增|[reproduction.json](../../research/jepa_state_bridge/reproduction.json)|15051|1159506e5e750a7281c77cbf55051e5c68e629f1872c5c4abbdda8b150d3d8ac|{|
|新增|[rollback.py](../../research/jepa_state_bridge/rollback.py)|4053|f2da07406e259d7065b2eb62f443e1cb6f76e360613ab7f102b653a3e8dcb1f7|"""Byte-exact rollback/re-application of the isolated demonstration checkpoint only."""|
|新增|[rollback_check.json](../../research/jepa_state_bridge/rollback_check.json)|515|6437bd3953fbb7d78c814203060dbf3a38a1033b3b333f7ef84224f75f351d24|{|
|新增|[rows_s0.npz](../../research/jepa_state_bridge/rows_s0.npz)|3860932|a8e24a486e0aabb6122a8adc5a0802be9455a4a62baa62b880bcd224004dfd5a|504b03042d00000008000000|
|新增|[rows_s1.npz](../../research/jepa_state_bridge/rows_s1.npz)|3858308|fb96a022a64f7b1b1194b9874343951e9f0e002fc4966222fe1d3ca2ff5adf79|504b03042d00000008000000|
|新增|[rows_s2.npz](../../research/jepa_state_bridge/rows_s2.npz)|3860917|117bdc4b258d62ed0e0d8896780c07855eac11d067dd2cd066e19c5a56a13409|504b03042d00000008000000|
|新增|[scores.py](../../research/jepa_state_bridge/scores.py)|3808|447c2b048078eaf05dda5df80a1ba48fa236cc1b5c99cac5e038a9664b27d169|"""Pair-cluster bootstrap. Checkpoint means are not independent observations."""|
|新增|[study.py](../../research/jepa_state_bridge/study.py)|6973|1d73e0fcfc92f315989ba6f54440efc33a12d1f9acb575e21e8d0ae3f64c668a|"""Lock before training, fit three adapters on unpaired trajectories, evaluate once per source."""|
|新增|[summary.json](../../research/jepa_state_bridge/summary.json)|58470|0431f481c82c75a818407173058adfcab39bdce8b33832c13d5359aca3eebab8|{|
|新增|[test_bridge.py](../../research/jepa_state_bridge/test_bridge.py)|4047|83e5c90b467e1034d169abb853ae59b63d57488abd6653d767d9b6ccbab38479|"""Fast structural tests. No training cases or confirmatory pairs consumed."""|
|新增|[verify.py](../../research/jepa_state_bridge/verify.py)|3514|bdd0a638668da014c5bb72131ec299fc61c9982f14044f7e462e01ad613322ac|"""Release check: verify pins, results, controls, challenge and the operation trail."""|
|新增|[worlds.py](../../research/jepa_state_bridge/worlds.py)|3432|3256eaaeb3a76e5754d23a22bfe7af91b1392c21b0ccb3cf9f0ea7fe52f88893|"""Trajectory generator. All physics labels stay on the rendering/scoring side."""|
