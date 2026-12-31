# JEPA 误差归因 · 原件与产物读回

相对 G:\JPEA。二进制为首行前 12 字节十六进制。完整首行长度与哈希见 verification.jsonl。清单和记录自身以最终回执为准。

|角色|文件|字节|SHA-256|首行|
|---|---|---:|---|---|
|源|[core.py](../../mjepa/core.py)|12052|6d8871240293907e9566ec6462b6f0d8b1da1589113e2bba8361f379b87f86c1|# -*- coding: utf-8 -*-|
|源|[world.py](../../mjepa/world.py)|5781|b19eb7754acc21b919bec0897e0a6d348ab91057bf315a51093c5bd523f521ad|# -*- coding: utf-8 -*-|
|源|[wide_s0.pt](../../results/solve_v2/wide_s0.pt)|5081289|0b159beded3ea34a0d8c74717531763fda5ee4ce90c4e2313d03ddfdfcfb169e|504b03040000080800000000|
|源|[wide_s1.pt](../../results/solve_v2/wide_s1.pt)|5081289|380a739d0e10b2480559ff1f92d27242735470eaf3986cb74e1c77bc8d722f87|504b03040000080800000000|
|源|[wide_s2.pt](../../results/solve_v2/wide_s2.pt)|5081289|088d239e3b644558d85fd16d9b98ce9f629628c385508650db4842ea96814d87|504b03040000080800000000|
|源|[bridge.py](../../research/jepa_state_bridge/bridge.py)|3486|59a4dd50009f95baebfa197879daf7ad5eaa7a9929e5f58e1a79d15a058cc58f|"""Opt-in temporal adapter for a frozen WideMJEPA. No target, labels or pair index at inference."""|
|源|[bridge_s0.pt](../../research/jepa_state_bridge/bridge_s0.pt)|269880|c1a7b7fc6329100335192404dab874526d44736aae094022aba5849b2dbaa50c|504b03040000080800000000|
|源|[bridge_s1.pt](../../research/jepa_state_bridge/bridge_s1.pt)|269880|4a07dc00706d92a56f2d4eb52fe436a4fa82b96a078f1a645c885e52c73fa45c|504b03040000080800000000|
|源|[bridge_s2.pt](../../research/jepa_state_bridge/bridge_s2.pt)|269880|0a823f68e3897ea7a4c32e9da2674ce9f3177b964684fa23678e763d5bdd3227|504b03040000080800000000|
|源|[cups_open.npz](../../research/jepa_env_loop/cups_open.npz)|32353820|440137c4a649eb7d9b3158950f372f651a606373faa1c56a9e129e97fc0b007d|504b03042d00000008000000|
|源|[coffee.npz](../../research/jepa_env_loop/coffee.npz)|42697870|57d03d7f33f47ffd8f63c69a7d529ed7298eb98b1f30f7abb1240deb8d9a965b|504b03042d00000008000000|
|源|[fresh_screw_driver.npz](../../research/jepa_env_loop/fresh_screw_driver.npz)|7743280|0d6e84059fe88833e3db20dca8dc4ca39d2b28afea4d9b4a2d64ecb78a60baf7|504b03042d00000008000000|
|源|[fresh_towel.npz](../../research/jepa_env_loop/fresh_towel.npz)|8579203|6d9f3fd15dc9e433bf69253f1c54978855ac2092f087fe65d57f8fbf3bf8e489|504b03042d00000008000000|
|新增|[analysis.py](../../research/jepa_attribution/analysis.py)|3687|95e093226fc5df193039dd2925247c9bea33e53657fb439e9c40fb0c9963ed10|"""Intersection gates with paired world-level intervals, not frame-level pseudoreplication."""|
|新增|[anchor.py](../../research/jepa_attribution/anchor.py)|3178|e2cdf21be954ef2e274bae97e9e39d466e682a079eac956f6f16890546bfce43|"""One optional persistent turn estimate. Never receives a switch time or clean target."""|
|新增|[audit.py](../../research/jepa_attribution/audit.py)|4599|32762f496080f3f55e229cafffb72eff4df26296e94310673c7187a5e3b3e539|"""Append command outcomes, source and artifact receipts; never change live weights."""|
|新增|[bank.json](../../research/jepa_attribution/bank.json)|6484|5c73346947e27b7b28ea3b4bc8ae53a7daeb3ff523316fdd1185895111253852|{|
|新增|[bank.npz](../../research/jepa_attribution/bank.npz)|197848|ec198afb1f621df18c3d3334e0026f301a389e50a3860a51ddb1c2e4052e0015|504b03042d00000008000000|
|新增|[bank_lock.json](../../research/jepa_attribution/bank_lock.json)|1340|e65ddf077637d466d208828d47dfec74b1d75ed0ea529f826717f56a7b408c1a|{|
|新增|[baselines.py](../../research/jepa_attribution/baselines.py)|2241|388af9395ae71a939ecd811804d9b5615863f9951a91b152d0bd16b26a6aef46|"""Classical causal controls, each tuned by validation prediction error only."""|
|新增|[challenge.py](../../research/jepa_attribution/challenge.py)|8908|6d425462ad8846f818b9f8ba85101f0c4d575eb2ff59970252a2a1b114a91da9|"""No reset: update one active angle and retain its predecessor from observed fit quality."""|
|新增|[changes.diff](../../research/jepa_attribution/changes.diff)|112238|2f1b2908c9a005d17d8204f19097153fa2f4f12891658a4de46f0f38534ea9cf|diff --git a/research/jepa_attribution/analysis.py b/research/jepa_attribution/analysis.py|
|新增|[demo.py](../../research/jepa_attribution/demo.py)|3279|6cc7d6bf6d7b3bb12b9317d315eef5c402cddb6cda0c5eb99154875030c8b401|"""Frame-at-a-time version of the two-slot experiment. No event time or world metadata."""|
|新增|[error_s0.pt](../../research/jepa_attribution/error_s0.pt)|98339|3e1bcad3cb6542832bcabb8be461fbe12a867c5050ecd13e7f2300f354033a1c|504b03040000080800000000|
|新增|[error_s1.pt](../../research/jepa_attribution/error_s1.pt)|98339|0afbc6b65b1fd1133ef49f053c8befb0b774322227f43e02f0522aeb0260db26|504b03040000080800000000|
|新增|[error_s2.pt](../../research/jepa_attribution/error_s2.pt)|98339|ecb4f737b9dc79bdf721b7cb7fb6103f8a1c5d700a245505f82f9fa7cd1856cb|504b03040000080800000000|
|新增|[evaluate.py](../../research/jepa_attribution/evaluate.py)|4809|d4d85987988405176822aab0182a31738fb1a95d42a171d7416595a9c589cc6d|"""Paired prequential scoring. No future, event marker, group or control flag to the agent."""|
|新增|[evidence.png](../../research/jepa_attribution/evidence.png)|187370|741dab4d3f01fb53fc2e10d4320b335bfbe3cccfe252982a084ec540e7ef043d|89504e470d|
|新增|[extra.json](../../research/jepa_attribution/extra.json)|5575|d8ab6a1ded95d329af4aaea4993cc3e0dcc4060812c28dfbb7b9a5df4bd7a89d|{|
|新增|[extra.npz](../../research/jepa_attribution/extra.npz)|561005|991c89f70baf172ce588dc59556511a09c152135fd713f2f80183210f93381a4|504b03042d00000008000000|
|新增|[extra.py](../../research/jepa_attribution/extra.py)|2072|649838409b1265c6bf47a750060707b4e0e3d78f0a4c2110a0d6228a5543529c|"""Post-hoc: do the full 46-tick effects survive on the earlier trial's two holdouts?"""|
|新增|[figure.py](../../research/jepa_attribution/figure.py)|3569|1865ca2c3a3e829810a35d27158bd67cd3198202c5c92f2e38d9c4d314164f22|"""Render the locked two-slot experiment from the measured bank.json, no model fitting."""|
|新增|[independent.json](../../research/jepa_attribution/independent.json)|1451|59e54e43526e23292e64cb312092d13e65abf13ad3157f9a5da762e0b834d41f|{|
|新增|[independent.npz](../../research/jepa_attribution/independent.npz)|560316|65730d034abf98b8873480b7ac8c58f4e2ab1a3ac8448612d74d2d438a29a78a|504b03042d00000008000000|
|新增|[independent.py](../../research/jepa_attribution/independent.py)|4354|25e87756c4c57572f49d889033c0fe7c12c496cc8e83b6db8ca3b55aa11d1824|"""Independent NumPy scoring, sensor substitution and a missed episode boundary (post hoc)."""|
|新增|[limits.json](../../research/jepa_attribution/limits.json)|8121|f3ef390a18515649d028cdd66583f0b562876b1462a70d7051b755f09438d81d|{|
|新增|[limits.npz](../../research/jepa_attribution/limits.npz)|220628|36e9d41b46177e7402b8181259b7c05ad410103bae70879e0cadd133d0c2a587|504b03042d00000008000000|
|新增|[limits.py](../../research/jepa_attribution/limits.py)|6437|427bf3dd75e2c5c34e993ba643ef0b4322ec41f8aaac100f5f154d3e8de0d516|"""Paired prefix intervention and an observationally indistinguishable camera, exploratory."""|
|新增|[lock.json](../../research/jepa_attribution/lock.json)|5223|5b897a046ee7692a6e3683864ed8f7dae1a27fe2c28a65c74ab321802cc37736|{|
|新增|[model.py](../../research/jepa_attribution/model.py)|4839|46fc1d2f04b5c8983bb8e40ce8730266e77bac4cca54b7175f81d292e69042c1|"""Causal two-level forecaster. Only observed image codes enter, never targets or events."""|
|新增|[README.md](../../research/jepa_attribution/README.md)|10577|7f8ae536fc1c3719b4ff1479fe45c778596c0edbc7a6139c36fb66862abc2efc|# JEPA 预测误差归因：什么时候保留旧规律，什么时候换？|
|新增|[reproduce.py](../../research/jepa_attribution/reproduce.py)|1853|032a17f52f0c8e085e7fe82c743e768edbd6dc0e5cf533c18de16a0980694f41|"""Deterministic execution adapter for the pinned CUDA median call; no protocol edits."""|
|新增|[results.json](../../research/jepa_attribution/results.json)|29640|0b8461b398013824084f03e0324cd76c06157a0062b5dd02d6fdb9f0e9efac15|{|
|新增|[rollback.py](../../research/jepa_attribution/rollback.py)|1758|a49cde77a0b1c148014031d16043fc6b78db207d50c5146c780ee19885ba717e|"""Rebuild the exact round-start experiment tree in a new, isolated directory only."""|
|新增|[shift_s0.json](../../research/jepa_attribution/shift_s0.json)|625|fbf59e630e1b7255bb0a2b726511049c1dd0a505752b9921a1cffc5bdccc26cb|{|
|新增|[shift_s0.npz](../../research/jepa_attribution/shift_s0.npz)|1134303|59f6d859774ad3ac997bda22ead4049d50e4f106498b6f8a2ad42d4e03f3c931|504b03042d00000008000000|
|新增|[shift_s1.json](../../research/jepa_attribution/shift_s1.json)|625|5e3969f578afe30fc01aaab636151dde704bf89791d76e5a69536367652c8bcc|{|
|新增|[shift_s1.npz](../../research/jepa_attribution/shift_s1.npz)|1133216|a917b26da5a696d5a1a36252bcbcb9ac9dcdb0d8c4b6409f2486298aaf4e876c|504b03042d00000008000000|
|新增|[shift_s2.json](../../research/jepa_attribution/shift_s2.json)|626|7c541ba60de924431890a6bb96e0901e7bd629716ce8bebb2f5730d3574f78f3|{|
|新增|[shift_s2.npz](../../research/jepa_attribution/shift_s2.npz)|1133947|4e37fa00254396158246cfbe8864a030b7fd34b5b060eb1447d047d03de6d1b0|504b03042d00000008000000|
|新增|[study.py](../../research/jepa_attribution/study.py)|7068|ab56ea62c98134789144e29115e1bb158839f4bb4861eacb601534e74ea04893|"""One write-once training run, fixed validation and paired holdouts."""|
|新增|[test_error.py](../../research/jepa_attribution/test_error.py)|3678|8b8a87553041a10f50b4d22e14c474ccf1ff7fef649a5f78b41675739d88f472|"""Structural and noninterference tests, on streams outside the evaluation seeds."""|
|新增|[test_s0.json](../../research/jepa_attribution/test_s0.json)|626|6f087a79f66788e61e1266fc066356863dc5b890b9fa64474f70160387a82436|{|
|新增|[test_s0.npz](../../research/jepa_attribution/test_s0.npz)|1106264|f2f575a1b3897bfa11afe635ccd23c12139c215abc36364f1eaf5bb98d601054|504b03042d00000008000000|
|新增|[test_s1.json](../../research/jepa_attribution/test_s1.json)|626|c6c23d8efe0c49e5fc1b8a5347ab305ffe50d82100428b9ed31faead88a9c8d7|{|
|新增|[test_s1.npz](../../research/jepa_attribution/test_s1.npz)|1106611|761e7343793cef9c3e52ec40d880c35d9c9e1362ea94c0f80ff32f90922eaa25|504b03042d00000008000000|
|新增|[test_s2.json](../../research/jepa_attribution/test_s2.json)|626|b821fea1ef358bac05638a5a4f4d7b41465d5368a9a936aa2e8ca8bed2ea249d|{|
|新增|[test_s2.npz](../../research/jepa_attribution/test_s2.npz)|1107328|701b5ccaf34affa6de15369fbedf603d1508f7717477207bace3a1bd1d42c6f4|504b03042d00000008000000|
|新增|[train_s0.json](../../research/jepa_attribution/train_s0.json)|3130|a8576a5632428434f23ce49326feaab30ac4f8bf974f3788782bfdfb2ca30253|{|
|新增|[train_s1.json](../../research/jepa_attribution/train_s1.json)|3115|7ddd3296612dab0650347e79bee385597f7cb4e6bee4f2b434d8ac36e092976c|{|
|新增|[train_s2.json](../../research/jepa_attribution/train_s2.json)|3126|e0040be1dd75b6b4033e0f1c7f2925e97a9c2003072a7aa3eb38758c2cf10689|{|
|新增|[trial.json](../../research/jepa_attribution/trial.json)|43252|d626ae868b2b16d6c9e1c0aeb8e2527ef41b70c013960223c4b30f44ffb05ab6|{|
|新增|[trial.py](../../research/jepa_attribution/trial.py)|8719|5f32ea007eefec4bfec7305f690e23dc3410b24f31e6614d28d94455b6124ecb|"""Prospective replication with a retained one-angle register. Never replaces results.json."""|
|新增|[trial_lock.json](../../research/jepa_attribution/trial_lock.json)|2745|5910631a814ffa5d587fd02d441b2a7e2ea94c23df552d9ee1704fdebf1a7f51|{|
|新增|[trial_shift.npz](../../research/jepa_attribution/trial_shift.npz)|4411845|df94bd6f8fd27beb9a2f9537f43fac782e6f458bed7cda1d36183462c35f27d6|504b03042d00000008000000|
|新增|[trial_test.npz](../../research/jepa_attribution/trial_test.npz)|4256928|b326001daf640829d658de7b66feea687099b285b02a67b6615ebff4b82059fc|504b03042d00000008000000|
|新增|[verify.py](../../research/jepa_attribution/verify.py)|3360|40bc0861cf5dce046fbcdd8df626bd42d0bcb4b6bc0562a6ae465590444d3ce8|"""Verify source bindings, replay aggregate gates, and check every retained measurement."""|
|新增|[vision.py](../../research/jepa_attribution/vision.py)|2403|c1e1e26af727bea79ce73dfc611143b0401081c7989a95b8abab20e734622edd|"""Frozen JEPA spatial moment readout learned from static images, without physical labels."""|
|新增|[worlds.py](../../research/jepa_attribution/worlds.py)|4791|7bc6b5d6c966618f8bc6fc262127435eb66bb8e536f221f32562bc0ccbd7b17d|"""Common-shock simulator: pure observations can be identical despite different causes."""|
