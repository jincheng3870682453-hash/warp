# JEPA 环境反馈：文件清单与读回

根目录 G:\JPEA；source 为只读原件，artifact 为本轮交付。二进制按首行前 12 字节十六进制展示；原始首行字节数、首行哈希在 verification.jsonl。清单自身在核验记录登记，核验记录本身的最终哈希在回复给出，避免循环引用。

|角色|相对路径（末项为文件名）|字节|SHA-256|首行或文件头|
|---|---|---:|---|---|
| source | mjepa/core.py | 12052 | 6d8871240293907e9566ec6462b6f0d8b1da1589113e2bba8361f379b87f86c1 | # -*- coding: utf-8 -*- |
| source | research/jepa_turn_h8/candidate.py | 11062 | 0791cde8efe4f4a2d51913e39f680b8518e370f6cf97e8dc6de5b1af5bac57d7 | """Frozen WideMJEPA + confidence-gated spatial memory, signed solve_v2 only. |
| source | results/solve_v2/wide_s0.pt | 5081289 | 0b159beded3ea34a0d8c74717531763fda5ee4ce90c4e2313d03ddfdfcfb169e | binary header 504b03040000080800000000 |
| source | results/solve_v2/wide_s1.pt | 5081289 | 380a739d0e10b2480559ff1f92d27242735470eaf3986cb74e1c77bc8d722f87 | binary header 504b03040000080800000000 |
| source | results/solve_v2/wide_s2.pt | 5081289 | 088d239e3b644558d85fd16d9b98ce9f629628c385508650db4842ea96814d87 | binary header 504b03040000080800000000 |
| artifact | research/jepa_env_loop/aligned.py | 2994 | af3b2e308642ac8dacca72ef372b5552055061f2dcb720aadc9cca3c34d70a1b | """Post-hoc sensitivity: remove the student vs teacher present-frame calibration gap.""" |
| artifact | research/jepa_env_loop/aligned_episodes.json | 92442 | 8b05e337b08433c170dca5bcdd61d1e61b2db578083fc205865cbebc5f665a2d | [ |
| artifact | research/jepa_env_loop/aligned_summary.json | 9502 | 2bd76a0a9dbd26f925ba20b9a67fb88699bbb7b3debb9aa1d212c12218ef9881 | { |
| artifact | research/jepa_env_loop/bank.py | 5021 | c6afe0dd6da0a65c35368cd331f4bdd858d6329ce3f56957291a1024dd0f63ea | """Unlabelled replay bank. Compute a WideMJEPA h8 head from previous episodes only.""" |
| artifact | research/jepa_env_loop/causal_check.json | 8931 | 5a2cc380f8f61a8e03721fe1fca7e3cde725cf2e7126a3464358f95c0250d828 | { |
| artifact | research/jepa_env_loop/causal_check.py | 3930 | 91532fa32eae3f15f95f9c82c69a2037a7231d530e9eca2a7b05a54f8923c9a1 | """Independent per-frame check. Settle previous forecasts now, then issue new ones.""" |
| artifact | research/jepa_env_loop/changes.diff | 98763 | 3a3c947e5d4f2514a9cb29fc8dee8b7b75bd9a7743b2ec85acfcc258c5fc5ce3 | --- /dev/null |
| artifact | research/jepa_env_loop/checkpoint.py | 2408 | 2fd4f0b22fbfb4ca87f64277dba2cdc5813d528c778bf2ab30fa67c97ddce5f0 | """Export a usable, standalone WideMJEPA copy and verify its exact changed tensor.""" |
| artifact | research/jepa_env_loop/checkpoint_diff.json | 624 | 29e7f6e12a461d49d09d1423dc2819e1e0bd1b8d4ed77c89b5564aaece985854 | { |
| artifact | research/jepa_env_loop/coffee.npz | 42697870 | 57d03d7f33f47ffd8f63c69a7d529ed7298eb98b1f30f7abb1240deb8d9a965b | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/cups_open.npz | 32353820 | 440137c4a649eb7d9b3158950f372f651a606373faa1c56a9e129e97fc0b007d | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/data.py | 5671 | adfbf89bf1d0cc4a88e9df9897ff8c04dda1e16522a98481054e2cc2714b5232 | """Ingest only silent ALOHA cam_high episodes, at native timestamps, for local experiments.""" |
| artifact | research/jepa_env_loop/deadline.py | 6981 | 6ac7691a173c2c200faa7c54929e7cfdc112859967230f8bc1ee099398888e78 | """Reforecast identical targets at different decision deadlines (no feedback from the future).""" |
| artifact | research/jepa_env_loop/deadline_episodes.json | 92524 | 1b217778b679e17711072096505c5385eaf05b397c7db05b54ee88dff2213e93 | [ |
| artifact | research/jepa_env_loop/deadline_lock.json | 1704 | 6a1b829f3ebeb62a3b3c939d236504b0eb4c217dfe7b61a931b12f8411f0b9d3 | { |
| artifact | research/jepa_env_loop/deadline_summary.json | 9499 | 55f330bbfa32a2edea1ca49333607ff08b7ee105f61bab97e886605d70ffa0d0 | { |
| artifact | research/jepa_env_loop/episodes.json | 79964 | 705ff3c4a02196f705c150e0dbd53ba62232a1fae95cb48423b28deef02cf68d | [ |
| artifact | research/jepa_env_loop/experiment.py | 9556 | a06a5265bc0d4831b9fae4526bb349a6475248980d5c9f19be62a857d872f934 | """Episode-wise A -> B trial and fixed, disjoint evaluation of h8 forecast errors.""" |
| artifact | research/jepa_env_loop/extra.py | 2045 | 22812f59f6903f9ecb65bf9d2a90aeffc4cd3710c8651206430535ad346c4a47 | """Two additional disjoint public domains for a prospective unlabeled replication.""" |
| artifact | research/jepa_env_loop/extra_sources.json | 17634 | 3306a71f7d3e67ba17546874c175af8abaa75eb9ad0fd793090f80dcaadbdf3e | { |
| artifact | research/jepa_env_loop/fresh.py | 1957 | 8bcb3790fec836aa73b2bcff73d777dfc9505dcda5ff5d7c3d01cdc3502318f2 | """Prospective cold-start episodes 24..35; same cameras, no video reused from the two prior trials.""" |
| artifact | research/jepa_env_loop/fresh_screw_driver.npz | 7743280 | 0d6e84059fe88833e3db20dca8dc4ca39d2b28afea4d9b4a2d64ecb78a60baf7 | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/fresh_sources.json | 9386 | 876916e05150357d84009782c15129477af809aaa0f99e3efb9fb2cddf0541a5 | { |
| artifact | research/jepa_env_loop/fresh_towel.npz | 8579203 | 6d9f3fd15dc9e433bf69253f1c54978855ac2092f087fe65d57f8fbf3bf8e489 | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/guarded.py | 2397 | 47419d282f72d60904b480fdad93d31d314e07ee6a812acc068272e915ae6348 | """Within-episode trust from matured errors. Raw predictions are never rewritten.""" |
| artifact | research/jepa_env_loop/heads_s0.npz | 2962065 | 337470b1dfbe18b7e8ee4311c72343ad41dc38e7f93a652a191560d6f4291254 | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/heads_s1.npz | 3210618 | 4d9556eb3eb05ff6759585eaa267b6b25642f9d667b685ae64314dd70464e5f6 | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/heads_s2.npz | 3182274 | 570d99dbb9a2dea71f036ee06d2c43e4d12941ccaeb1f56885099d1115155636 | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/loop.py | 5441 | 5713f014744778152c50a2ac8a951013f1ca05eeffa27deba2a1781eb7859559 | """Causal three-frame features and delayed episode feedback for WideMJEPA's h8 head.""" |
| artifact | research/jepa_env_loop/online.py | 5580 | 6763af9e00513c7403f28064028e6430e748b3e8358a28ec8ee232b489c345dc | """Frame API and replay CLI: learn a change relative to the latest teacher observation.""" |
| artifact | research/jepa_env_loop/protocol.json | 2352 | bb542f9243e0194c99c0b7bd10a8cd6fec8471648d786f67d7399b36f56c10cc | { |
| artifact | research/jepa_env_loop/README.md | 9228 | 34582019dbbc7b08d89b67ce1cdf4247acb7c7c3d8f7398d53359826c6331d3d | # 同一个目标，什么时候必须做决定？——JEPA 实拍反馈实验 |
| artifact | research/jepa_env_loop/replicate.py | 6200 | 2b446897f6c906edae16672c351d61d72ea1a7c9cbd9939ba9cbabfee550211c | """Prospective replication: random mix of two new tasks, no task labels fed to any head.""" |
| artifact | research/jepa_env_loop/replication_episodes.json | 72226 | b796bc826798897e1b1553efc1769811c3c8421729011ed6f7bc08da921d1364 | [ |
| artifact | research/jepa_env_loop/replication_lock.json | 3810 | 3615f08a395e03a3d57c1c95fad1b87fe0c9b547c39fcb0f4d9e16194405dcc2 | { |
| artifact | research/jepa_env_loop/replication_summary.json | 6637 | 3aa6116f12a89922bdcc5f48113a27650a7f74e62f2d5078e546cad127a7ba11 | { |
| artifact | research/jepa_env_loop/rollback.py | 2229 | c035fc0ab76e6bee4e26e45d5e331cc57b1cbea1d57e77d96e4bd6a35b03dcd1 | """Restore source bytes onto a disposable copy of the adjusted checkpoint; never write live files.""" |
| artifact | research/jepa_env_loop/rollback_check.json | 463 | 944e5c7daa453316243d568eb2ae556799387ff6e5686ca6d85bd2e16ffc09a8 | { |
| artifact | research/jepa_env_loop/score.py | 3431 | b8e774fa503c768fd2868e61d60dcca0395a5f1b7e7b80429e325a866345de90 | """Report paired episode-level errors. Positive percentages favor the first named method.""" |
| artifact | research/jepa_env_loop/screw_driver.json | 8590 | 8b5e0aac4ca308c13938a7adab9c13c07be9578ceecc4b710bf48270a2575719 | { |
| artifact | research/jepa_env_loop/screw_driver.npz | 15551557 | 8f6563d7654ac24d552ddf37d45496cba16a10b55afbd0404255c53e201dc04b | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/sources.json | 26596 | d839c7b1e6471bb239fe064427cec6a9a1c9e8035a4aa84352947c6ad66065a2 | { |
| artifact | research/jepa_env_loop/stream.py | 4871 | cdcb734002c74132e43e9095298b0da5c8228e911765b71787d5eac70f623767 | """Frame-by-frame replay, or pass --input [episodes,time,64,64] uint8 .npy from a 50Hz camera.""" |
| artifact | research/jepa_env_loop/stream_check.json | 49147 | 6f0a8d3fc7586dbcd644d127a41e2a7f95d32790b8cf9371a5ba77e242ddd7ce | [ |
| artifact | research/jepa_env_loop/summary.json | 11491 | 985b7e7c6a784de8262cd44cd0fc9f416d38aa6969d97447340b8bfcffdbc38f | { |
| artifact | research/jepa_env_loop/test_loop.py | 5363 | f0225c93a0f092bc654090d5f03c2bad641648d63148cd3f13d13e69017785e3 | """Reproducible causal, training, installation and split checks. No test tuning.""" |
| artifact | research/jepa_env_loop/test_online.py | 2885 | fe50da1ccfbc52b8ffd3f270fd38d1ef0c19a41baf3690fbe49c985d8c7148ef | """Verify the single-frame application against batch outputs and delayed update rules.""" |
| artifact | research/jepa_env_loop/test_replay.py | 4459 | d243938df1e0d08a928bfe76ee45f8f369d5a250797c1679d94a342d4bc970d6 | """Causality and integrity checks for retrieval, stream adaptation and matched cutoffs.""" |
| artifact | research/jepa_env_loop/towel.json | 8374 | 5c050c6c5d2da347dddc44c899479646f2203643353c2ff1e0c3320f1aea4e45 | { |
| artifact | research/jepa_env_loop/towel.npz | 20681169 | 60e44895b26f7500b76de254fe92c3356a6694155971c5da5eb8fda4203ccf9c | binary header 504b03042d00000008000000 |
| artifact | research/jepa_env_loop/training.json | 69390 | 2359c36a070d0eac06c5a9e65cb9fcbbe862d2b6db70c597e622aec1ee5f0f9a | { |
| artifact | research/jepa_env_loop/verify.py | 2432 | 26c756fb9d967c8d5292627c0d697a86e933bda28c70ad33e2c78dbe15930ae9 | """Executable final verification; commands run in child processes, with stdout/stderr separate.""" |
| artifact | research/jepa_env_loop/wide_AB_s0.pt | 5080649 | f47bcd4042b02ae2fdea91c3f02f192da162b25a2fc6e6c4aca5ca987fdc08fe | binary header 504b03040000080800000000 |
