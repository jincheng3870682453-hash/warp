"""Audit of OmniJEPA multimodal alignment failure (v0.5).

Reproduces the weak vision/text alignment reported in README section 2.2 and tests the
hypothesis that it is primarily caused by a dataset-split bug (class prototypes drawn
from the split seed, so train and eval give different visual templates and token motifs
for the same class label) rather than by the OmniJEPA architecture.

Three conditions (identical model, steps, optimizer and data budget):
  1. legacy_split:          prototype_shared=False (legacy bug) + instance InfoNCE
  2. fixed_instance:        prototype_shared=True  (shared class prototypes) + instance InfoNCE
  3. fixed_soft_target:     prototype_shared=True  + soft-target InfoNCE (label-free soft positives)

Also trains one 100-epoch checkpoint on the fixed split with the official config and saves
it as checkpoints/omni_jepa_smoke_fixed.pt + results/omni_smoke_fixed.json (the historical
checkpoint trained on the broken split is left untouched).

Usage: python research/omni_alignment_audit.py [--threads 2] [--workers 3]
"""
import argparse, json, multiprocessing as mp, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_CFG = {
    'd': 64, 'vocab': 32, 'seq_len': 8, 'audio_len': 400, 'video_len': 4, 'video_size': 16,
    'ema': 0.99, 'n_train': 1024, 'n_eval': 512, 'epochs': 60, 'batch': 128, 'lr': 0.0015,
    'reg_weight': 0.5, 'nce_weight': 1.0, 'temperature': 0.1,
}

CONDITIONS = {
    'legacy_split': dict(prototype_shared=False, nce_mode='instance'),
    'fixed_instance': dict(prototype_shared=True, nce_mode='instance'),
    'fixed_soft_target': dict(prototype_shared=True, nce_mode='soft_target'),
}


def _run_one(job):
    cond, seed, epochs, threads, ckpt_path = job
    import torch
    from warpjepa.train import train
    torch.set_num_threads(threads)
    cfg = dict(BASE_CFG)
    cfg.update(CONDITIONS[cond])
    cfg['threads'] = threads  # train() reads cfg['threads']; keep it consistent with worker budget
    cfg['seed'] = seed
    cfg['epochs'] = epochs
    cfg['checkpoint'] = ckpt_path
    res = train(cfg)
    ev = res['eval']
    summary = {
        'condition': cond, 'seed': seed, 'epochs': epochs, 'params': res['params'],
        'retrieval_summary': ev['retrieval_summary'],
        'vision_to_text_retrieval': ev['retrieval']['vision->text'],
        'text_to_vision_retrieval': ev['retrieval']['text->vision'],
        'vision_to_text_raw': ev['retrieval_raw']['vision->text'],
        'text_to_vision_raw': ev['retrieval_raw']['text->vision'],
        'linear_probe': ev['linear_probe'],
        'linear_probe_mean': sum(ev['linear_probe'].values()) / len(ev['linear_probe']),
        'last_train_loss': res['history'][-1]['loss'],
    }
    print(json.dumps(summary), flush=True)
    return summary, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    jobs = [(cond, seed, 60, args.threads, None) for cond in CONDITIONS for seed in (0, 1, 2)]
    ckpt_path = os.path.join(root, 'checkpoints', 'omni_jepa_smoke_fixed.pt')
    jobs.append(('fixed_instance', 0, 100, args.threads, ckpt_path))
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        out = pool.map(_run_one, jobs)
    summaries = [s for s, _ in out[:9]]

    full_summaries = {'fixed_instance': out[9][0]}
    with open(os.path.join(root, 'results', 'omni_smoke_fixed.json'), 'w', encoding='utf-8') as f:
        json.dump(out[9][1], f, indent=2)

    out_json = dict(
        protocol=dict(
            base_cfg=BASE_CFG, seeds=[0, 1, 2], audit_epochs=60,
            note='Only the dataset prototype sharing and InfoNCE target differ; model and parameter budget are identical.',
        ),
        summaries=summaries,
        full_100ep_fixed=full_summaries,
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(root, 'results', 'omni_alignment_audit.json'), 'w', encoding='utf-8') as f:
        json.dump(out_json, f, indent=2)
    print('saved results/omni_alignment_audit.json and results/omni_smoke_fixed.json', flush=True)


if __name__ == '__main__':
    main()
