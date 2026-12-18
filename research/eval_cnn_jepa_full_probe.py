"""Re-evaluate saved CNN-JEPA checkpoint with a stronger frozen linear probe on all 60k training images."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from real_image_jepa_cnn import CNNJEPA, extract
from real_image_jepa import load_mnist, probe_accuracy, effective_rank
p = r'G:\AI agent\publish\results\real_mnist_cnn_jepa.pt'
ck = torch.load(p, map_location='cpu', weights_only=False)
cfg = ck['config']
model = CNNJEPA(d=cfg.get('d', 128))
model.online.load_state_dict(ck['online']); model.target.load_state_dict(ck['target'])
(xtr, ytr), (xte, yte) = load_mnist(r'G:\AI agent\data')
torch.set_num_threads(6)
ftr = extract(model, xtr); fte = extract(model, xte)
acc_all = probe_accuracy(ftr, ytr, fte, yte, seed=0, epochs=600)
rank, std = effective_rank(ftr)
res = {'protocol': 'CNN-JEPA frozen encoder, linear probe trained on all 60k MNIST train embeddings; evaluated on 10k test', 'checkpoint': p, 'probe_acc_all60k': acc_all, 'latent_eff_rank': rank, 'latent_std': std}
print(json.dumps(res, indent=2))
out = r'G:\AI agent\publish\results\real_mnist_cnn_jepa_full_probe.json'
json.dump(res, open(out, 'w', encoding='utf-8'), indent=2)
