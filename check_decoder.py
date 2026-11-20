"""Real forward/backward regression check: every decoder layer must learn."""
import json
import torch
from lift_common import build_model, losses, model_config

torch.set_num_threads(2)
torch.manual_seed(7)
free, total = torch.cuda.mem_get_info()
assert free > 10 * 1024**3
torch.cuda.set_per_process_memory_fraction(8 * 1024**3 / total)
model = build_model(model_config(20)).cuda().eval()
state = torch.randn(2, 9, device="cuda")
images = torch.randn(2, 2, 3, 96, 96, device="cuda")
actions = torch.randn(2, 20, 7, device="cuda")
padding = torch.zeros(2, 20, device="cuda", dtype=torch.bool)
padding[0, 15:] = True
torch.manual_seed(11)
loss = losses(model, state, images, actions, padding, 10)[0]
loss.backward()
gradients = []
for layer in model.transformer.decoder.layers:
    grad = layer.linear1.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
    gradients.append(float(grad.norm()))
altered = actions.clone()
altered[padding] = 1000
torch.manual_seed(11)
with torch.no_grad():
    masked_loss = losses(model, state, images, altered, padding, 10)[0]
assert torch.allclose(loss, masked_loss), (loss, masked_loss)
print(json.dumps({"loss": float(loss.detach()), "decoder_gradient_norms": gradients,
                  "padding_invariance": True, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1024**3}))
