"""Compare CUDA training precision on frozen local weights, without writing a checkpoint."""
from random import Random
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import cosine_similarity

from neural_data import ReplayData
from neural_model import Agent, load_tensors, log_probs
from neural_ppo import CudaGradients
from policy import HOME


class Trial(Agent):
    """Autocast the network only. Keep the PPO objective and diagnostics in FP32."""
    def __init__(self, state, dtype):
        super().__init__()
        self.dtype = dtype
        self.load_state_dict(state)

    def forward(self, x):
        if self.dtype == torch.float32:
            return super().forward(x)
        with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            outputs = super().forward(x)
        return tuple(value.float() for value in outputs)


@torch.no_grad()
def inputs(model, sample):
    # A replay observation is a proxy for a simulation state here. Use the
    # same sampled actions and synthetic advantage targets for every trial.
    x, y, future = (torch.as_tensor(a, device="cuda") for a in sample)
    logits, values, _ = model(x[:256])
    action = (logits - torch.empty_like(logits).exponential_().log_()).argmax(-1)
    old, _ = log_probs(logits, action)
    advantage = torch.randn_like(old)
    weights = torch.tensor((.16, .08, 0.), device="cuda")
    return x, action, old, values + advantage, advantage, y[:320], y[320:], future[320:], weights


def benchmark(state, data, rounds=12, repeats=40):
    torch.manual_seed(7418)
    rng = Random(7418)
    precisions = [torch.float32, torch.float16]
    if torch.cuda.is_bf16_supported():
        precisions.append(torch.bfloat16)
    models = {dtype: Trial(state, dtype).cuda() for dtype in precisions}
    graphs = {key: CudaGradients(model) for key, model in models.items()}
    baseline = models[torch.float32]
    batches = [inputs(baseline, data.training_sample(448, rng)) for _ in range(8)]
    results = {key: [] for key in models}
    # Warm up both graph capture and host-to-device scheduling. Verify
    # fidelity on different rows from the ones used to capture the graph.
    for key, graph in graphs.items():
        if graph.run(batches[0]) is None:
            raise RuntimeError(f"CUDA capture failed for {key}")
    for batch in batches[1:]:
        for key, graph in graphs.items():
            drift = graph.run(batch)
            grad = torch.cat([p.grad.flatten() for p in models[key].parameters()])
            with torch.no_grad():
                controls = models[key](batch[0])[0].argmax(-1)
            if key == torch.float32:
                reference, original = grad, controls
            similarity = cosine_similarity(grad, reference, dim=0).item()
            agreement = (controls == original).all(-1).float().mean().item()
            results[key].append((similarity, agreement, drift))
    elapsed = {key: [] for key in models}
    for i in range(rounds):
        # Rotate order to spread interference from other GPU work.
        for key in precisions[i % len(models):] + precisions[:i % len(models)]:
            graph = graphs[key]
            torch.cuda.synchronize()
            start = perf_counter()
            for j in range(repeats):
                graph.run(batches[j % len(batches)])
            torch.cuda.synchronize()
            elapsed[key].append((perf_counter() - start) * 1000 / repeats)
    for key in models:
        similarities, agreements, drift = zip(*results[key])
        print(f"{key}  median {median(elapsed[key]):.4f} ms/gradient"
              f"  worst gradient cosine {min(similarities):.6f}"
              f"  mean full-control agreement {sum(agreements)/len(agreements):.3%}"
              f"  peak initial PPO drift {max(drift):.6g}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this comparison.")
    replay = ReplayData(HOME / "neural-replays.json")
    if not replay.clips:
        raise SystemExit("Wait for the replay sampler to produce training clips.")
    saved = load_tensors(HOME / "neural" / "training.pt")
    print(f"Generation {saved['generation']}, {replay.clips} training clips")
    benchmark(saved["agent"], replay)
