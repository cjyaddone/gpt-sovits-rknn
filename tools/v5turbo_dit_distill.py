"""Pilot two independent DiT distillations on frozen two-step teacher trajectories."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class FlowStep(nn.Module):
    def __init__(self, dit, frames=512):
        super().__init__()
        self.dit = dit
        frequencies, scale = dit.rotary_embed.forward_from_seq_len(frames)
        if scale != 1.0 or dit.long_skip_connection is not None or dit.d_embed is not None:
            raise ValueError("Expected the V5 Turbo DiT configuration")
        self.register_buffer("frequencies", frequencies)

    def forward(self, x, condition, time):
        dit = self.dit
        state = F.linear(x.transpose(1, 2), dit.input_embed.proj.weight[:, :x.shape[1]]) + condition
        state = state + dit.input_embed.conv_pos_embed(state)
        state = dit.run_blocks(state, time, None, (self.frequencies, 1.0))
        return dit.head(state, time).transpose(2, 1)


class FrozenTimeStep(FlowStep):
    def __init__(self, dit):
        super().__init__(dit)
        time = dit.time_embed(torch.zeros(1, device=dit.proj_out.weight.device))
        self.register_buffer("gates", torch.stack([block.attn_norm.linear(block.attn_norm.silu(time)).reshape(6, -1)
                                                  for block in dit.transformer_blocks]))
        self.register_buffer("final_modulation", dit.norm_out.linear(dit.norm_out.silu(time)).reshape(2, -1))

    def forward(self, x, condition):
        dit = self.dit
        state = F.linear(x.transpose(1, 2), dit.input_embed.proj.weight[:, :x.shape[1]]) + condition
        state = state + dit.input_embed.conv_pos_embed(state)
        for index, block in enumerate(dit.transformer_blocks):
            shift, scale, gate, shift_ff, scale_ff, gate_ff = self.gates[index].unbind(dim=0)
            normalized = block.attn_norm.norm(state) * (1 + scale) + shift
            state = state + gate * block.attn(normalized, rope=(self.frequencies, 1.0))
            normalized = block.ff_norm(state) * (1 + scale_ff) + shift_ff
            state = state + gate_ff * block.ff(normalized)
        scale, shift = self.final_modulation.unbind(dim=0)
        return dit.proj_out(dit.norm_out.norm(state) * (1 + scale) + shift).transpose(2, 1)


class Adapter(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def select_layers(dit, indices):
    dit.transformer_blocks = nn.ModuleList([dit.transformer_blocks[index] for index in indices])
    dit.depth = len(indices)


@torch.no_grad()
def restore_dit(dit, path, steps=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if steps is not None and steps != {"half-two": 2, "full-one": 1}[state["variant"]]:
        raise ValueError("Use the solver step count for this DiT checkpoint")
    select_layers(dit, state["indices"])
    for path, pair in state["adapters"].items():
        linear = dit.get_submodule(path)
        down, up = (item.to(device=linear.weight.device, dtype=torch.float32) for item in pair)
        linear.weight.copy_(linear.weight.float() + up @ down)
    return dit


@torch.inference_mode()
def capture(args):
    from v5turbo_s1_independent import locked
    from v5turbo_s1_long import Pipeline

    torch.set_num_threads(4)
    manifest = locked(args.references)
    rows = []
    for ref in manifest["references"].values():
        pipe = Pipeline(SimpleNamespace(backend="cuda", weights=args.weights, speech_weights=args.speech_weights,
                                        reference_wav=args.references / ref["wav"], reference_text=args.references / ref["text"],
                                        checkpoint=args.s1, clause_s2=False, audit=False, vocoder_overlap=26,
                                        denorm_once=True, split_punctuation=True, duration_prior=None,
                                        duration_prior_weight=0.35, fixed_semantics=None))
        step = FlowStep(pipe.dit).eval()

        def recorded(noise, ref_mel, ref_feature, target, trace):
            reference = ref_mel.shape[-1]
            prompt = noise.new_zeros((1, 100, 512))
            prompt[..., :reference] = ref_mel
            text = torch.cat((ref_feature, target), dim=-1).to(dtype=pipe.dtype)
            cache = pipe.dit.prepare_static_cache(prompt, pipe.lengths, text)
            x0 = torch.zeros_like(prompt)
            x0[..., reference:] = noise
            condition = cache["condition"]
            first = step(x0, condition, pipe.time_embed[:1])
            x1 = x0.clone()
            x1[..., reference:] += first[..., reference:] * 0.5
            second = step(x1, condition, pipe.time_embed[1:])
            rows.append({"case": case.stem, "ref": reference, "condition": condition[0].cpu(),
                         "x0": x0[0].cpu(), "x1": x1[0].cpu(), "v0": first[0].cpu(), "v1": second[0].cpu(),
                         "time": pipe.time_embed.cpu()})
            return (x1[..., reference:] + second[..., reference:] * 0.5).contiguous()

        pipe.sample_chunk = recorded
        try:
            for case in args.cases:
                clauses = [line.strip() for line in case.read_text(encoding="utf-8").splitlines() if line.strip()]
                for seed in args.seeds:
                    pipe.synthesize(clauses, seed)
        finally:
            pipe.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rows, args.output)
    print(f"Saved {len(rows)} trajectories from {len(args.cases)} distinct development texts", flush=True)


def load_base(weights, dtype, device):
    from v5turbo_baseline import load_sovits

    model = load_sovits(weights, torch.device("cpu"), torch.float32)
    return model.cfm.estimator.to(device=device, dtype=dtype).eval()


def load_student(weights, checkpoint, steps, initialize=None):
    dit = load_base(weights, torch.float32, torch.device("cpu"))
    if initialize is not None:
        restore_dit(dit, initialize, steps=steps)
    return restore_dit(dit, checkpoint, steps=steps) if checkpoint else dit


def train(args):
    from v5turbo_s1_student_run import save_json

    torch.set_num_threads(4)
    if args.steps < 1 or args.rank < 1 or not 0 < args.lr < float("inf"):
        raise ValueError("Use positive training steps, rank and learning rate")
    torch.manual_seed(876)
    device = torch.device("cuda")
    steps = {"half-two": 2, "full-one": 1}[args.variant]
    if args.rollout_target and steps != 2:
        raise ValueError("Endpoint supervision requires the two-step DiT")
    dit = load_student(args.weights, None, steps, args.initialize)
    dit = dit.to(device=device, dtype=torch.bfloat16).requires_grad_(False)
    indices = list(range(dit.depth)) if args.variant == "full-one" else torch.linspace(0, dit.depth - 1, 11).round().int().tolist()
    select_layers(dit, indices)
    targets = [name for name, layer in dit.named_modules() if isinstance(layer, nn.Linear) and name.startswith("transformer_blocks.")
               and (".attn." in name or ".ff." in name)]
    adapters = {}
    for name in targets:
        base = dit.get_submodule(name)
        parent, _, key = name.rpartition(".")
        adapter = Adapter(base, args.rank)
        setattr(dit.get_submodule(parent), key, adapter)
        adapters[name] = adapter
    params = [parameter for parameter in dit.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True)
    step = FlowStep(dit).eval()
    rows = torch.load(args.data, map_location="cpu", weights_only=True)
    valid = [row for row in rows if row["case"] in args.valid]
    train_rows = [row for row in rows if row["case"] not in args.valid]
    if not valid or not train_rows:
        raise ValueError("Distillation needs nonempty development train and validation sets")
    rng = torch.Generator().manual_seed(876)
    score_key = "validation_mel_mae" if args.rollout_target else "validation_mse"

    def endpoint(row):
        ref = row["ref"]
        x = row["x0"][None].to(device=device, dtype=torch.float32)
        condition = row["condition"][None].to(device=device, dtype=torch.bfloat16)
        times = row["time"].to(device=device, dtype=torch.bfloat16)
        for time in times:
            velocity = step(x.to(torch.bfloat16), condition, time[None]).float()
            x = x + F.pad(velocity[..., ref:] * 0.5, (ref, 0))
        if args.rollout_target == "recording":
            gold = row["target_mel"]
        else:
            gold = row["x1"][:, ref:].float() + row["v1"][:, ref:].float() * 0.5
        return x[..., ref:], gold[None].to(device=device, dtype=torch.float32)

    def loss(row, index):
        if args.rollout_target:
            prediction, gold = endpoint(row)
            level = F.smooth_l1_loss(prediction, gold, beta=0.1)
            dynamics = F.l1_loss(prediction.diff(dim=-1), gold.diff(dim=-1))
            return level + 0.1 * dynamics
        ref = row["ref"]
        x = row[f"x{index}"][None].to(device=device, dtype=torch.bfloat16)
        condition = row["condition"][None].to(device=device, dtype=torch.bfloat16)
        time = row["time"][index:index + 1].to(device=device, dtype=torch.bfloat16)
        gold = row[f"v{index}"] if args.variant == "half-two" else (row["v0"].float() + row["v1"].float()) * 0.5
        prediction = step(x, condition, time)[..., ref:]
        return F.mse_loss(prediction.float(), gold[None, :, ref:].to(device, torch.float32))

    @torch.no_grad()
    def verify():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.rollout_target:
                values = [F.l1_loss(*endpoint(row)).item() for row in valid]
            else:
                values = [loss(row, index).item() for row in valid for index in range(steps)]
        return sum(values) / len(values)

    history, start = [], perf_counter()
    best = float("inf")
    for iteration in range(args.steps + 1):
        if iteration:
            index = int(torch.randint(len(train_rows), (), generator=rng))
            time_index = iteration % 2 if args.variant == "half-two" else 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value = loss(train_rows[index], time_index)
            value.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        if iteration not in (0, args.steps) and iteration % 60:
            continue
        score = verify()
        history.append({"step": iteration, score_key: score, "elapsed_s": perf_counter() - start})
        print(history[-1], flush=True)
        if score < best:
            best = score
            torch.save({"variant": args.variant, "indices": indices, "step": iteration, score_key: score,
                        "adapters": {name: (module.down.weight.detach().cpu(), module.up.weight.detach().cpu())
                                     for name, module in adapters.items()}}, args.output)
    save_json(args.output.with_suffix(".json"), {"variant": args.variant, "layers": len(indices),
              "train_trajectories": len(train_rows), "validation_trajectories": len(valid),
              "rollout_target": args.rollout_target,
              "adapter_parameters": sum(parameter.numel() for parameter in params), "history": history})


@torch.inference_mode()
def export(args):
    import onnx

    torch.set_num_threads(4)
    model = load_student(args.weights, args.checkpoint, None, args.initialize)
    x = torch.randn((1, 100, 512), generator=torch.Generator().manual_seed(876))
    condition = torch.zeros(1, 512, model.dim)
    graph = FlowStep(model).eval()
    inputs = x, condition, model.time_embed(torch.zeros(1))
    names = ("x", "condition", "time_embedding")
    if args.freeze_time_zero:
        folded = FrozenTimeStep(model).eval()
        torch.testing.assert_close(folded(x, condition), graph(*inputs), atol=3e-5, rtol=5e-5)
        graph, inputs, names = folded, inputs[:2], names[:2]
    torch.onnx.export(graph, inputs, str(args.output), external_data=True,
                      input_names=names, output_names=("velocity",),
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(args.output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    generate, learner, convert = (modes.add_parser(name) for name in ("capture", "train", "export"))
    for mode in (generate, learner, convert):
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--weights", type=Path, required=True)
    for name in ("speech-weights", "references", "s1"):
        generate.add_argument(f"--{name}", type=Path, required=True)
    generate.add_argument("--cases", type=Path, nargs="+", required=True)
    generate.add_argument("--seeds", type=int, nargs="+", default=[876, 877])
    learner.add_argument("--data", type=Path, required=True)
    learner.add_argument("--variant", choices=("half-two", "full-one"), required=True)
    learner.add_argument("--valid", nargs="+", required=True)
    learner.add_argument("--steps", type=int, default=300)
    learner.add_argument("--rank", type=int, default=24)
    learner.add_argument("--lr", type=float, default=4e-4)
    learner.add_argument("--rollout-target", choices=("recording", "teacher"),
                         help="Train both student calls together against a recorded or teacher final mel")
    convert.add_argument("--checkpoint", type=Path, required=True)
    for mode in (learner, convert):
        mode.add_argument("--initialize", type=Path, help="Fold an existing distilled checkpoint before applying the new adapters")
    convert.add_argument("--freeze-time-zero", action="store_true", help="Fold the only time embedding of a one-step graph")
    generate.set_defaults(run=capture)
    learner.set_defaults(run=train)
    convert.set_defaults(run=export)
    args = parser.parse_args()
    args.run(args)
