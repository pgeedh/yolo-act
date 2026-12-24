"""
Test a trained policy on many episodes with several worker processes, and compare with LeRobot's published ACT on the same seeds.

  python benchmarks/benchmark.py --ckpt runs/aloha/<run>/model --episodes 500 --workers 3

Episode k always uses seed 1000 + k. Finished blocks are saved, so an interrupted benchmark continues where it stopped.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aloha  # noqa: E402
import lerobot_act  # noqa: E402

REFERENCE = "https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/resolve/main/eval_info.json"
BLOCK = 10  # episodes per saved file


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [round(c - h, 4), round(c + h, 4)]


def worker(a, out):
    if lerobot_act.is_lerobot_act(a.ckpt):  # needs .venv-ref; runs each 100-action chunk to the end, as LeRobot does
        lerobot_act.use_full_resolution(a.task)
        m, every = lerobot_act.LeRobotACT.load(a.ckpt), lerobot_act.HORIZON
    else:
        m, every = aloha.VLAMPolicy.from_pretrained(a.ckpt), a.query_every
    m = m.to(a.device or aloha._device()).eval()
    for b in range(a.worker, -(-a.episodes // BLOCK), a.workers):
        path = os.path.join(out, f"block_{b:03d}.json")
        if os.path.exists(path):
            continue
        n = min(BLOCK, a.episodes - b * BLOCK)
        res = aloha.evaluate(m, n, 1000 + b * BLOCK, out, query_every=every, videos=0, log=lambda s: None)
        json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(f"block {b}: {sum(e['success'] for e in res['per_episode'])}/{n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="transfer", choices=list(aloha.TASKS))
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--query-every", dest="query_every", type=int, default=1, help="1 = look every step and blend; 100 = run each chunk to the end")
    ap.add_argument("--device", default=None)
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    aloha.set_task(a.task)
    if os.path.isdir(a.ckpt):
        a.ckpt = os.path.abspath(a.ckpt)
        base = os.path.join(os.path.dirname(a.ckpt), "benchmark-" + os.path.basename(a.ckpt))
    else:
        base = os.path.join("runs/aloha", "benchmark-" + a.ckpt.replace("/", "--"))
    out = f"{base}-{a.episodes}" + (f"-every{a.query_every}" if a.query_every != 1 else "")
    os.makedirs(out, exist_ok=True)
    if a.worker is not None:
        return worker(a, out)
    ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--worker", str(w)]) for w in range(a.workers)]
    if any([p.wait() for p in ps]):
        sys.exit("a worker failed; run the same command again to continue")
    eps = []
    for b in range(-(-a.episodes // BLOCK)):
        for e in json.load(open(os.path.join(out, f"block_{b:03d}.json")))["per_episode"]:
            eps.append(dict(seed=1000 + b * BLOCK + e["episode"], success=e["success"], max_reward=e["max_reward"]))
    n, k = len(eps), sum(e["success"] for e in eps)
    res = dict(task=a.task, episodes=n, successes=k, success_rate=k / n, ci95=wilson(k, n), first_50=sum(e["success"] for e in eps[:50]))
    if a.task == "transfer":
        try:
            ref = {e["seed"]: e["success"] for e in json.load(urllib.request.urlopen(REFERENCE, timeout=60))["per_episode"]}
            both = [(e["success"], ref[e["seed"]]) for e in eps if e["seed"] in ref]
            r = sum(y for _, y in both)
            res["published_act_same_seeds"] = dict(source=REFERENCE, episodes=len(both), successes=r, ci95=wilson(r, len(both)),
                                                   both=sum(x and y for x, y in both), only_ours=sum(x and not y for x, y in both),
                                                   only_theirs=sum(y and not x for x, y in both))
        except OSError as e:
            print(f"(could not fetch the published results: {e})")
    print(json.dumps(res, indent=2))
    json.dump(dict(res, per_episode=eps), open(os.path.join(out, "benchmark.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
