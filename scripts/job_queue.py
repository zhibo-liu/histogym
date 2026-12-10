"""按内存预算与每卡并发上限排队跑一组命令（任务书 28：九个主实验 + 超参网格共用本机）。

jobs 文件每行：`<name>\t<gpu>\t<est_mem_GB>\t<command>`（`#` 开头为注释）。
按行序启动；同时满足
  (1) 正在跑的 est_mem 之和 + 本条 ≤ --budget，
  (2) 该卡正在跑的条数 < --per_gpu，
  (3) 系统可用内存（/proc/meminfo MemAvailable）≥ 本条 est_mem + --reserve
才启动下一条（严格按行序，不跳队）。每条的 stdout/stderr 写到 <logdir>/<name>.log，
退出码写进 <logdir>/queue.tsv。已有 `<logdir>/<name>.done` 的条目跳过（续跑用）。
v0.3.2 起排队逻辑是 `run_queue()`，`benchmark.py --run` 复用；不改变任何训练行为。
v0.3.8（任务书 34-B）：`per_gpu` 默认 5 → 10——`feature_store_mode: mmap` 的 run 单条估算内存
≈ 5–8 GB（特征走共享文件页），两卡 20 路是上限；ram 模式的 run（25 GB / 条）仍先被 100 GB
预算卡在 4–5 路，行为不变。
"""
import argparse
import os
import shlex
import subprocess
import time


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def run_queue(jobs, logdir, budget=100.0, per_gpu=10, reserve=8.0, stagger=90.0,
              on_finish=None, on_start=None):
    """jobs = [(name, gpu, est_mem_GB, command)]；规则见模块说明。v0.3.2（任务书 29-D）起
    `benchmark.py --run` 也调它；`on_finish(name, rc)` 在每条结束时回调（记失败用）；
    `on_start(name, gpu)` 在每条启动时回调（v0.3.3，写 benchmark-progress.txt）。"""
    os.makedirs(logdir, exist_ok=True)
    qlog = os.path.join(logdir, "queue.tsv")
    running = {}   # name -> (Popen, gpu, mem, t0)
    pending = [j for j in jobs if not os.path.exists(os.path.join(logdir, j[0] + ".done"))]
    last_start = 0.0
    while pending or running:
        for name, (proc, gpu, mem, t0) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                with open(qlog, "a") as f:
                    f.write(f"{time.strftime('%F %T')}\t{name}\tgpu{gpu}\trc={rc}\t"
                            f"{(time.time() - t0) / 3600:.2f}h\n")
                if rc == 0:
                    open(os.path.join(logdir, name + ".done"), "w").close()
                if on_finish is not None:
                    on_finish(name, rc)
                del running[name]
        if pending and time.time() - last_start >= stagger:
            name, gpu, mem, cmd = pending[0]
            used = sum(r[2] for r in running.values())
            n_gpu = sum(1 for r in running.values() if r[1] == gpu)
            if (used + mem <= budget and n_gpu < per_gpu
                    and mem_available_gb() >= mem + reserve):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                logf = open(os.path.join(logdir, name + ".log"), "w")
                proc = subprocess.Popen(["bash", "-c", cmd], stdout=logf,
                                        stderr=subprocess.STDOUT, env=env)
                running[name] = (proc, gpu, mem, time.time())
                pending.pop(0)
                last_start = time.time()
                if on_start is not None:
                    on_start(name, gpu)
                with open(qlog, "a") as f:
                    f.write(f"{time.strftime('%F %T')}\t{name}\tgpu{gpu}\tstart\t"
                            f"mem_est={mem}\tused={used + mem:.0f}\n")
        time.sleep(10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("--logdir", required=True)
    p.add_argument("--budget", type=float, default=100.0)
    p.add_argument("--per_gpu", type=int, default=10)
    p.add_argument("--reserve", type=float, default=8.0)
    p.add_argument("--stagger", type=float, default=90.0,
                   help="两次启动之间至少隔几秒（错开建 bundle 的内存峰）")
    args = p.parse_args()

    jobs = []
    with open(args.jobs) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            name, gpu, mem, cmd = line.split("\t", 3)
            jobs.append((name, gpu, float(mem), cmd))
    run_queue(jobs, args.logdir, args.budget, args.per_gpu, args.reserve, args.stagger)


if __name__ == "__main__":
    main()
