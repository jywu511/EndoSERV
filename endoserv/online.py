from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import threading
import numpy as np
import torch
from .geometry import solve
from .head import tune_head
from .models import Localizer, regressor
from .retrieval import Retriever, around
from .transfer import Cycle, tune_decoder


@dataclass
class Decision:
    confident: bool
    alert: bool
    trigger: bool
    threshold: float


class Confidence:
    def __init__(self, cfg):
        self.cfg = cfg
        self.good = deque(maxlen=cfg.history)
        self.bad = 0
        self.alert = False

    def observe(self, count, valid=True):
        ready = len(self.good) == self.cfg.history
        mu, sigma = (np.mean(self.good), np.std(self.good)) if ready else (0.0, 0.0)
        ok = bool(valid and (not ready or count > mu - 2 * sigma))
        if ok:
            self.good.append(count)
            self.alert = False
        else:
            self.bad += 1
            self.alert = bool(self.alert or not valid or count <= mu - 3 * sigma)
        return Decision(ok, self.alert, self.bad > self.cfg.trigger, float(mu - 2 * sigma))


class Latest:
    """Keep only the latest pending frame."""

    def __init__(self):
        self.cv = threading.Condition()
        self.pending = None
        self.closed = False
        self.dropped = 0

    def put(self, frame):
        with self.cv:
            if self.closed:
                raise RuntimeError("Producer closed")
            self.dropped += int(self.pending is not None)
            self.pending = frame
            self.cv.notify()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    def __iter__(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.pending is not None)
                if self.pending is None:
                    return
                item, self.pending = self.pending, None
            yield item


class Session:
    def __init__(self, cfg, gallery):
        self.cfg = cfg
        self.gallery = gallery
        if len(gallery) < cfg.window and cfg.protocol == "route":
            raise ValueError("Gallery smaller than window")
        self.real = deque(maxlen=cfg.window)
        self.gate = Confidence(cfg)
        self.lock = threading.Lock()
        self.version = 0
        self.generation = 0
        self.future = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.cuda = str(cfg.device).startswith("cuda")
        self.background = torch.cuda.Stream(device=cfg.device) if self.cuda else None
        self.cycle = Cycle(cfg)
        self.retriever = Retriever(cfg, gallery)
        self.live = None
        self.trainer = None
        self.selected = None
        self.last_losses = {}
        self.started = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.wait()
        finally:
            self.worker.shutdown(wait=True)

    def wait(self):
        if self.future is not None:
            self.future.result()

    def initialize(self, frames, index=None):
        if self.started or len(frames) != self.cfg.window:
            raise ValueError("Initialize once with a full first real buffer")
        cfg = self.cfg
        if cfg.protocol == "phantom" or cfg.whole_gallery:
            ids = list(range(len(self.gallery)))
        elif index is not None:
            ids = around(index, len(self.gallery), cfg.window)
        else:
            raise ValueError("Route initialization requires a confirmed gallery index")
        self.real.extend(frames)
        net = regressor(cfg, self.gallery.poses[ids, :3, 3].mean(0))
        self.trainer = Localizer(cfg, net).to(cfg.device)
        self.live = copy.deepcopy(self.trainer).eval().requires_grad_(False)
        if self.cuda:
            torch.cuda.synchronize(cfg.device)
        self._adapt(list(self.real), ids, self.generation)
        self.started = True

    def _publish(self, part, generation):
        # Lock only the weight copy and inference forward pass.
        if self.cuda:
            torch.cuda.current_stream(self.cfg.device).synchronize()
        with self.lock, torch.no_grad():
            if generation != self.generation:
                return
            src, dst = (
                (self.trainer.net.heads, self.live.net.heads)
                if part == "head"
                else (self.trainer.decoder, self.live.decoder)
            )
            dst.load_state_dict(src.state_dict())
            if self.cuda:
                torch.cuda.current_stream(self.cfg.device).synchronize()
            self.version += 1

    def _adapt(self, snapshot, ids, generation):
        cfg = self.cfg
        with torch.cuda.stream(self.background) if self.cuda else nullcontext():
            if ids is None:
                ids = (
                    list(range(len(self.gallery)))
                    if cfg.whole_gallery
                    else self.retriever.retrieve(snapshot, min(cfg.window, len(self.gallery)))
                )

            def publish(part):
                self._publish(part, generation)

            snapshots = self.cycle.snapshots(snapshot, self.gallery, ids)
            decoder, aligned = tune_decoder(cfg, self.trainer, snapshots, self.gallery, ids, publish)
            gan = self.cycle.last_loss
            head = tune_head(cfg, self.trainer.net, self.gallery, ids, publish, aligned)
            if generation == self.generation:
                self.last_losses = dict(head=head, cycle=gan, decoder=decoder)
                self.selected = ids

    def _schedule(self, ids=None):
        self.future = self.worker.submit(self._adapt, list(self.real), ids, self.generation)
        self.gate.bad = 0

    def candidates(self, n=10):
        return self.retriever.candidates(list(self.real), n)

    def restart(self, index):
        if not self.started:
            raise RuntimeError("Initialize first")
        if self.future is not None and self.future.done():
            self.future.result()
        ids = around(index, len(self.gallery), min(self.cfg.window, len(self.gallery)))
        with self.lock:
            self.generation += 1
        self.gate = Confidence(self.cfg)
        self._schedule(ids)
        return self.gallery.poses[index].numpy().copy()

    @torch.no_grad()
    def step(self, frame, acquired=None):
        if not self.started:
            raise RuntimeError("Initialize first")
        if self.future is not None and self.future.done():
            self.future.result()
        if acquired is None:
            self.real.append(frame)
        else:
            if len(acquired) != self.cfg.window or acquired[-1].id != frame.id:
                raise ValueError("Invalid acquisition snapshot")
            self.real = deque(acquired, maxlen=self.cfg.window)
        x = frame.image[None].to(self.cfg.device)
        with self.lock, torch.cuda.amp.autocast(enabled=self.cuda and self.cfg.amp):
            version = self.version
            coords = self.live(x).float().cpu()
        est = solve(coords, frame.K, self.cfg)
        decision = self.gate.observe(est.count, est.pose is not None)
        triggered = False
        if decision.trigger and (self.future is None or self.future.done()):
            self.wait()
            self._schedule()
            triggered = True
        return dict(
            id=frame.id,
            pose=None if est.pose is None else est.pose.tolist(),
            inliers=est.count,
            pairs=est.total,
            version=version,
            confident=decision.confident,
            alert=decision.alert,
            lower=decision.threshold,
            triggered=triggered,
        )

    def save(self, path):
        self.wait()
        torch.save(
            dict(
                encoder=self.live.net.encoder.state_dict(),
                head=self.live.net.heads.state_dict(),
                decoder=self.live.decoder.state_dict(),
                cycle=self.cycle.state_dict(),
                version=self.version,
                window=self.selected,
            ),
            path,
        )


def timed_stream(stream, first, fps):
    """Buffer all acquired frames for adaptation."""
    import time

    if fps <= 0:
        raise ValueError("FPS must be positive")
    pending = Latest()
    stop = threading.Event()

    def produce():
        buffer = deque(first, maxlen=len(first))
        origin = time.monotonic()
        try:
            for i in range(len(first), len(stream)):
                frame = stream[i]
                due = origin + (i - len(first)) / fps
                if stop.wait(max(0, due - time.monotonic())):
                    return
                buffer.append(frame)
                pending.put((i, frame, list(buffer)))
        finally:
            pending.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(produce)
        try:
            yield from pending
        finally:
            stop.set()
            job.result()
    print("live skipped", pending.dropped, flush=True)
