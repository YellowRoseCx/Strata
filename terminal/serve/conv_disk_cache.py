"""Disk spill for the engine's conversation cache (config "conversation_disk_cache").

Two layers work together in the same config-specific directory (<dir>/<model_name or config stem>/):
1. Native engine SSD tier: when the engine binary supports --conversation-spill-dir (and --conversation-spill-mib),
   `spill_args()` passes `<dir>/<name>/spill` so conversations evicted from the RAM cache spill to SSD and reload
   automatically in C++ without `--conversation-spill-persist`.
2. Control-plane SAVE/RESTORE fallback: when a live conversation is too large to fit in the engine's RAM cache
   budget at all (which causes the engine to log `skip parking (snapshot ... exceeds available budget)` instead of
   parking/spilling), or when the engine has no native SSD tier (or RAM cache is disabled), `ConvDiskCache` writes
   the live session (`SAVE`) before switching away and restores it (`RESTORE`) when a later request resumes it
   (including conversations with images, matched by their picture keys).

The config-specific directory is cleaned up at startup and on program exit.

Config:
  "conversation_disk_cache": {
      "dir": "/path",
      "max_gb": 64,
      "min_tokens": 1024,
      "ram_cache_mib": 0,          # optional: pass --conversation-cache-mib N (0 lets SSD own all parking)
      "prompt_cache_every": 4096,  # optional: pass --prompt-cache-every N (GDN/SSM checkpoint interval)
      "prompt_cache_spread": true, # optional: pass --prompt-cache-spread (keep early checkpoints pinned)
      "prompt_cache_root": 15360   # optional: pass --prompt-cache-root N (system-prompt checkpoint)
  }
"""
from __future__ import annotations

import array
import atexit
import hashlib
import os
import re
import shutil
import threading
import time
from pathlib import Path

SAME_CONV = 0.9            # a prompt sharing >= this fraction of the live tokens continues the live conversation
RESTORE_MARGIN = 256       # a disk file must beat what RAM/live already give by this many tokens to be restored
EST_MIB_PER_TOKEN = 0.032  # conservative snapshot size (~32 KiB/token) to detect conversations exceeding RAM budget
_RAM_BUDGET_RE = re.compile(r"conversation cache sized from the free RAM: (\d+) MiB")
_CACHE_OFF_RE = re.compile(r"conversation cache off:")
_SSD_ON_RE = re.compile(r"conversation cache: SSD tier in ")          # the engine's own tier started
_SSD_OFF_RE = re.compile(r"conversation cache: no SSD tier")         # ... or said why it did not
_TRANSIENT_ERR_RE = re.compile(
    r"not enough ram|cannot allocate|out of memory|\boom\b|temporarily unavailable",
    re.IGNORECASE,
)
_SSD_ARG = "--conversation-spill-dir"
_SSD_MIB_ARG = "--conversation-spill-mib"
_RAM_MIB_ARG = "--conversation-cache-mib"
_CKPT_EVERY_ARG = "--prompt-cache-every"
_CKPT_SPREAD_ARG = "--prompt-cache-spread"
_CKPT_ROOT_ARG = "--prompt-cache-root"
_KV_DISK_DIR_ARG = "--kv-disk-dir"
_KV_GPU_TOKS_ARG = "--kv-gpu-tokens"


def _lcp(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    step = 512
    while i + step <= n and a[i:i + step] == b[i:i + step]:
        i += step
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _find_img_positions(svc, ids: list, img_keys: tuple) -> tuple[int, ...] | None:
    """Locate each image placeholder's token index inside `ids` when the tokenizer maps 1 placeholder per image."""
    if not img_keys:
        return ()
    tok = getattr(svc, "tok", None)
    if tok is None or not hasattr(tok, "encode"):
        return None
    marker = "[IMG]" if getattr(svc, "nemochonk", False) else "<|image|>" if getattr(svc, "inkling", False) else None
    if marker is None:
        return None
    try:
        enc = tok.encode(marker, parse_special=True)
    except Exception:  # noqa: BLE001
        return None
    if len(enc) != 1:
        return None
    img_tok = int(enc[0])
    pos = tuple(i for i, t in enumerate(ids) if t == img_tok)
    return pos if len(pos) == len(img_keys) else None


def _lcp_with_images(ids_a, keys_a: tuple, pos_a: tuple[int, ...] | None,
                     ids_b, keys_b: tuple, pos_b: tuple[int, ...] | None) -> int:
    """Longest common token prefix where any image placeholders inside the prefix must also share identical
    content hashes (`img_keys`).  When placeholder positions are known, stops at the first differing image
    instead of zeroing out all earlier matching text tokens."""
    n = _lcp(ids_a, ids_b)
    if not keys_a and not keys_b:
        return n
    if pos_a is not None and pos_b is not None and len(pos_a) == len(keys_a) and len(pos_b) == len(keys_b):
        for k in range(max(len(pos_a), len(pos_b))):
            pa = pos_a[k] if k < len(pos_a) else len(ids_a)
            pb = pos_b[k] if k < len(pos_b) else len(ids_b)
            if pa >= n and pb >= n:
                return n
            if k >= len(keys_a) or k >= len(keys_b) or pa != pb or keys_a[k] != keys_b[k]:
                return min(pa, pb)
        return n
    # Fallback when placeholder positions are unknown: require stored image keys to be a prefix of the new keys.
    if keys_b and keys_b != keys_a[:len(keys_b)]:
        return 0
    return n


def _session_hash(tokens: list, img_keys: tuple) -> str:
    """Hash the full token sequence + picture keys so threads sharing a long system prefix never collide."""
    h = hashlib.sha1()
    try:
        h.update(array.array("q", tokens).tobytes())
    except (TypeError, OverflowError):
        h.update(repr(tokens).encode("utf-8", errors="replace"))
    h.update(b"|")
    h.update(repr(img_keys).encode("utf-8", errors="replace"))
    h.update(b"|")
    h.update(str(len(tokens)).encode("ascii"))
    return h.hexdigest()[:20]


def _diff_snippet(tok, ids, pos: int, window: int = 16, max_chars: int = 80) -> str:
    """Decode a short single-line snippet starting at `pos` for prefix-divergence diagnostics."""
    chunk = list(ids[pos:pos + window])
    if not chunk:
        return "<EOF>"
    if tok is not None and hasattr(tok, "decode"):
        try:
            text = tok.decode(chunk)
            if isinstance(text, str):
                text = text.replace("\r", "\\r").replace("\n", "\\n")
                if len(text) > max_chars:
                    text = text[:max_chars] + "..."
                return repr(text)
        except Exception:  # noqa: BLE001 - diagnostic helper must never fail a request
            pass
    return repr(chunk[:8])


def _say(text: str) -> None:
    print(f"[strata] conversation disk cache: {text}", flush=True)


def _raw_cfg(cfg: dict) -> dict | None:
    c = cfg.get("conversation_disk_cache")
    if not c:
        return None
    if isinstance(c, str):
        c = {"dir": c}
    if not isinstance(c, dict) or not c.get("dir") or c.get("enabled", True) is False:
        return None
    return c


def _parse_cfg(cfg: dict, config_path: str | None = None) -> tuple[Path, float, int] | None:
    c = _raw_cfg(cfg)
    if c is None:
        return None
    name = str(cfg.get("model_name") or (Path(config_path).stem if config_path else "default"))
    name = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in name)
    base = Path(os.path.expanduser(str(c["dir"]))) / name
    return base, float(c.get("max_gb", 64)), max(1, int(c.get("min_tokens", 1024)))


def spill_args(cfg: dict, args: list[str], binary: str | None, *, config_path: str | None = None,
               has_text=None) -> list[str]:
    """Add conversation/checkpoint engine flags when configured and supported by the engine.

    - Optional `ram_cache_mib` passes `--conversation-cache-mib N` (setting 0 frees RAM for SAVE/RESTORE on fast SSDs).
    - Optional `prompt_cache_every`, `prompt_cache_spread`, `prompt_cache_root` pass the corresponding checkpoint flags
      so hybrid GDN/SSM models retain checkpoints inside shared prefixes.
    - When the engine supports `--conversation-spill-dir` (and RAM cache is not explicitly disabled), passes
      `<dir>/<model>/spill` for the native C++ SSD tier.
    Called for every engine start, so it is idempotent."""
    raw = _raw_cfg(cfg)
    parsed = _parse_cfg(cfg, config_path)
    if raw is None or parsed is None or not binary or has_text is None:
        return args

    out = list(args)

    # Optional RAM cache override (e.g. "ram_cache_mib": 0 to disable redundant RAM parking on Optane/NVMe)
    ram_mib = raw.get("ram_cache_mib")
    if ram_mib is not None and _RAM_MIB_ARG not in out and has_text(binary, _RAM_MIB_ARG.encode()) is True:
        try:
            out += [_RAM_MIB_ARG, str(max(0, int(ram_mib)))]
        except (TypeError, ValueError):
            pass

    # Optional GDN/SSM checkpoint tuning so partial/shared prefixes (e.g. 14K-16K system prompts) hit a checkpoint
    ckpt_every = raw.get("prompt_cache_every")
    if ckpt_every is not None and _CKPT_EVERY_ARG not in out and has_text(binary, _CKPT_EVERY_ARG.encode()) is True:
        try:
            v = int(ckpt_every)
            if v > 0:
                out += [_CKPT_EVERY_ARG, str(v)]
        except (TypeError, ValueError):
            pass

    if raw.get("prompt_cache_spread") and _CKPT_SPREAD_ARG not in out and has_text(binary, _CKPT_SPREAD_ARG.encode()) is True:
        out.append(_CKPT_SPREAD_ARG)

    ckpt_root = raw.get("prompt_cache_root")
    if ckpt_root is not None and _CKPT_ROOT_ARG not in out and has_text(binary, _CKPT_ROOT_ARG.encode()) is True:
        try:
            v = int(ckpt_root)
            if v >= 0:
                out += [_CKPT_ROOT_ARG, str(v)]
        except (TypeError, ValueError):
            pass

    # Optional opt-in sparse KV disk tier (e.g. NemoChonk io_uring + O_DIRECT + 256 MiB RAM page cache)
    kv_disk_cfg = raw.get("kv_disk_dir") or (str(parsed[0].parent / "kv_disk") if raw.get("kv_disk") else None)
    if kv_disk_cfg and _KV_DISK_DIR_ARG not in out and has_text(binary, _KV_DISK_DIR_ARG.encode()) is True:
        kv_dir = Path(os.path.expanduser(str(kv_disk_cfg)))
        try:
            kv_dir.mkdir(parents=True, exist_ok=True)
            out += [_KV_DISK_DIR_ARG, str(kv_dir)]
            kv_gpu = raw.get("kv_gpu_tokens")
            if kv_gpu is not None and _KV_GPU_TOKS_ARG not in out and has_text(binary, _KV_GPU_TOKS_ARG.encode()) is True:
                v = int(kv_gpu)
                if v >= 0:
                    out += [_KV_GPU_TOKS_ARG, str(v)]
        except (OSError, TypeError, ValueError):
            pass

    # Determine whether RAM cache was disabled; native C++ spill tier only runs when the RAM cache is active
    ram_disabled = False
    if _RAM_MIB_ARG in out[:-1]:
        try:
            ram_disabled = int(out[out.index(_RAM_MIB_ARG) + 1]) <= 0
        except ValueError:
            pass

    if ram_disabled or _SSD_ARG in out:
        return out
    if has_text(binary, _SSD_ARG.encode()) is not True:
        return out
    base, max_gb, _ = parsed
    spill = base / "spill"
    try:
        spill.mkdir(parents=True, exist_ok=True)
    except OSError:
        return out
    out += [_SSD_ARG, str(spill)]
    if max_gb > 0 and _SSD_MIB_ARG not in out and has_text(binary, _SSD_MIB_ARG.encode()) is True:
        out += [_SSD_MIB_ARG, str(max(256, int(max_gb * 1024)))]
    return out


def spill_dir(cfg: dict, config_path: str | None = None) -> Path | None:
    """The folder `spill_args()` would hand the engine, or None when the config does not ask for disk caching."""
    parsed = _parse_cfg(cfg, config_path)
    return None if parsed is None else parsed[0] / "spill"


class ConvDiskCache:
    def __init__(self, directory: str, max_gb: float = 64.0, min_tokens: int = 1024):
        self.dir = Path(directory)
        self.max_bytes = int(float(max_gb) * (1 << 30)) if max_gb else 0
        self.min_tokens = max(1, int(min_tokens))
        self.lock = threading.Lock()
        self.entries: list[dict] = []     # {"path", "tokens", "img_keys", "img_positions", "bytes", "used"}
        self.live: list | None = None      # prompt (+ optional reply) tokens of the engine's live session
        self.live_img_keys: tuple = ()     # picture content keys of the live session
        self.live_img_positions: tuple[int, ...] | None = None  # token index of each picture placeholder in `live`
        self.live_saved = False            # the live session is already on disk as it is
        self.ram: list[list] = []          # conservative mirror of parked RAM sessions, oldest first
        self.proc = None                   # the engine process the mirrors describe
        self.evictions: int | None = None
        self.refused_total: int = 0
        self.ram_budget_mib: int | None = None
        self.native_ssd: bool | None = None    # None: the engine has not said yet (neither line in its log)
        self.budget_refused: bool = False
        self.cleanup(spill=False)
        self.dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self.cleanup)
        _say(f"on: {self.dir} (max {max_gb:g} GB, conversations >= {self.min_tokens} tokens)")

    # -- files ------------------------------------------------------------------------------------------------
    def cleanup(self, spill: bool = True) -> None:
        """Delete what this feature wrote.  `spill=False` leaves the engine's own SSD tier folder alone, which is
        how the constructor clears a dead run's leftovers without wiping the tier the live engine is using."""
        try:
            if self.dir.is_dir():
                for p in list(self.dir.iterdir()):
                    if p.is_dir():
                        if p.name == "spill" and not spill:
                            continue
                        shutil.rmtree(p, ignore_errors=True)
                    elif p.is_file() and (p.suffix in (".session", ".tmp") or p.name.endswith(".session.tmp")):
                        p.unlink(missing_ok=True)
                try:
                    self.dir.rmdir()
                except OSError:
                    pass
        except OSError:
            pass
        self.entries = []

    def _drop(self, e: dict) -> None:
        try:
            Path(e["path"]).unlink(missing_ok=True)
        except OSError:
            pass
        if e in self.entries:
            self.entries.remove(e)

    def _trim(self) -> None:
        if not self.max_bytes:
            return
        self.entries.sort(key=lambda e: e["used"])
        while self.entries and sum(e["bytes"] for e in self.entries) > self.max_bytes:
            self._drop(self.entries[0])

    # -- engine state -----------------------------------------------------------------------------------------
    def _probe_engine_caps(self, svc) -> None:
        """Read the engine's RAM cache budget and whether its native SSD tier started (its own startup lines)."""
        self.ram_budget_mib = None
        self.native_ssd = None
        self.budget_refused = False
        self.refused_total = 0
        args = list(svc.engine.spawn[1]) if hasattr(svc.engine, "spawn") else []
        if _RAM_MIB_ARG in args[:-1]:
            try:
                self.ram_budget_mib = int(args[args.index(_RAM_MIB_ARG) + 1])
            except ValueError:
                pass
        log_path = getattr(svc.engine, "log_path", None)
        log_start = getattr(svc.engine, "log_start", None) or 0
        if log_path:
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(log_start)
                    head = f.read(1 << 20)
                if self.ram_budget_mib is None:
                    m = _RAM_BUDGET_RE.search(head)
                    if m:
                        self.ram_budget_mib = int(m.group(1))
                    elif _CACHE_OFF_RE.search(head):
                        self.ram_budget_mib = 0
                if _SSD_ON_RE.search(head):
                    self.native_ssd = True
                elif _SSD_OFF_RE.search(head):
                    self.native_ssd = False
            except OSError:
                pass

    def _sync_engine(self, svc) -> None:
        proc = getattr(svc.engine, "proc", None)
        if proc is not self.proc:            # a (re)started engine: its RAM cache and live session are empty
            self.proc, self.live, self.live_img_keys, self.live_img_positions, self.live_saved = proc, None, (), None, False
            self.ram, self.evictions, self.refused_total = [], None, 0
            self._probe_engine_caps(svc)
        try:
            st = svc.conv_log.poll(getattr(svc.engine, "log_path", None), getattr(svc.engine, "log_start", None))
        except Exception:  # noqa: BLE001
            return
        refused = st.get("refused") or {}
        refused_sum = sum(int(v or 0) for v in refused.values() if isinstance(v, (int, float)))
        if refused.get("budget") or refused.get("ram_floor") or refused.get("ram_after_capture"):
            self.budget_refused = True
        if refused_sum > self.refused_total or self.budget_refused:
            # Once the engine refuses parking, our blind FIFO mirror of RAM is no longer reliable:
            # clear it so a phantom RAM entry can never suppress a valid disk RESTORE.
            self.ram.clear()
        self.refused_total = refused_sum
        if self.ram_budget_mib is not None and self.ram_budget_mib <= 0:
            self.ram.clear()
            return
        ev = int(st.get("evictions") or 0)
        if self.evictions is not None and ev > self.evictions:
            del self.ram[:ev - self.evictions]   # the engine evicts its oldest parked conversations
        self.evictions = ev
        parked = st.get("parked")
        if isinstance(parked, int) and parked >= 0 and len(self.ram) > parked:
            del self.ram[:len(self.ram) - parked]

    def _exceeds_ram_budget(self, live: list) -> bool:
        if self.ram_budget_mib is None:
            return False
        if self.ram_budget_mib <= 0:
            return True
        return len(live) * EST_MIB_PER_TOKEN >= self.ram_budget_mib * 0.80

    def _need_disk_save(self, live: list) -> bool:
        """True when the engine's own RAM + SSD tier cannot reliably keep this conversation reachable, so this
        layer saves it itself.  Even with native SSD on, conversations exceeding the RAM park budget trigger
        `skip parking` instead of spilling, so check the estimated size proactively."""
        if self.budget_refused:
            return True                                                    # "skip parking (.. exceeds available budget)"
        if self.native_ssd is False:
            return True                                                    # RAM only: an eviction here is a lost prefix
        if self.ram_budget_mib is not None and self.ram_budget_mib <= 0:
            return True                                                    # the RAM cache is off
        if self._exceeds_ram_budget(live):
            return True                                                    # too big to park in RAM (won't native-spill)
        if self.native_ssd is None and self.ram_budget_mib is None:
            return True                                                    # unknown engine caps: save defensively
        return False

    def _session(self, svc, action: str, path: str):
        return svc.engine.session_file(action, path)

    def _save_live(self, svc, *, force: bool = False) -> bool:
        live = self.live
        if not live or len(live) < self.min_tokens:
            return False
        if self.live_saved:
            return True
        if not force and not self._need_disk_save(live):
            return False
        img_keys = self.live_img_keys
        img_pos = self.live_img_positions
        name = _session_hash(live, img_keys) + ".session"
        path = str(self.dir / name)

        # Save FIRST before pruning older snapshots so a failed SAVE (e.g. transient low RAM)
        # never destroys an older valid checkpoint of the same conversation.
        t0 = time.perf_counter()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            r = self._session(svc, "save", path)
        except Exception as ex:  # noqa: BLE001 - a failed save only loses this turn's snapshot
            _say(f"save of {len(live)} tokens failed: {ex}")
            return False

        size = int(r.get("bytes") or 0) or (os.path.getsize(path) if os.path.exists(path) else 0)
        saved_n = int(r.get("tokens") or 0)
        # Keep the exact token count reported by the engine for text-only sessions so unfed EOS tokens are never claimed;
        # for image sessions (where engines like Hy-4/NemoChonk expand 1 placeholder into many vision tokens), keep `live` unexpanded.
        saved_toks = list(live[:saved_n]) if (not img_keys and 0 < saved_n < len(live)) else list(live)
        now = time.time()
        for e in list(self.entries):         # remove superseded older snapshots (and any stale record for `path`)
            if e["path"] == path:
                self.entries.remove(e)
            elif len(e["tokens"]) <= len(saved_toks):
                old_n = len(e["tokens"])
                lcp = _lcp_with_images(saved_toks, img_keys, img_pos,
                                       e["tokens"], e["img_keys"], e.get("img_positions"))
                # Drop exact prefix ancestors AND prior turns of the same conversation whose trailing [THINK]
                # block was stripped (matching >= SAME_CONV of the old turn within a 4096-token thinking tail).
                if lcp == old_n or (
                    len(saved_toks) > old_n and lcp >= SAME_CONV * old_n and (old_n - lcp) <= 4096
                ):
                    self._drop(e)

        self.entries.append({"path": path, "tokens": saved_toks, "img_keys": img_keys,
                             "img_positions": img_pos, "bytes": size, "used": now})
        self.live_saved = True
        _say(f"saved {len(saved_toks)} tokens ({size / 1048576:.0f} MiB, {time.perf_counter() - t0:.2f} s)")
        self._trim()
        return True

    # -- hooks (the caller holds the service FIFO) ------------------------------------------------------------
    def before(self, svc, ids, img_keys=None, img_positions=None) -> None:
        if getattr(svc.engine, "batch", 0) or not hasattr(svc.engine, "session_file"):
            return
        with self.lock:
            ids = list(ids)
            keys = tuple(img_keys) if img_keys else ()
            pos = tuple(img_positions) if img_positions is not None else _find_img_positions(svc, ids, keys)
            try:
                self._before(svc, ids, keys, pos)
            finally:
                # the engine holds this prompt (and its reply) after the request
                self.live, self.live_img_keys, self.live_img_positions, self.live_saved = ids, keys, pos, False

    def after(self, output_ids, _extra=None) -> None:
        """Optional post-generation hook: appends generated reply token IDs to `self.live` so saved disk
        entries reflect the full cached session (prompt + reply) for LCP matching and RAM-budget sizing.
        Accepts either `after(output_ids)` or `after(svc, output_ids)`."""
        toks = _extra if _extra is not None else output_ids
        if not toks:
            return
        with self.lock:
            if self.live is not None:
                self.live.extend(toks)
                self.live_saved = False

    def partial(self, n_tokens: int) -> None:
        """Retain a cleanly stopped mid-prefill session truncated to the exact (or conservative unexpanded)
        token count the engine holds, so an immediate retry continues in-place or a session switch saves
        the partial progress to disk."""
        with self.lock:
            if self.live is not None and 0 < n_tokens <= len(self.live):
                if not self.live_img_keys:
                    self.live = self.live[:n_tokens]
                    self.live_saved = False
                    _say(f"kept partial prefill ({n_tokens:,} tokens)")
                    return
                if self.live_img_positions is not None and len(self.live_img_positions) == len(self.live_img_keys):
                    keep = sum(1 for p in self.live_img_positions if p < n_tokens)
                    self.live = self.live[:n_tokens]
                    self.live_img_keys = self.live_img_keys[:keep]
                    self.live_img_positions = self.live_img_positions[:keep]
                    self.live_saved = False
                    _say(f"kept partial prefill ({n_tokens:,} tokens, {keep} img)")
                    return
            self.live, self.live_img_keys, self.live_img_positions, self.live_saved = None, (), None, False

    def invalidate_live(self) -> None:
        """Clear tracked live session when the engine dropped its KV state (e.g., nonfinite logits or prefill cancel)."""
        with self.lock:
            self.live, self.live_img_keys, self.live_img_positions, self.live_saved = None, (), None, False

    def _pick_best_entry(self, ids: list, img_keys: tuple,
                         img_positions: tuple[int, ...] | None = None) -> tuple[dict | None, int]:
        """Pick the entry with the longest common prefix; on equal LCP, prefer the smallest file
        (uses less RAM on restore, reads faster, and is more likely to keep early checkpoints)."""
        best, best_n = None, 0
        for e in self.entries:
            n = _lcp_with_images(ids, img_keys, img_positions,
                                 e["tokens"], e["img_keys"], e.get("img_positions"))
            if n > best_n:
                best, best_n = e, n
            elif n == best_n and n > 0 and best is not None:
                if (e["bytes"], -e["used"]) < (best["bytes"], -best["used"]):
                    best = e
        return best, best_n

    def _before(self, svc, ids, img_keys: tuple, img_positions: tuple[int, ...] | None = None) -> None:
        self._sync_engine(svc)
        live = self.live
        lcp_live = _lcp_with_images(ids, img_keys, img_positions,
                                    live, self.live_img_keys, self.live_img_positions) if live else 0
        if live and lcp_live >= SAME_CONV * len(live):
            return                                   # the live conversation goes on

        ram_best = max((_lcp(ids, r) for r in self.ram), default=0)
        best, best_n = self._pick_best_entry(ids, img_keys, img_positions)
        restore = (best is not None and best_n >= self.min_tokens
                   and best_n > max(ram_best, lcp_live) + min(RESTORE_MARGIN, self.min_tokens)
                   and Path(best["path"]).is_file())

        if live and len(live) >= self.min_tokens:
            if restore:
                _say(f"switching session (live={len(live):,}, match={lcp_live:,} -> "
                     f"disk={len(best['tokens']):,}, {best_n:,} reused)")
            else:
                pct = 100.0 * lcp_live / max(1, len(live))
                img_only_miss = (
                    bool(self.live_img_keys)
                    and lcp_live == 0
                    and (self.live_img_positions is None or img_positions is None)
                    and self.live_img_keys != img_keys[:len(self.live_img_keys)]
                )
                if img_only_miss:
                    _say(f"prefix diverged on images (live={len(self.live_img_keys)} img, new={len(img_keys)} img)")
                else:
                    tok = getattr(svc, "tok", None)
                    ctx_before = _diff_snippet(tok, live, max(0, lcp_live - 8), window=min(8, lcp_live), max_chars=48) if lcp_live > 0 else "''"
                    old_snip = _diff_snippet(tok, live, lcp_live)
                    new_snip = _diff_snippet(tok, ids, lcp_live)
                    _say(f"prefix diverged at token {lcp_live:,} of {len(live):,} ({pct:.1f}% match, new={len(ids):,}) "
                         f"after {ctx_before} | live={old_snip} -> new={new_snip}")

        saved = False
        if live:
            # Force-save `live` before RESTORE overwrites the GPU slot directly (bypassing engine RAM parking).
            saved = self._save_live(svc, force=restore)

        if restore:
            t0 = time.perf_counter()
            try:
                self._session(svc, "restore", best["path"])
            except Exception as ex:  # noqa: BLE001 - the prompt is read from where the engine stands
                transient = bool(_TRANSIENT_ERR_RE.search(str(ex))) and Path(best["path"]).is_file()
                if transient:
                    _say(f"restore of {len(best['tokens'])} tokens skipped (transient, kept on disk): {ex}")
                else:
                    _say(f"restore of {len(best['tokens'])} tokens failed: {ex}")
                    self._drop(best)
                if hasattr(svc, "ensure_loaded"):
                    svc.ensure_loaded()
                self._sync_engine(svc)
                if live and not saved and self.proc is getattr(svc.engine, "proc", None):
                    self._park(live, ids)
                return
            best["used"] = time.time()
            _say(f"restored {len(best['tokens'])} tokens ({best_n} reused, "
                 f"{time.perf_counter() - t0:.2f} s)")
            return

        if live and not saved:
            self._park(live, ids)

    def _park(self, live, ids) -> None:
        """Mirror the engine parking `live` in RAM only when the RAM cache is active and trusted; never let a
        speculative RAM mirror shadow a session that was saved to disk or refused parking."""
        if self.budget_refused:
            self.ram.clear()
            return
        if self.ram_budget_mib is not None and self.ram_budget_mib <= 0:
            self.ram.clear()
            return
        hit = max(self.ram, key=lambda r: _lcp(ids, r), default=None)
        if hit is not None and _lcp(ids, hit) >= self.min_tokens:
            self.ram.remove(hit)
        if len(live) >= self.min_tokens and not self._exceeds_ram_budget(live):
            self.ram.append(list(live))


def from_config(cfg: dict, config_path: str | None) -> ConvDiskCache | None:
    parsed = _parse_cfg(cfg, config_path)
    if parsed is None:
        return None
    base, max_gb, min_tokens = parsed
    return ConvDiskCache(str(base), max_gb=max_gb, min_tokens=min_tokens)