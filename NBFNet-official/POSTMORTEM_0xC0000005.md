# Postmortem: a self-inflicted `0xC0000005` in a long NBFNet training run

**TL;DR** — A recurring `0xC0000005` (access violation) inside CPython during long
training runs was traced not to the GPU, the driver, or the model code, but to a
**diagnostic hook we had installed into `site-packages` ourselves**:
`faulthandler.dump_traceback_later(300, repeat=True)`, which walks every thread's
stack every five minutes without holding the GIL. Removing it ended the crashes.

This note documents the signature, the hypotheses that were eliminated (with the
evidence for each), and the time-line reasoning that finally identified the cause.
It is written for anyone running heavy custom kernels under CPython on Windows.

---

## 1. Signature

All crashes shared one signature, regardless of configuration:

```
ExceptionCode: c0000005 (Access violation)
Faulting module: python312.dll
Offset:          0x287734 / 0x287747 / 0x28774b / 0x287719 (same code region)
Read address:    0x70 / 0x71   -> [tstate + 0x70]
Main thread:     blocked in nvcuda64!cuStreamSynchronize
```

Two features made this look like a GPU problem:

1. the faulting thread's stack ended inside CPython's internal traceback/thread-state
   handling, i.e. **a victim, not a culprit**;
2. the **main thread was always waiting on the GPU driver**, and at the moment of
   death the GPU was idle (0 %, low clock).

That combination ("GPU stopped, then Python crashed") is easy to misread as a
driver-level fault. It is worth stating up front: **the crashing stack is often the
first place a corrupted pointer is *read*, not the place where it was *written*.**

## 2. Hypotheses eliminated

Each entry lists the evidence that ruled it out, not just a conclusion.

| Hypothesis | Why it was ruled out |
|---|---|
| Unstable GPU overclock | Crashes persisted at stock clocks |
| VRAM exhaustion / WDDM paging | Crashed at 3.2 GB / 6 GB (half headroom) as well as at 5.8 GB |
| Host memory exhaustion | The "13 GB held, disk at 100 %" observation was *Windows Error Reporting writing a 14 GB crash dump*, not a cause |
| Compiler flags (`-Ofast`, mismatched MSVC) | Environment was rebuilt with MSVC 14.37 + `-O2`; crashes continued |
| External process kill | Event ID 1000 entries showed application-level crashes |
| TDR timeout | `TdrDelay` raised 2 s → 60 s and rebooted; crash still occurred after 1 h 14 min, and **no** Event 4101 was ever logged |
| Hardware-accelerated GPU scheduling (HAGS) | Disabling it changed throughput only (12.5 → 12.48 min/100 updates) |
| GPU driver version | Downgrading 582.78 → 566.14 made it **worse** (survival 0.5–15 h → 8 min) |

## 3. Root cause

A file we placed at `site-packages/sitecustomize.py` (loaded automatically by
**every** interpreter start):

```python
import faulthandler, os

_d = r"...\stacks"
os.makedirs(_d, exist_ok=True)
faulthandler.dump_traceback_later(
    300, repeat=True,
    file=open(os.path.join(_d, "stack_%d.txt" % os.getpid()), "w"))
```

`dump_traceback_later(..., repeat=True)` starts a **watchdog thread** that, every
300 s, walks the frames/thread-states of *all other threads* **without holding the
GIL**. A thread that is concurrently modifying or releasing its own frame state can
leave a `PyThreadState` pointer that is freed or reused. The walker dereferences it
anyway; the next field read is `tstate->next` at `+0x70`, which is exactly the
faulting address observed in every dump.

The GPU connection is incidental: `Py_DumpTracebackThreads`-style walks happen on a
timer, so the fault surfaces at whatever moment the watchdog runs, while the main
thread happens to be parked in a CUDA stream synchronisation — which is why every
crash *looked* GPU-related.

## 4. Time-line evidence (the decisive step)

Windows Event Log, `Application`, Event ID 1000, python.exe crashes:

| Timestamp | Fault offset | python312 timestamp |
|---|---|---|
| 11-10 15:24 | `0x17c6305` | `0x6a3d7c89` (different build) |
| **11-14 17:26:30** | — | **`sitecustomize.py` created** |
| **11-14 20:15** | **`0x287734`** | `0x6a96de9b` ← first crash of this family |
| 11-15 … 11-22 | `0x2877xx` (15 events) | same build |
| 11-20 22:20, 11-21 20:16 | `0x17c6305` | `0x6a3d7c89` (separate family) |

**No `0x2877xx` crash exists before the hook was installed; the first one appears
2 h 49 min after.** That alignment — not a theory — is what identified the cause.

## 5. Why the same fault was invisible in one run and observable in the other

This was the single most important factor in solving the case.

**Run A — `faulthandler` disabled** (`NBFNET_NO_FAULTHANDLER=1`):

```
access violation on a non-training thread
  -> no handler installed
  -> Windows default path: WER writes a full dump, terminates the process
  -> unhandled exception = process-level death; every thread dies
  -> log shows only EXITCODE=-1073741819 plus a 10-16 GB dump
```

**Run B — `faulthandler.enable()` (the official interpreter path):**

```
access violation
  -> faulthandler's vectored exception handler prints
     "Windows fatal exception: access violation" to the log
  -> EXCEPTION_CONTINUE_SEARCH: the exception continues to that thread's
     hard-error dialog ("python.exe has stopped working, click to terminate")
  -> while the dialog is open, ONLY the faulting thread is parked
  -> all other threads keep running: the BCE heartbeat continues, epochs
     advance, checkpoints are written and archived
```

So "training survived with a dialog on screen" was not the fault failing to
happen — it was **a single non-training thread dying while the training thread
carried on**. That partial-zombie state is what produced the only observable
evidence we ever had.

Corollary: the earlier conclusion "disabling faulthandler made the crashes stop"
was wrong. The crashes continued; they became **silent**. Turning the handler off
removed the one entry point through which the fault was visible.

## 6. Verification

```
Removed     2026-11-24 21:36
Reboot      2026-11-24 21:44   (so no process reloads the hook)
Training    2026-11-24 21:47 onward
Uptime      21:47 (11-24) -> 01:49 (12-01, process exit) ≈ 148 h, zero crashes
            (mid-run measurement of the same window: 38.5 h at 11-26 12:17)
Completed   all 20 epochs inside the clean window (model_epoch_3..20; ep20 saved 01:28:34)
Baseline    before the fix: longest continuous run 10 h 46 min,
            12 training crashes recorded (45.9 h lost),
            18 Event-1000 0xC0000005 crashes in python312.dll
            between 11-14 20:15 and 11-22 11:32
```

The clean window ended up covering the entire remaining training: ≈148 hours with zero crashes
(~14x the previous longest run of 10 h 46 min), and all 18 Event-1000
crashes fall inside the exact period in which the hook was installed. The
attribution is considered settled.

## 7. Lessons that generalise

1. **Diagnostics must not be installed globally.** A file in `site-packages`
   silently changes every interpreter in the environment. Put instrumentation in
   the launcher, scope it to the target process, and delete it when done.
2. **Anything invasive needs a tracked expiry.** Ours was listed for removal twice
   and never removed, because removal depended on someone else's approval.
3. **"The stack ends in the interpreter" usually means the interpreter is the
   victim.** Look for what else walks thread state: `faulthandler`, profilers,
   sampling tools, GC hooks, C extensions holding stale references.
4. **A GPU-looking signature is not necessarily a GPU bug.** If the main thread is
   always parked in a driver call, check whether the crash is a *timer-driven*
   walker that fires independently of GPU progress.
5. **Eliminate hypotheses with evidence, and record the cost.** Seven hypotheses
   were ruled out here; each cost hours to days. Writing down *why* something was
   ruled out is what makes the last step (time-line alignment) possible.

## 8. How to check for this in your own environment

```powershell
# any global startup hooks?
Get-ChildItem <venv>\Lib\site-packages -Filter "sitecustomize.py" -Recurse
Get-ChildItem <venv>\Lib\site-packages -Filter "usercustomize.py" -Recurse

# is faulthandler installed by default?
python -c "import faulthandler; print(faulthandler.is_enabled())"

# which processes are dumping stacks?
Get-ChildItem <project>\stacks -ErrorAction SilentlyContinue
```

If a `dump_traceback_later(..., repeat=True)` watchdog is active, disable it before
attributing crashes to a GPU driver: the watchdog itself is a plausible source of
`[tstate + 0x70]`-style faults under concurrent thread churn.

## Appendix: crash-dialog evidence

`postmortem_assets/` archives the recurring `python.exe` application-error
dialogs (an instruction referencing `0x...0070`, which could not be read):

| File | What it shows |
|---|---|
| `11-23_1224_dialog_rsi0_read0x70.jpg` | monitor photo of the dialog (read `0x...0070`), cropped to the dialog only |
| `11-24_dialog_crop.png` | tight crop of the same dialog on 11-24 |
| `11-24_scene_dialog_rsi8_read0x78_dump_capture.png` | dump-capture variant (rsi=8, read `0x...078`) |
| `dialog_read0x70_screenshot.png` | clean screen capture of the dialog (instruction `0x00007FF8456E990` → read `0x...0070`) |

The same signature recurred across the event-level crashes; instruction addresses vary with ASLR.
