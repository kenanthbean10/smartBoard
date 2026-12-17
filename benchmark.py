# benchmark.py
# ACCURACY TEST of the board memory and the page detection, with a known answer.
#
# Why synthetic? To measure accuracy you need the TRUE clean board in every frame.
# With a real camera you never have it. So this script builds a small "lecture video"
# where we know everything: a hand writes 3 lines, rests, erases the board, writes
# 3 new lines. Then each method (median / mog2 / knn / mask / hybrid / final) watches the
# video, and we compare what it remembered with the truth.
#
# mog2 and knn are the two classic background-subtraction methods of OpenCV (Gaussian mixture
# model and K-nearest neighbours, Zivkovic 2004/2006). They replace my thin-ink rule in the
# same cell memory, so the comparison shows which "who is in front?" detector works best.
#
#   python benchmark.py            -> prints a table, writes benchmark_report.md
#                                     and report_images/benchmark_example.png (for the slides)
#
# Two scenarios:
#   paper     : only a hand + forearm in front of the paper (like the laptop demo).
#               The AI person model sees NOTHING (this is what happened in our tests).
#   classroom : body + arm + hand. The AI person model finds the body and the arm,
#               but misses the hand and the pen (also seen in our tests).

import json
import os
import time
import cv2
import numpy as np
import board_core as core
import evaluate

W, H = 600, 760              # size of the straightened board
FPS = 15
SEED = 7

PAGE_A = [("Hello class", (20, 20, 20), 120),
          ("Computer Vision", (150, 60, 20), 240),      # blue, underlined (important)
          ("Edge detection", (20, 20, 20), 360)]
PAGE_B = [("Lecture two", (40, 40, 190), 160),          # red marker
          ("Hough transform", (40, 140, 40), 290),       # green marker
          ("Exam on Monday", (20, 20, 20), 420)]
UNDERLINED = "Computer Vision"

# classic background subtraction (OpenCV). history = how many frames the model remembers;
# 150 frames = 10 s: the best of 150 / 300 / 500 for both methods in our tuning run
# (python benchmark.py tune), so the classic methods get a fair chance.
CLASSIC_HISTORY = 150
CLASSIC = {
    "mog2": lambda h=None: cv2.createBackgroundSubtractorMOG2(history=h or CLASSIC_HISTORY,
                                                             varThreshold=16, detectShadows=True),
    "knn": lambda h=None: cv2.createBackgroundSubtractorKNN(history=h or CLASSIC_HISTORY,
                                                           dist2Threshold=400, detectShadows=True),
}
METHODS = ("median", "mog2", "knn", "mask", "hybrid", "final")

# 4 more lectures with other words, marker colours, line positions, underlined line and camera
# noise (python benchmark.py lectures): the same test again, to show the results are not the
# luck of one video. Lecture 1 = PAGE_A / PAGE_B above.
BLACK, BLUE, RED, GREEN = (20, 20, 20), (150, 60, 20), (40, 40, 190), (40, 140, 40)
MORE_LECTURES = [
    dict(PAGE_A=[("Good morning", BLACK, 140), ("Image filters", BLUE, 270), ("Gaussian blur", RED, 400)],
         PAGE_B=[("Optical flow", GREEN, 130), ("Exam on Friday", BLACK, 260), ("Read chapter 3", BLUE, 390)],
         UNDERLINED="Exam on Friday", SEED=11),
    dict(PAGE_A=[("Lecture three", BLUE, 120), ("Corners", BLACK, 230), ("Harris detector", RED, 340)],
         PAGE_B=[("Homework", BLACK, 150), ("Due on Sunday", GREEN, 280), ("Segmentation", BLUE, 410)],
         UNDERLINED="Harris detector", SEED=23),
    dict(PAGE_A=[("Deep learning", BLACK, 160), ("Neural networks", GREEN, 300), ("Training data", BLACK, 440)],
         PAGE_B=[("Quiz today", RED, 120), ("Convolution", BLACK, 250), ("Pooling layers", BLUE, 380)],
         UNDERLINED="Training data", SEED=37),
    dict(PAGE_A=[("Camera models", RED, 130), ("Calibration", BLACK, 250), ("Pinhole camera", BLUE, 370)],
         PAGE_B=[("Stereo vision", BLACK, 170), ("Depth maps", GREEN, 300), ("Thank you", BLACK, 430)],
         UNDERLINED="Calibration", SEED=51),
]


# ======================== 1. DRAW THE LECTURE ========================

def paper_background():
    """White paper with uneven, warm lighting (like a real room)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 236 - 20 * xx / W - 12 * yy / H
    texture = np.random.default_rng(1).normal(0, 1.5, (H, W)).astype(np.float32)
    light = light + cv2.GaussianBlur(texture, (0, 0), 2)
    return np.dstack([light * 0.95, light * 0.985, light])          # B, G, R


def text_layers(page):
    """One alpha mask (0..1) per text line, plus its color and x-range."""
    layers = []
    for text, color, y in page:
        mask = np.zeros((H, W), np.uint8)
        cv2.putText(mask, text, (40, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.55, 255, 3,
                    cv2.LINE_AA)
        if text == UNDERLINED:
            cv2.line(mask, (40, y + 18), (420, y + 18), 255, 3, cv2.LINE_AA)
        xs = np.where(mask.max(axis=0) > 0)[0]
        layers.append({"alpha": mask.astype(np.float32) / 255, "color": color,
                       "x0": int(xs.min()), "x1": int(xs.max()), "y": y})
    return layers


def schedule():
    """Frame-by-frame plan: what is written, where the hand is, what is erased."""
    steps = []                                   # one dict per frame

    def add(seconds, **state):
        for i in range(int(seconds * FPS)):
            steps.append(dict(state, t=i / max(1, int(seconds * FPS) - 1)))

    # seg = the "event" each frame belongs to (for the erase-detection confusion matrix)
    add(1.0, kind="idle", page="A", line=-1, seg="start")
    for n in range(3):
        add(0.5, kind="enter", page="A", line=n, seg=f"write A{n + 1}")
        add(3.0, kind="write", page="A", line=n, seg=f"write A{n + 1}")
        add(1.2, kind="rest", page="A", line=n, seg=f"write A{n + 1}")   # hand rests (hard case!)
    add(0.6, kind="leave", page="A", line=2, seg="pause A")
    add(2.5, kind="idle", page="A", line=3, check="A", seg="pause A")    # page A complete
    for n in range(3):
        add(1.6, kind="erase", page="A", line=n, seg="ERASE")
    add(0.6, kind="leave_erase", page="A", line=3, seg="ERASE")
    add(2.5, kind="idle", page="B", line=-1, seg="ERASE")
    for n in range(3):
        add(0.5, kind="enter", page="B", line=n, seg=f"write B{n + 1}")
        add(3.0, kind="write", page="B", line=n, seg=f"write B{n + 1}")
        add(1.2, kind="rest", page="B", line=n, seg=f"write B{n + 1}")
    add(0.6, kind="leave", page="B", line=2, seg="pause B")
    add(2.5, kind="idle", page="B", line=3, check="B", seg="pause B")    # page B complete
    return steps


def draw_hand(frame, fg, tip, scenario, eraser=False):
    """Hand (+ pen or eraser), forearm/sleeve, and the body in the classroom scenario.
    fg collects 'what is in front of the board'; person collects what the AI would see."""
    px, py = int(tip[0]), int(tip[1])
    person = np.zeros((H, W), np.uint8)
    skin = (120, 150, 200)
    sleeve = (95, 60, 45) if scenario == "classroom" else skin
    shapes = []                                   # (drawing function, color, seen by AI?)
    if scenario == "classroom":
        shapes.append((lambda m, c: cv2.ellipse(m, (min(W + 60, px + 330), py + 330), (190, 360),
                                                0, 0, 360, c, -1), (110, 80, 60), True))
    shapes.append((lambda m, c: cv2.line(m, (px + 55, py + 55), (px + 330, py + 520), c, 70),
                   sleeve, scenario == "classroom"))
    if eraser:
        shapes.append((lambda m, c: cv2.rectangle(m, (px - 45, py - 23), (px + 45, py + 23), c, -1),
                       (75, 72, 70), False))
        shapes.append((lambda m, c: cv2.ellipse(m, (px + 20, py + 30), (44, 30), 30, 0, 360, c, -1),
                       skin, False))
    else:
        shapes.append((lambda m, c: cv2.line(m, (px, py), (px + 46, py + 46), c, 5),
                       (35, 35, 35), False))                          # pen
        shapes.append((lambda m, c: cv2.ellipse(m, (px + 40, py + 36), (46, 32), 35, 0, 360, c, -1),
                       skin, False))                                  # hand
        shapes.append((lambda m, c: cv2.ellipse(m, (px + 16, py + 16), (20, 10), 45, 0, 360, c, -1),
                       skin, False))                                  # fingers
    # soft shadow first (shifted, blurred), then the shapes
    shadow = np.zeros((H, W), np.uint8)
    for draw, _, _ in shapes:
        draw(shadow, 255)
    shift = np.float32([[1, 0, 14], [0, 1, 18]])
    shadow = cv2.GaussianBlur(cv2.warpAffine(shadow, shift, (W, H)), (0, 0), 9) / 255.0
    frame *= (1 - 0.18 * shadow)[:, :, None]
    for draw, color, seen in shapes:
        m = np.zeros((H, W), np.uint8)
        draw(m, 255)
        a = cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32)[:, :, None] / 255
        shade = np.linspace(1.08, 0.9, H, dtype=np.float32)[:, None, None]
        frame[:] = frame * (1 - a) + np.float32(color) * shade * a
        fg |= m > 0
        if seen:
            person |= m
    return person


def render(steps, layers_a, layers_b, scenario, rng):
    """Yield (camera frame, AI person mask, true clean board ink, info) for every frame."""
    bg = paper_background()
    erased = np.zeros((H, W), np.float32)          # where the eraser removed page A
    written = {"A": [0.0] * 3, "B": [0.0] * 3}      # how much of each line is written (0..1)
    for s in steps:
        page = layers_a if s["page"] == "A" else layers_b
        tip, eraser = None, False
        if s["kind"] in ("write", "rest", "enter"):
            L = page[s["line"]]
            if s["kind"] == "write":
                written[s["page"]][s["line"]] = s["t"]
            frac = written[s["page"]][s["line"]]
            x = L["x0"] + frac * (L["x1"] - L["x0"])
            tip = (x, L["y"] - 8)
            if s["kind"] == "enter":                 # hand arrives from the bottom right
                tip = (x + (1 - s["t"]) * 300, L["y"] - 8 + (1 - s["t"]) * 300)
        elif s["kind"] == "leave":
            L = page[s["line"]]
            tip = (L["x1"] + s["t"] * 320, L["y"] - 8 + s["t"] * 320)
        elif s["kind"] == "erase":
            L = layers_a[s["line"]]
            x = L["x0"] - 30 + s["t"] * (L["x1"] - L["x0"] + 60)
            tip, eraser = (x, L["y"] - 12), True
            cv2.rectangle(erased, (int(x) - 45, L["y"] - 60), (int(x) + 45, L["y"] + 35), 1, -1)
        elif s["kind"] == "leave_erase":
            tip, eraser = (W - 60 + s["t"] * 300, 420 + s["t"] * 300), True

        # the true board: paper + written ink (page A minus erased parts, then page B)
        ink_alpha = np.zeros((H, W), np.float32)
        ink_color = np.zeros((H, W, 3), np.float32)
        for name, lay in (("A", layers_a), ("B", layers_b)):
            for n, L in enumerate(lay):
                frac = written[name][n]
                if frac <= 0:
                    continue
                cut = int(L["x0"] + frac * (L["x1"] - L["x0"]))
                a = L["alpha"].copy()
                a[:, cut + 1:] = 0
                if name == "A":
                    a *= (1 - erased)
                ink_color[a > ink_alpha] = L["color"]
                ink_alpha = np.maximum(ink_alpha, a)
        clean = bg * (1 - ink_alpha[:, :, None]) + ink_color * ink_alpha[:, :, None]

        frame = clean.copy()
        fg = np.zeros((H, W), bool)
        person = np.zeros((H, W), np.uint8)
        if tip is not None:
            person = draw_hand(frame, fg, tip, scenario, eraser)
        # camera: auto-exposure reacts to big dark things, plus sensor noise
        gain = 1 + 0.10 * fg.mean() + rng.normal(0, 0.004)
        frame = np.clip(frame * gain + rng.normal(0, 2.5, frame.shape), 0, 255).astype(np.uint8)
        if person.any():                         # the AI mask is dilated like in board_memory.py
            person = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12)))
        yield frame, person, ink_alpha > 0.5, fg, s


# ======================== 2. MEASURE ========================

def ink_scores(pred_ink, true_ink, tolerance=3):
    """precision, recall, F1 and ghost pixels (ink that is not on the real board)."""
    k = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    true_near = cv2.dilate(true_ink.astype(np.uint8), k) > 0
    pred_near = cv2.dilate(pred_ink.astype(np.uint8), k) > 0
    tp_p = np.count_nonzero(pred_ink & true_near)
    precision = tp_p / max(1, np.count_nonzero(pred_ink))
    recall = np.count_nonzero(true_ink & pred_near) / max(1, np.count_nonzero(true_ink))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    ghosts = np.count_nonzero(pred_ink & ~true_near)
    return precision, recall, f1, ghosts


class Runner:
    """One method watching the video (memory + page detector + measurements)."""

    def __init__(self, method, history=None, label=None):
        self.method = label or method
        self.kind = method
        # mog2 / knn: an OpenCV background model says what is in front (instead of the thin-ink rule)
        self.subtractor = CLASSIC[method](history) if method in CLASSIC else None
        self.mem = self.detector = None
        self.pages, self.last_page = [], None
        self.ghost_sum = self.ghost_max = self.n = 0
        self.residue_sum = 0.0
        self.checkpoints, self.times, self.example = {}, [], None
        self.cells = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}   # teacher cells protected or not
        self.erase_pages, self.segments = [], set()

    def step(self, i, frame, person, true_ink, fg, s, example_at):
        now = i / FPS
        if self.subtractor is not None:
            moving = self.subtractor.apply(frame)          # 255 = foreground, 127 = shadow, 0 = background
            moving = cv2.morphologyEx((moving > 0).astype(np.uint8) * 255, cv2.MORPH_OPEN,
                                      np.ones((3, 3), np.uint8))          # remove single noisy pixels
            moving = cv2.dilate(moving, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12)))
            person = person | moving                        # AI person mask + background model
        if self.mem is None:
            memory_kind = "hybrid" if self.kind in CLASSIC else self.kind
            self.mem, self.detector = core.BoardMemory(frame, memory_kind), core.PageDetector()
            return
        if self.kind == "median":
            person = np.zeros_like(person)      # the median method uses no person mask
        before, ink_before = self.mem.memory.copy(), self.mem.memory_ink.copy()
        t0 = time.perf_counter()
        erased = self.mem.update(frame, person, now)
        page = None
        if self.kind != "median":
            page = self.detector.step(erased, now, before, ink_before, self.mem.memory_ink,
                                      self.last_page)
        self.times.append(time.perf_counter() - t0)
        self.segments.add(s["seg"])
        if page is not None:
            self.pages.append(page)
            self.erase_pages.append(s["seg"])   # in which event was a page saved?
            self.last_page = page
        if self.mem.updated is not None:        # confusion matrix: is the teacher's cell protected?
            teacher = core.cells_touched(fg.astype(np.uint8), self.mem.grid)
            protected = ~self.mem.updated
            self.cells["tp"] += int(np.count_nonzero(teacher & protected))
            self.cells["fn"] += int(np.count_nonzero(teacher & ~protected))   # teacher copied!
            self.cells["fp"] += int(np.count_nonzero(~teacher & protected))   # only a delay
            self.cells["tn"] += int(np.count_nonzero(~teacher & ~protected))
        if i % 5 == 0:                          # how much "teacher" is left in the memory?
            g = ink_scores(core.find_ink(self.mem.memory) > 0, true_ink)[3]
            self.ghost_sum, self.n, self.ghost_max = self.ghost_sum + g, self.n + 1, max(self.ghost_max, g)
            gray = cv2.cvtColor(self.mem.memory, cv2.COLOR_BGR2GRAY)
            near_ink = cv2.dilate(true_ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            self.residue_sum += np.count_nonzero((gray < 200) & ~near_ink) / (H * W)
        if i == example_at:
            self.example = self.mem.memory.copy()
        if s.get("check") and s["t"] >= 1.0:
            self.checkpoints[s["check"]] = (ink_scores(core.find_ink(self.mem.memory) > 0, true_ink),
                                            true_ink.copy())

    def finish(self, scenario):
        # the teacher presses q at the end: last page (if it has writing and is new)
        final = self.mem.memory
        if core.has_writing(final) and (self.last_page is None or
                                        core.ink_overlap(final, self.last_page) < core.DUPLICATE_OVERLAP):
            self.pages.append(final.copy())
        # which saved pages are correct? (ink F1 >= 0.7 against page A or page B)
        expected = {name: self.checkpoints[name][1] for name in ("A", "B")}
        found, false_pages = set(), 0
        for p in self.pages:
            pred = core.find_ink(p) > 0
            best = max(expected, key=lambda n: ink_scores(pred, expected[n])[2])
            if ink_scores(pred, expected[best])[2] >= 0.7 and best not in found:
                found.add(best)
            else:
                false_pages += 1
        # erase detection, per event: 1 real erase ("ERASE") and 9 other events
        # (writing a line with the hand resting, pauses). Did the event make a new page?
        with_page = set(self.erase_pages)
        others = self.segments - {"ERASE"}
        erase = {"tp": int("ERASE" in with_page), "fn": int("ERASE" not in with_page),
                 "fp": len(others & with_page), "tn": len(others - with_page)}
        cA, cB = self.checkpoints["A"][0], self.checkpoints["B"][0]
        return {"method": self.method, "scenario": scenario,
                "F1_A": cA[2], "F1_B": cB[2], "precision_B": cB[0], "recall_B": cB[1],
                "ghost_mean": self.ghost_sum / max(1, self.n), "ghost_max": self.ghost_max,
                "residue": 100 * self.residue_sum / max(1, self.n),
                "pages": len(self.pages), "correct": len(found), "false": false_pages,
                "missed": len(expected) - len(found), "ms": 1000 * float(np.mean(self.times)),
                "cells": self.cells, "erase": erase}


def run_scenario(scenario, methods, layers_a, layers_b, steps, example_at, runners=None):
    """Render the video ONCE and let all methods watch it at the same time."""
    runners = runners or [Runner(m) for m in methods]
    rng = np.random.default_rng(SEED)
    camera_example = None
    for i, (frame, person, true_ink, fg, s) in enumerate(render(steps, layers_a, layers_b,
                                                                  scenario, rng)):
        for r in runners:
            r.step(i, frame, person, true_ink, fg, s, example_at)
        if i == example_at:
            camera_example = frame.copy()
        if i % 100 == 0:
            print(f"  {scenario}: frame {i}/{len(steps)}", end="\r")
    print(" " * 40, end="\r")
    return [r.finish(scenario) for r in runners], camera_example, {r.method: r.example for r in runners}


def main():
    layers_a, layers_b = text_layers(PAGE_A), text_layers(PAGE_B)
    steps = schedule()
    # an example frame: hand resting at the end of line 2 of page A
    rest_frames = [i for i, s in enumerate(steps) if s["kind"] == "rest" and s["line"] == 1
                   and s["page"] == "A"]
    example_at = rest_frames[-1]
    print(f"This takes a few minutes (2 videos x {len(METHODS)} methods)...")
    print(f"Synthetic lecture: {len(steps)} frames ({len(steps) / FPS:.0f} s), "
          f"2 pages expected, 1 erase.\n")
    rows, examples, camera = [], {}, {}
    methods = METHODS
    for scenario in ("paper", "classroom"):
        results, camera[scenario], memories = run_scenario(scenario, methods, layers_a, layers_b,
                                                           steps, example_at)
        for r in results:
            rows.append(r)
            examples[(scenario, r["method"])] = memories[r["method"]]
            print(f"{scenario:9s} {r['method']:6s} | F1 page A {r['F1_A']:.3f} | F1 page B {r['F1_B']:.3f}"
                  f" | ghost px {r['ghost_mean']:7.0f} (max {r['ghost_max']:5d})"
                  f" | residue {r['residue']:5.2f}% | pages {r['pages']} "
                  f"(correct {r['correct']}, false {r['false']}, missed {r['missed']})"
                  f" | {r['ms']:.0f} ms/frame")

    # picture for the slides: camera frame + what each method remembers
    rows_img = []
    for scenario in ("paper", "classroom"):
        tiles = []
        for label, img in [("camera", camera[scenario])] + [(m, examples[(scenario, m)])
                                                            for m in methods]:
            t = cv2.resize(img, (240, 304))
            cv2.putText(t, f"{label}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            tiles.append(t)
        rows_img.append(np.hstack(tiles))
    big = np.vstack(rows_img)
    os.makedirs("report_images", exist_ok=True)
    cv2.imwrite("report_images/benchmark_example.png", big)

    with open("benchmark_report.md", "w", encoding="utf-8") as f:
        f.write("# Benchmark: board memory and page detection (synthetic lecture)\n\n")
        f.write(f"{len(steps)} frames at {FPS} fps ({len(steps) / FPS:.0f} s): a hand writes 3 lines, "
                "rests, erases everything, writes 3 new lines. 2 pages expected.\n\n")
        f.write("* **F1** = how well the remembered ink matches the true ink (1.0 = perfect), "
                "measured when the page is complete.\n")
        f.write("* **ghost px** = 'ink' in the memory that is not on the real board "
                "(hand / pen / shadow left behind), mean over the video.\n")
        f.write("* **residue** = % of the board covered by dark leftovers.\n")
        f.write("* **pages** = saved pages (correct / false / missed).\n\n")
        f.write("| scenario | method | F1 page A | F1 page B | ghost px (mean) | ghost px (max) "
                "| residue % | pages | correct | false | missed | ms/frame |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['scenario']} | {r['method']} | {r['F1_A']:.3f} | {r['F1_B']:.3f} | "
                    f"{r['ghost_mean']:.0f} | {r['ghost_max']} | {r['residue']:.2f} | {r['pages']} | "
                    f"{r['correct']} | {r['false']} | {r['missed']} | {r['ms']:.0f} |\n")
        f.write("\nMethods: median = Method 1 (temporal median), mog2 / knn = OpenCV background "
                "subtraction (Gaussian mixture / K-nearest neighbours) + cell age, mask = Method 2 "
                "(AI person mask), hybrid = Method 3 (mask + cell age), final = Method 4 "
                "(hybrid + thin-ink rule).\n")
        f.write("\n![example](report_images/benchmark_example.png)\n")

        # ---------- confusion matrices ----------
        f.write("\n## Confusion matrices\n\n")
        f.write("**1. Teacher removal, per cell and per frame.** Truth: is the teacher (body, hand, "
                "pen, eraser) in this 16x16 cell? Prediction: did the method PROTECT the cell "
                "(not copy it into the clean board)? FN = a teacher cell copied into the board "
                "(this is what makes ghosts). FP = an empty cell waiting a bit longer (harmless).\n\n")
        f.write("| scenario | method | TP | FN (ghost risk) | FP | TN | recall | precision | accuracy |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        print("\nConfusion matrix 1 - is the teacher's cell protected? (per cell, per frame)")
        for r in rows:
            if r["method"] == "median":
                continue                        # the median does not decide per cell
            c = r["cells"]
            m = evaluate.binary_confusion(c["tp"], c["fp"], c["fn"], c["tn"])
            f.write(f"| {r['scenario']} | {r['method']} | {c['tp']:,} | {c['fn']:,} | {c['fp']:,} | "
                    f"{c['tn']:,} | {100 * m['recall']:.2f}% | {100 * m['precision']:.1f}% | "
                    f"{100 * m['accuracy']:.1f}% |\n")
            print(f"  {r['scenario']:9s} {r['method']:6s} TP {c['tp']:7,} FN {c['fn']:6,} "
                  f"FP {c['fp']:7,} TN {c['tn']:8,} | recall {100 * m['recall']:.2f}%")
            if r["method"] in ("hybrid", "final"):
                evaluate.save_binary_confusion(
                    c["tp"], c["fp"], c["fn"], c["tn"],
                    f"report_images/confusion_cells_{r['scenario']}_{r['method']}.png",
                    f"Teacher cells - {r['scenario']} - {r['method']}", "teacher", "no teacher",
                    "protected", "copied to board")
        f.write("\n**2. Erase detection, per event.** The video has 10 events: 1 real erase and 9 "
                "others (6 lines written with the hand resting on the board, start and pauses). "
                "Truth: was the event a real erase? Prediction: did the program save a new page "
                "during it?\n\n")
        f.write("| scenario | method | TP | FN | FP | TN | precision | recall |\n|---|---|---|---|---|---|---|---|\n")
        print("\nConfusion matrix 2 - erase detection per event (1 real erase, 9 other events)")
        for r in rows:
            if r["method"] == "median":
                continue
            e = r["erase"]
            m = evaluate.binary_confusion(e["tp"], e["fp"], e["fn"], e["tn"])
            f.write(f"| {r['scenario']} | {r['method']} | {e['tp']} | {e['fn']} | {e['fp']} | {e['tn']} | "
                    f"{100 * m['precision']:.0f}% | {100 * m['recall']:.0f}% |\n")
            print(f"  {r['scenario']:9s} {r['method']:6s} TP {e['tp']} FN {e['fn']} FP {e['fp']} TN {e['tn']}")
            if r["method"] == "final":
                evaluate.save_binary_confusion(
                    e["tp"], e["fp"], e["fn"], e["tn"],
                    f"report_images/confusion_erase_{r['scenario']}_final.png",
                    f"Erase detection - {r['scenario']} - final", "real erase", "no erase",
                    "new page", "no page")
        f.write("\n![cells](report_images/confusion_cells_paper_final.png)\n")
    import json                                  # all numbers, for the evaluation notebook
    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print("\nSaved benchmark_report.md, benchmark_results.json and report_images/ "
          "(example + confusion matrices)")


def run_lectures(lectures=None):
    """The whole test on the 4 other lectures (2 scenes x 6 methods each, ~35 minutes)
    -> benchmark_lectures.json (one row per lecture, scene and method)."""
    global PAGE_A, PAGE_B, UNDERLINED, SEED
    saved = PAGE_A, PAGE_B, UNDERLINED, SEED
    rows = []
    try:
        for number, lecture in enumerate(lectures or MORE_LECTURES, start=2):
            PAGE_A, PAGE_B = lecture["PAGE_A"], lecture["PAGE_B"]
            UNDERLINED, SEED = lecture["UNDERLINED"], lecture["SEED"]
            layers_a, layers_b = text_layers(PAGE_A), text_layers(PAGE_B)
            steps = schedule()
            for scenario in ("paper", "classroom"):
                results, _, _ = run_scenario(scenario, METHODS, layers_a, layers_b, steps, -1)
                for r in results:
                    r["lecture"] = number
                    rows.append(r)
                    print(f"lecture {number} {scenario:9s} {r['method']:6s} | ghost {r['ghost_mean']:7.0f} | "
                          f"pages {r['correct']}/{r['false']}/{r['missed']} | erase {r['erase']}")
    finally:
        PAGE_A, PAGE_B, UNDERLINED, SEED = saved
    with open("benchmark_lectures.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print("Saved benchmark_lectures.json")


def tune_classic(histories=(150, 300, 500)):
    """Fair baseline: try a few history lengths for mog2 / knn (python benchmark.py tune)."""
    layers_a, layers_b = text_layers(PAGE_A), text_layers(PAGE_B)
    steps = schedule()
    for scenario in ("paper", "classroom"):
        runners = [Runner(m, h, f"{m}-{h}") for m in CLASSIC for h in histories]
        results, _, _ = run_scenario(scenario, None, layers_a, layers_b, steps, -1, runners)
        for r in results:
            m = evaluate.binary_confusion(r["cells"]["tp"], r["cells"]["fp"], r["cells"]["fn"], r["cells"]["tn"])
            print(f"{scenario:9s} {r['method']:9s} ghost {r['ghost_mean']:7.0f} | F1 A {r['F1_A']:.3f} "
                  f"B {r['F1_B']:.3f} | pages {r['correct']}/{r['false']}/{r['missed']} | "
                  f"recall {100 * m['recall']:.2f}% | {r['ms']:.0f} ms")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "tune":
        tune_classic()
    elif len(sys.argv) > 1 and sys.argv[1] == "lectures":
        run_lectures()
    else:
        main()
