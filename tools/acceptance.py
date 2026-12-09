"""Verify for release without changing any experiment event."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pymupdf as pdf

from tools.aggregate import ARMS, SEEDS, read_csv
from train.run import dump, sha


def flow():
    root = Path("results")
    accepted = root/"summary"
    validation = json.loads((accepted/"validation.json").read_text())
    assert validation["models"] == 12
    assert validation["same_initial_policy_per_seed"]
    config = json.loads(Path("configs/frozen.json").read_text())
    assert config["frozen"] and tuple(config["formal_seeds"]) == SEEDS
    epochs = config["training"]["updates"]
    figures = []
    for image in sorted(Path("figures").glob("*.png")):
        with Image.open(image) as pic:
            pic.load()
            assert pic.width >= 1280 and pic.height >= 720, image
            figures.append(dict(file=str(image),dims=list(pic.size),sha256=sha(image)))
    assert len(figures) == 10 and len({f["sha256"] for f in figures}) == 10
    frames = []
    for scene in ("straight", "slope"):
        path = root/"formal"/"G_101"/f"{epochs:04d}"/f"{scene}_frames.npz"
        with np.load(path,allow_pickle=False) as run:
            ticks = run["tick"].tolist()
            assert len(ticks) == len(run["qpos"]) == len(run["qvel"]) == len(run["ctrl"]) == 4
            assert np.isfinite(run["qpos"]).all() and len(run["packet"]) > max(ticks)
            rendered = dict(scene=scene,episode=int(run["episode"]),ticks=ticks,sha256=sha(path))
        rows = read_csv(path.with_name(f"{scene}.csv"))
        assert int(rows[rendered["episode"]]["steps"]) > max(ticks)
        frames.append(rendered)

    # Check force and neutral traces for episodes present at the scripted onset.
    force_proof = []
    for arm in ARMS:
        for seed in SEEDS:
            base = root/"formal"/f"{arm}_{seed}"/f"{epochs:04d}"
            force = read_csv(base/"push.csv")
            seen = []
            eligible = 0
            for event in force:
                peak = float(event["actual_peak_n"])
                impulse = float(event["actual_impulse_y_ns"])
                if float(event["peak_target_n"]) == 0:
                    assert peak == impulse == 0, event
                    continue
                if int(event["steps"]) > config["evaluation"]["push_start"] + config["evaluation"]["push_ticks"]:
                    eligible += 1
                    theta = np.pi*(np.arange(config["evaluation"]["push_ticks"])+.5)/config["evaluation"]["push_ticks"]
                    force_trace = config["evaluation"]["push_peak_n"]*np.sin(theta)
                    assert np.isclose(peak, force_trace.max(), rtol=1e-5), event
                    assert np.isclose(impulse, .02*int(event["direction"])*force_trace.sum(), rtol=1e-5), event
                    seen.append(peak)
            assert len(seen) == eligible
            force_proof.append(dict(arm=arm,seed=seed,eligible=eligible,complete_force_episodes=len(seen)))

    document = pdf.open("report/REPORT.pdf")
    pages = []
    preview = Path("report/preview")
    preview.mkdir(exist_ok=True)
    for i, page in enumerate(document, 1):
        extracts = page.get_text()
        assert "网格自适应指令课程" in extracts and "�" not in extracts, i
        assert page.get_fonts() and len(extracts) >= 120
        for block in page.get_text("blocks"):
            if len(block) > 6 and block[6] == 0:
                x0,y0,x1,y1 = block[:4]
                assert 41 < x0 < x1 < 550 and 26 < y0 < y1 < 827, (i,block)
        if i in {1,4,8,9,13,14}:
            page.get_pixmap(matrix=pdf.Matrix(.9,.9)).save(preview/f"page-{i:02d}.jpg",jpg_quality=65)
        pages.append(dict(page=i,text_chars=len(extracts),image_count=len(page.get_images())))
    assert 12 <= len(pages)-2 <= 20
    assert sum(p["image_count"] for p in pages) >= 10
    replay=json.loads((root/"replay_g101/check.json").read_text())
    assert replay["original"]["seed"]==replay["replay"]["seed"]
    assert replay["original"]["vx"]==replay["replay"]["vx"]
    assert len(read_csv(root/"replay_g101/straight.csv"))==1
    receipt = dict(replay=replay,report_sha256=sha("report/REPORT.pdf"),body_pages=len(pages)-2,
                   appendix_pages=2,figures=figures,frames=frames,force=force_proof,pages=pages,
                   validation=validation)
    dump(accepted/"publication_checks.json",receipt)


if __name__ == "__main__":
    flow()
