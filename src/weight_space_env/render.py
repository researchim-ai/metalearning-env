"""Deterministic behavior contact sheets for VLM observations (Pillow optional)."""
import torch
from .tasks import control_start, control_step


@torch.no_grad()
def render_observation(session, size=256):
    from PIL import Image, ImageDraw

    e = session.env
    family = e.task_ids[0].item()
    image = Image.new("RGB", (size, size), "#101827")
    draw = ImageDraw.Draw(image)
    panel = size//2
    colors = ["#38bdf8", "#fb923c", "#a78bfa", "#f472b6"]

    def point(p, ox, oy):
        if family != 0 and e.context is not None:
            p = p-e.context[0, 4:6]
        x, y = p.tolist()
        return (ox + panel/2 + max(-2, min(2, x))*panel/5,
                oy + panel/2 - max(-2, min(2, y))*panel/5)

    if family == 0:
        predictions = e.layout.forward(e.weights, e.probes)[0, :4]
        targets = torch.tanh(e.probes[0, :4] @ e.spec[0, 3:11].reshape(2, 4).T)
        frames = [predictions]*4
    else:
        pos, vel = control_start(e.probes[:, :4], e.context)
        frames = [pos[0].clone()]
        samples = {max(1, round(e.config.inner_horizon*f/3)) for f in (1, 2, 3)}
        for t in range(1, e.config.inner_horizon+1):
            a = e.layout.forward(e.weights, torch.cat((pos, vel), -1))
            pos, vel = control_step(pos, vel, a, e.spec, e.context)
            if t in samples:
                frames.append(pos[0].clone())
        frames = (frames + [frames[-1]]*4)[:4]
    for i, frame in enumerate(frames):
        ox, oy = (i % 2)*panel, (i//2)*panel
        draw.rectangle((ox+1, oy+1, ox+panel-1, oy+panel-1), outline="#334155")
        draw.text((ox+6, oy+5), f"probe {i}" if family == 0 else f"frame {i}", fill="white")
        cx, cy = ox+panel//2, oy+panel//2
        draw.line((cx-5, cy, cx+5, cy), fill="#4ade80")
        draw.line((cx, cy-5, cx, cy+5), fill="#4ade80")
        for j, p in enumerate(frame):
            x, y = point(p, ox, oy)
            draw.ellipse((x-3, y-3, x+3, y+3), fill=colors[j])
            if family == 0:
                tx, ty = point(targets[j], ox, oy)
                draw.line((x, y, tx, ty), fill=colors[j])
                draw.rectangle((tx-4, ty-4, tx+4, ty+4), outline=colors[j])
    return image
