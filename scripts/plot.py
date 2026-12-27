"""Render separate full-generation and browser playback measurements."""
from report import ROOT, ten_seconds, playback


def chart():
    scores = ten_seconds()
    timing = playback()
    names = {
        "control": "22 layers / 2 steps",
        "plain-one": "22 layers / 1 step",
        "full-one": "22 layers / 1 step · distilled",
        "half-two": "11 layers / 2 steps · distilled",
        "combined": "11 layers + WaveNet + mixed windows",
    }
    out = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="425" viewBox="0 0 1280 425" font-family="DejaVu Sans,Arial,sans-serif" role="img">
<title>RK3588S · Full synthesis time for 10 s of audio and streaming time to first playback</title>
<rect width="1280" height="425" fill="#0c252e" rx="20"/>
<text x="32" y="51" font-size="26" font-weight="700" fill="#f1fbf9">End-to-end latency · 10 s audio</text>
<text x="32" y="84" font-size="17" fill="#aac5ca">RK3588S   /   2 matched inputs × 3 runs per variant</text>
<text x="858" y="51" font-size="18" fill="#6be7c2" text-anchor="end">P50 · lower is better</text>''']
    for tick in (0, 2, 4, 6, 8):
        x = 422 + 42 * tick
        out.append(f'<path d="M{x} 108v258" stroke="#33525b"/>')
        out.append(f'<text x="{x}" y="394" font-size="16" fill="#a0bfc3" text-anchor="middle">{tick} s</text>')
    for i, (key, label) in enumerate(names.items()):
        t = scores[key]["total_s"]
        y = 134 + i * 52
        color = {"combined": "#6be7c2", "control": "#ffd08a"}.get(key, "#83b0be")
        out.append(f'<text x="32" y="{y+7}" font-size="18" fill="#eaf3f5">{label}</text>')
        out.append(f'<rect x="422" y="{y-12}" width="{t*42:.2f}" height="24" rx="5" fill="{color}"/>')
        out.append(f'<text x="858" y="{y+7}" font-size="20" font-weight="700" fill="{color}" text-anchor="end">{t:.2f} s</text>')
    out.append(f'''<rect x="890" y="20" width="370" height="385" rx="15" fill="#123a40"/>
<g transform="translate(918 0)">
<g fill="#6be7c2">
<path d="M0 49v12M7 43v24M14 38v34M21 45v20M28 50v10" stroke="#6be7c2" stroke-width="3.5" stroke-linecap="round"/>
<text x="46" y="61" font-size="16" font-weight="700" letter-spacing="2">STREAMING</text>
</g>
<text y="107" font-size="23" font-weight="700" fill="#f1fbf9">Time to first playback</text>
<text y="138" font-size="17" fill="#aac5ca">AR S1 · 22 layers · Web Audio</text>
<text y="225" font-size="74" font-weight="700" fill="#6be7c2">{timing["p50"]:.2f} s</text>
<text x="312" y="222" font-size="18" text-anchor="end" fill="#b9dadd">P50</text>
<path d="M0 256h314" stroke="#376065"/>
<g font-size="17" fill="#b9dadd">
<text y="294">Range</text>
<text y="334">Under 3 s</text>
<text y="375" font-size="15">2 texts × 3 runs · warm service</text>
</g>
<g font-size="18" font-weight="700" fill="#f1fbf9" text-anchor="end">
<text x="314" y="294">{timing["minimum"]:.2f}–{timing["maximum"]:.2f} s</text>
<text x="314" y="334">{timing["below"]} / {timing["count"]}</text>
</g></g>''')
    return "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    (ROOT / "assets/latency.svg").write_text(chart(), encoding="utf-8")
