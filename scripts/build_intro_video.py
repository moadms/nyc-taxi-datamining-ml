"""Build the real HD explainer MP4 video from NanoBanana NYC keyframes + Edge Neural French AI voiceover."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

import cv2
import edge_tts
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
FRAMES_DIR = ASSETS_DIR / "video_frames"
AUDIO_TMP_DIR = ASSETS_DIR / "video_audio_tmp"
OUT_VIDEO = ASSETS_DIR / "intro_nyc_taxi_kdd.mp4"

W, H, FPS = 1280, 720, 24
VOICE = "fr-FR-YvesNeural"

FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"

# NanoBanana keyframes produced for Team 10
SOURCE_KEYFRAMES = [
    Path(r"C:\Users\hp\.gemini\antigravity\brain\6e26cabd-2fb1-46eb-b5d5-5d07b6776658\nyc_yellow_taxi_midtown_1797790190865.jpg"),
    Path(r"C:\Users\hp\.gemini\antigravity\brain\6e26cabd-2fb1-46eb-b5d5-5d07b6776658\nyc_taxi_congestion_keyframe_1797790193334.jpg"),
    Path(r"C:\Users\hp\.gemini\antigravity\brain\6e26cabd-2fb1-46eb-b5d5-5d07b6776658\urban_analytics_studio_manhattan_1797790194439.jpg"),
    Path(r"C:\Users\hp\.gemini\antigravity\brain\6e26cabd-2fb1-46eb-b5d5-5d07b6776658\nyc_aerial_twilight_taxis_emerald_amber_1797790214578.jpg"),
]

SCENES = [
    {
        "kicker": "ÉQUIPE 10 · SUJET : TAXIS DE NEW YORK",
        "headline": "3,47 Millions de Courses Urbaines",
        "badges": ["3 475 226 trajets / mois", "Profils horaires 24h", "Prédiction de durée"],
        "accent": (234, 179, 8),
        "pan_dir": (1.0, 1.12, 0.0, 0.03),
        "narration": (
            "Bienvenue dans le projet de l'Équipe dix : les Taxis de New York. "
            "Chaque mois, plus de trois virgule quarante-sept millions de courses traversent la ville. "
            "Notre mission répond à deux questions simples : quelles zones ont les mêmes rythmes horaires, "
            "et de quoi dépend la durée d'un trajet ?"
        ),
        "subtitle": "3,47M courses NYC : regrouper les zones par profil horaire 24h et modéliser la durée d'un trajet.",
    },
    {
        "kicker": "ÉTAPE 0 · LE PROBLÈME CONCRET",
        "headline": "Données Bruitées, Incomplètes & Fuite",
        "badges": ["Durées <= 0 & Erreurs GPS", "15,5 % Manquants (MNAR)", "Asymétrie & Fuite Test"],
        "accent": (239, 68, 68),
        "pan_dir": (1.10, 1.02, -0.02, 0.02),
        "narration": (
            "Le problème, c'est que les données brutes ne sont pas exploitables directement. "
            "Elles contiennent des durées négatives ou nulles, plus de cinq cent mille trajets incomplets, "
            "des valeurs extrêmes qui faussent la moyenne, et un volume trop lourd sans échantillonnage justifié."
        ),
        "subtitle": "Problème : erreurs de capteurs, >540k valeurs manquantes MNAR, extrêmes faussant la moyenne et saturation RAM.",
    },
    {
        "kicker": "NOTRE SOLUTION · PIPELINE KDD ORGANISÉ",
        "headline": "7 Étapes Logiques & Zéro Fuite",
        "badges": ["1-2. Audit & Seuils %", "3. Échantillon MAD", "4. Split 80/20 avant Calculs"],
        "accent": (16, 185, 129),
        "pan_dir": (1.02, 1.13, 0.02, -0.02),
        "narration": (
            "Notre solution guide chaque utilisateur étape par étape avec une logique simple : "
            "d'abord collecter et auditer la qualité, puis nettoyer et supprimer selon vos seuils en pourcentage, "
            "justifier un échantillon stratifié par l'erreur MAD, et séparer entraînement et test avant toute statistique."
        ),
        "subtitle": "Solution : Collecte -> Nettoyage (%) -> Échantillonnage MAD -> Split Anti-Fuite (Moyenne/Médiane/IQR sur Train seul).",
    },
    {
        "kicker": "RÉSULTATS & MODÈLES EXPLIQUÉS",
        "headline": "Clustering 24h & Prédiction Fiable",
        "badges": ["K-Means / CAH / DBSCAN / GMM", "8 Modèles ML (MAE -47%)", "Prêt pour Étape 1 ->"],
        "accent": (52, 211, 153),
        "pan_dir": (1.12, 1.01, 0.0, -0.03),
        "narration": (
            "Enfin, le clustering révèle les profils matinaux et nocturnes des quartiers sur vingt-quatre heures, "
            "et huit modèles du cours comparent leurs prédictions de durée avec des exemples concrets. "
            "Commençons tout de suite par l'Étape une : la collecte des données !"
        ),
        "subtitle": "Résultat : Profils horaires NYC (Ch. 6) + Modèles ML (Ch. 5 & 4) expliqués par l'exemple. Démarrez par la Collecte !",
    },
]


def _probe_duration_sec(audio_path: Path) -> float:
    """Measure exact audio duration in seconds via ffmpeg stderr/Decoding."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(audio_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
            h, m, s = part.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 8.5


async def _synthesize_edge(out_paths: List[Path]) -> None:
    for sc, out_p in zip(SCENES, out_paths):
        comm = edge_tts.Communicate(sc["narration"], VOICE, rate="+4%")
        await comm.save(str(out_p))


def _synthesize_winrt_ps(out_paths: List[Path]) -> List[Path]:
    """Use Windows 11 OneCore French voices (Microsoft Paul / Julie) cleanly via PowerShell WinRT."""
    ps_script = AUDIO_TMP_DIR / "winrt_tts.ps1"
    wav_paths = [p.with_suffix(".wav") for p in out_paths]

    blocks = [
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime",
        "[Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime] | Out-Null",
        "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer",
        "$v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -in @('Microsoft Paul','Microsoft Julie','Microsoft Hortense') } | Select-Object -First 1",
        "if ($v) { $synth.Voice = $v }",
        "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]",
        "Function Await($WinRtTask, $ResultType) { $t = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask)); $t.Wait(-1) | Out-Null; return $t.Result }",
    ]
    for sc, wp in zip(SCENES, wav_paths):
        txt = sc["narration"].replace("'", "''")
        wpath = str(wp).replace("'", "''")
        blocks.append(f"$stream = Await ($synth.SynthesizeTextToStreamAsync('{txt}')) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])")
        blocks.append(f"$fs = [System.IO.File]::Create('{wpath}')")
        blocks.append("$ns = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)")
        blocks.append("$ns.CopyTo($fs); $fs.Close(); $ns.Dispose(); $stream.Dispose()")

    ps_script.write_text("\n".join(blocks), encoding="utf-8-sig")
    subprocess.run(
        ["powershell", "-NoProfile", "-MTA", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
        check=True,
        capture_output=True,
    )
    print("[TTS] Windows OneCore French synthesis complete.")
    return wav_paths


def _synthesize_all_audio(out_paths: List[Path]) -> List[Path]:
    AUDIO_TMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        asyncio.run(_synthesize_edge(out_paths))
        print("[TTS] Synthesized clean French Neural Voice via edge-tts.")
        return out_paths
    except Exception as exc:
        print(f"[TTS] edge-tts unreachable ({type(exc).__name__}); using Windows OneCore French voice (Paul/Julie).")
        return _synthesize_winrt_ps(out_paths)


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _wrap_text(text: str, font, max_w: int, draw: ImageDraw.ImageDraw) -> List[str]:
    words = text.split()
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _render_scene_frame(
    img_bgr: np.ndarray,
    sc: dict,
    local_t: float,
    global_t: float,
    scene_idx: int,
    f_kicker,
    f_title,
    f_badge,
    f_sub,
) -> np.ndarray:
    """Render one animated Ken Burns frame with crisp HUD & subtitle overlays."""
    ih, iw = img_bgr.shape[:2]
    z0, z1, px0, px1 = sc["pan_dir"]
    zoom = z0 + (z1 - z0) * local_t
    pan_x = px0 + (px1 - px0) * local_t

    crop_w = int(iw / zoom)
    crop_h = int(ih / zoom)
    cx = int(iw * (0.5 + pan_x))
    cy = int(ih * 0.5)
    x1 = max(0, min(iw - crop_w, cx - crop_w // 2))
    y1 = max(0, min(ih - crop_h, cy - crop_h // 2))
    cropped = img_bgr[y1 : y1 + crop_h, x1 : x1 + crop_w]
    frame = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)

    # Slight top/bottom gradient darkening so text pops cleanly on datashows
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, 185), (7, 25, 16), -1)
    cv2.rectangle(overlay, (0, H - 140), (W, H), (7, 25, 16), -1)
    frame = cv2.addWeighted(overlay, 0.58, frame, 0.42, 0)

    # Convert to Pillow for crisp antialiased French typography
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
    draw = ImageDraw.Draw(pil, "RGBA")
    accent = sc["accent"]

    # Top kicker badge
    kicker_txt = f"  {sc['kicker']}  "
    kb = draw.textbbox((0, 0), kicker_txt, font=f_kicker)
    draw.rounded_rectangle([36, 22, 36 + (kb[2] - kb[0]) + 14, 54], radius=16, fill=(*accent, 235))
    k_fg = (10, 25, 18, 255) if sum(accent) > 400 else (255, 255, 255, 255)
    draw.text((43, 27), kicker_txt, font=f_kicker, fill=k_fg)

    # Step progress pills top-right
    sx = W - 260
    for idx_pill in range(4):
        fill_p = (234, 179, 8, 240) if idx_pill == scene_idx else ((52, 211, 153, 210) if idx_pill < scene_idx else (255, 255, 255, 65))
        draw.rounded_rectangle([sx + idx_pill * 56, 26, sx + idx_pill * 56 + 44, 38], radius=6, fill=fill_p)

    # Main scene headline
    draw.text((38, 62), sc["headline"], font=f_title, fill=(255, 255, 255, 255))

    # Animated badge pills appearing sequentially during scene
    bx = 38
    for bi, btxt in enumerate(sc["badges"]):
        if local_t >= bi * 0.14:
            bb = draw.textbbox((0, 0), btxt, font=f_badge)
            bw = (bb[2] - bb[0]) + 26
            draw.rounded_rectangle(
                [bx, 120, bx + bw, 154],
                radius=10,
                fill=(13, 62, 36, 215),
                outline=(*accent, 245),
                width=2,
            )
            draw.text((bx + 13, 127), btxt, font=f_badge, fill=(248, 250, 252, 255))
            bx += bw + 14

    # Moving animated taxi progress indicator above subtitle box
    bar_y = H - 112
    draw.rounded_rectangle([38, bar_y, W - 38, bar_y + 7], radius=4, fill=(255, 255, 255, 60))
    fill_x = int(38 + (W - 76) * max(0.02, min(1.0, global_t)))
    draw.rounded_rectangle([38, bar_y, fill_x, bar_y + 7], radius=4, fill=(234, 179, 8, 255))
    draw.ellipse([fill_x - 7, bar_y - 4, fill_x + 7, bar_y + 10], fill=(52, 211, 153, 255), outline=(255, 255, 255, 255), width=2)

    # Subtitle card at bottom
    sub_lines = _wrap_text(sc["subtitle"], f_sub, W - 110, draw)[:2]
    draw.rounded_rectangle([38, H - 96, W - 38, H - 20], radius=12, fill=(7, 25, 16, 225), outline=(234, 179, 8, 170), width=2)
    ty = H - 84 if len(sub_lines) == 2 else H - 70
    for ln in sub_lines:
        draw.text((56, ty), ln, font=f_sub, fill=(241, 245, 249, 255))
        ty += 29

    return cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def build_video() -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_TMP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy NanoBanana frames cleanly inside project assets/
    local_imgs = []
    for i, src in enumerate(SOURCE_KEYFRAMES, start=1):
        dst = FRAMES_DIR / f"scene_0{i}.jpg"
        if src.exists():
            shutil.copy2(src, dst)
        if not dst.exists():
            raise FileNotFoundError(f"Keyframe manquante : {dst}")
        arr = cv2.imread(str(dst))
        if arr is None:
            raise RuntimeError(f"Impossible de lire l'image : {dst}")
        local_imgs.append(cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA))

    # 2. Generate crisp French AI narration per scene (Edge Neural TTS or Win11 OneCore fallback)
    audio_targets = [AUDIO_TMP_DIR / f"narration_0{i}.mp3" for i in range(1, 5)]
    audio_files = _synthesize_all_audio(audio_targets)
    durations = [max(4.0, _probe_duration_sec(af) + 0.55) for af in audio_files]
    total_dur = sum(durations)

    # 3. Render 1280x720 video track with crossfades & HUD motion
    f_kicker = _load_font(FONT_BOLD, 16)
    f_title = _load_font(FONT_BOLD, 38)
    f_badge = _load_font(FONT_BOLD, 17)
    f_sub = _load_font(FONT_REG, 22)

    silent_mp4 = AUDIO_TMP_DIR / "silent_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(silent_mp4), fourcc, FPS, (W, H))

    scene_frames: List[List[np.ndarray]] = []
    elapsed = 0.0
    for s_idx, (sc, img_bgr, dur) in enumerate(zip(SCENES, local_imgs, durations)):
        n_fr = max(24, int(round(dur * FPS)))
        fr_list = []
        for fi in range(n_fr):
            lt = fi / max(n_fr - 1, 1)
            gt = (elapsed + fi / FPS) / max(total_dur, 0.1)
            fr_list.append(_render_scene_frame(img_bgr, sc, lt, gt, s_idx, f_kicker, f_title, f_badge, f_sub))
        scene_frames.append(fr_list)
        elapsed += dur

    fade_frames = int(0.45 * FPS)
    for s_idx, fr_list in enumerate(scene_frames):
        start_cut = fade_frames if s_idx > 0 else 0
        end_cut = len(fr_list) - fade_frames if s_idx < len(scene_frames) - 1 else len(fr_list)
        for fi in range(start_cut, end_cut):
            writer.write(fr_list[fi])
        if s_idx < len(scene_frames) - 1:
            nxt_list = scene_frames[s_idx + 1]
            for k in range(fade_frames):
                alpha = (k + 1) / (fade_frames + 1)
                a_frame = fr_list[len(fr_list) - fade_frames + k]
                b_frame = nxt_list[k]
                blend = cv2.addWeighted(b_frame, alpha, a_frame, 1.0 - alpha, 0)
                writer.write(blend)
    writer.release()

    # 4. Align & mux each scene narration MP3 sequentially into full AAC audio track + H.264 MP4
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    padded_wavs = []
    for i, (af, fr_list) in enumerate(zip(audio_files, scene_frames), start=1):
        # Match exact emitted frames per scene (accounting for fade_frames overlap)
        emitted_frames = len(fr_list) - (fade_frames if i < len(scene_frames) else 0)
        exact_dur = emitted_frames / float(FPS)
        wav_p = AUDIO_TMP_DIR / f"seg_{i}.wav"
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(af),
                "-af",
                f"highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=7,apad=whole_dur={exact_dur:.3f}",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(wav_p),
            ],
            check=True,
            capture_output=True,
        )
        padded_wavs.append(wav_p)

    concat_txt = AUDIO_TMP_DIR / "concat_list.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in padded_wavs), encoding="utf-8")
    merged_wav = AUDIO_TMP_DIR / "full_narration.wav"
    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(merged_wav)],
        check=True,
        capture_output=True,
    )

    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(silent_mp4),
            "-i",
            str(merged_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(OUT_VIDEO),
        ],
        check=True,
        capture_output=True,
    )

    # Cleanup temporary audio/silent files
    shutil.rmtree(AUDIO_TMP_DIR, ignore_errors=True)
    size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"[VIDEO READY] {OUT_VIDEO} | Duration: {total_dur:.1f}s | Size: {size_mb:.2f} MB")
    return OUT_VIDEO


if __name__ == "__main__":
    build_video()
