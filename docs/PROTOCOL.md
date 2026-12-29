# Evaluation Protocol (Research Plan)

## Research questions
- **RQ1 Illumination**: Does display-active illumination + multi-exposure fusion extend RGB face verification to near-zero-light and high-glare scenes while meeting latency and FMR targets?
- **RQ2 Liveness**: Does fusing passive PAD with active screen-flash photometric/reflection cues reduce APCER vs passive-only and motion-only checks?
- **RQ3 Lifelong memory**: Does the drift-bounded, condition-tagged adaptive gallery improve genuine scores across simulated aging/accessories without raising FMR or enabling template poisoning?
- **RQ4 Systems**: Is p95 ≤ 2.5 s / max ≤ 3.0 s achievable on the reference i5-1135G7 laptop while preserving password fallback?

## Metrics
- Verification: FMR/FNMR, ROC/DET, EER, genuine/impostor cosine distributions, TPR at fixed FAR (report confidence intervals; participant-disjoint threshold calibration).
- PAD: APCER/BPCER per ISO/IEC 30107-3 conventions, per-attack breakdown.
- Latency: p50/p95/p99 per stage (capture, detect, embed, liveness, total) per lighting condition and mode (normal/glare/dark).
- Longitudinal: genuine-score drift across AgeDB age gaps; anchor-only vs adaptive; poisoning simulations.
- Usability/failures: unlock success at first attempt, fallback rate, brightness-restore verification.

## Conditions (live)
- Lighting: 0 lux (screen off), screen-only dark (backlight max, bright login surface), 1–10 lux, 50–200 lux, 1000+ lux, direct glare/window.
- Distance 30–70 cm; yaw/pitch angles; eyewear none/glasses; mask; glasses+mask; multiple sessions/time gaps.
- Spoof attacks: A4 print (colour/mono, flat/curved), phone/tablet screen photo, video replay (with motion), paper cutout/eye holes, printed photo as mask, glasses with printed eyes; 3D mask if available.

## Datasets
- **LumenSet** (to collect with consent): embeddings/measurements only; raw video not retained.
- Public component evaluation: AgeDB (aging), RMFRD/SMFRD/MFR2 (masks), synthetic glasses/mask augmentation.

## Ablations
1. Single-exposure RGB baseline (Gaze/Kenning-style) vs +backlight boost vs +glare bracket/fusion vs +photometric cue.
2. ArcFace MobileFaceNet vs stronger embedder; masked-condition route on/off.
3. Synthetic vs real accessory enrollment.
4. Anchor-only vs adaptive memory; poisoning/drift-guard on/off.
5. Liveness off vs passive-only vs passive + micro-motion (+ photometric cue).

## Acceptance gates
- Lockout: 100 forced failures never lock out password; `faillock` clean after password-correct auth.
- Latency: p95 ≤ 2.5 s and max ≤ 3.0 s until password prompt in all lighting modes.
- Brightness restored to pre-scan value in 100% of attempts, including timeouts/crashes.
- No raw biometric images or secrets in repo/logs; audit chain verifies.

## Publication
Target title: *UNIV SECURITY: Display-Illuminated, Occlusion- and Age-Adaptive Face Authentication on Commodity Linux Laptops*.
Venue path: arXiv → IEEE TBIOM / TIFS / ACM CCS or USENIX Security artifact. Open-source artifact with pinned model hashes, configs, protocols and scripts.
