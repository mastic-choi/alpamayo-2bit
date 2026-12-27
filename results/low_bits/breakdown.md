
## bf16 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.000 [+0.000, +0.000] | +0.000 | 29 → 29 |
| 가속 (3 m/s 넘게) | 10 | +0.000 [+0.000, +0.000] | +0.000 | 4 → 4 |
| 감속 (3 m/s 넘게) | 37 | +0.000 [+0.000, +0.000] | +0.000 | 13 → 13 |
| 어려운 장면 | 49 | +0.000 [+0.000, +0.000] | +0.000 | 19 → 19 |
| 정지 | 4 | +0.000 [+0.000, +0.000] | +0.000 | 0 → 0 |
| 직진 정속 | 43 | +0.000 [+0.000, +0.000] | +0.000 | 8 → 8 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.000 [+0.000, +0.000] | +0.000 | 10 → 10 |
1m 넘게 나빠진 장면 0개, 1m 넘게 좋아진 장면 0개. 가장 나빠진 5개:
- +0.00 m (1.90 → 1.90) 직진 정속 | BF16 CoT: Keep lane since the lane is clear ahead | 02678d04
- +0.00 m (3.18 → 3.18) 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Yield to the cut-in vehicle since it is entering our right-turn path ahead | 02a00399
- +0.00 m (1.22 → 1.22) 직진 정속 | BF16 CoT: Nudge left due to the stopped SUV blocking the right side of our lane | 04994d08
- +0.00 m (1.56 → 1.56) 직진 정속 | BF16 CoT: Keep speed through the intersection since the traffic light is green | 070bbf42
- +0.00 m (0.27 → 0.27) 직진 정속 | BF16 CoT: Slow down to maintain a safe following distance due to the lead car ahead decelerating into a queue of traffic and about to stop, requiring a safe gap to avoid a rear-end collision. | 0b5142c1

## bf16_f1 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.717 [+0.275, +1.216] | +0.959 | 29 → 47 |
| 가속 (3 m/s 넘게) | 10 | +0.420 [-0.755, +1.444] | +0.622 | 4 → 6 |
| 감속 (3 m/s 넘게) | 37 | +1.326 [+0.331, +2.482] | +1.943 | 13 → 24 |
| 어려운 장면 | 49 | +1.050 [+0.272, +1.917] | +1.481 | 19 → 29 |
| 정지 | 4 | +0.075 [-0.047, +0.227] | +1.489 | 0 → 0 |
| 직진 정속 | 43 | +0.285 [-0.182, +0.785] | -0.101 | 8 → 13 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +1.363 [+0.325, +2.619] | +2.219 | 10 → 12 |
1m 넘게 나빠진 장면 33개, 1m 넘게 좋아진 장면 13개. 가장 나빠진 5개:
- +14.53 m (0.20 → 14.73) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Stop to keep distance to the lead vehicle since it stops ahead | de9cf513
- +7.69 m (1.44 → 9.14) 감속 (3 m/s 넘게), 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Nudge left due to the stopped vehicle blocking the right side of our lane | 95bf6003
- +7.05 m (6.13 → 13.18) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Yield to the pedestrian since they are crossing our lane ahead | ff0dbfc5
- +5.84 m (2.43 → 8.27) 직진 정속 | BF16 CoT: Keep lane since the lane is clear ahead | dc9077b9
- +4.98 m (1.78 → 6.76) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Slow down because of yellow traffic light ahead | 52071780

## bf16_f2 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.328 [+0.021, +0.637] | +1.015 | 29 → 38 |
| 가속 (3 m/s 넘게) | 10 | -0.299 [-1.688, +0.846] | -0.016 | 4 → 4 |
| 감속 (3 m/s 넘게) | 37 | +0.557 [-0.028, +1.187] | +1.728 | 13 → 17 |
| 어려운 장면 | 49 | +0.478 [-0.023, +0.997] | +1.192 | 19 → 24 |
| 정지 | 4 | -0.156 [-0.271, -0.040] | +0.764 | 0 → 0 |
| 직진 정속 | 43 | +0.204 [-0.103, +0.517] | +0.566 | 8 → 12 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.999 [-0.057, +2.138] | +1.983 | 10 → 12 |
1m 넘게 나빠진 장면 23개, 1m 넘게 좋아진 장면 10개. 가장 나빠진 5개:
- +5.96 m (1.44 → 7.40) 감속 (3 m/s 넘게), 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Nudge left due to the stopped vehicle blocking the right side of our lane | 95bf6003
- +4.29 m (4.44 → 8.73) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Nudge left due to the stopped vehicle blocking the right side of our lane | 7de2e535
- +3.66 m (0.89 → 4.56) 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Adjust speed and keep safe distance due to the vehicle ahead | 11ba4e81
- +3.64 m (0.95 → 4.60) 감속 (3 m/s 넘게) | BF16 CoT: Nudge to the right to clear the stopped truck blocking the lane ahead | 7a2c222d
- +3.53 m (0.95 → 4.47) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 87ca3d9f

## bf16_nocot (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.160 [-0.166, +0.484] | -0.025 | 29 → 31 |
| 가속 (3 m/s 넘게) | 10 | -0.919 [-2.395, +0.270] | -0.364 | 4 → 4 |
| 감속 (3 m/s 넘게) | 37 | +0.619 [+0.080, +1.223] | +0.247 | 13 → 15 |
| 어려운 장면 | 49 | +0.396 [-0.079, +0.880] | +0.131 | 19 → 24 |
| 정지 | 4 | -0.097 [-0.219, -0.003] | +0.016 | 0 → 0 |
| 직진 정속 | 43 | -0.009 [-0.429, +0.381] | -0.220 | 8 → 7 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.170 [-0.851, +1.101] | +0.185 | 10 → 12 |
1m 넘게 나빠진 장면 16개, 1m 넘게 좋아진 장면 15개. 가장 나빠진 5개:
- +6.46 m (12.52 → 18.98) 감속 (3 m/s 넘게) | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | adf9a841
- +4.64 m (0.61 → 5.25) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | c8ec7be0
- +4.54 m (9.22 → 13.76) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Yield to the pedestrian since they are crossing our lane ahead | 858d739b
- +3.77 m (3.01 → 6.78) 어려운 장면, 직진 정속 | BF16 CoT: Create a usable gap because a car is behind in the right lane blocking an immediate merge to the right | 42f92807
- +3.14 m (1.19 → 4.34) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee

## bf16_random50 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.175 [-0.151, +0.507] | +0.626 | 29 → 41 |
| 가속 (3 m/s 넘게) | 10 | -0.514 [-2.011, +0.761] | -0.025 | 4 → 4 |
| 감속 (3 m/s 넘게) | 37 | +0.335 [-0.197, +0.913] | +0.716 | 13 → 18 |
| 어려운 장면 | 49 | +0.268 [-0.226, +0.832] | +0.589 | 19 → 24 |
| 정지 | 4 | -0.025 [-0.164, +0.112] | +0.844 | 0 → 0 |
| 직진 정속 | 43 | +0.260 [-0.185, +0.756] | +0.737 | 8 → 15 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | -0.168 [-0.758, +0.384] | +0.288 | 10 → 10 |
1m 넘게 나빠진 장면 17개, 1m 넘게 좋아진 장면 12개. 가장 나빠진 5개:
- +7.48 m (1.19 → 8.67) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +6.88 m (1.79 → 8.67) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae
- +3.26 m (1.49 → 4.75) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Nudge left due to the stopped vehicle blocking the right side of our lane | 9bb1f857
- +2.71 m (0.77 → 3.48) 가속 (3 m/s 넘게) | BF16 CoT: Change to the right lane and accelerate because the lead vehicle is slow and there is a clear gap in the right lane, then continue straight while avoiding the right‑turn‑only lane and preparing for the signal ahead; monitor potential vehicles entering from the right‑side stop‑controlled side street after the merge, which leads to slight slowing after it is clear. | a91d4c7b
- +2.42 m (3.01 → 5.43) 어려운 장면, 직진 정속 | BF16 CoT: Create a usable gap because a car is behind in the right lane blocking an immediate merge to the right | 42f92807

## bf16_seed1 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | -0.113 [-0.323, +0.090] | -0.096 | 29 → 31 |
| 가속 (3 m/s 넘게) | 10 | +0.088 [-0.596, +0.743] | -0.124 | 4 → 5 |
| 감속 (3 m/s 넘게) | 37 | -0.185 [-0.574, +0.178] | -0.154 | 13 → 12 |
| 어려운 장면 | 49 | -0.224 [-0.542, +0.077] | -0.091 | 19 → 18 |
| 정지 | 4 | -0.057 [-0.219, +0.077] | +0.150 | 0 → 0 |
| 직진 정속 | 43 | -0.164 [-0.466, +0.147] | +0.020 | 8 → 10 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.003 [-0.428, +0.397] | -0.366 | 10 → 9 |
1m 넘게 나빠진 장면 9개, 1m 넘게 좋아진 장면 16개. 가장 나빠진 5개:
- +3.43 m (1.22 → 4.65) 직진 정속 | BF16 CoT: Keep lane since the lane is clear ahead | c2d44a70
- +2.12 m (0.77 → 2.89) 가속 (3 m/s 넘게) | BF16 CoT: Change to the right lane and accelerate because the lead vehicle is slow and there is a clear gap in the right lane, then continue straight while avoiding the right‑turn‑only lane and preparing for the signal ahead; monitor potential vehicles entering from the right‑side stop‑controlled side street after the merge, which leads to slight slowing after it is clear. | a91d4c7b
- +1.85 m (1.19 → 3.04) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +1.55 m (0.93 → 2.48) 감속 (3 m/s 넘게) | BF16 CoT: Keep lane since the lane is clear ahead | f668074d
- +1.41 m (0.35 → 1.76) 어려운 장면, 직진 정속 | BF16 CoT: Nudge left due to the stopped car blocking the right side of our lane | 78f7cb5c

## bf16_temporal50 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.507 [+0.093, +0.965] | +1.313 | 29 → 42 |
| 가속 (3 m/s 넘게) | 10 | +0.084 [-1.920, +2.190] | +0.817 | 4 → 5 |
| 감속 (3 m/s 넘게) | 37 | +0.506 [-0.159, +1.201] | +1.533 | 13 → 19 |
| 어려운 장면 | 49 | +0.593 [+0.061, +1.147] | +1.157 | 19 → 27 |
| 정지 | 4 | +0.090 [-0.011, +0.215] | +1.710 | 0 → 0 |
| 직진 정속 | 43 | +0.595 [-0.004, +1.335] | +1.240 | 8 → 13 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.205 [-0.962, +1.232] | +1.026 | 10 → 10 |
1m 넘게 나빠진 장면 27개, 1m 넘게 좋아진 장면 9개. 가장 나빠진 5개:
- +12.39 m (2.43 → 14.82) 직진 정속 | BF16 CoT: Keep lane since the lane is clear ahead | dc9077b9
- +8.27 m (1.19 → 9.46) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +7.40 m (0.77 → 8.17) 가속 (3 m/s 넘게) | BF16 CoT: Change to the right lane and accelerate because the lead vehicle is slow and there is a clear gap in the right lane, then continue straight while avoiding the right‑turn‑only lane and preparing for the signal ahead; monitor potential vehicles entering from the right‑side stop‑controlled side street after the merge, which leads to slight slowing after it is clear. | a91d4c7b
- +3.63 m (0.33 → 3.96) 감속 (3 m/s 넘게), 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 76916359
- +3.14 m (3.18 → 6.33) 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Yield to the cut-in vehicle since it is entering our right-turn path ahead | 02a00399

## combo (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | -0.008 [-0.263, +0.231] | -0.267 | 29 → 34 |
| 가속 (3 m/s 넘게) | 10 | -0.584 [-1.937, +0.400] | -0.914 | 4 → 4 |
| 감속 (3 m/s 넘게) | 37 | +0.098 [-0.228, +0.396] | +0.014 | 13 → 16 |
| 어려운 장면 | 49 | +0.144 [-0.213, +0.519] | -0.009 | 19 → 24 |
| 정지 | 4 | -0.013 [-0.136, +0.143] | +0.400 | 0 → 0 |
| 직진 정속 | 43 | -0.006 [-0.394, +0.379] | -0.331 | 8 → 9 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.049 [-0.466, +0.610] | -0.711 | 10 → 11 |
1m 넘게 나빠진 장면 13개, 1m 넘게 좋아진 장면 11개. 가장 나빠진 5개:
- +4.43 m (1.79 → 6.22) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae
- +2.51 m (3.01 → 5.52) 어려운 장면, 직진 정속 | BF16 CoT: Create a usable gap because a car is behind in the right lane blocking an immediate merge to the right | 42f92807
- +2.42 m (1.49 → 3.91) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Nudge left due to the stopped vehicle blocking the right side of our lane | 9bb1f857
- +2.40 m (0.89 → 3.29) 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Adjust speed and keep safe distance due to the vehicle ahead | 11ba4e81
- +1.69 m (2.28 → 3.97) 감속 (3 m/s 넘게) | BF16 CoT: Keep speed through the intersection since the traffic light is green | bd90cd1a

## combo_lora (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | -0.070 [-0.287, +0.137] | -0.278 | 29 → 31 |
| 가속 (3 m/s 넘게) | 10 | -0.210 [-1.698, +0.919] | -0.210 | 4 → 5 |
| 감속 (3 m/s 넘게) | 37 | +0.146 [-0.177, +0.498] | -0.044 | 13 → 15 |
| 어려운 장면 | 49 | +0.047 [-0.235, +0.359] | -0.056 | 19 → 21 |
| 정지 | 4 | -0.024 [-0.194, +0.092] | +0.118 | 0 → 0 |
| 직진 정속 | 43 | -0.132 [-0.339, +0.093] | -0.416 | 8 → 9 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | -0.304 [-0.699, +0.052] | -0.734 | 10 → 7 |
1m 넘게 나빠진 장면 5개, 1m 넘게 좋아진 장면 10개. 가장 나빠진 5개:
- +3.62 m (1.19 → 4.82) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +3.04 m (0.95 → 3.99) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 87ca3d9f
- +3.00 m (1.79 → 4.80) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae
- +2.99 m (0.77 → 3.75) 가속 (3 m/s 넘게) | BF16 CoT: Change to the right lane and accelerate because the lead vehicle is slow and there is a clear gap in the right lane, then continue straight while avoiding the right‑turn‑only lane and preparing for the signal ahead; monitor potential vehicles entering from the right‑side stop‑controlled side street after the merge, which leads to slight slowing after it is clear. | a91d4c7b
- +1.52 m (9.22 → 10.74) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Yield to the pedestrian since they are crossing our lane ahead | 858d739b

## combo_lora_a8 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | -0.063 [-0.350, +0.228] | -0.135 | 29 → 30 |
| 가속 (3 m/s 넘게) | 10 | -0.748 [-2.073, +0.281] | -0.322 | 4 → 5 |
| 감속 (3 m/s 넘게) | 37 | +0.117 [-0.257, +0.523] | +0.072 | 13 → 13 |
| 어려운 장면 | 49 | +0.055 [-0.343, +0.527] | -0.009 | 19 → 21 |
| 정지 | 4 | -0.013 [-0.053, +0.020] | +0.140 | 0 → 0 |
| 직진 정속 | 43 | -0.096 [-0.522, +0.408] | -0.191 | 8 → 8 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | -0.309 [-0.998, +0.518] | -0.509 | 10 → 7 |
1m 넘게 나빠진 장면 12개, 1m 넘게 좋아진 장면 17개. 가장 나빠진 5개:
- +7.15 m (1.79 → 8.95) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae
- +4.40 m (12.52 → 16.92) 감속 (3 m/s 넘게) | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | adf9a841
- +4.33 m (1.22 → 5.55) 직진 정속 | BF16 CoT: Keep lane since the lane is clear ahead | c2d44a70
- +3.93 m (3.71 → 7.64) 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Change to the left lane due to right‑lane closure from construction cones and slow/stopped vehicles ahead, then match speed with traffic after merging. | b213af37
- +3.25 m (0.95 → 4.20) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 87ca3d9f

## combo_lora_a8_vision (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | -0.017 [-0.295, +0.266] | -0.123 | 29 → 32 |
| 가속 (3 m/s 넘게) | 10 | -0.801 [-2.150, +0.224] | -0.383 | 4 → 3 |
| 감속 (3 m/s 넘게) | 37 | +0.307 [-0.101, +0.776] | +0.240 | 13 → 17 |
| 어려운 장면 | 49 | +0.102 [-0.243, +0.467] | +0.030 | 19 → 23 |
| 정지 | 4 | -0.054 [-0.150, +0.016] | +0.088 | 0 → 0 |
| 직진 정속 | 43 | -0.152 [-0.508, +0.224] | -0.325 | 8 → 8 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | -0.181 [-0.887, +0.593] | -0.218 | 10 → 9 |
1m 넘게 나빠진 장면 14개, 1m 넘게 좋아진 장면 15개. 가장 나빠진 5개:
- +6.19 m (12.52 → 18.71) 감속 (3 m/s 넘게) | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | adf9a841
- +3.81 m (1.22 → 5.03) 직진 정속 | BF16 CoT: Keep lane since the lane is clear ahead | c2d44a70
- +3.79 m (1.79 → 5.58) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae
- +3.60 m (3.71 → 7.31) 어려운 장면, 회전/차로 변경 (옆으로 5m 넘게) | BF16 CoT: Change to the left lane due to right‑lane closure from construction cones and slow/stopped vehicles ahead, then match speed with traffic after merging. | b213af37
- +2.31 m (1.76 → 4.07) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Nudge to the left to clear the stopped truck blocking the right side of our lane | 7fab2350

## combo_lora_prune50 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | -0.041 [-0.341, +0.243] | +0.353 | 29 → 33 |
| 가속 (3 m/s 넘게) | 10 | -0.431 [-1.712, +0.408] | -0.035 | 4 → 3 |
| 감속 (3 m/s 넘게) | 37 | +0.066 [-0.558, +0.681] | +0.736 | 13 → 16 |
| 어려운 장면 | 49 | +0.157 [-0.333, +0.650] | +0.458 | 19 → 24 |
| 정지 | 4 | +0.035 [-0.121, +0.164] | +0.844 | 0 → 0 |
| 직진 정속 | 43 | -0.078 [-0.414, +0.243] | +0.114 | 8 → 9 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.265 [-0.093, +0.601] | +0.316 | 10 → 11 |
1m 넘게 나빠진 장면 15개, 1m 넘게 좋아진 장면 14개. 가장 나빠진 5개:
- +6.63 m (1.19 → 7.83) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +3.41 m (0.95 → 4.36) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 87ca3d9f
- +3.00 m (1.79 → 4.79) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae
- +1.65 m (0.44 → 2.09) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Yield to the cut-in vehicle from the left since it is turning into our lane ahead | dafe14f5
- +1.58 m (3.01 → 4.59) 어려운 장면, 직진 정속 | BF16 CoT: Create a usable gap because a car is behind in the right lane blocking an immediate merge to the right | 42f92807

## combo_lora_steps5 (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.052 [-0.162, +0.271] | -0.489 | 29 → 32 |
| 가속 (3 m/s 넘게) | 10 | +0.121 [-1.195, +1.227] | -0.369 | 4 → 5 |
| 감속 (3 m/s 넘게) | 37 | +0.233 [-0.129, +0.618] | -0.246 | 13 → 14 |
| 어려운 장면 | 49 | +0.247 [-0.025, +0.558] | -0.262 | 19 → 23 |
| 정지 | 4 | -0.064 [-0.268, +0.056] | +0.073 | 0 → 0 |
| 직진 정속 | 43 | -0.064 [-0.306, +0.190] | -0.643 | 8 → 9 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | -0.158 [-0.445, +0.133] | -1.040 | 10 → 9 |
1m 넘게 나빠진 장면 12개, 1m 넘게 좋아진 장면 10개. 가장 나빠진 5개:
- +3.62 m (1.19 → 4.81) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +3.38 m (0.77 → 4.15) 가속 (3 m/s 넘게) | BF16 CoT: Change to the right lane and accelerate because the lead vehicle is slow and there is a clear gap in the right lane, then continue straight while avoiding the right‑turn‑only lane and preparing for the signal ahead; monitor potential vehicles entering from the right‑side stop‑controlled side street after the merge, which leads to slight slowing after it is clear. | a91d4c7b
- +3.32 m (0.95 → 4.26) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 87ca3d9f
- +3.15 m (12.52 → 15.67) 감속 (3 m/s 넘게) | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | adf9a841
- +2.96 m (1.79 → 4.75) 어려운 장면, 직진 정속 | BF16 CoT: Change to the left lane after completing a left turn to position in a through lane and avoid curbside conflicts, proceeding once cross‑traffic has cleared under the signalized intersection and then accelerating once the merge is complete. | b87683ae

## combo_prune50_lora (n=100, BF16 과 짝지은 차이, +는 나빠짐)
| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |
|---|---|---|---|---|
| 전체 | 100 | +0.098 [-0.226, +0.421] | +0.335 | 29 → 29 |
| 가속 (3 m/s 넘게) | 10 | -0.261 [-1.535, +0.666] | -0.208 | 4 → 3 |
| 감속 (3 m/s 넘게) | 37 | +0.427 [-0.268, +1.119] | +0.958 | 13 → 14 |
| 어려운 장면 | 49 | +0.373 [-0.151, +0.917] | +0.549 | 19 → 22 |
| 정지 | 4 | +0.115 [+0.005, +0.224] | +0.608 | 0 → 0 |
| 직진 정속 | 43 | -0.179 [-0.545, +0.150] | -0.052 | 8 → 8 |
| 회전/차로 변경 (옆으로 5m 넘게) | 14 | +0.443 [-0.130, +1.038] | +0.356 | 10 → 8 |
1m 넘게 나빠진 장면 15개, 1m 넘게 좋아진 장면 9개. 가장 나빠진 5개:
- +8.25 m (1.19 → 9.44) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 65387aee
- +3.39 m (0.95 → 4.34) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | 87ca3d9f
- +2.94 m (0.20 → 3.14) 감속 (3 m/s 넘게), 어려운 장면 | BF16 CoT: Stop to keep distance to the lead vehicle since it stops ahead | de9cf513
- +2.63 m (12.52 → 15.15) 감속 (3 m/s 넘게) | BF16 CoT: Keep distance to the lead vehicle since it is directly ahead in our lane | adf9a841