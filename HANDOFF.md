# 인수인계: 동적 객체 분리 · 장면 id 비디오 · 3DGS 실험 (persist_ego)

최종 갱신: 2026-12-08. 실험이 진행되면 이 문서를 같이 갱신한다(아래 "변경 기록").

**코드 위치:** github junhee98/persist_ego의 main (2026-12-08에 `pipeline-final`을 merge했다).
- `code/`: 최종 파이프라인과 그 의존 파일만 둔다. 전체 실행은 `code/run_pipeline.sh <seq> <gpu> <processed dir> [crop|full]`.
- `archive/`: 파이프라인 밖의 이전 버전과 실험 코드를 보관한다(`archive/README.md`).
- 외부 코드 `third_party/egolifter`의 로컬 패치는 이 저장소에 없다(8절 참고).

- 작업 위치: `/root/dev/junhee/persist_ego` (Docker 컨테이너 `b15a2e300d37`, RTX 3090 x2).

## 1. 목표

에고센트릭 영상(ADT / AEA / Ego-Exo4D)에서 장면 전체에 걸쳐 일관된 instance id를 얻는다.

- 정적 영역: 정적 linker(lean4)가 id를 맡는다.
- 동적 객체: 2D 마스크 수준에서 시퀀스 전체를 하나의 id로 이어 붙인다(움직이기 전·후 포함).
- 결과물은 동적 마스크와 정적 마스크가 하나로 합쳐진 **장면 id 비디오**다.
- 이후 EgoLifter 방식을 변형·발전시킨 3DGS(초기점, transient, instance, 동적 객체 별도 모델링, language feature)에
  이 비디오를 쓴다.

**방법 원칙(사용자 요구)**

- 특정 케이스를 막는 장치를 덧붙이지 않는다. 원인을 분석하고, 필요 없는 것은 덜어내고, 근본적인 방법을 쓴다.
- GT는 진단과 평가에만 쓴다. 방법에는 넣지 않는다.

## 2. 먼저 읽을 것

| 무엇 | 어디 |
|---|---|
| 이번 작업 요약 메모 | `/root/.claude/projects/-root-dev-junhee/memory/dynamic-scene-gs-2026-12.md` |
| 정적 linker 이력 (lean2~5) | 같은 폴더 `instance-lifting-current.md` |
| 각 스크립트의 방법 설명 | 각 파일 첫 docstring (아래 3절) |

## 3. 파이프라인과 코드 (`code/`)

시퀀스 run 이름: `<seq>_crop_mpsda3`.

- 입력 프레임: 가운데 crop, stride 3, 시계방향 90° 회전.
- depth: crop DA3를 MPS 점에 맞춘 것(scale만, `tools/make_mpsda3_run.py`, `mps_align.py`).

| 단계 | 파일 | 출력 |
|---|---|---|
| 동적 픽셀 (RAFT, depth+pose로 예측한 flow와 비교, 앞뒤 일관성 검사) | `dyn_mask.py --sam --tag fb2sam` | `dyn/fb2sam` |
| 손 마스크 (SAM3 text "hand") | `hand_mask.py` | `hands/hand` |
| 움직임 track (box prompt carry) | `dyn_track.py --box_only --hands hand --tag trackhand` | `dyn/trackhand` |
| track 이름 (Qwen3-VL, vlm env) | `track_names.py --tag trackhand` | `names.json` |
| 누구의 손이든 상호작용 물체 (Qwen3-VL, `who` 기록) | `hand_interact.py` | `dyn/<tag>/interactions.json` |
| **동적 물체 최종 추적** (핵심) | `dyn_text_track.py` (stage tracklets → group → final) | `dyn/objects9` |
| 외형 feature (DINOv3 mask-mean, vlm env) | `tracklet_embed.py` | `emb.npz`, `emb_fill.npz` |
| 정적 linker (lean4) | `export_viewer.py` → `sam_points.py --full_frames ...` → `assoc_rule4d.py --tag lean4` (lean4: 커밋 c538b0a의 linker. 결과를 픽셀 단위로 재현함을 확인) | `sam31/lean4_final` |
| **장면 id 비디오 + 종류 분류** | `merge_scene.py --dyn objects9 --reach_arm 0.8` | `scene/scene/ids/*.png`, `scene.json` |
| 장면 비디오 렌더 | `tools/scene_video.py <run>` | `viewer/videos/scene_scene.mp4` |
| GS 비교 실험 | `gs_exp.py` | `gs/<out>/eval.json` |
| 동적 물체 GS | `gs_dyn.py --id <scene id>` | `gsdyn/<id>/object.npz`, `path.json` |
| EgoLifter 입력 변환 | `tools/make_egolifter_input.py`, `gen_gsa_none.py` (egolifter env) | `dataset/<ds>/processed/<seq>_ego` |

### dyn_text_track.py 핵심 규칙 (objects9)

1. **이름 찾기:** 이름의 출처는 두 가지다.
   - flow로 잡은 움직임 track에 VLM이 붙인 이름
   - VLM이 본 "누구의 손이든 쥐거나 만진 물체"
2. **이름 합치기:** 같은 것을 찾는 이름끼리 complete linkage로 합친다. 기준은 일치 검출 수 / 합집합 ≥ .5이다.
3. **같은 물체 판정:** 서로 다른 그룹이라도 함께 보이는 프레임의 50% 이상에서 mask IoU ≥ .5이면 한 물체로 본다.
   containment가 아니라 IoU를 쓰는 이유는 bowl 안의 knife 같은 경우 때문이다.
4. **조각:** 잘린 조각은 원래 물체의 id를 이어받는다(`--split`).
5. **움직임 증거:** 다음 중 하나가 있어야 동적 물체가 된다. 손에 닿기만 한 물체는 증거가 아니다.
   - 마스크 대부분이 동적 픽셀인 프레임이 3개 이상
   - 시간상 이어지는 두 위치(정지했던 곳 / 손에 들렸던 곳)가 0.2 m 이상 떨어짐
   - 있던 자리가 보이고 가려지지 않았는데 그 물체가 없는 프레임이 10개 이상
6. **사람:** 항상 찾는다. 중앙 거리 ≥ 0.7 m이고 10프레임 이상 보이면 3자 사람이고, 더 가까우면 착용자 팔로 본다.

### merge_scene.py 분류 기준

| 종류 | 기준 |
|---|---|
| own_body | 손 덩어리가 0.8 m 이내이고, 3자에게 닿아 있지 않음 |
| person | 위 6번 규칙의 사람. 2D와 depth 모두로(깊이 차 0.15 m) 닿은 손은 그 사람의 손 |
| wearer_object / other_object | 동적 물체가 움직이는 프레임에서 착용자 손 vs 3자와의 접촉(2D+depth) 다수결. VLM이 기록한 `who`도 한 표씩 |
| moved_unseen | 움직임 증거는 있으나 접촉이 관측되지 않음 |
| static | 나머지 정적 linker id. 단, 픽셀의 50% 이상이 동적 물체 위에 있는 linker id는 그 물체 id로 흡수 |

- id 체계: 정적 = linker id, 동적 물체 = 10000+, 사람 = 20000+(20000은 식별 안 된 사람), 착용자 몸 = 30000.
- 한계: 물체 단위 다수결이다. 두 사람이 다 만진 물체는 하나로만 분류된다. 0.8 m 이내의 3자 손은 그 프레임에 3자 몸이 검출되지
  않으면 착용자 손으로 들어간다.

## 4. 데이터와 실행 환경

- 시퀀스:
  - ADT `Apartment_release_multiuser_cook_seq114` (GT 있음)
  - AEA `AEA_loc2_script2_seq4_rec1`
  - Ego-Exo4D `EE_sfu_cooking017_2` (MPS 점 없음, DA3 자체 scale)
- 변환: `tools/aria_prepare.py`, `tools/egoexo_prepare.py`가 ADT와 같은 processed 형식으로 만든다.
- conda env:
  - `da3sam3`: 대부분(SAM3, gsplat 1.5.3)
  - `vlm`: Qwen3-VL, DINOv3, SigLIP2
  - `egolifter`: 원본 EgoLifter, segment-anything
- SAM ViT-H 체크포인트: `/root/dev/junhee/third_party/checkpoints/sam_vit_h_4b8939.pth`.
- 전체 실행: `code/run_pipeline.sh <seq> <gpu> <processed dataset dir> [crop|full]`.
  - 단계별로 끝난 것은 건너뛴다.
  - 로그는 `output/<run>.<step>.log`에 남는다.
  - 예: `code/run_pipeline.sh Apartment_release_multiuser_cook_seq114 0 /root/dev/junhee/persist_ego/dataset/adt/processed`
- GS 비교 실험과 EgoLifter 원본 학습·평가는 `run_pipeline.sh`에 들어 있지 않다. 아래 5절과 6절의 명령을 따로 실행한다.
- GT 기반 동적 추적 진단(ADT): `code/tools/eval_dyn_tracks.py <run> objects9`.

### 실행 순서 예 (한 시퀀스)

```bash
cd /root/dev/junhee/persist_ego/code; R=<seq>_crop_mpsda3
python dyn_mask.py --name $R --sam --tag fb2sam; python hand_mask.py --name $R
python dyn_track.py --name $R --tag trackhand --box_only --hands hand
<vlm>/python track_names.py --name $R --tag trackhand
<vlm>/python hand_interact.py --name $R --tag objects9
python dyn_text_track.py --stage tracklets --interact --merge_names --persons --name $R --tag objects9
<vlm>/python tracklet_embed.py --name $R --tag objects9
python dyn_text_track.py --stage group --persons --split --name $R --tag objects9
<vlm>/python tracklet_embed.py --name $R --tag objects9 --masks fill_masks.npz --out emb_fill.npz
python dyn_text_track.py --stage final --persons --split --name $R --tag objects9
python export_viewer.py --name $R
python sam_points.py --name $R --prompts v3 --tag sam_v3 --dedup 0 --cell 12 --save_emb --online 0.15 --online_feat --lam 0.25 --cand_voxel 0.025 --carve --carve_rel 0.06 --full_frames
python assoc_rule4d.py --name $R --src sam_v3 --prompts v3 --tag lean4
python merge_scene.py --name $R --dyn objects9 --tag scene --reach_arm 0.8; python tools/scene_video.py $R
python gs_exp.py --name $R --out <exp> --init {mps,da3,da3d} --transient {none,ours,unet,unet_ours} --inst {none,sam,ids} [--inst_dyn]
python gs_dyn.py --name $R --id <10000+> --eval_gt
```

## 5. GS 실험 설정 (gs_exp.py)

- 레시피: EgoLifter와 같다. 30k step, densify 500~15k, L1 + 0.2 SSIM, SH 3, 16차원 instance feature,
  EgoLifter contrastive(T=100 positives / 1 negatives).
- 분할: 앞 80%는 seen(그중 5번째마다 valid), 뒤 20%는 novel(2번째마다 test, 학습하지 않음).
- 평가 지표:
  - 정적 픽셀 PSNR. ADT는 GT 동적 instance를 제외하고, 그 밖은 우리 장면 비디오의 정적 픽셀만 쓴다.
  - ADT instance query mIoU: GT 물체마다 기준 프레임의 feature 평균으로 query를 만들고, threshold는 grid 중 최고값(oracle)을 쓴다.
    정적 / 움직이는 물체를 따로 잰다.
- EgoLifter 원본 평가(`--eval_ply`): 흰 배경, 렌더×vignette, 카메라 중심으로 구한 강체 변환으로 카메라를 원본 좌표계로 옮긴다.
  원본 자체 로그 PSNR을 재현함을 확인했다.

## 6. 결과 (2026-12-07 기준)

### seq114 (GT)

| 실험 | valid PSNR | test PSNR | mIoU 정적 | mIoU 움직임 | #G |
|---|---|---|---|---|---|
| EgoLifter 원본 full (stride 1 학습) | 26.31* | 25.81 | .427 | .474 | 0.11M |
| EgoLifter 원본 static | 26.61* | 22.93 | .403 | .476 | 0.14M |
| init MPS + ours | 29.21 | 26.97 | – | – | 1.07M |
| init DA3 + ours | 29.38 | 27.28 | – | – | 1.71M |
| init DA3+depth + ours | 29.33 | **27.43** | – | – | 1.90M |
| none + SAM | 28.15 | 22.67 | .350 | .449 | 1.03M |
| U-Net + SAM (재구현) | 28.52 | 26.74 | .423 | .442 | 0.82M |
| ours + SAM | 29.22 | 27.23 | .398 | .470 | 1.11M |
| U-Net+ours 지도 + SAM | 29.26 | 27.18 | .421 | .461 | 0.94M |
| ours + ids | 29.11 | 26.82 | **.444** | .436 | 1.27M |
| ours + ids + dyn | 28.91 | 26.33 | .417 | .472 | 1.25M |
| U-Net+ours + ids + dyn | 28.96 | 26.41 | .409 | **.479** | 1.08M |
| DA3+depth + ours + ids + dyn | 29.13 | 27.10 | .419 | .464 | 2.12M |

\* 원본은 stride 1로 학습해서 우리 valid 프레임과 겹칠 수 있다. 공정한 비교는 test 열이다.

U-Net transient와 GT 동적 영역의 IoU는 .27에 그친다.

### AEA, sfu (GT 없음: 우리 정적 마스크 기준 PSNR, valid / test)

| 실험 | AEA | sfu |
|---|---|---|
| EgoLifter 원본 full | 11.79 / 9.34 (학습 실패, Gaussian 8k) | 24.32 / 21.60 |
| EgoLifter 원본 static | 17.66 / 10.58 | 25.67 / 22.68 |
| EgoLifter 원본 full, extent 보정 | 15.26 / 12.00 | – |
| EgoLifter 원본 static, extent 보정 | 21.40 / 15.44 | – |
| init MPS + ours | 24.85 / 17.07 | – (MPS 점 없음) |
| init DA3 + ours | – | 28.26 / 23.56 |
| init DA3+depth + ours | 24.68 / **17.79** | **28.41 / 23.99** |
| MPS + ours + SAM | 25.01 / 17.05 | – |
| DA3+depth + ours + SAM | 24.64 / 17.79 | 28.37 / 23.99 |
| DA3+depth + ours + ids | 24.69 / 17.62 | 28.33 / 23.91 |
| DA3+depth + ours + ids + dyn | 24.65 / 17.65 | 28.23 / 23.92 |

- AEA 원본 EgoLifter 실패 원인: 착용자가 거의 앉아 있어서 카메라 반경이 0.34 m다. 3DGS는 반경의 10%(3.7 cm)보다 큰 Gaussian을 지운다.
  로컬 패치 `+scene.extent_from_points=True`는 반경을 max(카메라 반경, 초기 점의 중앙 거리 2.15 m)로 잡는다. 패치 후 static 21.40 / 15.44로
  회복했지만, 여전히 우리 셋업(24.68 / 17.79)보다 낮다.
- sfu 원본 EgoLifter는 MPS 점이 없어 우리 DA3 점으로 초기화했다.

### 동적 물체 GS (gs_dyn.py v3, seq114, GT 물체 pose 대비)

**v3 방법**
- 멈춤: 동적도 아니고 손에 닿아 있지도 않은 프레임(2D와 depth 모두로 판정).
- 기준 구간에서 앞뒤로 하나의 RAFT flow + depth Kabsch 체인을 잇는다.
- 멈춘 구간에 들어가면 국소 ICP와 렌더링으로 다시 맞춘다(re-anchor).

| id | 물체 | 전체 위치 중앙/p90 | 전체 회전 중앙 | 움직이는 프레임 위치 / 회전 | 중심 추적 기준 |
|---|---|---|---|---|---|
| 10010 | Cracker box | .004 / .014 | 1.1° | .003 / 2.2° | .039 |
| 10007 | Wooden spoon | .014 / .064 | 11.1° | .041 / 77° | .035 |
| 10003 | Green apple (대칭) | .017 / .047 | 31.7° | .030 / 31° | .041 |
| 10005 | Bowl (대칭) | .032 / .085 | 141° | .056 / 142° | .034 |
| 10004 | Knife | .036 / .202 | 26.1° | .146 / 61° | .074 |
| 10002 | Orange (대칭) | .000 / .009 | 0.4° | .157 / 116° | .017 |
| 10008 | Flask (대칭) | .000 / .141 | 0.1° | .106 / 168° | .106 |
| 10006 | Wooden fork | .113 / .161 | 85.7° | .117 / 86° | .116 |

- v1(구간별 24가설 ICP)과 비교: 숟가락 .267 → .014, 상자 움직이는 구간 회전 17.5° → 2.2°.
- 대칭 물체는 회전 수치가 의미 없다.
- 남은 문제: 일부 멈춘 구간의 90°/180° 뒤집힘, fork·knife·orange·flask의 움직이는 구간.

**정적 GS(i_da3d) + 물체 GS 합성** (`gs_compose.py`, 사람·착용자 몸 제외 PSNR)

| | valid | test |
|---|---|---|
| 정적 GS만, 전체 | 26.35 | 23.40 |
| 합성, 전체 | 25.93 | 23.56 |
| 정적 GS만, 물체 픽셀 | 13.43 | 14.40 |
| 합성, 물체 픽셀 | 16.21 | 19.58 |

- 영상: `viewer/videos/compose_i_da3d.mp4`

### 정적+동적 통합 학습 (gs_joint.py, seq114)

**구조**
- 모든 Gaussian에 소속(owner)을 둔다: 0 = 정적 장면, k = 동적 물체.
- 물체 Gaussian은 gs_dyn.py의 canonical 모델과 pose로 렌더링 시 배치한다. 등장 구간 밖에서는 숨긴다.
- 사람·착용자 몸, 모델이 없는 동적 물체는 모든 loss에서 제외한다.
- 장면 id 비디오의 정적 id와 동적 id를 한 공간에서 contrastive + prototype으로 학습한다.

**지표**
- PSNR: 사람·착용자 몸을 뺀 전체 픽셀 / 동적 물체 픽셀 (valid / test).
- 모든 방법을 `gs_exp.py --eval_ply / --eval_npz`로 같은 기준에서 재평가했다.

| 방법 | 사람 제외 PSNR | 물체 PSNR | mIoU 정적 | mIoU 움직임 | #G |
|---|---|---|---|---|---|
| EgoLifter 원본 full | 24.88 / 23.44 | 15.43 / 16.90 | .427 | .474 | 0.11M |
| EgoLifter 원본 static | 25.55 / 22.04 | 18.39 / 18.09 | .403 | .476 | 0.14M |
| 재구현 U-Net + SAM | 26.09 / 23.32 | 15.26 / 16.19 | .423 | .442 | 0.82M |
| 우리 정적 GS (DA3+depth, 우리 마스크) | 26.35 / 23.40 | 13.43 / 14.40 | – | – | 1.90M |
| 우리 정적 GS + id (동적 포함) | 26.20 / 23.12 | 13.51 / 14.35 | .419 | .464 | 2.12M |
| **우리 통합 (정적+동적, id)** | **29.03 / 23.78** | **21.35 / 20.02** | **.448** | **.537** | 2.10M (물체 0.09M) |

**산출물**
- 뷰어: `http://localhost:8888/gs/view.html?seq=Apartment_release_multiuser_cook_seq114_gs_joint`
  - ply: scene / static / wearer_objects / other_objects / ids
  - EgoLifter 원본: `...?seq=Apartment_release_multiuser_cook_seq114_gs_ego_orig`
- 영상: `viewer/videos/joint_joint.mp4` (원본 | 렌더(사람 제거) | id | 착용자가 다룬 물체만)

### 통합 학습 3시퀀스 비교 (같은 지표: 사람 제외 PSNR / 물체 PSNR, valid / test)

| 시퀀스 | EgoLifter 원본 full | EgoLifter 원본 static | 우리 정적 GS (DA3+depth) | 우리 정적 GS + id (동적 포함) | **우리 통합** |
|---|---|---|---|---|---|
| seq114 | 24.88 / 23.44 · 15.43 / 16.90 | 25.55 / 22.04 · 18.39 / 18.09 | 26.35 / 23.40 · 13.43 / 14.40 | 26.20 / 23.12 · 13.51 / 14.35 | **29.03 / 23.78 · 21.35 / 20.02** |
| AEA* | 15.38 / 12.44 · 23.21 / 20.48 | 21.08 / 15.63 · 20.96 / 18.02 | 23.63 / 17.81 · 17.36 / 18.16 | 23.63 / 17.65 · 17.90 / 17.75 | **24.48** / 17.64 · **29.19 / 20.98** |
| sfu** | 23.38 / 20.88 · 21.00 / 18.96 | 24.70 / 21.82 · 21.63 / 19.27 | 23.57 / 21.15 · 15.54 / 15.31 | 23.68 / 21.28 · 15.86 / 15.87 | **27.51 / 22.78 · 25.91 / 19.40** |

\* AEA 원본은 extent 보정 버전(`+scene.extent_from_points=True`).
\** sfu 원본은 MPS 점이 없어 우리 DA3 점으로 초기화했다.

### EgoLifter Table 2 (3D box query, seq114)

**설정**
- 질의 파일: EgoLifter 원래 스크립트로 생성했다(`scripts/generate_2dseg_query.py` → `generate_2dseg_query_sample.py` →
  `generate_3dbox_query.py`; 3dbox는 scratchpad의 ariaenv + tyro로 실행).
- 원본 평가: `eval_query_3dbox.py --threshold_mode gt --query_type 2davg`.
- 우리 평가: `gs_table2.py`. 같은 절차이며, query 이미지 카메라로 1408 전체 프레임을 렌더링해 query 픽셀의 feature를 읽는다.
- static/dynamic 분할은 EgoLifter 자체 분할(static 116 / dynamic 11)로 맞췄다.

| 모델 | static (116) | dynamic (11) |
|---|---|---|
| EgoLifter 원본 full | **.211** | **.198** |
| EgoLifter 원본 static | .192 | .178 |
| 우리 정적 GS + id (MPS 초기점) | .207 | .147 |
| 우리 통합 (joint, DA3 초기점) | .176 | .148 |
| 우리 DA3+depth + id + 동적 포함 | .162 | .180 |
| 재구현 U-Net + SAM | .146 | .136 |

**우리가 뒤지는 원인 (진단)**
1. **학습 영역:** 우리는 가운데 crop만 학습했는데, query 픽셀은 1408 전체 프레임에서 뽑힌다.
   query 픽셀이 crop 안에 있는 물체(92개)만 보면 우리 .224 vs 원본 .257(static .236)로 격차가 줄어든다.
2. **box 이상치:** box는 feature가 비슷한 모든 Gaussian을 감싸는 범위라 멀리 떨어진 잡음 Gaussian에 민감하다.
   DA3 초기점 모델(Gaussian 200만 개)이 MPS 초기점 모델(127만 개, .207)보다 낮다.
   투명에 가까운 Gaussian을 빼면(opacity ≥ .1) 조금 오른다(crop 질의 .187 → .197).
- 2D query mIoU(gs_exp 방식)에서는 우리가 높았다(.448 vs .427). 3D box 지표에서만 뒤진다.

### Language A: id 단위 SigLIP2 (lang_ids.py, lang_eval.py, seq114)

**방법**
- 장면 id마다 가장 크게 보인 8개 시점(시간 간격 ≥ 20프레임)의 배경 회색 crop을 SigLIP2 so400m-patch14-384로 인코딩하고,
  평균해 embedding 하나를 둔다.
- Gaussian은 id(통합 모델의 prototype)로 embedding을 찾는다. distill하지 않는다.

**평가**
- 평가 프레임에서 통합 모델 feature를 렌더링해 픽셀별 id를 만든다.
- ADT 카테고리 텍스트("a photo of a <category>.")로 질의한다. 대상은 보이는 카테고리 52개.

| 방식 | mIoU | 비고 |
|---|---|---|
| top-1 id (텍스트에 가장 가까운 id 하나) | .180 | 적중 33% |
| 어휘 할당 (id마다 가장 가까운 카테고리, 카테고리 = 그 id들의 합집합) | .141 | |
| oracle id (카테고리별 최고 id; 언어 매칭이 완벽할 때의 상한) | .417 | |

- 맥락 crop(box×1.5, 배경 유지)은 top-1 .130으로 더 나빠서 기각했다.
- **시점 선택 개선(현재 기본값):** 화면 안에 온전히 있고 손·사람에 닿지 않은 시점을 우선하고, 그다음 큰 시점 순으로 고른다.
  top-1 .180 → **.216**, 적중 35%.
- **시각화 (`lang_vis.py --queries ...`)**
  - 관련도 = SigLIP 자체 쌍 확률 sigmoid(scale·cos + bias). 화면에는 가장 관련 높은 id 대비 상대값으로 표시한다.
  - 영상: `viewer/videos/lang_joint.mp4` (RGB | 질의별 heatmap)
  - 뷰어: `gs/joint/viewer/gs/query_<text>.ply`
  - 실행 질의
    - seq114: cracker box / bowl / muffin tin / chair
    - AEA: coffee mug / phone / milk carton / sofa
    - sfu: cucumber / tomato / cutting board / faucet
  - 뷰어 장면: `<seq>_gs_joint` (세 시퀀스)
- 해석: id 분할 자체(oracle .42)보다 id ↔ 텍스트 매칭이 병목이다. 그릇·병·의자는 놓치고, 벽시계·상자·도마·냉장고는 맞힌다.

#### 예시: language A를 처음부터 실행하기 (seq114)

```bash
cd /root/dev/junhee/persist_ego/code; R=Apartment_release_multiuser_cook_seq114_crop_mpsda3
# 전제: scene/scene (merge_scene.py), gs/joint (gs_joint.py)가 있어야 한다
# 1) id별 SigLIP2 embedding (vlm env). ADT면 instances.json 카테고리 텍스트도 함께 계산한다 (AEA/sfu는 --texts object)
CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/vlm/bin/python lang_ids.py --name $R
#   -> "194 ids, 108 texts -> output/$R/scene/scene/lang_siglip2-so400m-patch14-384.npz"
# 2) 수치 평가 (ADT만, da3sam3 env)
CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/da3sam3/bin/python lang_eval.py --name $R
#   -> {"categories": 52, "miou_top1": 0.216, "top1_hit": 0.346, "miou_oracle_id": 0.417, "miou_vocab": 0.147, ...}
#      카테고리별 결과: output/$R/gs/joint/lang_eval.json (per_category: 고른 id, iou, oracle id)
# 3) 시각화: 원하는 텍스트로 질의 (da3sam3 env; 텍스트 embedding은 vlm env를 내부에서 호출한다)
CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/da3sam3/bin/python lang_vis.py --name $R --queries "cracker box" bowl "muffin tin" chair
#   콘솔: 질의마다 관련도 상위 3개 id (id, 종류, 이름, SigLIP 확률)
#     cracker box: 10010 wearer_object box p=0.891, 43 static p=0.0437, ...
#     muffin tin: 11 static p=0.955, 10005 wearer_object bowl p=0.143, ...
#     chair: 6 static p=0.673, 48 static p=0.659, 21 static p=0.598
#     bowl: 10 static p=0.000703, ...   (상대값으로는 나무 그릇이 맞지만 절대 확률은 낮다)
#   -> output/$R/viewer/videos/lang_joint.mp4 (RGB | 질의별 heatmap), gs/joint/viewer/gs/query_<text>.ply
```

**결과 예시 이미지** (영상의 한 프레임, 왼쪽부터 RGB | cracker box | bowl | muffin tin | chair)

- `output/Apartment_release_multiuser_cook_seq114_crop_mpsda3/viewer/videos/lang_joint_sample.jpg`
- AEA (coffee mug | phone | milk carton | sofa): `output/AEA_loc2_script2_seq4_rec1_crop_mpsda3/viewer/videos/lang_joint_sample.jpg`
- sfu (cucumber | tomato | cutting board | faucet): `output/EE_sfu_cooking017_2_crop_mpsda3/viewer/videos/lang_joint_sample.jpg`

**뷰어에서 보기**

1. `http://localhost:8888/gs/view.html` → Scene에서 `<seq>_gs_joint`를 고른다.
2. Colour에서 `query_<text>.ply`를 고르면, 관련도 > 0.5인 id의 Gaussian은 turbo 색, 나머지는 흐린 원래 색으로 보인다.
   동적 물체는 마지막 프레임 위치에 있다.

**관련도 계산**

- id i의 질의 q 관련도는 sigmoid(logit_scale · cos(e_i, t_q) + logit_bias)이다.
  - logit_scale / logit_bias는 SigLIP2 자체 값이고, `lang_*.npz`에 저장된다.
- 화면 표시는 max_i로 나눈 상대값이다.
- 수치 평가(`lang_eval.py`)는 cos 순위만 쓴다(top-1 / 어휘 할당 / oracle).

### EgoLifter 대비 우리가 더 잘하는 부분 (누적 기록)

1. **사람·착용자 몸 제거:**
   - 장면 id 비디오의 사람/몸 마스크로 학습에서 뺀다.
   - 원본 U-Net transient는 GT 동적 영역과 IoU .27에 그친다.
   - 그래서 우리 쪽은 잔상이 적고, 새 구간 PSNR이 높다(seq114 test +1.6 dB, sfu +2.4 dB).
2. **동적 물체 모델링:**
   - 원본은 움직인 물체를 transient로 지우거나(full), 잔상으로 남긴다(static).
   - 우리는 물체마다 canonical GS + pose로 따로 렌더링한다.
   - 물체 픽셀 PSNR(seq114): 원본 15.4–18.4 / 16.9–18.1 → 우리 21.35 / 20.02.
3. **instance:**
   - 프레임을 넘어 이어지는 id(정적 linker + 동적 추적)로 학습한다.
   - mIoU(seq114): 정적 .448(원본 .427), 움직이는 물체 .537(원본 .474).
4. **초기점 / 장면 크기:**
   - DA3+depth 초기점으로 MPS 점이 없는 Ego-Exo4D에서도 학습된다.
   - 카메라가 거의 안 움직이는 AEA에서 원본은 pruning으로 무너진다(보정 후에도 3 dB 낮다).
5. **동적 영역 관리:**
   - 착용자가 다룬 물체 / 3자가 다룬 물체 / 사람을 id 종류로 구분해 따로 켜고 끌 수 있다(ply·영상 분리).

## 7. 현재 결론과 다음 단계

- **현재 가장 좋은 셋업** (EgoLifter 대비):
  - 초기점: DA3 + depth loss
  - transient: 우리 동적 마스크로 제외
  - instance: 우리 persistent id + prototype (동적 id 포함 여부는 정적/동적 trade-off)
- **다음 순서** (사용자 합의):
  1. 동적 물체 GS 개선 + 정적 GS와 합성 렌더링
  2. language feature A: id 단위 SigLIP2 embedding (id → embedding 표)
  3. 필요 시 B: Gaussian 단위 dense distill
- **남은 문제:**
  - 3자가 들고 간 can(너무 작음), chopping board(사실상 정적)
  - sfu의 얇은 knife 조각화
  - AEA에서 원본 EgoLifter 실패 원인

## 8. 이번에 발견하고 고친 버그 (문서에 꼭 반영)

- `gs_lift.py` contrastive temperature가 EgoLifter와 반대였다(positives 1 / negatives 100 → 고침). 예전 seq136/137 `*_gs_lift` 결과는
  잘못된 loss로 나온 것이다.
- instance feature를 0으로 초기화하면 contrastive loss의 안장점에 걸려 학습되지 않는다 → randn×0.1로 초기화한다.
- `dyn_text_track.py`에서 한때 `--split` 블록이 편집 중 사라졌다가 복구됐다(objects8은 split 없이 돌았다).
- 외부 코드 `third_party/egolifter` 로컬 패치 2개(`git diff`로 확인 가능):
  - gsplat 1.5 radii `[N,2]` → max
  - GSA 파일이 없으면 "검출 없음"으로 처리
- 원본 EgoLifter 입력의 `rgb_mask.png`는 1채널이어야 한다.

## 변경 기록

- 2026-12-08: 코드를 정리해 브랜치 `pipeline-final`에 커밋했다.
  - 최종 파이프라인만 `code/`에 두고, 나머지는 `archive/`로 옮겼다.
  - 정적 linker는 실제로 돌린 lean4로 통일했다(이후 버전은 `archive/code/linker_post_lean5`). `sam_points.py`에는 `--full_frames`를 합쳤다.
  - 합친 linker가 seq114 lean4_final을 픽셀 단위로 재현함을 확인했다.
  - `code/run_pipeline.sh`(전체 실행)와 `code/tools/eval_dyn_tracks.py`(GT 진단)를 추가했다.

- 2026-12-07: language A 실행 예시(명령, 실제 출력, 예시 이미지, 뷰어 사용법, 관련도 식) 추가.

- 2026-12-07: language A 시점 선택 개선(.216), lang_vis.py 시각화(영상 + query ply), AEA·sfu id embedding과 시각화, 세 시퀀스 joint 뷰어 등록.

- 2026-12-07: AEA·sfu 통합 학습 완료, 같은 지표로 기준선 재평가(3시퀀스 비교표 추가). 통합이 사람 제외 PSNR·물체 PSNR 모두 최고(AEA test 사람 제외만 동률).

- 2026-12-07: 전체 프레임 재처리 시작. `run_da3_gt_pose.py --full`, `tools/make_mpsda3_run.py <q> --full` → `<q>_full_mpsda3`. 파이프라인 전체를 scratchpad `run_full.sh <seq> <gpu> <dataset dir>`로 실행한다(DA3 → 동적 → 정적 linker → scene → gs_dyn → gs_joint → Table 2 / language). 목적: crop 학습 vs 전체 프레임 질의 문제 제거, EgoLifter와 입력 조건 일치. gs_joint.py `--full`(crop run을 전체 프레임으로 학습)은 과도기 옵션으로 남겨 두었고 쓰지 않는다.

- 2026-12-07: EgoLifter Table 2(3D box query) seq114 측정. 원본 static .211 > 우리 최고 .207(MPS) / 통합 .176. 원인: crop 학습 vs 전체 프레임 질의, DA3 초기점의 잡음 Gaussian.

- 2026-12-07: language A(lang_ids.py / lang_eval.py) seq114 결과. 뷰어에 joint 장면·scene_feat.ply 추가(view.html 필터 수정).

- 2026-12-07: gs_dyn 기본값 = 렌더링 미세 조정, 모양 보강 끔(v4 기각). gs_joint seq114 결과, 같은 지표로 재평가한 비교표, '우리가 더 잘하는 부분' 절 추가.

- 2026-12-07: gs_dyn v3(손 닿음 = 멈춤 아님, 하나의 flow 체인 + 멈춘 구간 re-anchor), gs_compose 결과, AEA EgoLifter extent 원인과 패치 재실행.

- 2026-12-07: sfu DA3+depth + ours + ids + dyn 결과 추가 (28.23 / 23.92).
- 2026-12-07: 최초 작성(objects9, scene 비디오, GS 비교 3시퀀스, EgoLifter 원본, gs_dyn 첫 결과).
