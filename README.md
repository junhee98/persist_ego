# persist_ego

에고센트릭 영상(ADT / AEA / Ego-Exo4D)에서 장면 전체에 일관된 instance id를 만들고, 그것으로 정적+동적 3DGS를 학습한다.
- 동적 물체: 시퀀스 전체에 걸쳐 2D로 추적한다(움직이기 전·후 포함).
- 정적 영역: 정적 linker가 id를 맡는다.
- 사람: 착용자 몸과 3자 사람을 구분해 제거한다.
- 동적 물체 분류: 착용자가 다룬 물체 / 3자가 다룬 물체로 나눠 관리한다.
- language: 장면 id마다 SigLIP2 embedding을 붙인다.

방법, 기준, 결과, 알려진 문제의 상세는 **[HANDOFF.md](HANDOFF.md)**에 있다. 이 문서는 처음부터 다시 돌리는 방법만 다룬다.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `code/` | 최종 파이프라인과 그 의존 파일 |
| `code/run_pipeline.sh` | 한 시퀀스 전체 실행 (단계별, 끝난 단계는 건너뜀) |
| `code/tools/` | 데이터 변환(AEA, Ego-Exo4D, EgoLifter 입력), 영상, 평가 도구 |
| `code/viewer/` | 웹 뷰어 (`serve_viewer.py`로 :8888) |
| `env/` | conda env 3개의 `pip freeze` |
| `patches/` | 외부 코드(third_party)에 넣은 로컬 패치 |
| `archive/` | 파이프라인 밖의 이전 버전과 실험 코드 (`archive/README.md`) |
| `dataset/`, `output/`, `third_party/` | git에 넣지 않는다 (데이터, 결과, 외부 저장소) |

## 2. 환경 (2x RTX 3090 24GB, CUDA 12.8, Python 3.12에서 확인)

### 2.1 외부 저장소 (`third_party/`)

```bash
mkdir -p third_party && cd third_party
git clone https://github.com/facebookresearch/sam3.git && git -C sam3 checkout 2345a4a
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git && git -C Depth-Anything-3 checkout 3d835ec
git clone https://github.com/facebookresearch/egolifter.git && git -C egolifter checkout d177089   # 비교 실험용
git -C sam3 apply ../patches/sam3.patch            # SAM 3.1 start_session TypeError (upstream #544)
git -C egolifter apply ../patches/egolifter.patch  # gsplat 1.5 radii, 빠진 GSA 파일, --scene.extent_from_points
mkdir -p checkpoints && wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth   # EgoLifter의 SAM 마스크용
```

### 2.2 conda env

패키지 목록은 `env/*.txt`에 있다(`pip install -r env/<env>.txt`).

| env | 용도 | 비고 |
|---|---|---|
| `da3sam3` | DA3, SAM 3, RAFT, gsplat, 대부분의 단계 | sam3와 Depth-Anything-3를 editable 설치. `setuptools<81`, `addict` 별도 설치, gsplat 1.5.3 |
| `vlm` | Qwen3-VL, DINOv3, SigLIP2 | transformers 5.x |
| `egolifter` | EgoLifter 원본 학습·평가, GSA 마스크 생성 | egolifter 요구 패키지 + gsplat 1.5.3 + segment-anything |
| (venv) | `projectaria_tools`가 필요한 데이터 변환(`aria_prepare.py`, `egoexo_prepare.py`, EgoLifter의 `generate_3dbox_query.py`) | py3.12 venv + projectaria-tools, tyro |

**3090 주의**
- SAM 3는 bf16 autocast로 돌린다(코드에 반영됨).
- FlashAttention-3를 쓸 수 없다. SAM 3.1 video predictor를 쓸 때는 `use_fa3=False`를 넘긴다.

### 2.3 모델 (Hugging Face; 처음 실행 시 자동 다운로드)

- 승인이 필요한 모델: `facebook/sam3`, `facebook/dinov3-vitl16-pretrain-lvd1689m`. 미리 `huggingface-cli login`을 해 둔다.
- 나머지:
  - `depth-anything/DA3NESTED-GIANT-LARGE-1.1`
  - `Qwen/Qwen3-VL-8B-Instruct`
  - `google/siglip2-so400m-patch14-384`
  - torchvision RAFT-large

## 3. 데이터 (`dataset/<ds>/processed/<seq>`, ADT processed 형식)

각 시퀀스 폴더에 있어야 하는 것:
- `images/rgb_<ns>.jpg`: 1408 px pinhole, f = 460
- `transforms.json`: 프레임마다 pose와 내부 파라미터
- `rgb_mask.png`
- MPS 점: `dataset/<ds>/raw/<seq>_M*/mps/slam/` 아래

| 데이터셋 | 준비 |
|---|---|
| ADT | EgoLifter의 `scripts/download_process_adt.bash` (`process_adt_3dgs.py`) → `dataset/adt/processed/<seq>`. GT(`instances.json`, `scene_objects.csv`, `masks/`)도 함께 생긴다. raw 다운로드(MPS 포함)는 `dataset/adt/raw/<seq>_M*` |
| AEA | `code/tools/aria_prepare.py <vrs> <mps dir> <points dir> dataset/aea <name>` (projectaria venv) |
| Ego-Exo4D | `code/tools/egoexo_prepare.py <egoexo4d root> <take> dataset/egoexo4d` (projectaria venv; MPS 점이 없어 DA3 자체 scale을 쓴다) |

## 4. 실행

### 4.1 파이프라인 전체 (한 시퀀스)

```bash
cd code
./run_pipeline.sh Apartment_release_multiuser_cook_seq114 0 /abs/path/persist_ego/dataset/adt/processed        # crop (HANDOFF의 결과)
./run_pipeline.sh AEA_loc2_script2_seq4_rec1           1 /abs/path/persist_ego/dataset/aea/processed
./run_pipeline.sh EE_sfu_cooking017_2                  1 /abs/path/persist_ego/dataset/egoexo4d/processed
./run_pipeline.sh <seq> <gpu> <processed dir> full     # 전체 프레임 버전 (실험 중; HANDOFF 참고)
```

**단계 순서** (로그는 `output/<seq>_crop_mpsda3.<step>.log`)

1. MPS 점 → DA3(GT/MPS pose 조건) → MPS에 scale 정렬
2. 동적 픽셀 → 손 → 움직임 track → VLM 이름 → 손 상호작용(VLM) → 동적 물체 추적(`dyn/objects9`)
3. 정적 linker lean4(`sam31/lean4_final`)
4. 장면 id 비디오와 종류(`scene/scene`, `viewer/videos/scene_scene.mp4`)
5. 동적 물체 GS(`gsdyn/<id>`) → 정적+동적 통합 GS(`gs/joint`, `viewer/videos/joint_joint.mp4`)
6. language A(`scene/scene/lang_siglip2-so400m-patch14-384.npz`)
7. ADT만: Table 2(`gs/joint/table2.json`)와 텍스트 질의 평가(`gs/joint/lang_eval.json`)

**소요 시간** (seq114, 799프레임, 3090 한 장)
- DA3: 약 10분
- 동적 추적: 약 2시간
- 정적 linker: 약 30분
- 동적 물체 GS: 약 20–60분
- 통합 GS: 약 1–1.5시간

### 4.2 결과 보기

```bash
cd code; /opt/conda/envs/da3sam3/bin/python serve_viewer.py     # http://localhost:8888
ln -sfn $PWD/../output/<seq>_crop_mpsda3/gs/joint ../output/<seq>_gs_joint   # 통합 GS를 뷰어 목록에 등록
```

- 3D 뷰어: `http://localhost:8888/gs/view.html` → Scene `<seq>_gs_joint`
  - ply 종류: `scene` / `static` / `wearer_objects` / `other_objects` / `ids` / `scene_feat` / `query_<text>`
- 영상: `http://localhost:8888/data/<seq>_crop_mpsda3/videos/<name>.mp4`
  - `scene_scene`: 장면 id와 종류
  - `joint_joint`: 원본 | 사람 제거 렌더 | id | 착용자 물체만
  - `lang_joint`: 텍스트 질의
- 텍스트 질의 시각화: `python lang_vis.py --name <seq>_crop_mpsda3 --queries cup "cutting board" knife`

### 4.3 비교 실험 (선택)

- **GS 구성 비교** (`code/gs_exp.py`)

  ```bash
  python gs_exp.py --name <run> --out <exp> --init {mps,da3,da3d} --transient {none,ours,unet,unet_ours} --inst {none,sam,ids} [--inst_dyn]
  ```

  - `--inst sam`과 `--transient unet*`은 EgoLifter 방식이다. EgoLifter의 SAM 마스크(`gsa_det_none_sam`)가 필요하다.
  - ADT는 EgoLifter 데이터에 들어 있다. AEA / Ego-Exo4D는 `gen_gsa_none.py <run>`(egolifter env)로 만든다.
- **EgoLifter 원본**
  1. 입력을 만든다: `tools/make_egolifter_input.py <run>` → `dataset/<ds>/processed/<seq>_ego` (ADT는 원래 폴더를 그대로 쓴다).
  2. `third_party/egolifter`에서 학습한다.

     ```bash
     python train_lightning.py scene.scene_name=<seq or seq_ego> scene.data_root=<processed dir> model=unc_2d_unet \
       model.unet_acti=sigmoid model.dim_extra=16 lift.use_contr=True exp_name=egolifter output_root=<persist_ego>/output/egolifter
     ```

     - 카메라가 거의 안 움직이는 시퀀스(AEA)에는 `+scene.extent_from_points=True`를 붙인다.
  3. 우리 지표로 평가한다: `python gs_exp.py --name <run> --out orig_egolifter --init da3 --transient none --inst sam --eval_ply <.../point_cloud/iteration_30000/point_cloud.ply>`
- **Table 2** (ADT)
  1. EgoLifter의 `scripts/generate_2dseg_query.py` → `generate_2dseg_query_sample.py` → `generate_3dbox_query.py`로 질의 파일을 만든다.
  2. 평가한다.
     - 원본: `eval_query_3dbox.py --threshold_mode gt --query_type 2davg`
     - 우리 모델: `python gs_table2.py --name <run> --model joint`
- **GT 진단** (ADT): `python tools/eval_dyn_tracks.py <run> objects9`(동적 추적), `tools/evalq.sh lean4_final`(정적 linker; `N=<run>`)
