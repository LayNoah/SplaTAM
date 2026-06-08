# diff-gaussian-rasterization → gsplat 마이그레이션 기록

## 1. 배경 및 동기

SplaTAM은 원래 렌더러로 [`diff-gaussian-rasterization-w-depth`](https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth)
(INRIA 3DGS 래스터라이저의 depth 지원 포크)를 사용했다.

- 이 레포지토리는 **INRIA Gaussian-Splatting 라이선스**를 따른다. 해당 라이선스는
  연구·비상업적 용도로 사용을 제한하는 조항을 포함하고 있어, 상업적 활용 시 문제가 된다.
- 대안인 [`gsplat`](https://github.com/nerfstudio-project/gsplat)은 **Apache-2.0** 라이선스로,
  상업적 사용에 제약이 없다.

따라서 SplaTAM의 모든 래스터라이저 호출을 `diff-gaussian-rasterization` → `gsplat`으로 교체했다.

## 2. 설계 원칙 — 왜 "shim"이 아니라 네이티브 교체인가

처음에는 기존 `GaussianRasterizer(raster_settings=cam)(**rendervar)` 호출 규약을 그대로
흉내내는 호환 래퍼(shim)를 만드는 방안을 검토했다. 호출부 수정이 최소화되기 때문이다.

그러나 **함수/인자의 이름과 호출 규약(I/O 인터페이스) 자체도 원 레포지토리의 저작물**로
볼 여지가 있다. 라이선스 문제를 깨끗이 제거하는 것이 목적이므로, 인터페이스를 복제하는
shim 방식을 버리고 **gsplat 네이티브 API(`gsplat.rasterization`)를 직접 호출**하는 방식으로
전환했다.

이에 따라:

- `GaussianRasterizationSettings` / `GaussianRasterizer` 를 모방하는 객체·클래스를 만들지 않았다.
- `rendervar` 딕셔너리의 키를 diff-gaussian의 인자명이 아니라 **gsplat 규약**으로 바꿨다.
  - `means3D` → `means`
  - `colors_precomp` → `colors`
  - `rotations` → `quats`
  - `opacities`: `[N, 1]` → `[N]`
  - `means2D` 더미 텐서 → **제거** (gsplat이 `info['means2d']`로 제공)

단, **depth+silhouette 트릭**과 **카메라 행렬 계산**은 SplaTAM 자체 코드이므로 그대로 유지했다.

## 3. 두 래스터라이저 API 차이

| 항목 | diff-gaussian-rasterization | gsplat |
|------|-----------------------------|--------|
| 카메라 입력 | OpenGL projection matrix (`projmatrix`) + `tanfovx/y` | intrinsic `K` `[1,3,3]` + world-to-camera `viewmat` `[1,4,4]` |
| 호출 형태 | `GaussianRasterizer(raster_settings)(**rendervar)` | `rasterization(means, quats, scales, opacities, colors, viewmats, Ks, ...)` |
| opacities | `[N, 1]` | `[N]` |
| 출력 축 순서 | `[C, H, W]` (channel-first) | `[..., H, W, C]` (channel-last) |
| silhouette | color 트릭으로 직접 렌더 | `render_alphas` 또는 color 트릭 |
| densification | `means2D.grad` (NDC 좌표) | `info['means2d'].grad` (**픽셀 좌표**) |
| quaternion 규약 | wxyz (scalar-first) | wxyz (scalar-first) — **호환** |
| 라이선스 | INRIA (제한적) | Apache-2.0 |

gsplat은 `quats`를 내부에서 정규화하고 wxyz 규약을 사용하므로, SplaTAM의
`F.normalize(unnorm_rotations)` (wxyz)와 그대로 호환된다.

## 4. depth + silhouette 트릭 보존

SplaTAM은 깊이/실루엣을 별도 채널로 렌더링하기 위해, color 채널에
`[depth_z, 1.0, depth_z²]`를 실어 alpha-compositing 시킨다 (`get_depth_and_silhouette`).

- 채널 0 = alpha-weighted depth
- 채널 1 = accumulated alpha = **silhouette**
- 채널 2 = depth² → `uncertainty = E[d²] − E[d]²` 계산용

이 트릭은 "임의 채널 color를 alpha-compositing 한다"는 일반 성질에만 의존하므로
gsplat에서도 동일하게 동작한다. `sh_degree=None`으로 호출하면 gsplat은 color를
임의 채널 수의 precomputed 값으로 취급하여 채널별로 합성한다.

→ **diff-gaussian 없이 gsplat만으로 깊이/실루엣/uncertainty가 모두 재현된다.**

## 5. 파일별 상세 변경

### 5.1 `utils/recon_helpers.py` (핵심)

- `GaussianRasterizationSettings` import 제거.
- `setup_camera(w, h, k, w2c, near, far, bg=(0,0,0))`:
  - OpenGL projection matrix 계산을 제거하고, intrinsic `K`와 `viewmat`을 그대로 담는
    경량 `GSCamera` 객체를 반환.
  - `bg` 인자 추가 (viz의 white background 카메라 재현용).
- **신규 `render_gaussians(cam, means, quats, scales, opacities, colors)`**:
  - `gsplat.rasterization(..., sh_degree=None, render_mode="RGB+ED", packed=False)` 호출.
  - 반환: `(color[C,H,W], radii[N], depth[1,H,W], info)`
  - gsplat의 channel-last 출력을 `permute(2,0,1)`로 channel-first로 변환.
  - `info['radii']` `[1,N,2]` → `[N]` (axis별 max).
  - `info['width']`, `info['height']`를 채워 densification 단계에 전달.
  - `info['means2d']`에 `requires_grad`가 있을 때만 `retain_grad()` 호출
    (eval/viz의 `torch.no_grad()` 경로에서 에러 방지).

### 5.2 `utils/slam_helpers.py`, `utils/gs_helpers.py`

- diff-gaussian import 제거 (`gs_helpers.py`).
- 6개 rendervar 빌더(`params2rendervar`, `transformed_params2rendervar`,
  `params2silhouette`, `transformed_params2silhouette`, `params2depthplussilhouette`,
  `transformed_params2depthplussilhouette`)의 키를 gsplat 규약으로 변경하고
  `means2D` 더미 제거, `opacities`에 `.squeeze(-1)` 적용.
- `gs_helpers.py`의 렌더 호출부를 `render_gaussians(...)`로 교체.

### 5.3 `scripts/splatam.py`

- diff-gaussian import 제거, `render_gaussians` import 추가.
- RGB / depth-silhouette 렌더 호출을 `render_gaussians(...)`로 교체.
- densification용 screen-space gradient를 `variables['means2D'] = info['means2d']`로 연결.
- `variables['means2D_dims'] = (info['width'], info['height'])` 추가 (NDC 보정용, §6 참고).
- 기존 `rendervar['means2D'].retain_grad()` 라인 제거 (헬퍼 내부에서 처리).

### 5.4 `utils/eval_helpers.py`, `scripts/gaussian_splatting.py`, `scripts/post_splatam_opt.py`

- diff-gaussian import 제거, `render_gaussians` import 추가.
- 모든 렌더 호출부 교체.
- densification이 있는 `get_loss` 들에는 `means2D`/`means2D_dims` 연결 추가.

### 5.5 `scripts/iphone_demo.py`

- `Renderer` import만 있고 실제 사용처가 없어 import만 제거.

### 5.6 `viz_scripts/online_recon.py`, `viz_scripts/final_recon.py`

- `Renderer`, `Camera` import 제거.
- 인라인 rendervar 딕셔너리를 gsplat 키로 변경.
- `white_bg_cam`을 `Camera(...)` 대신 `setup_camera(..., bg=(1.0,1.0,1.0))`로 생성.
- 렌더 호출부 교체.

### 5.7 `utils/slam_external.py`, `utils/gs_external.py`

- `accumulate_mean2d_gradient`를 gsplat의 `[1,N,2]` 형태 처리 + 픽셀→NDC 환산으로 수정 (§6).

## 6. densification gradient 좌표계 보정 (중요)

가장 미묘하고 중요한 부분이다.

- diff-gaussian의 `means2D.grad`는 **NDC([-1,1]) 좌표계**의 gradient였다.
- gsplat의 `info['means2d'].grad`는 **픽셀 좌표계**의 gradient다.
  (실측: 64×48 이미지에서 means2d 값이 x∈[0,64], y∈[0,48] 범위)

모든 SplaTAM config는 `densify_dict['grad_thresh'] = 0.0002` (INRIA 3DGS의 NDC 기준값)를
사용한다. 좌표계가 다르면 누적 gradient 크기가 약 `width/2`배(예: 640px → 320배) 커져서
이 임계값이 무의미해진다.

이를 위해 누적 단계에서 픽셀 gradient를 NDC로 환산한다:

```python
# dL/d(ndc_x) = dL/d(pixel_x) * d(pixel_x)/d(ndc_x) = dL/d(pixel_x) * (W/2)
grad[:, 0] *= W / 2.0
grad[:, 1] *= H / 2.0
```

이렇게 하면 `grad_thresh=0.0002`가 **해상도와 무관하게** 기존과 동일한 의미를 갖는다.
`means2D_dims`(=`(width, height)`)는 `render_gaussians`가 `info`에 채워주고,
각 `get_loss`에서 `variables['means2D_dims']`로 전달한다.

> 검증: 640×480 이미지에서 NDC 환산 후 평균 grad ≈ 0.0011, 최대 ≈ 0.0026 으로
> `0.0002` 임계값과 같은 스케일임을 확인 (환산 없으면 ~320배 큼).

## 7. 검증

`.venv` (torch 2.12+cu130, gsplat 1.5.3) 환경에서 더미 데이터로 스모크 테스트 수행:

- RGB 렌더 출력 `[3,H,W]`, depth `[1,H,W]`, radii `[N]` 형태 확인.
- depth+silhouette 트릭: 채널 0=depth, 1=silhouette(누적 alpha), 2=depth², uncertainty 유한값 확인.
- `slam_helpers`의 rendervar 빌더 → `render_gaussians` 경로 동작 확인 (isotropic `[N,1]` /
  anisotropic `[N,3]` scale 모두).
- backward 후 `info['means2d'].grad` `[1,N,2]` 정상 생성, densification 누적 동작 확인.
- `torch.no_grad()` 경로(eval/viz) 정상 동작 확인.

> 주의: 실제 데이터셋 시퀀스로 한 번 돌려 품질/궤적 정확도를 확인하는 것을 권장한다.
> 좌표계 보정은 했지만 두 래스터라이저의 내부 구현 차이로 미세한 수치 차이는 있을 수 있다.

## 8. 의존성 / 설치 변경

`requirements.txt`, `environment.yml`, `venv_requirements.txt`에서

```
git+https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git@cb65e4b...
```

를 다음으로 교체:

```
gsplat==1.5.3
```

로컬 클론 디렉토리 `diff-gaussian-rasterization-w-depth.git/`는 제거되었으며,
venv에도 `diff_gaussian_rasterization` 패키지가 설치되어 있지 않음을 확인했다.

## 9. 부수적으로 함께 고친 것 (numpy 2.x 비호환)

gsplat 교체와는 **무관한** SplaTAM 자체 버그지만, 새 환경(numpy 2.x)에서 실제 시퀀스를
돌려 검증하는 과정에서 드러나 함께 수정했다.

- `utils/eval_helpers.py`의 `align()`이 ATE 궤적 정합에 쓰는 `np.linalg.linalg.svd`는
  **numpy 2.x에서 제거된 내부 별칭**이라 `AttributeError`를 일으킨다.
- 이 호출은 `try/except`로 감싸져 있어 SLAM 자체는 계속 돌지만, 매 평가에서
  `Failed to evaluate trajectory with alignment.`만 출력되고 ATE 지표가 안 나온다.
- 한 줄 수정으로 해결:

```python
# utils/eval_helpers.py  (align 함수 내)
- U, d, Vh = np.linalg.linalg.svd(W.transpose())
+ U, d, Vh = np.linalg.svd(W.transpose())
```

수정 후 ATE 평가가 정상 동작한다 (검증 실행에서 `Final Average ATE RMSE: 0.04 cm`).

## 10. 실제 데이터셋 검증 결과

Replica `room0`(앞 50프레임)을 RTX 5090에서 실행하여 마이그레이션이 전 파이프라인에서
정상 동작함을 확인했다. (실행 방법은 `doc/build.md`의 SplaTAM 섹션 참고.)

| 지표 | 값 |
|------|-----|
| Average PSNR | 40.70 dB |
| Depth RMSE / L1 | 0.19 cm |
| MS-SSIM | 0.996 |
| LPIPS | 0.025 |
| ATE RMSE | 0.04 cm |
| 속도 | tracking 0.56 s/frame, mapping 0.77 s/frame |

→ RGB 렌더링, depth+silhouette 트릭, densification(NDC 보정), 카메라 tracking, 평가까지
모두 gsplat 위에서 정상 동작.

## 11. 정리

- 코드·디렉토리·의존성·설치물에서 diff-gaussian 관련 흔적을 모두 제거.
- gsplat 네이티브 API로 전환하여 라이선스 문제(인터페이스 복제 포함)를 깨끗이 해소.
- SplaTAM 고유 로직(depth+silhouette 트릭, 카메라 수학, densification 임계값)은 의미를 보존.
- 실제 Replica 시퀀스로 정상 동작을 검증 (PSNR 40.70 / ATE 0.04 cm).
