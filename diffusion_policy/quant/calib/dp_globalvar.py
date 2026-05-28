"""
To collect input data for naive quantization's calibration data.

* 기존 함수(appendInput/getInputList/resetInput)는 그대로 유지 — quant_dataset 등
  다른 코드 호환 보존.
* 추가: 모델 forward 직전에 (sample, timestep, cond) 를 자동 캡처하는 표준
  PyTorch forward_pre_hook 헬퍼. production DP 파이프라인(워커/정책 파일) 미접촉,
  런타임에 모델 인스턴스에만 등록된다.

지원 모델 (두 forward 시그니처 모두 안전 처리):
  - ConditionalUnet1D.forward(sample, timestep, local_cond=None, global_cond=None, **kw)
      → 정책 호출: model(traj, t, local_cond=..., global_cond=...)  (kwargs)
  - TransformerForDiffusion.forward(sample, timestep, cond, **kw)
      → 정책 호출: model(traj, t, cond)                              (positional)
"""

# collect input data for calibration data
global diffusion_input_list
diffusion_input_list = []

# 수집 한도 (집계만, 강제 종료는 호출 측 책임)
_max_samples = None


def appendInput(value):
    diffusion_input_list.append(value)


def getInputList():
    return diffusion_input_list


def resetInput():
    diffusion_input_list.clear()


# ---------------------------------------------------------------------------
# Calibration hook (added; original three funcs above untouched)
# ---------------------------------------------------------------------------

def set_max_samples(n):
    """수집 한도 설정. None = 무제한."""
    global _max_samples
    _max_samples = None if n is None else int(n)


def is_full():
    """한도 도달 여부. 호출 측이 정상 종료(shutdown)에 활용."""
    return _max_samples is not None and len(diffusion_input_list) >= _max_samples


def _cpu_copy(x):
    """텐서면 detach→cpu 사본, 아니면 원형(int/None 등) 그대로."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        return x.detach().to("cpu")
    return x


def _pre_hook(module, args, kwargs):
    """forward_pre_hook(with_kwargs=True): (sample, timestep, cond) 캡처.

    cond 추출 우선순위 (UNet kwargs / DiT positional 둘 다 안전):
      1) kwargs['global_cond']         — UNet 표준 호출 (image_policy 244-245)
      2) kwargs['cond']                — DiT kwargs 호출 (드묾)
      3) args[3] if len(args)>=4       — UNet positional (sample,t,local_cond,global_cond)
      4) args[2] if len(args)>=3       — DiT positional (sample,t,cond)
      5) None                          — cond 없음 (UNet local_cond-only 등)
    """
    if is_full():
        return  # 한도 도달 — 더 안 채움
    s = args[0] if len(args) > 0 else kwargs.get("sample")
    t = args[1] if len(args) > 1 else kwargs.get("timestep")
    if "global_cond" in kwargs:
        c = kwargs["global_cond"]
    elif "cond" in kwargs:
        c = kwargs["cond"]
    elif len(args) >= 4:
        c = args[3]
    elif len(args) >= 3:
        c = args[2]
    else:
        c = None
    appendInput((_cpu_copy(s), _cpu_copy(t), _cpu_copy(c)))


def register_calib_hook(model):
    """torch.nn.Module 에 forward_pre_hook 등록. 모델 파일 미접촉.
    반환값(handle)은 호출 측이 hold 했다가 remove() 가능 (필요 시)."""
    return model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
