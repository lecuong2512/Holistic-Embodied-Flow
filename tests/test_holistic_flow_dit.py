import torch
from hef.models.holistic_flow_dit import (
    HolisticFlowDiT,
    HolisticFlowTwoStepOnnxWrapper,
    sample_rectified_flow_ode,
)
from hef.models.rvq_mlp_baseline import RVQMlpBaseline


def test_coupled_vs_decoupled_ablation_modes_and_2step_sampling():
    B = 2
    x_past = torch.randn(B, 16, 381)
    aud = torch.randn(B, 32, 32)
    sem = torch.randn(B, 32, 32)
    intent = torch.tensor([5, 11], dtype=torch.long)
    z0 = torch.randn(B, 32, 381)

    m_coupled = HolisticFlowDiT(d_model=128, depth=2, n_heads=4, coupled=True).eval()
    m_disjoint = HolisticFlowDiT(d_model=128, depth=2, n_heads=4, coupled=False).eval()

    out_c = sample_rectified_flow_ode(m_coupled, x_past, aud, sem, intent, steps=2, z_init=z0)
    out_d = sample_rectified_flow_ode(m_disjoint, x_past, aud, sem, intent, steps=2, z_init=z0)

    wrapper = HolisticFlowTwoStepOnnxWrapper(m_coupled).eval()
    out_wrap = wrapper(z0, x_past, aud, sem, intent)

    assert out_c.shape == (B, 32, 381)
    assert out_d.shape == (B, 32, 381)
    assert torch.allclose(out_c, out_wrap, atol=1e-5)

    # Parameter budgets between coupled (A0) and disjoint (A1) stay within comparable order
    p_c = sum(p.numel() for p in m_coupled.parameters())
    p_d = sum(p.numel() for p in m_disjoint.parameters())
    assert 0.75 < (p_d / p_c) < 1.35


def test_rvq_mlp_baseline_a3_forward_and_grad():
    B = 2
    x_past = torch.randn(B, 16, 381)
    aud = torch.randn(B, 32, 32)
    sem = torch.randn(B, 32, 32)
    intent = torch.tensor([1, 7], dtype=torch.long)
    m = RVQMlpBaseline(hidden_dim=128, code_dim=64, num_quantizers=3)
    pred, vq_loss = m(x_past, aud, sem, intent)
    assert pred.shape == (B, 32, 381)
    (pred.mean() + vq_loss).backward()
    assert any(p.grad is not None for p in m.parameters())
