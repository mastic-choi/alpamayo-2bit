import torch

from a2b import shift
from a2b.quant import dequantize, quantize


def test_correct_removes_the_constant_part_of_the_quantization_error():
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 64, bias=False)
    x = torch.randn(4000, 256) * 0.3 + torch.randn(256)  # inputs with a mean, like hidden states
    want_y = lin(x).detach()
    m = shift.Mean()
    m.add(torch.cat([x, torch.full((1, 256), 1e4)]))  # the huge token must not count
    means = {"l": m.total / m.n}
    torch.testing.assert_close(means["l"], x.mean(0), atol=1e-4, rtol=1e-3)
    want = shift.outputs({"l": lin}, means)
    lin.weight.data = dequantize(*quantize(lin.weight.data, 2, 32), 32, torch.float32)
    before = (lin(x) - want_y).mean(0).abs().mean()
    assert shift.correct({"l": lin}, means, want) > 0
    after = (lin(x) - want_y).mean(0).abs().mean()
    assert after < 0.01 * before


def test_quantlinear_student_gets_the_shift_and_the_teacher_does_not():
    from a2b.quant import QuantLinear

    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 64, bias=False)
    x = torch.randn(4000, 256) * 0.3 + torch.randn(256)
    means = {"l": x.mean(0)}
    want = shift.outputs({"l": lin}, means)
    q = QuantLinear.from_linear(lin, 2, 32, lora_r=4, lora_alpha=4, teacher=True)
    q.mode = "teacher"
    teacher = q(x)
    q.mode = "student"
    before = (q(x) - lin(x)).mean(0).abs().mean()
    shift.correct({"l": q}, means, want)
    assert (q(x) - lin(x)).mean(0).abs().mean() < 0.01 * before
    q.mode = "teacher"
    assert torch.equal(q(x), teacher)
