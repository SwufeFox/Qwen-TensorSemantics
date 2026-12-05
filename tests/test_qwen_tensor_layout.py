from datetime import date, timedelta

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from scripts.qwen_tensor_layout import decode_text_layout, layout_embeddings, render_layout


@pytest.mark.parametrize('style', ['grid', 'keyed', 'verbose'])
def test_raw_text_roundtrip_and_soft_substitution_at_every_coordinate(style):
    nr, nc = 13, 7
    dates = tuple(date(2022, 1, 2)+timedelta(days=2*i) for i in range(nr))
    assets = ('Games','Coal','Books','Food','Autos','Steel','Smoke')
    raw = np.arange(-45, 46, dtype=np.float64).reshape(nr,nc) / 100
    raw[0,2], raw[12,6] = np.nan, -1.23
    enc = lambda s: list(s.encode())
    a = render_layout(dates,assets,raw,enc,'',style,soft=False)
    b = render_layout(dates,assets,raw,enc,'',style,soft=True)
    recovered_dates, recovered_assets, recovered = decode_text_layout(bytes(a.ids).decode(), style)
    assert (recovered_dates, recovered_assets) == (dates, assets)
    np.testing.assert_equal(recovered,raw)
    assert a.cells == b.cells and sorted(a.cells) == list(range(raw.size))
    assert all(a.ids[p]==b.ids[q]==ord('|') for p,q in zip(a.boundaries,b.boundaries,strict=True))

    class RawPair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, values, observed):
            return torch.stack((torch.nan_to_num(values)*self.scale, observed.float()),dim=1)[:,:,None]

    embedding=torch.nn.Embedding(256,1).requires_grad_(False)
    adapter=RawPair()
    output=layout_embeddings(b,raw,embedding,adapter)
    pos=torch.tensor(b.slots)
    seen=output[pos+1,0].detach().numpy().astype(bool)
    flat=raw.ravel()[b.cells]
    np.testing.assert_equal(seen,np.isfinite(flat))
    np.testing.assert_allclose(output[pos,0].detach().numpy()[seen],flat[seen],rtol=1e-6)
    output[pos,0].sum().backward()
    assert adapter.scale.grad.item()==pytest.approx(np.nansum(raw),abs=1e-5)


def test_source_precision_is_not_silently_rounded():
    with pytest.raises(ValueError, match='hundredths'):
        render_layout([date(2025,1,1)],['Books'],np.array([[.173]]),lambda s:list(s.encode()),'','grid',soft=False)
