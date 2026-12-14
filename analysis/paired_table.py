from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AUX = HERE / 'aux'
RESULTS = HERE.parent / 'fieldnet'


def measure(code, maps, pairs):
    material = 'ti64' if code.startswith('I') else 'in718'
    names = [material] + [f'{material}_{i}' for i in range(1, 5)]
    key = code[0] + '_' + code[1].upper()
    survey = pd.concat([pd.read_csv(AUX / f'survey_{name}_8.csv') for name in names])
    survey = survey[(survey.mark + survey.axis == code) & (survey.width == 1)].set_index('name').loc[names]
    assert len(survey) == 5 and set(survey.aux) == {'FieldNet'}
    ref = 1000 * survey.ref.mean()
    sd = 1000 * np.linalg.norm(survey[['sd_direct', 'sd_cf']], axis=0) / 5
    prob = pd.read_csv(AUX / f'paired_{material}.csv')
    prob = prob[prob.mark + prob.axis == code]
    assert len(prob) == 160 and (prob.groupby('rep').window.nunique() == 5).all()
    pooled = prob.groupby('rep')[['ref', 'direct', 'corrected', 'var']].mean()
    np.testing.assert_allclose(pooled.ref * 1000, ref)
    pair = pairs[pairs.code == code].sort_values('rep')
    np.testing.assert_array_equal(pair.rep, pooled.index)
    np.testing.assert_allclose(pair.ref, ref)
    np.testing.assert_allclose(pair.direct, pooled.direct * 1000, atol=1e-8)
    draws = np.stack([np.load(AUX / f'draw_{name}_8.npz')[code] for name in names])
    assert draws.shape == (5, 512, 3)
    avg = 1000 * draws[:, :, :2].mean(axis=0)
    np.testing.assert_allclose(avg[:32], 1000 * pooled[['direct','corrected']].to_numpy(), atol=1e-8)
    np.testing.assert_allclose(draws[:, :32, 2].mean(axis=0), pooled['var'], atol=1e-12)
    est = pooled.corrected.iloc[0] * 1000
    half = 1.96 * 1000 * np.sqrt(max(0, pooled['var'].iloc[0]) / 5)
    signs = np.sum(avg * ref > 0, axis=0)
    def rmse(x):
        return np.sqrt(np.mean(np.square(x - ref)))
    mr = []
    for method in ['FieldNet','FieldNet constrained']:
        subset = maps[(maps.method == method) & maps.name.isin(names)]
        values = subset.pivot(index='rep', columns='name', values=key)[names]
        assert values.shape == (3, 5) and values.notna().all().all()
        np.testing.assert_allclose(subset.groupby('rep')['ref_' + key].mean(), ref)
        if method == 'FieldNet':
            np.testing.assert_allclose(values, 1000 * prob.pivot(index='rep',columns='window',values='map')[names].iloc[:3])
            masks = subset.pivot(index='rep', columns='name', values='mask_sha256')
        else:
            assert masks.equals(subset.pivot(index='rep', columns='name', values='mask_sha256'))
        mr.append(rmse(values.mean(axis=1)))
        print(code, method, values.mean(axis=1).round(6).tolist(), 'wrong sign by window', (values * survey.ref < 0).sum().tolist())
    print(code, 'first assisted ± approx 95% margin, endpoints', est, half, est - half, est + half, 'correct signs', signs)
    return [code, ref, *mr, rmse(1000*pooled.direct), rmse(1000*pooled.corrected), rmse(pair.pair), *sd, est, half, *signs]


if __name__ == '__main__':
    maps = pd.read_csv(RESULTS / 'all_windows.csv')
    pairs = pd.read_csv(HERE / 'count32.csv')
    columns = 'code ref map constrained direct assisted ipw sd_direct sd_assisted first half95 n_direct n_assisted'.split()
    table = pd.DataFrame([measure(c, maps, pairs) for c in ('Hd', 'Sd', 'Im', 'Ia', 'Id')],
                         columns=columns).set_index('code')
    table.to_csv(HERE / 'table_results.csv')
    main = table.loc[['Hd', 'Sd', 'Im', 'Ia'], 'ref':'sd_assisted']
    main.to_csv(HERE / 'table1.csv', float_format='%.3f')
    print(main.to_string(float_format='%.3f'))
