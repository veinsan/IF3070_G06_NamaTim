"""Notebook sections for the regression market and classification domain experiments."""
import ast

from nbtools import SRC, code, inline, md


def definitions(module, names):
    """Embed selected top-level functions and constants without project imports."""
    source = (SRC / (module + ".py")).read_text(encoding="utf-8")
    blocks = []
    for node in ast.parse(source).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            blocks.append(ast.get_source_segment(source, node))
    return "\n\n".join(blocks)


def classification_followup():
    return [
        md("""# 12. Domain similarity experiments <a name="12"></a>

The classification metric is ROC-AUC. The public benchmark discussed here was 0.99277. Train labels are used for local validation. Public scores below are the scores the team reported after submission.

The metadata pattern below was discovered in training data. Similar records may share a profile; these CSVs do not identify the underlying website."""),
        code("""def domain_cluster(frame):
    return (frame.durasi_registrasi_domain.eq(25) & frame.usia_domain.between(3700, 4300)
            & frame.lalu_lintas_web.between(5200000, 6100000))

def link_anomaly(frame):
    return frame.jumlah_hyperlink.eq(0) & (frame.rasio_hyperlink_internal + frame.rasio_hyperlink_eksternal).gt(.1)

for label, select in [('Registration duration = 25', lambda f: f.durasi_registrasi_domain.eq(25)),
                      ('Narrow domain profile', domain_cluster), ('Zero links with nonzero ratios', link_anomaly)]:
    mask = select(train_df)
    print(label, '| train:', int(mask.sum()), '| phishing:', int(train_df.loc[mask, 'target'].sum()),
          '| test:', int(select(test_df).sum()))"""),
        md("""## Validation results

These are recorded mean ROC-AUCs over five stratified folds repeated with three seeds. Reusing these splits for selection makes small gains exploratory. The cached four-block reference scored 0.99286 (production configuration 0.99285, public 0.99139).

| Change | Mean CV AUC |
|---|---:|
| Absolute distance on domain / HTML / both | 0.99280 / 0.99268 / 0.99271 |
| Relative domain / URL path / both | **0.99307** / 0.99252 / 0.99284 |
| Relative domain plus hostname / registration cycle / both | 0.99305 / 0.99292 / 0.99293 |
| Domain weight 60 / 600; bandwidth 3x / 0.4x | 0.99306 / 0.99267 / 0.99298 / 0.99297 |
| Per-feature local similarity / smaller weight / conditioned on Google index | 0.99307 / 0.99309 / 0.99305 |
| NCA weights raised to 0.65 / 1.5, then normalized | 0.99297 / **0.99313** |

Using the tenth-neighbour radius to rescale the four-block decision score also failed to improve its 0.99286 mean. The radius screen used the earlier four-block OOF decisions, while the hostname, cycle, bandwidth, per-feature and exponent comparisons used the relative-domain SVM as their reference.

The relative-domain model and the sharper model each won 12 of 15 paired folds against their respective references. Relative vs sharper mean AUCs by seed were 0.993204 / 0.993252, 0.993046 / 0.993145, and 0.992968 / 0.992988. Public scores were **0.99242** and **0.99243**."""),
        md("""## Reproduce both submissions from the competition CSVs

Each candidate fits one SVM. The shared setup learns the feature scaling and NCA weights on training data. The extra kernel compares log-transformed domain age, registration duration and traffic, using scales 0.035, 0.07 and 0.035 and weight 200. Both records need at least two positive fields. The sharper variant raises the learned feature weights to 1.5 before normalizing them. The two variants have independent SVM fits and predictions."""),
        code("NSUB = 5000\n" + inline("submit_cls_domain", ["domain_profile", "domain_svm_kernel", "prepare_domain_svm", "predict_domain_svm"])),
        code("""with threadpool_limits(limits=2):
    domain_y = train_df.target.to_numpy()
    prepared_domain = prepare_domain_svm(train_df.drop(columns='target'), domain_y, test_df)
    for power, filename in [(1., 'submission_domain_relative' if CFG.ON_KAGGLE else 'submission'),
                            (1.5, 'submission_domain_sharp')]:
        prob = predict_domain_svm(prepared_domain, domain_y, metric_power=power)
        csv_path, digest = write(filename, 'cls', prob, test_df, sample_df)
        exported = pd.read_csv(csv_path, dtype={'id': str})
        validate(exported, sample_df, 'cls')
        assert exported.id.equals(sample_df.id)
        print(csv_path.name, len(exported), digest)
if CFG.ON_KAGGLE:
    (CFG.SUB_DIR / 'submission.csv').write_bytes(csv_path.read_bytes())"""),
        md("""## Replay the validation experiments locally

The export above needs only the three competition CSVs. For the full 15-fold comparisons, enable the switch below in the project checkout with the original fold cache in `data/cache_r5` and the saved OOF archive in `output/eda`. The radius screen uses the same fold-specific NCA distances."""),
        code("RUN_DOMAIN_AUDITS = False\n" + definitions("audit_cls_similarity", ["scaled_columns", "audit"])
             .replace("def audit(", "def audit_similarity(")
             .replace('pd.read_csv(DATA["cls"] / "train.csv", dtype={"id": str})', "train_df")
             .replace('ROOT / "output/eda', 'CFG.ROOT / "output/eda')),
        code(definitions("audit_cls_domain_pairs", ["VARIANTS", "PROFILES", "LOCAL", "METRICS", "profile_adjust",
                                                   "extra_kernel", "local_kernel", "audit"])
             .replace("def audit(", "def audit_domain_variants(")
             .replace('train,y,_,_ = read("cls")', "train, y = train_df.drop(columns='target'), train_df.target.to_numpy()")
             .replace('ROOT / "output/eda', 'CFG.ROOT / "output/eda')
             .replace("=kernel(", "=domain_svm_kernel(")),
        code("""def load_fold(task, key, fold):
    path = CFG.ROOT / 'data' / 'cache_r5' / f'{task}_{key}_{fold}.npz'
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}

if RUN_DOMAIN_AUDITS:
    with threadpool_limits(limits=2):
        audit_similarity()
        audit_similarity(use_relative_scales=True)
        for options in [{}, {'profiles': True}, {'local': True}, {'metrics': True}]:
            audit_domain_variants(**options)"""),
        code("""if RUN_DOMAIN_AUDITS:
    from scipy.spatial.distance import cdist
    with np.load(CFG.ROOT / 'output/eda/oof_r5_cls.npz', allow_pickle=True) as archive:
        assert np.array_equal(archive['id'], train_df.id) and np.array_equal(archive['y'], domain_y)
        modes = [(0,0),(-.5,0),(-1,0),(0,.3),(0,-.3),(-.5,.3),(-.5,-.3),(.25,0),(.5,0),(1,0),(.5,-.15)]
        scores = []
        for fold, (_, valid) in enumerate(make_splits('cls', train_df, domain_y)):
            cache = load_fold('cls', 'z', fold)
            raw = cache['kinds'] == 'raw'
            scale = np.sqrt(archive['theta'][fold].astype(float))
            distances = cdist(cache['Xva'][:,raw]*scale, cache['Xtr'][:,raw]*scale, 'sqeuclidean')
            radius = np.sqrt(np.partition(distances, 9, axis=1)[:,9]).clip(.25, 4)
            base = archive['oof'][valid, fold//5]
            scores.append([roc_auc_score(domain_y[valid], base*radius**p + b*np.log(radius)) for p,b in modes])
        display(pd.DataFrame(modes, columns=['radius_power','offset']).assign(mean_auc=np.mean(scores,axis=0)))"""),
    ]


def regression_followup():
    return [
        md("""# 12. Market experiment results <a name="12"></a>

The original target was RMSE 0.30972. Section 10 reproduces the market-weighted submission. The age/potential-aware baseline scored 0.35770 in local validation and 0.35256 public. A market-only neighbour diagnostic first reached 0.33380. The selected formula reached **0.30461 CV** and **0.29583 public**, as recorded in the project. All 15 folds improved. By seed, mean RMSE was 0.30469, 0.30405 and 0.30508.

| Training subgroup | Players | Baseline RMSE | Market-weighted RMSE |
|---|---:|---:|---:|
| Positive market value | 10,951 | 0.34061 | 0.27321 |
| Missing or zero market value | 1,932 | 0.44261 | 0.44284 |

The group counts below are computed directly from the CSV. The RMSE values were measured with out-of-fold predictions. Some settings were selected on these folds. Q-11 in the team constraints records the team's interpretation of this procedure and its use of SciPy for neighbour search."""),
        code("""print(train_df.nilai_pasar.isna().sum(), 'missing;', train_df.nilai_pasar.eq(0).sum(), 'zero market values')
players = train_df[(train_df.usia == 28) & (train_df.potensi == 67) & (train_df.target == 68)]
display(players[players.posisi_utama.isin(['Bek Kiri','Gelandang Kiri'])].groupby('posisi_utama').nilai_pasar.agg(['count','min','max']))"""),
        md("""### Reproduce the regression ablations

The smooth log-price alternative scored 0.34498; using it alongside neighbour likelihoods scored 0.33521. With the broader price bandwidth of 0.08, including the release clause reached 0.32219. The final grouped positions and market bandwidth of 0.04 gave 0.30461. Enable the switch below to rerun all comparisons against the original out-of-fold latent ratings."""),
        code("""def smooth_price(frame, train, valid, candidates, column, width, roles):
    age, potential, y = (frame[k].to_numpy() for k in ['usia', 'potensi', 'target'])
    price = frame[column].to_numpy()
    usable = np.isfinite(price) & (price > 0)

    def design(rows, rating):
        def indicators(values, lo, hi):
            return (np.clip(values, lo, hi)[:, None] == np.arange(lo, hi + 1)).astype(float)
        r = indicators(rating, 48, 88)
        a = indicators(age[rows], 18, 38)
        gap = indicators(potential[rows] - rating, -2, 18)
        level = np.clip(rating - 65, -12, 20)[:, None] / 10
        role = np.select([roles.iloc[rows].eq('Kiper'), roles.iloc[rows].isin(['Bek Tengah','FB','Gelandang Bertahan']),
                          roles.iloc[rows].isin(['Penyerang Tengah','W'])], [1,2,3], default=0)
        return np.column_stack([r, a, gap, a*level, gap*level] +
                               [x*(role[:,None] == k) for k in (1,2,3) for x in (a,r,gap)])

    rows = train[usable[train]]
    X = design(rows, y[rows])
    log_price = np.log(price[rows])
    weight = np.ones(len(rows))
    for _ in range(4):
        fitted = np.linalg.solve((X.T*weight) @ X + np.eye(X.shape[1]), X.T @ (weight*log_price))
        weight = np.minimum(1, .12 / np.maximum(1e-8, abs(log_price-X@fitted)))
    seen = usable[valid]
    out = np.ones(candidates.shape)
    for j in range(candidates.shape[1]):
        error = np.log(price[valid[seen]]) - design(valid[seen], candidates[seen,j]) @ fitted
        out[seen,j] = .02 + .98*np.exp(-.5*(error/width)**2)
    return out"""),
        code("""RUN_MARKET_AUDIT = False
if RUN_MARKET_AUDIT:
    from sklearn.model_selection import KFold
    frame = train_df
    with np.load(CFG.ROOT / 'output/eda/oof_r4_reg.npz', allow_pickle=True) as archive:
        assert np.array_equal(archive['id'], frame.id) and np.array_equal(archive['y'], frame.target)
        latent = archive['oof']
    roles = frame.posisi_utama.fillna('?')
    fine_roles = roles.replace({'Bek Kiri':'FB','Bek Kanan':'FB','Gelandang Kiri':'WM','Gelandang Kanan':'WM',
                                'Penyerang Sayap Kiri':'W','Penyerang Sayap Kanan':'W'})
    fine_position = pd.get_dummies(fine_roles).to_numpy()*1.3
    grouped = pd.get_dummies(roles.replace(PRICE_GROUP)).to_numpy()*2.
    scores = []
    with threadpool_limits(limits=1):
        for seed in range(3):
            for tr, va in KFold(5, shuffle=True, random_state=seed).split(frame):
                f = latent[va,seed,None]
                k = np.round(f) + np.arange(-3,4)
                sigma = np.where(roles.iloc[va].isin(['Kiper','?']), .26, .21)[:,None]
                prior = ndtr((k+.5-f)/sigma) - ndtr((k-.5-f)/sigma)
                pot = frame.potensi.to_numpy()[va,None]
                outside = (k > pot+1) | ((frame.usia.to_numpy()[va,None]>=29) & (k<pot-1))
                prior *= np.where(outside, .06, 1)
                seen = frame.nilai_pasar.gt(0).to_numpy()[va,None]
                market = price_likelihood(frame,fine_position,tr,va,k,'nilai_pasar',.08)
                clause = price_likelihood(frame,fine_position,tr,va,k,'klausul_pelepasan',.18)
                sm = smooth_price(frame,tr,va,k,'nilai_pasar',.095,fine_roles)
                sc = smooth_price(frame,tr,va,k,'klausul_pelepasan',.19,fine_roles)
                gm = price_likelihood(frame,grouped,tr,va,k,'nilai_pasar',.04)
                gc = price_likelihood(frame,grouped,tr,va,k,'klausul_pelepasan',.18)
                factors = [1, market**.7, sm**.8*sc**np.where(seen,.12,.85),
                           sm**.6*market**.35*sc**np.where(seen,.12,.85),
                           market*clause**np.where(seen,.10,.8), market**1.3*clause**np.where(seen,.10,.8),
                           gm, gm**1.8*gc**np.where(seen,.15,.3), gm**2.6*gc**np.where(seen,.15,.3)]
                fold = []
                for factor in factors:
                    w = prior*factor
                    pred = np.clip((w*k).sum(1)/w.sum(1),47,91)
                    fold.append(np.mean((pred-frame.target.to_numpy()[va])**2)**.5)
                scores.append(fold)
    display(pd.Series(np.mean(scores,axis=0),index=['baseline','market only','smooth','smooth + neighbours',
                      'market + clause','larger market weight','grouped market','selected','higher exponent'],name='Mean fold RMSE'))"""),
    ]

def regression_price_tier_cells():
    return [
        md("""### Market valuation with uncertain age and potential

For each candidate rating, estimate the likelihood of the observed market price by considering nine possible age–potential pairs. Each reported value can move by one unit. Fit the log-price relationship using only the training fold, with rating, age, potential gap and position terms. Reweight the nine possibilities according to how well they explain the training price. The release-clause term and latent rating prior are the same as in section 10. The offsets are a modeling assumption.

The configuration was selected on seed 0 and then evaluated on seeds 1 and 2 using the same training dataset. Mean fold RMSE fell from 0.30461 to **0.27448**, improving in all 15 paired folds. The seed means were 0.27519, 0.27421 and 0.27402. Among 10,951 players with a positive market value, pooled OOF RMSE fell from 0.27321 to 0.23268. Among the other 1,932 players it remained 0.44284. The previous submission scored 0.29583 publicly; the new public score is unknown."""),
        code("from scipy.sparse import coo_matrix\nfrom scipy.linalg import solve\n" +
             definitions("reg_price_tiers", ["price_design", "tier_prices"])),
        code(definitions("submit_reg_tiers", ["predict", "export"])
             .replace("def predict(", "def tier_rating_predictions(")
             .replace("pred=predict(", "pred=tier_rating_predictions(")
             .replace("def export(", "def export_price_tiers(")),
        code("""from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1):
    export_price_tiers(train_df.drop(columns='target'), train_df.target.to_numpy(), test_df, sample_df)
if CFG.ON_KAGGLE:
    (CFG.SUB_DIR / 'submission.csv').write_bytes((CFG.SUB_DIR / 'regression_market_tiers.csv').read_bytes())"""),
    ]
