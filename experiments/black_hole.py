"""Forward appearance model, query search and grouped evaluation."""
import numpy as np
import torch
import cv2
from torch import nn
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
WIDTH, HEIGHT = 40, 25
SEED = 20261115
def image_channels(path):
    image = cv2.imread(str(path))
    if image is None or image.shape != (1600, 2560, 3):
        raise ValueError(f'Invalid forward-only input {path}')
    image = cv2.resize(image, (640, 400), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    tone = np.log1p(20 * gray) / np.log(21)
    # Pool diffuse structure and point-source contrast separately at matching scales.
    star = np.clip(gray - cv2.GaussianBlur(gray, (0, 0), 2), 0, .14)
    density = cv2.resize(star, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    hue = (image[:, :, 0].astype(np.float32) - image[:, :, 2]) / 255
    rgb = np.stack((cv2.resize(tone, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA),
                    9 * density, cv2.resize(hue, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)))

    # The sky comparison excludes an extended bright disk, its immediate halo,
    # the image periphery and the BH shadow. It reduces larger-scale gradients.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray > .27))
    ids = np.flatnonzero((stats[:, 4] > 180) & (np.arange(count) > 0))
    disk = cv2.dilate(np.uint8(np.isin(labels, ids)), np.ones((59, 59), np.uint8))
    yy, xx = np.indices(gray.shape)
    radius = np.hypot(xx - 319.5, yy - 199.5)
    valid = (disk == 0) & (radius > 43) & (radius < 182)
    pooled = cv2.resize(valid.astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    contrast = np.clip(tone - cv2.GaussianBlur(tone, (0, 0), 24), -.22, .22)
    sky = np.stack([cv2.resize(channel * valid, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                    / np.maximum(.035, pooled) for channel in (contrast, 9 * star)])

    # Center-only silhouette/inner-ring cue. The forward capture protocol centers the BH.
    center = tone[177:223, 297:343]
    ds = cv2.resize(center, (12, 12), interpolation=cv2.INTER_AREA)
    center = (ds - ds.mean()) / max(.035, float(ds.std()))
    return rgb, sky, np.broadcast_to(pooled >= .95, sky.shape).copy(), center


class AppearanceField(nn.Module):
    """A separable neural field F(position, pixel) on a sampled pixel grid."""

    def __init__(self, channels):
        super().__init__()
        self.decoder = nn.Sequential(nn.Linear(9, 80), nn.SiLU(), nn.Linear(80, 80), nn.SiLU(),
                                     nn.Linear(80, channels * WIDTH * HEIGHT))

    def forward(self, p):
        phase = 1.25 * p
        return self.decoder(torch.cat((p, phase.sin(), phase.cos()), dim=-1))


def candidate_locations(xyz):
    distances = cdist(xyz, xyz)
    np.fill_diagonal(distances, np.inf)
    pairs = sorted({tuple(sorted((i, j))) for i in range(len(xyz))
                    for j in np.argsort(distances[i])[:3]})
    ia, ib = np.array(pairs).T
    t = np.linspace(.05, .95, 19)
    weights = np.zeros((len(pairs), len(t), len(xyz)))
    ii, jj = np.indices(weights.shape[:2])
    weights[ii, jj, ia[ii]] = 1 - t[jj]
    weights[ii, jj, ib[ii]] = t[jj]
    weights = np.vstack((np.eye(len(xyz)), weights.reshape(-1, len(xyz))))
    return weights @ xyz, weights


def fit_field(xyz, descriptors, valid, n_steps, device):
    torch.manual_seed(SEED)
    model = AppearanceField(descriptors.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    y = torch.as_tensor(descriptors.reshape(len(xyz), -1), device=device)
    mask = torch.as_tensor(valid.reshape(len(xyz), -1), device=device)
    positions = torch.as_tensor(xyz, device=device, dtype=torch.float32)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_steps, eta_min=.0002)
    for _ in range(n_steps):
        pred = model(positions)
        loss = (((pred - y).square() * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    return model.eval()


def ranking(pred, observed, valid):
    diff = np.where(valid, (pred - observed)**2, 0)
    flat_valid = valid.reshape(len(pred), -1)
    support = flat_valid.sum(1)
    score = diff.reshape(len(pred), -1).sum(1) / np.maximum(1, support)
    score[support < max(1, .70*support.max())] = np.inf
    return np.argmin(score)


def normalize_channels(target, valid, train):
    """Scale each image channel using only pixels from the training split."""
    axes = (0, 2, 3)
    count = np.maximum(1, valid[train].sum(axis=axes, keepdims=True))
    avg = (target[train] * valid[train]).sum(axis=axes, keepdims=True) / count
    variance = (((target[train]-avg)**2)*valid[train]).sum(axis=axes, keepdims=True) / count
    spread = np.maximum(.012, variance**.5)
    return ((target-avg) / spread).astype(np.float32), avg, spread


def evaluate(features, ids, xyz, sessions, steps, device):
    full, sky, mask, center = (features[name] for name in ('full','sky','mask','center'))
    index = np.arange(len(ids))
    predictions = []
    splits = {}
    # Nearby repeat shots belong to the same interleaved fold. When entire
    # sessions are held out, purge repeat shots from the remaining sessions.
    separation = cdist(xyz, xyz)
    _, repeat_group = connected_components(separation <= 20, directed=False)
    modes = {'full_frame': (full, np.ones_like(full, dtype=bool)), 'masked_sky': (sky, mask)}
    for protocol, membership in [('interleaved', repeat_group % 5), ('session_holdout', sessions)]:
        for fold in np.unique(membership):
            test = index[membership == fold]
            train = index[(membership != fold) & (separation[:,test].min(1) > 20)]
            key = f'{protocol}_{fold}'
            splits[key] = dict(train=ids[train].tolist(), test=ids[test].tolist())
            assert not set(ids[train]) & set(ids[test])
            scale = np.max(np.std(xyz[train], axis=0))
            origin = xyz[train].mean(0)
            candidates, weights = candidate_locations(xyz[train])
            splits[key]['search_floor_km'] = {int(ids[i]):float(cdist(xyz[[i]],candidates).min()) for i in test}
            norm_train, norm_candidates = [(v - origin) / scale for v in (xyz[train], candidates)]
            results = {i: {'train_mean': origin,
                           'center_only_nearest': xyz[train[np.argmin(np.mean((center[train]-center[i])**2,axis=(1,2)))]]}
                       for i in test}
            for name, (target, valid) in modes.items():
                features, _, _ = normalize_channels(target, valid, train)
                model = fit_field(norm_train, features[train], valid[train], steps, device)
                with torch.inference_mode():
                    pred_field = model(torch.as_tensor(norm_candidates, dtype=torch.float32,device=device))
                    pred_field = pred_field.cpu().numpy().reshape(-1,*target.shape[1:])
                shape = (-1, *target.shape[1:])
                weight_support = (weights @ valid[train].reshape(len(train), -1)).reshape(shape)
                pred_interp = (weights @ (features[train]*valid[train]).reshape(len(train), -1)).reshape(shape)
                pred_interp /= np.maximum(weight_support, .01)
                for i in test:
                    # Use the same supported pixels for both renderers at each position.
                    supported = (weight_support >= .999) & valid[i]
                    idx = ranking(pred_field, features[i], supported)
                    results[i][f'{name}_neural'] = candidates[idx]
                    idx = ranking(pred_interp, features[i], supported)
                    results[i][f'{name}_linear'] = candidates[idx]
                    idx = ranking(features[train], features[i], valid[train] & valid[i])
                    results[i][f'{name}_nearest'] = xyz[train[idx]]
            for i, estimates in results.items():
                for method, guess in estimates.items():
                    truth = xyz[i]
                    distance = np.linalg.norm(guess-truth)
                    radial_error = abs(np.linalg.norm(guess)-np.linalg.norm(truth))
                    cosine = np.dot(guess,truth) / (np.linalg.norm(guess)*np.linalg.norm(truth))
                    predictions.append(dict(protocol=protocol, fold=key, group=int(ids[i]),
                                            session=sessions[i], method=method,
                                            x_km=guess[0], y_km=guess[1], z_km=guess[2],
                                            reference_x_km=truth[0], reference_y_km=truth[1],reference_z_km=truth[2],
                                            xyz_error_km=distance, radial_error_km=radial_error,
                                            bearing_error_deg=np.degrees(np.arccos(np.clip(cosine,-1,1)))))
            print(key, 'test groups', ids[test].tolist(), flush=True)
    return predictions, splits
