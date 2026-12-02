import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import ttest_1samp
import cartopy.crs as ccrs
import cartopy.feature as cfeaturel
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from model import Conv3DAttention


def indexing(lead_time, real_time, sup_data): 
    rt = real_time[4:-lead_time-1]
    t_data = sup_data[lead_time+4:-1]
    print(t_data.shape)
    #idx = np.where((rt.year <= 2015))[0]
    #idx = np.where((rt.year <= 2015)& (rt.month >= 6) & (rt.month <= 9))[0]
    #idx = np.where(((rt.year <= 2007) | (rt.year > 2015)) & (rt.month >= 6) & (rt.month <= 9))[0]
    idx = np.where(((rt.year <= 1999) | (rt.year > 2007)) & (rt.month >= 6) & (rt.month <= 9))[0]
    t_train = t_data[idx]
    #idx = np.where((rt.year > 2015))[0]
    #idx = np.where((rt.year > 2015) & (rt.month >= 6) & (rt.month <= 9))[0]
    #idx = np.where((rt.year > 2007) & (rt.year <= 2015) & (rt.month >= 6) & (rt.month <= 9))[0]
    idx = np.where((rt.year > 1999) & (rt.year <= 2007) & (rt.month >= 6) & (rt.month <= 9))[0]
    t_test = t_data[idx]
    rt_test = rt[idx]
    print('t_train, t_test =', t_train.shape, t_test.shape)
    return rt, rt_test, t_train, t_test


def preprocess(data, real_time):
    rt = real_time[4:-1]
    ipt = np.stack([data[4-lag:-1-lag] for lag in range(5)], axis=1)
    print(ipt.shape)
    # 訓練データの作成(通年データとする)
    #idx1 = np.where((rt.year <= 2015))[0]
    #idx1 = np.where((rt.year <= 2015) & (rt.month >= 6) & (rt.month <= 9))[0]
    #idx1 = np.where(((rt.year <= 2007) | (rt.year > 2015)) & (rt.month >= 6) & (rt.month <= 9))[0]
    idx1 = np.where(((rt.year <= 1999) | (rt.year > 2007)) & (rt.month >= 6) & (rt.month <= 9))[0]
    ipt_train = ipt[idx1]
    # 検証データの作成
    #idx2 = np.where((rt.year > 2015))[0]
    #idx2 = np.where((rt.year > 2015) & (rt.month >= 6) & (rt.month <= 9))[0]
    #idx2 = np.where((rt.year > 2007) & (rt.year <= 2015) & (rt.month >= 6) & (rt.month <= 9))[0]
    idx2 = np.where((rt.year > 1999) & (rt.year <= 2007) & (rt.month >= 6) & (rt.month <= 9))[0]
    ipt_test = ipt[idx2]
    rt_test = rt[idx2]
    return ipt_train, ipt_test, rt_test


#### region perturbation

def box_mask(lats, lons, lat1, lat2, lon1, lon2):
    lat_min, lat_max = sorted([lat1, lat2])
    lat_mask = (lats >= lat_min) & (lats <= lat_max)

    lons = np.asarray(lons) % 360
    lon1, lon2 = lon1 % 360, lon2 % 360
    if lon1 <= lon2:
        lon_mask = (lons >= lon1) & (lons <= lon2)
    else:
        lon_mask = (lons >= lon1) | (lons <= lon2)

    return lat_mask, lon_mask


def infer_mu_logsigma(model, x_cpu, device, batch_size=64, 
                      box=None, alpha=None, channels=None, lats=None, lons=None):
    mu_list, ls_list = [], []

    with torch.inference_mode():
        for s in range(0, x_cpu.shape[0], batch_size):
            e = min(s + batch_size, x_cpu.shape[0])
            xb = x_cpu[s:e].to(device)

            if box is not None and alpha is not None:
                xb = perturb_box(xb, lats=lats, lons=lons, box=box, alpha=alpha, channels=channels)

            mu, log_sigma = model(xb)
            mu_list.append(mu.squeeze(-1).cpu())
            ls_list.append(log_sigma.squeeze(-1).cpu())

    return torch.cat(mu_list).numpy(), torch.cat(ls_list).numpy()

def perturb_box(x, lats, lons, box, alpha, channels=None):
    lat_mask, lon_mask = box_mask(lats, lons, *box)
    lat_idx = torch.as_tensor(np.where(lat_mask)[0], device=x.device)
    lon_idx = torch.as_tensor(np.where(lon_mask)[0], device=x.device)

    x2 = x.clone()
    if channels is None:
        x2[:, :, :, lat_idx[:, None], lon_idx] += alpha * x[:, :, :, lat_idx[:, None], lon_idx]
    else:
        x2[:, channels, :, lat_idx[:, None], lon_idx] += alpha * x[:, channels, :, lat_idx[:, None], lon_idx]
    return x2


def perturbation(model, x_cpu, lats, lons, boxes, alphas, device, batch_size=64, channel_idx=None):
    base_mu, base_ls = infer_mu_logsigma(
        model, x_cpu, device, batch_size=batch_size
    )

    names = list(boxes.keys())
    nreg, na, ns = len(names), len(alphas), len(base_mu)

    pert_mu  = np.empty((nreg, na, ns), dtype=np.float32)
    pert_ls  = np.empty((nreg, na, ns), dtype=np.float32)
    delta_mu = np.empty((nreg, na, ns), dtype=np.float32)
    delta_ls = np.empty((nreg, na, ns), dtype=np.float32)

    for i, name in enumerate(names):
        box = boxes[name]
        for j, a in enumerate(alphas):
            mu_p, ls_p = infer_mu_logsigma(
                model, x_cpu, device, batch_size=batch_size,
                box=box, alpha=a, channels=channel_idx, lats=lats, lons=lons
            )
            pert_mu[i, j]  = mu_p
            pert_ls[i, j]  = ls_p
            delta_mu[i, j] = mu_p - base_mu
            delta_ls[i, j] = ls_p - base_ls

    return {
        "base_mu": base_mu,
        "base_log_sigma": base_ls,
        "pert_mu": pert_mu,
        "pert_log_sigma": pert_ls,
        "delta_mu": delta_mu,
        "delta_log_sigma": delta_ls,
        "region_names": np.array(names),
        "region_boxes": np.array([boxes[k] for k in names], dtype=np.float32),
        "alphas": np.array(alphas, dtype=np.float32),
    }



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)

    lead_time = 9
    batch_size = 64

    alphas = [-1.0, -0.5, 0.5, 1.0]
    boxes = {
    "midlat": (30, 45, 80, 200),
    "subtrop": (7.5, 27.5, 120, 200),
    "tropics": (-10, 5, 60, 180),
    }


    channel_idx = None
    rt_test = lats = lons = None
    
    path = '.data/era5/ipt_data'
    variables = [
        'mtnlwrf', 'z850', 'z500', 'z200', 'u850', 'u200',
        'v850', 'v200', 'w500', 't2m', 'tcwv'
    ]

    rt_test = None
    C = 12
    Tte = 976
    x_test_t  = torch.empty((Tte, C, 5, 30, 144), dtype=torch.float32)
    

    for c, variable in enumerate(variables):
        data = np.load(f'{path}/{variable}.npz')
        
        if variable == 'mtnlwrf':
            data_i = - data['data'][:,13:43,:]  # 57.5N-15S
        else:
            data_i = data['data'][:,13:43,:]
        real_time = pd.to_datetime(data['rt'][:])
        x_train_i, x_test_i, rt_test_i = preprocess(data_i, real_time)
        x_train_i = x_train_i.astype(np.float32, copy=False)
        x_test_i  = x_test_i.astype(np.float32, copy=False)
        std = x_train_i.std(axis=0, dtype=np.float32) + 1e-5
        x_test_norm = x_test_i / std
        #print(x_train_norm.shape[0], x_test_norm.shape[0])
        x_test_t[:, c] = torch.from_numpy(x_test_norm)

        if rt_test is None:
            rt_test = rt_test_i
        if lats is None:
            lats = data['lat'][13:43]
        if lons is None:
            lons = data['lon']

    print('x_test_t =', x_test_t.shape)   # (N, C, lag, H, W)
    print('rt_test =', rt_test.shape)
    print('lats =', lats.shape)

    out_dir = f'./results/perturbation/{lead_time:02}'
    os.makedirs(out_dir, exist_ok=True)

    all_base_mu = []
    all_base_ls = []
    all_delta_mu = []
    all_delta_ls = []

    for seed in range(10):
        print("=" * 80)
        print("seed =", seed)

        model_path = (
            
            f'./results/model/'
            f'fine-tuning/{lead_time:02}/{seed:03}_m010_2016-2023.pth'
        )

        model = Conv3DAttention(input_shape=x_test_t[0].shape).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        result = perturbation(
            model=model,
            x_cpu=x_test_t,
            lats=lats,
            lons=lons,
            boxes=boxes,
            alphas=alphas,
            device=device,
            batch_size=batch_size,
            channel_idx=channel_idx,
        )

        all_base_mu.append(result["base_mu"])
        all_base_ls.append(result["base_log_sigma"])
        all_delta_mu.append(result["delta_mu"])
        all_delta_ls.append(result["delta_log_sigma"])

        np.savez(
            f"{out_dir}/seed_{seed:03}_perturbation_2016-2023.npz",
            base_mu=result["base_mu"],
            base_log_sigma=result["base_log_sigma"],
            pert_mu=result["pert_mu"],
            pert_log_sigma=result["pert_log_sigma"],
            delta_mu=result["delta_mu"],
            delta_log_sigma=result["delta_log_sigma"],
            region_names=result["region_names"],
            region_boxes=result["region_boxes"],
            alphas=result["alphas"],
            lats=lats,
            lons=lons,
            time=rt_test.values.astype("datetime64[ns]"),
            lead_time=np.array([lead_time], dtype=np.int32),
        )
        print(f"saved: seed={seed:03d}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_base_mu = np.stack(all_base_mu, axis=0)
    all_base_ls = np.stack(all_base_ls, axis=0)
    all_delta_mu = np.stack(all_delta_mu, axis=0)
    all_delta_ls = np.stack(all_delta_ls, axis=0)

    np.savez(
        f"{out_dir}/seed_mean_perturbation_2016-2023.npz",
        base_mu_mean=all_base_mu.mean(axis=0),
        base_mu_std=all_base_mu.std(axis=0),
        base_log_sigma_mean=all_base_ls.mean(axis=0),
        base_log_sigma_std=all_base_ls.std(axis=0),
        delta_mu_mean=all_delta_mu.mean(axis=0),
        delta_mu_std=all_delta_mu.std(axis=0),
        delta_log_sigma_mean=all_delta_ls.mean(axis=0),
        delta_log_sigma_std=all_delta_ls.std(axis=0),
        region_names=result["region_names"],
        region_boxes=result["region_boxes"],
        alphas=result["alphas"],
        lats=lats,
        lons=lons,
        time=rt_test.values.astype("datetime64[ns]"),
        lead_time=np.array([lead_time], dtype=np.int32),
    )
    print("saved: seed_mean")
