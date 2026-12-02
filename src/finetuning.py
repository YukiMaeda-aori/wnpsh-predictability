import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.optim as optimizers
import torch.nn.functional as F
from sklearn.utils import shuffle
from torch.distributions.normal import Normal
from callbacks import EarlyStopping
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.utils import clip_grad_norm_
from model import Conv3DAttention


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

VAL_YEARS = (1996, 1999)

def indexing(lead_time, real_time, sup_data):
    rt = real_time[4:-lead_time-1]
    t_data = sup_data[lead_time+4:-1]
    mjjas = (rt.month >= 5) & (rt.month <= 9)

    # evaluation
    #is_eval = (rt.year > 1999) & (rt.year <= 2007)
    #is_eval = (rt.year > 2007) & (rt.year <= 2015)
    is_eval = (rt.year > 2015) & (rt.year <= 2023)
    # validation
    is_val  = (rt.year >= VAL_YEARS[0]) & (rt.year <= VAL_YEARS[1])

    idx_train = np.where(mjjas & ~is_eval & ~is_val)[0]
    idx_val   = np.where(mjjas &  is_val)[0]
    idx_test  = np.where(mjjas &  is_eval)[0]

    t_train = t_data[idx_train]
    t_val = t_data[idx_val]
    t_test = t_data[idx_test]

    std = t_train.std()
    print(std)
    return (rt, rt[idx_test],
            t_train/std, t_val/std, t_test/std)

def preprocess(data, real_time):
    rt = real_time[4:-1]
    ipt = np.stack([data[4-lag:-1-lag] for lag in range(5)], axis=1)
    mjjas = (rt.month >= 5) & (rt.month <= 9)

    # evaluation
    #is_eval = (rt.year > 1999) & (rt.year <= 2007)
    #is_eval = (rt.year > 2007) & (rt.year <= 2015)
    is_eval = (rt.year > 2015) & (rt.year <= 2023)
    # validation
    is_val  = (rt.year >= VAL_YEARS[0]) & (rt.year <= VAL_YEARS[1])

    ipt_train = np.where(mjjas & ~is_eval & ~is_val)[0]
    ipt_val   = np.where(mjjas &  is_val)[0]
    ipt_test  = np.where(mjjas &  is_eval)[0]

    return (ipt[ipt_train], ipt[ipt_val], ipt[ipt_test])



class CRPSLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sqrt_pi_inv = 1.0 / torch.sqrt(torch.tensor(np.pi))
        
    def forward(self, y, mu, log_sigma):
        sigma = torch.exp(log_sigma) + 1e-6
        z = (y - mu) / sigma
        normal = Normal(0, 1)
        cdf = normal.cdf(z)
        pdf = torch.exp(normal.log_prob(z))
        crps = sigma * (z * (2 * cdf - 1) + 2 * pdf - self.sqrt_pi_inv)
        return crps.mean()

        
def culc_cor(predict, y_test, lead_time):
  cor = np.corrcoef(predict[:], y_test[:,0])[0,1]
  return cor
  
def culc_bimodal_cor(predict, y_test, lead_time):
  cor = (np.sum(predict[:,0] * y_test[:,0], axis=0) + np.sum(predict[:,1] * y_test[:,1], axis=0)) / \
          (np.sqrt(np.sum(predict[:,0] ** 2 + predict[:,1] ** 2, axis=0)) * np.sqrt(np.sum(y_test[:,0] ** 2 + y_test[:,1] ** 2, axis=0)))
  return cor



'''
main program
'''
if __name__ == '__main__':
    #np.random.seed(123)
    #torch.manual_seed(123)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    

    
    path = './data/ipt_data/'
    variables = ['mtnlwrf', 'z850', 'z500', 'z200', 'u850', 'u200', 'v850', 'v200', 'w500', 't2m', 'tcwv']
    #for pritraining:['ULWT', 'Z850', 'Z500', 'Z200', 'U850', 'U200', 'V850', 'V200', 'OMEGA500', 'TA', 'PRECIPI']

    C = 12
    x_train_list, x_valid_list, x_test_list = [], [], []                 
    for c, variable in enumerate(variables):
        data = np.load(f'{path}/{variable}.npz')
        #print('Loading:', member, variable)
        if variable == 'mtnlwrf':
          data_i = - data['data'][:,13:43,:]  # 57.5N-15S
        else:
          data_i = data['data'][:,13:43,:]
        real_time = pd.to_datetime(data['rt'][:])
        xtr, xva, xte = preprocess(data_i, real_time)
        xtr, xva, xte = (a.astype(np.float32, copy=False) for a in (xtr, xva, xte))
        std = xtr.std(axis=0, dtype=np.float32) + 1e-5
        x_train_list.append(xtr/std); x_valid_list.append(xva/std); x_test_list.append(xte/std)
    
    def to_tensor(lst, C):
        arr = np.stack(lst, axis=1)
        if arr.shape[1] < C:
            pad = np.zeros((arr.shape[0], C - arr.shape[1]) + arr.shape[2:],
                           dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        return torch.from_numpy(arr)

    x_train_t = to_tensor(x_train_list, C)
    x_valid_t = to_tensor(x_valid_list, C)
    x_test_t  = to_tensor(x_test_list,  C)

    print(x_train_t.shape, x_valid_t.shape, x_test_t.shape)
    time = data['rt'][:]
    real_time = pd.to_datetime(time)
  
    data_file = './data/wnpsh_eddy_idx_5d_rm.npz'
    
    wpsh = np.load(data_file)['wnpsh'][:,np.newaxis]
  
    '''
    training description
    '''
    def train_step(x, t):
        model.train()
        optimizer.zero_grad()
        mu, log_sigma = model(x)
        crps = loss_fn(t, mu, log_sigma)
        preds = torch.cat((mu, log_sigma), dim=1)
        crps.backward()
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        return crps, preds
    
    def test_step(x, t):
        model.eval()
        mu, log_sigma = model(x) 
        crps = loss_fn(t, mu, log_sigma)
        preds = torch.cat((mu, log_sigma), dim=1)
        return crps, preds
  
    def warmup_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        return 1.0
        
    def cosine_annealing_lr(epoch, T_max, eta_max, eta_min):
        lr = eta_min + 0.5 * (eta_max - eta_min) * (1 + np.cos(np.pi * epoch / T_max))
        return lr

    def warmup_cosine_lambda(epoch):
        if epoch < warmup_epochs:
        # warmup
            return epoch / warmup_epochs
        # cosine annealing
        progress = (epoch - warmup_epochs) / (50 - warmup_epochs)
        return eta_min + 0.5 * (eta_max - eta_min) * (1 + np.cos(np.pi * progress))

    
    #lt_box = [20]
    lt_box = np.arange(0, 31)
  
    for lead_time in lt_box:
        print('==== lead time : {} day ====='.format(lead_time))
        # answer data
        rt, rt_test, t_train, t_valid, t_test = indexing(lead_time, real_time, sup_data=wpsh)
        print('rt, t_train, t_test = ', rt.shape, t_train.shape, t_valid.shape, t_test.shape)
        
        #batch_size = 128
        #batch_size = 256
        batch_size = 64
        epoch_num = 50
        warmup_epochs = 5
        eta_min = 1e-5
        eta_max =1.0
        
        n_batches = x_train_t.shape[0] // batch_size
        n_valid_batches = x_valid_t.shape[0] // batch_size
        n_test_batches = x_test_t.shape[0] // batch_size
    
        train_dataset = torch.utils.data.TensorDataset(
            x_train_t, 
            torch.Tensor(t_train),

        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=0, 
            pin_memory=True)
        
        t_valid_loader = t_valid.copy()

        valid_dataset = torch.utils.data.TensorDataset(
            x_valid_t, 
            torch.Tensor(t_valid_loader), 
        )
        valid_loader = torch.utils.data.DataLoader(
            valid_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=0, 
            pin_memory=True)
        
        t_test_loader = t_test.copy()

        test_dataset = torch.utils.data.TensorDataset(
            x_test_t, 
            torch.Tensor(t_test_loader), 
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=0, 
            pin_memory=True)
    
        for seed in range(10):
            print('Seed = ', seed)
            model_path = f'./results/model/pre-training/{lead_time:02}/{seed:03}_m10.pth'
            state_dict = torch.load(model_path)
            model = Conv3DAttention(input_shape=x_train_t[0].shape)
            model.load_state_dict(state_dict)
            
            model = nn.DataParallel(model)
            model = model.to(device)
            es = EarlyStopping(patience=5, 
                                verbose=0,   # EalyStopping Counter
                                path=f'./results/model/fine-tuning/{lead_time:02}/{seed:03}_m010_2016-2023.pth'
                                )
            loss_fn = CRPSLoss()
            optimizer = optimizers.AdamW(model.parameters(), weight_decay=0.01, lr=1e-6)
            scheduler = LambdaLR(optimizer, lr_lambda=warmup_cosine_lambda)

            
            for epoch in range(epoch_num):
                train_loss = 0.
                valid_loss = 0.
                loss = 0.
                preds_list = []
        
                for x_, t_ in train_loader:
                    x_ = x_.to(device)
                    t_ = t_.to(device)
                    loss, _ = train_step(x_, t_) 
                    train_loss += loss.item()
                
                scheduler.step()
                
                with torch.no_grad():
                    for x_, t_ in valid_loader:
                        x_ = torch.Tensor(x_).to(device)
                        t_ = torch.Tensor(t_).to(device)
                        vl_, pt_ = test_step(x_, t_)
                        valid_loss += vl_.item()

                print('epoch: {}, loss: {:.3}, valid loss: {:.3}, lr: {:.3}'.format(
                epoch+1,
                train_loss/n_batches,
                valid_loss/n_valid_batches,
                optimizer.param_groups[0]['lr'],
                ))

                es_counter = es(valid_loss, model)
                if (epoch > warmup_epochs) and es.early_stop:
                    print('Early stopping')
                    break


            model.module.load_state_dict(torch.load(es.path))
            model.eval()
            preds_list = []
    
            with torch.no_grad():
                for x_, t_ in test_loader:
                    x_ = x_.to(device); t_ = t_.to(device)
                    _, pt_ = test_step(x_, t_)
                    preds_list.append(pt_)
            preds_test = torch.cat(preds_list, dim=0)
            predict = preds_test.cpu().numpy() 
    
            print('test lead time {} day: WNPSH  = '.format(lead_time), culc_cor(predict[:,0], t_test, lead_time))         
            np.savez(f'./results/array/fine-tuning/{lead_time:02}/{seed:03}_m010_2026-2023.npz', predict=predict, wpsh=t_test)

print('==== Finish ====')
